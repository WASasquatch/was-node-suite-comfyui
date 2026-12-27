"""Join, cut or overlap two closed models."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D

#: The operations, in the order the menu lists them.
OPERATIONS = ("cut", "join", "overlap")

#: Whose material a cut leaves behind.
CUT_SURFACES = ("as the tool", "as the model")


class MeshBoolean(io.ComfyNode):
    """Work two closed models into one."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshBoolean",
            display_name="Mesh Boolean",
            search_aliases=["WASMeshBoolean", "Mesh Boolean", "csg", "union", "difference", "subtract", "intersection", "intersect",
                            "cut hole", "drill", "carve", "weld solids", "merge overlapping", "3d print"],
            category="WAS Suite/3D/Build",
            description=(
                "Cut one closed model out of another, join them into a single skin, or keep only what they share. It works on the "
                "models' own triangles: untouched ones stay exactly as they were, and the answer is always closed."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="The model worked on. It has to be closed: 3D models made by the pack's build nodes are, scans often are not."),
                io.MultiType.Input("tool", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], optional=True, tooltip="The model cut out of it, joined to it or overlapped with it, already in its place: move it with 3D Model Transform. Unwired = the model's own overlapping pieces are joined into one skin."),
                io.Combo.Input("operation", options=list(OPERATIONS), default="cut",
                               tooltip="`cut` = the model with the tool taken out of it; `join` = both as one skin, nothing left inside; `overlap` = only what lies in both."),
                io.Combo.Input("cut_surface", options=list(CUT_SURFACES), default="as the tool",
                               tooltip="What the new surfaces are made of: `as the tool` = the tool's materials, a red core in a stone; `as the model` = the material of the first part worked on."),
                io.String.Input("parts", default="", advanced=True, tooltip="Parts of the model to work on: comma-separated names or labels, wildcards allowed, such as `body, armor*`. The rest is left alone. Empty works on every part."),
                io.String.Input("tool_parts", default="", advanced=True, tooltip="Parts of the tool to use, written the same way, such as `blade`. Empty uses every part."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The whole model: parts with their materials, and the skeleton, skin, springs, expressions and animations it carries."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.String.Output("report", tooltip="Triangles before and after, part by part, and the time taken."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model_3d, tool=None, operation="cut", cut_surface="as the tool", parts="", tool_parts="") -> io.NodeOutput:
        """Put the two models in one, work their parts together and drop what is empty.

        Raises:
            ValueError: A model is open, no part matches, nothing is left, or ``cut`` or ``overlap`` has no tool.
        """
        import time

        from ...modules.mesh import solids
        from ...modules.model3d import edit, inputs, made, merge, report, selection

        began = time.perf_counter()
        if operation not in OPERATIONS:
            raise ValueError(f"`{str(operation)[:40]}` is not one of {', '.join(OPERATIONS)}")
        if tool is None and operation != "join":
            raise ValueError(f"`{operation}` needs a second model. Wire one to `tool`, or choose `join` to weld the model's own pieces together")
        model = inputs.to_model(model_3d)
        before = report.figures(model)

        def chosen(held, text, word):
            found = [index for index in selection.selected(held, text) if held.parts[index].triangle_count]
            if not found:
                raise ValueError(f"no part of the {word} with triangles matches '{str(text)[:80]}'; its parts are {edit.part_names(held)}. "
                                 "Leave the box empty to use every part.")
            return found

        first = chosen(model, parts, "model")
        second = []
        if tool is not None:
            other = inputs.to_model(tool)
            wanted = chosen(other, tool_parts, "tool")
            offset = len(model.parts)
            # Parts of the tool that are not asked for do not join the model.
            merge.reindex_parts(other, [other.parts[index] for index in wanted], [[index] for index in wanted])
            merge.add_model(model, other)
            second = list(range(offset, len(model.parts)))
        joints = model.skeleton.count if model.skeleton is not None else 0
        old = {index: (model.parts[index].name or f"part {index}", model.parts[index].triangle_count) for index in (*first, *second)}
        held = list(model.parts)
        found = solids.combine_parts(held, first, second, operation, joints, first[0] if second and cut_surface == "as the model" else None)
        lines = [f"{name}: {count:,} -> {held[index].triangle_count if held[index] is not None else 0:,} triangles"
                 for index, (name, count) in old.items()]
        left = [index for index, part in enumerate(held) if part is not None]
        merge.reindex_parts(model, [held[index] for index in left], [[index] for index in left])
        after = sum(part.triangle_count for part in model.parts)
        said = f"{operation}, {sum(count for _, count in old.values()):,} -> {after:,} triangles, {'closed' if not found['open'] else 'open'}"
        return made.answer(cls, model, "Mesh Boolean", said, time.perf_counter() - began, lines[:40], before=before,
                           counts={"open edges": found["open"]}, facts={"operation": operation})
