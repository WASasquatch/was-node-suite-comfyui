"""Two 3D models as one."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D


class Model3DMerge(io.ComfyNode):
    """Put one model into another."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASModel3DMerge",
            display_name="3D Model Merge",
            search_aliases=["WASModel3DMerge", "3D Model Merge", "combine models", "join models", "add model", "group", "append", "assemble"],
            category="WAS Suite/3D/Model",
            description=(
                "Put two models into one, each part left as it is and where it is, with skeletons, motions and shape keys. "
                "Chain several to add more. Mesh Boolean melts models into one skin instead."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="The first model. Its skeleton and settings lead where both have one."),
                io.MultiType.Input("added", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="What is put into it, such as a hat, a table or another figure."),
                io.String.Input("name", default="", tooltip="Put before the names of the added parts so other nodes can pick them, such as `hat` for `hat/brim`. Empty = the names they have."),
                io.Float.Input("move_x", default=0.0, min=-10000.0, max=10000.0, step=0.01, advanced=True, tooltip="Metres the added model is moved to its own left: `0`; `0.5`."),
                io.Float.Input("move_y", default=0.0, min=-10000.0, max=10000.0, step=0.01, advanced=True, tooltip="Metres it is moved up: `0`; `1` = onto a table."),
                io.Float.Input("move_z", default=0.0, min=-10000.0, max=10000.0, step=0.01, advanced=True, tooltip="Metres it is moved towards the viewer: `0`; `0.5`."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="Both models as one, for the mesh nodes, 3D Model Save and Three Load Model."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.String.Output("report", tooltip="What each model brought: parts, triangles, joints and motions."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model_3d, added, name="", move_x=0.0, move_y=0.0, move_z=0.0) -> io.NodeOutput:
        """Read both, move the second and add it to the first."""
        import time

        import torch

        from ...modules.model3d import inputs, made, merge, orient, report

        began = time.perf_counter()
        model, other = inputs.to_model(model_3d, copies=True), inputs.to_model(added, copies=True)
        before = report.figures(model)
        if move_x or move_y or move_z:
            place = torch.eye(4, dtype=torch.float64)
            place[:3, 3] = torch.tensor((float(move_x), float(move_y), float(move_z)), dtype=torch.float64)
            orient.transform(other, place)
        prefix = str(name or "").strip().strip("/")[:40]
        if prefix:
            for part in other.parts:
                part.name = f"{prefix}/{part.name}" if part.name else prefix
        apart = _own_bones(model, other, prefix or "added")
        brought = f"{len(other.parts)} part{'s' if len(other.parts) != 1 else ''}, {other.triangle_count:,} triangles"
        counts = merge.add_model(model, other)
        lines = [f"{key}: {value}" for key, value in counts.items() if value]
        if apart:
            lines.append(f"both have bones of the same names in other places, so those of the second now begin with `{prefix or 'added'}/`")
        return made.answer(cls, model, "3D Model Merge", f"{len(model.parts)} parts, {brought} added", time.perf_counter() - began, lines, before=before)


def _own_bones(model, other, prefix: str) -> bool:
    """Rename the added model's bones where they are another figure's, changed in place. Bones that stand alike are shared."""
    if model.skeleton is None or other.skeleton is None:
        return False
    first, second = model.skeleton, other.skeleton
    places = {name: index for index, name in enumerate(first.names)}
    shared = [(places[name], index) for index, name in enumerate(second.names) if name in places]
    if not shared:
        return False
    heads = first.heads()
    size = float((heads.amax(0) - heads.amin(0)).max()) or 1.0
    off = max(float((heads[one] - second.heads()[two]).norm()) for one, two in shared)
    if off <= size * 0.01:
        return False
    taken, names = set(first.names), []
    for name in second.names:
        made, number = f"{prefix}/{name}", 2
        while made in taken:
            made, number = f"{prefix} {number}/{name}", number + 1
        taken.add(made)
        names.append(made)
    second.names = names
    return True
