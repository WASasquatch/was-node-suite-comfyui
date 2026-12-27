"""Relief from any procedural look or picture, pressed into a model."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, FILE_3D, FILE_3D_FBX, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_OBJ, MODEL_3D

#: Ways the relief is laid on, in the order the menu lists them.
MAPPINGS = ("solid", "box", "front", "around", "texture coordinates")

#: Most triangles the node may be asked for.
LIMIT = 30_000_000


class MeshDisplace(io.ComfyNode):
    """Push a model's surface in and out by a height."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshDisplace",
            display_name="Mesh Displace",
            search_aliases=["WASMeshDisplace", "Mesh Displace", "displacement", "height map", "emboss", "engrave", "sculpt detail",
                            "bump to geometry", "bark", "hammered metal", "stone surface", "noise deform"],
            category="WAS Suite/3D/Build",
            description=(
                "Press real relief into any model from a procedural look, a height map or a mask: hammered metal, bark, engraving, "
                "scales. The model gets as many triangles as the detail needs, round shapes stay round, and no seam opens."
            ),
            inputs=[
                io.MultiType.Input("model_3d", types=[MODEL_3D, io.Mesh, FILE_3D, FILE_3D_GLB, FILE_3D_GLTF, FILE_3D_FBX, FILE_3D_OBJ], tooltip="The model to work on: a 3D model from another 3D node, a mesh from core's mesh nodes, or a GLB, glTF, VRM, FBX or OBJ file from Load 3D or a 3D generator such as Tripo."),
                io.MultiType.Input("height", [FIELD, io.Image, io.Mask], tooltip="How high the surface stands at each place: any procedural value, a height map, a depth map or a mask. White rises by `strength`."),
                io.Float.Input("strength", default=0.02, min=-10.0, max=10.0, step=0.001, tooltip="How far white moves the surface, as a share of the model's longest side: `0.005` = hammer marks; `0.02` = bark; below `0` = pressed in."),
                io.Float.Input("middle", default=0.0, min=-10.0, max=10.0, step=0.01, tooltip="The value that leaves the surface where it was: `0` = everything rises; `0.5` = dark sinks and light rises."),
                io.Combo.Input("mapping", options=list(MAPPINGS), default="solid",
                               tooltip="`solid` = carved out of the look as from a block, best for noise; `box` = laid on from six sides, best for pictures; `front` = from the viewer; `around` = wrapped round the upright axis; `texture coordinates` = the model's own."),
                io.Float.Input("repeat", default=1.0, min=0.01, max=1000.0, step=0.1, tooltip="Times it goes across the model: `1` = once along its longest side; `4` = four times as fine. `around` takes whole numbers."),
                io.MultiType.Input("mask", [FIELD, io.Image, io.Mask], optional=True, tooltip="Where it works, laid on the same way: `1` = in full; `0` = the surface is left alone. Unwired = everywhere."),
                io.Int.Input("detail", default=256, min=8, max=4096, step=8, tooltip="Edges along its longest side: `128` = a quick look; `256` = most relief; `768` = fine engraving. Double can make four times the triangles."),
                io.Boolean.Input("even", default=False, advanced=True, tooltip="`false` = small triangles only where the relief bends, several times fewer in all; `true` = the whole surface as fine, for sculpting on."),
                io.Float.Input("crease_angle", default=60.0, min=0.0, max=180.0, step=1.0, advanced=True, tooltip="Folds sharper than this many degrees stay sharp edges: `60` = soft relief and crisp cuts; `180` = smooth everywhere."),
                io.Int.Input("max_faces", default=6_000_000, min=1000, max=LIMIT, step=1000, advanced=True, tooltip="Most triangles the chosen parts may end up with, such as 6000000. The node stops with a message before building more."),
                io.String.Input("parts", default="", advanced=True, tooltip="Parts to work on: comma-separated names or labels, wildcards allowed, such as `armor, shield*`. Empty works on every part."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The whole model: parts with their materials, and the skeleton, skin, springs, expressions and animations it carries."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. Parts are merged, their textures packed into one atlas, and the skeleton left out."),
                io.String.Output("report", tooltip="Triangles before and after, how far the surface moved in millimetres, and the time taken."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, model_3d, height, strength=0.02, middle=0.0, mapping="solid", repeat=1.0, mask=None, detail=256, even=False, crease_angle=60.0,
                max_faces=6_000_000, parts="") -> io.NodeOutput:
        """Split the chosen parts finely enough, then move them.

        Raises:
            ValueError: No part matches, the detail needs more than ``max_faces``, or the parts have no texture coordinates to lay it by.
        """
        import time

        import torch

        from ...modules.mesh import displace
        from ...modules.model3d import edit, inputs, made, report, selection

        began = time.perf_counter()
        if mapping not in MAPPINGS:
            raise ValueError(f"`{str(mapping)[:40]}` is not one of {', '.join(MAPPINGS)}")
        model = inputs.to_model(model_3d)
        before = report.figures(model)
        chosen = [index for index in selection.selected(model, parts) if model.parts[index].triangle_count]
        if not chosen:
            raise ValueError(f"no part with triangles matches '{str(parts)[:80]}'; the model's parts are {edit.part_names(model)}. "
                             "Leave parts empty to work on every part.")
        low = torch.stack([model.parts[index].bounds()[0] for index in chosen]).amin(0)
        high = torch.stack([model.parts[index].bounds()[1] for index in chosen]).amax(0)
        span = float((high - low).max())
        readers = [displace.reader(value, repeat / detail / 2) for value in (height, mask) if value is not None]

        def lifted(places, normals, uvs):
            with torch.inference_mode():
                held = [displace.laid(read, mapping, places, normals, uvs, low.to(places), high.to(places), float(repeat), aspect, tiled)[:, 0]
                        for read, aspect, tiled in readers]
                value = (held[0] - float(middle)) * float(strength) * span
                value = value * held[1].clamp(0, 1) if len(held) > 1 else value
            return value.clone()

        joints = model.skeleton.count if model.skeleton is not None else 0
        new, least, most = displace.displaced([model.parts[index] for index in chosen], joints, lifted, span / int(detail),
                                              min(int(max_faces), LIMIT), float(crease_angle), made.working_run().halt, bool(even),
                                              [part for index, part in enumerate(model.parts) if index not in chosen])
        old = sum(model.parts[index].triangle_count for index in chosen)
        lines = []
        for index, part in zip(chosen, new):
            lines.append(f"{part.name or 'part ' + str(index)}: {model.parts[index].triangle_count:,} -> {part.triangle_count:,} triangles")
            model.parts[index] = part
        after = sum(part.triangle_count for part in new)
        said = f"{old:,} -> {after:,} triangles, moved {least * 1000:.3g} to {most * 1000:.3g} mm"
        return made.answer(cls, model, "Mesh Displace", said, time.perf_counter() - began, lines[:40], before=before,
                           facts={"mapping": mapping, "parts": edit.part_names(model, 8)})
