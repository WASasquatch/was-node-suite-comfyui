"""Letters, logos and mattes as solid relief."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import MODEL_3D, SHAPES

#: Edge shapes, in the order the menu lists them.
BEVELS = ("round", "flat", "cove", "chisel")


class MeshExtrude(io.ComfyNode):
    """Raise a flat shape into a solid with shaped edges."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshExtrude",
            display_name="Mesh Extrude",
            search_aliases=["WASMeshExtrude", "Mesh Extrude", "3d text", "text to mesh", "logo to 3d", "svg to 3d", "mask to mesh",
                            "bevel", "chisel letters", "relief", "emboss", "cookie cutter"],
            category="WAS Suite/3D/Build",
            description=(
                "Turn letters, a drawn shape, a logo or any mask into a solid 3D model with bevelled edges. The face, bevel, sides "
                "and back are parts of their own, so each can take its own material."
            ),
            inputs=[
                io.MultiType.Input("shape", [SHAPES, io.Mask],
                                   tooltip="What to raise: Procedural Text, Procedural Shape, a closed Procedural Path, or a mask such as the one Load SVG gives."),
                io.Float.Input("depth", default=0.1, min=0.0001, max=100.0, step=0.005, tooltip="How thick it is, as a share of the canvas height: `0.05` = a badge; `0.1` = a sign; `0.5` = a block."),
                io.Float.Input("bevel", default=0.01, min=0.0, max=10.0, step=0.001, tooltip="How far in from its outline the edge is shaped, as a share of the canvas height: `0` = square edges; `0.01` = a fine bevel on large letters."),
                io.Combo.Input("bevel_shape", options=list(BEVELS), default="round",
                               tooltip="`round` = rolled over; `flat` = cut at a slant; `cove` = hollowed; `chisel` = carved letters, climbing to a ridge along the middle, with `bevel` as the height of the ridge."),
                io.Int.Input("bevel_steps", default=6, min=1, max=64, step=1, tooltip="Pieces a rounded or hollowed edge is made of: `1` = a slant; `6` = smooth; `16` = smooth up close."),
                io.Boolean.Input("both_sides", default=False, tooltip="`true` = the back edge is shaped too, as on a coin; `false` = a flat back."),
                io.Float.Input("height", default=0.0, min=0.0, max=1000.0, step=0.01, tooltip="How tall the model is, in metres: `2` = a sign on a wall; `0` = one metre for each canvas height."),
                io.String.Input("color", default="#c8c8c8", tooltip="Its colour, as `#c0a060` or `orange`."),
                io.Float.Input("roughness", default=0.6, min=0.0, max=1.0, step=0.01, tooltip="How it shines: `0.1` = polished; `0.6` = satin; `1` = chalk."),
                io.Float.Input("metal", default=0.0, min=0.0, max=1.0, step=0.01, tooltip="What it is: `0` = stone, wood, plastic or skin; `1` = bare metal."),
                io.Boolean.Input("separate_pieces", default=False, tooltip="`true` = every separate piece is a part of its own, left to right, as `letters 1`, `letters 2`; `false` = parts for the face, back, bevel and sides."),
                io.Float.Input("bevel_height", default=0.0, min=0.0, max=10.0, step=0.001, advanced=True, tooltip="How far down the edge is shaped, as a share of the canvas height: `0` = the same as `bevel`; `0.002` with a wide bevel = a shallow dish."),
                io.Float.Input("soften", default=0.0, min=0.0, max=50.0, step=0.1, advanced=True, tooltip="Rounds the outline off first, in pixels: `0` = as drawn; `1.5` = takes the steps out of a hard-edged mask."),
                io.Int.Input("detail", default=1536, min=64, max=8192, step=64, advanced=True, tooltip="Steps along its longest side the outline is followed at: `512` = a quick look; `1536` = crisp letters; `4096` = tiny print in a large shape."),
                io.Float.Input("reach", default=4.0, min=0.5, max=50.0, step=0.5, advanced=True, tooltip="Canvas heights from the middle searched each way: `4` = a line of text eight times as wide as the canvas is tall. What lies beyond is cut off."),
                io.Float.Input("crease_angle", default=40.0, min=0.0, max=180.0, step=1.0, advanced=True, tooltip="Turns of the outline sharper than this many degrees stay sharp edges: `40` = smooth curves and crisp corners."),
                io.String.Input("name", default="letters", advanced=True, tooltip="What its parts are called in the model, such as `logo`, which gives `logo face` and `logo sides`."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The model, for the mesh nodes, 3D Model Save and Three Load Model."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model."),
                io.String.Output("report", tooltip="Its pieces, size, triangles and the time taken."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, shape, depth=0.1, bevel=0.01, bevel_shape="round", bevel_steps=6, both_sides=False, height=0.0, color="#c8c8c8",
                roughness=0.6, metal=0.0, separate_pieces=False, bevel_height=0.0, soften=0.0, detail=1536, reach=4.0, crease_angle=40.0,
                name="letters") -> io.NodeOutput:
        """Follow the outline, raise each piece and split the result into parts.

        Raises:
            ValueError: There is no shape, or it is only open lines.
        """
        import time

        import torch

        from ...modules.interface.progress import progress_bar
        from ...modules.mesh import build, device, relief
        from ...modules.model3d import made
        from ...modules.model3d.scene import Model3D
        from ...modules.procedural import outlines

        began = time.perf_counter()
        if bevel_shape not in BEVELS:
            raise ValueError(f"`{str(bevel_shape)[:40]}` is not one of {', '.join(BEVELS)}")
        run = made.working_run()
        with torch.inference_mode():
            found = outlines.pieces(shape, int(detail), float(reach), float(soften), run)
        found = [(outer.clone(), [hole.clone() for hole in holes]) for outer, holes in found]
        found.sort(key=lambda piece: float(piece[0][:, 0].amin()))
        where = device.compute_device()
        where = where if where.type == "cuda" else torch.device("cpu")
        bar = progress_bar(len(found))
        solids = []
        for outer, holes in found:
            solids.append(relief.raised([outer, *holes], float(depth), float(bevel), float(bevel_height), bevel_shape, int(bevel_steps),
                                        bool(both_sides), device=where, crease=float(crease_angle), step=run.halt))
            bar.update(1)
        places = torch.cat([solid.places for solid in solids])
        scaled = made.grown(places, height).split([len(solid.places) for solid in solids])
        solids = [solid.moved(spots) for solid, spots in zip(solids, scaled)]
        name = made.named(name, "letters")
        material = made.surface(name, color, roughness, metal)
        parts = []
        if separate_pieces:
            parts = [build.part(solid, f"{name} {number}", material) for number, solid in enumerate(solids, 1)]
        else:
            whole = build.joined(solids) if len(solids) > 1 else solids[0]
            for kind, word in ((relief.FACE, "face"), (relief.BEVEL, "bevel"), (relief.SIDES, "sides"), (relief.BACK, "back")):
                chosen = whole.kinds == kind
                if bool(chosen.any()):
                    parts.append(build.part(whole, f"{name} {word}", made.surface(f"{name} {word}", color, roughness, metal), chosen))
        # Texture coordinates laid over the canvas, the right way up.
        for part in parts:
            part.uvs = torch.stack((part.uvs[:, 0] + 0.5, 0.5 - part.uvs[:, 1]), -1)
        model = Model3D(parts=parts).copy()
        size = torch.cat(scaled)
        size = " x ".join(f"{each:.3g}" for each in (size.amax(0) - size.amin(0)).tolist())
        total = sum(part.triangle_count for part in parts)
        holes = sum(len(each[1]) for each in found)
        said = f"{len(found)} piece{'s' if len(found) != 1 else ''}, {total:,} triangles, {size} m"
        return made.answer(cls, model, "Mesh Extrude", said, time.perf_counter() - began,
                           [f"{part.name}: {part.triangle_count:,} triangles" for part in parts[:40]],
                           counts={"pieces": len(found), "holes": holes})
