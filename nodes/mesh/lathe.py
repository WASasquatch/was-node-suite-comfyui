"""A profile turned into a vessel."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import MODEL_3D, SHAPES


class MeshLathe(io.ComfyNode):
    """Turn a drawn profile round an upright axis."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshLathe",
            display_name="Mesh Lathe",
            search_aliases=["WASMeshLathe", "Mesh Lathe", "revolve", "surface of revolution", "vase", "goblet", "bottle", "bowl",
                            "turned wood", "chess piece", "wheel", "spin"],
            category="WAS Suite/3D/Build",
            description=(
                "Turn a drawn profile round an upright axis into a vase, goblet, bottle, bowl, column or wheel. Draw the right half "
                "of its outline: the middle of the canvas is the axis."
            ),
            inputs=[
                io.MultiType.Input("profile", [SHAPES, io.Mask],
                                   tooltip="Half of its outline, right of the canvas middle, from Procedural Path. A line that starts and ends on the middle is solid; a closed shape beside it makes a ring."),
                io.Float.Input("thickness", default=0.0, min=0.0, max=10.0, step=0.001, tooltip="Gives an open line a wall this thick, as a share of the canvas height: `0` = the line is the surface; `0.01` = a bowl from a single curve."),
                io.Int.Input("segments", default=96, min=3, max=4096, step=1, tooltip="Pieces round a full turn: `6` = six flat sides, as on a bolt; `96` = round; `512` = round up close."),
                io.Float.Input("angle", default=360.0, min=1.0, max=360.0, step=1.0, tooltip="Degrees it is turned: `360` = whole; `180` = a half."),
                io.Float.Input("height", default=0.0, min=0.0, max=1000.0, step=0.01, tooltip="How tall the model is, in metres: `0.2` = a goblet; `0` = one metre for each canvas height."),
                io.String.Input("color", default="#c8c8c8", tooltip="Its colour, as `#c0a060` or `orange`."),
                io.Float.Input("roughness", default=0.6, min=0.0, max=1.0, step=0.01, tooltip="How it shines: `0.1` = polished; `0.6` = satin; `1` = chalk."),
                io.Float.Input("metal", default=0.0, min=0.0, max=1.0, step=0.01, tooltip="What it is: `0` = stone, wood, plastic or skin; `1` = bare metal."),
                io.Float.Input("crease_angle", default=40.0, min=0.0, max=180.0, step=1.0, advanced=True, tooltip="Turns of the profile sharper than this many degrees stay sharp edges: `40` = smooth curves and crisp rims; `0` = every face flat."),
                io.Int.Input("detail", default=1024, min=64, max=8192, step=64, advanced=True, tooltip="Steps a filled shape or mask is followed at along its longest side: `1024` = smooth. A drawn line is followed as closely."),
                io.Float.Input("reach", default=4.0, min=0.5, max=50.0, step=0.5, advanced=True, tooltip="Canvas heights from the middle searched for a filled shape: `4` = far beyond the canvas."),
                io.String.Input("name", default="vessel", advanced=True, tooltip="What the part is called in the model, such as `goblet`."),
                io.Boolean.Input("cut_faces", default=True, advanced=True, tooltip="For a part turn: `true` = closed where it was cut, a solid; `false` = left open, a curved sheet such as a cape for Mesh Cloth."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The model, for the mesh nodes, 3D Model Save and Three Load Model."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model."),
                io.String.Output("report", tooltip="Its size, triangles, whether it is closed, and the time taken."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, profile, thickness=0.0, segments=96, angle=360.0, height=0.0, color="#c8c8c8", roughness=0.6, metal=0.0,
                crease_angle=40.0, detail=1024, reach=4.0, name="vessel", cut_faces=True) -> io.NodeOutput:
        """Read the profile and turn it.

        Raises:
            ValueError: There is no profile, or none of it lies to one side of the middle.
        """
        import time

        import torch

        from ...modules.mesh import build, turned
        from ...modules.model3d import made
        from ...modules.model3d.scene import Model3D
        from ...modules.procedural import outlines

        began = time.perf_counter()
        run = made.working_run()
        with torch.inference_mode():
            lines = outlines.curves(profile, int(detail), float(reach), run)
        solids = []
        for line, closed in lines:
            line = line.clone()
            if thickness > 0 and not closed:
                (line,), closed = turned.stroked(line, False, float(thickness)), True
            solids.append(turned.lathed(line, closed, int(segments), float(angle), float(crease_angle), bool(cut_faces)))
        built = build.joined(solids) if len(solids) > 1 else solids[0]
        built = built.moved(made.grown(built.places, height))
        name = made.named(name, "vessel")
        gaps = build.ends(built)
        size = " x ".join(f"{each:.3g}" for each in (built.places.amax(0) - built.places.amin(0)).tolist())
        said = f"{len(built.faces):,} triangles, {size} m, {'closed' if not gaps else 'open'}"
        lines = [] if not gaps else ["The line does not start and end on the middle of the canvas, so the surface is open. Mesh Boolean "
                                     "needs a closed one: give the line a thickness, or end it on the middle"]
        model = Model3D(parts=[build.part(built, name, made.surface(name, color, roughness, metal))])
        return made.answer(cls, model, "Mesh Lathe", said, time.perf_counter() - began, lines, counts={"open edges": gaps})
