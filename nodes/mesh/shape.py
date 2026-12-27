"""A plain shape as a 3D model."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import MODEL_3D

#: The shapes, in the order the menu lists them.
SHAPES = ("box", "sphere", "cylinder", "cone", "capsule", "torus", "pipe", "plane")


class MeshShape(io.ComfyNode):
    """Build a box, ball, cylinder or another plain shape."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMeshShape",
            display_name="Mesh Shape",
            search_aliases=["WASMeshShape", "Mesh Shape", "primitive", "cube", "box", "sphere", "ball", "cylinder", "cone", "capsule",
                            "torus", "ring", "pipe", "tube", "plane", "rounded box", "3d model"],
            category="WAS Suite/3D/Build",
            description=(
                "Make a box, ball, cylinder, cone, capsule, ring, pipe or flat sheet as a 3D model, sized in metres, with rounded "
                "edges and texture coordinates. Join, cut and scatter it with the other mesh nodes."
            ),
            inputs=[
                io.Combo.Input("shape", options=list(SHAPES), default="box",
                               tooltip="`box`, `sphere`, `cylinder`, `cone`, `capsule` = a cylinder with round ends, `torus` = a ring, `pipe` = a cylinder with a hole, `plane` = a flat sheet facing the viewer."),
                io.Float.Input("width", default=1.0, min=0.0001, max=10000.0, step=0.01, tooltip="Metres across. It sets how wide round shapes are: `1` = a ball one metre wide."),
                io.Float.Input("height", default=1.0, min=0.0001, max=10000.0, step=0.01, tooltip="Metres upwards: `2` with a width of `1` = a tall cylinder. A ring's is how thick it stands."),
                io.Float.Input("depth", default=1.0, min=0.0001, max=10000.0, step=0.01, tooltip="Metres towards the viewer. Another number than `width` makes round shapes oval."),
                io.Float.Input("bevel", default=0.0, min=0.0, max=1000.0, step=0.005, tooltip="Metres its edges are rounded over, on a box, cylinder and pipe: `0` = sharp; `0.02` = the edge of a table."),
                io.Float.Input("inner", default=0.5, min=0.01, max=0.98, step=0.01, tooltip="The hole of a pipe, or how thick a ring is, as a share of its width: `0.9` = a thin pipe; `0.2` = a thin ring."),
                io.Int.Input("detail", default=64, min=3, max=2048, step=1, tooltip="Pieces round a full turn: `6` = a hexagon; `64` = round; `256` = round up close."),
                io.String.Input("color", default="#c8c8c8", tooltip="Its colour, as `#c0a060` or `orange`."),
                io.Float.Input("roughness", default=0.6, min=0.0, max=1.0, step=0.01, tooltip="How it shines: `0.1` = polished; `0.6` = satin; `1` = chalk."),
                io.Float.Input("metal", default=0.0, min=0.0, max=1.0, step=0.01, tooltip="What it is: `0` = stone, wood, plastic or skin; `1` = bare metal."),
                io.Float.Input("crease_angle", default=40.0, min=0.0, max=180.0, step=1.0, advanced=True, tooltip="Folds sharper than this many degrees stay sharp edges: `40` = smooth sides and crisp rims; `0` = every face flat."),
                io.String.Input("name", default="", advanced=True, tooltip="What the part is called in the model, such as `table`. Empty = the shape's own name."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The model, for the mesh nodes, 3D Model Save and Three Load Model."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model."),
                io.String.Output("report", tooltip="Its size, triangles and the time taken."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def execute(cls, shape="box", width=1.0, height=1.0, depth=1.0, bevel=0.0, inner=0.5, detail=64, color="#c8c8c8", roughness=0.6,
                metal=0.0, crease_angle=40.0, name="") -> io.NodeOutput:
        import time

        from ...modules.mesh import build, turned
        from ...modules.model3d import made
        from ...modules.model3d.scene import Model3D

        began = time.perf_counter()
        if shape not in SHAPES:
            raise ValueError(f"`{str(shape)[:40]}` is not one of {', '.join(SHAPES)}")
        name = made.named(name, shape)
        built = turned.plain(shape, width, height, depth, bevel, inner, detail, crease_angle)
        model = Model3D(parts=[build.part(built, name, made.surface(name, color, roughness, metal))])
        return made.answer(cls, model, "Mesh Shape", f"{shape}, {len(built.faces):,} triangles, {width:g} x {height:g} x {depth:g} m",
                           time.perf_counter() - began)
