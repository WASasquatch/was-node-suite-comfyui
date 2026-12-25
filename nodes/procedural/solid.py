"""One 3D solid as a distance field."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralSolid(io.ComfyNode):
    """A ball, box, tube, ring or ground, given by the distance to its surface."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralSolid",
            display_name="Procedural Solid",
            search_aliases=["WASProceduralSolid", "Procedural Solid", "sdf", "signed distance", "sphere", "cube", "tunnel", "torus", "cylinder", "plane", "3d shape"],
            category="WAS Suite/Procedural/Space",
            description=(
                "A 3D solid, given as the distance to its surface, so any maths can bend, melt or roughen it. Take "
                "noise or a spectrum away from it with Procedural Math to raise relief, then look at it with "
                "Procedural 3D View."
            ),
            inputs=[
                io.Combo.Input("shape", options=["ball", "box", "tube", "square tube", "pillar", "ring", "ground", "slab"], default="ball",
                               tooltip="`tube` = runs into the picture, a tunnel when `hollow`; `pillar` = runs up and down; `ground` = everything below `y`; `slab` = a sheet facing the viewer, for thick letters."),
                io.MultiType.Input(
                    io.Float.Input("size", default=0.6, min=0.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Height or width, in canvas heights: `0.6` = just over half; `2` = a tunnel with walls one away. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("stretch", default=1.0, min=0.01, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Width against height of a box and a square tube: `1` = even; `2` = twice as wide."),
                io.MultiType.Input(
                    io.Float.Input("thickness", default=0.2, min=0.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Depth of a box and a slab, and how thick a ring is: `0.2` = a fifth of the canvas height."),
                io.MultiType.Input(
                    io.Float.Input("rounding", default=0.0, min=0.0, max=10.0, step=0.005), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights the edges of a box and a square tube are rounded by: `0` = sharp; `0.05` = soft."),
                io.MultiType.Input(
                    io.Float.Input("x", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights right of the middle of the canvas: `0` = the middle; below 0 = left."),
                io.MultiType.Input(
                    io.Float.Input("y", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights below the middle of the canvas, or how low the ground lies: `0.5` = the bottom edge."),
                io.MultiType.Input(
                    io.Float.Input("z", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights into the picture: `0` = on the canvas; `3` = three behind it."),
                io.Boolean.Input("hollow", default=False, tooltip="Swap inside and outside: `true` = a room to fly through; `false` = a solid seen from outside."),
            ],
            outputs=[
                FIELD.Output(display_name="solid", tooltip="Distance to the surface in canvas heights, below 0 inside."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, shape="ball", size=0.6, stretch=1.0, thickness=0.2, rounding=0.0, x=0.0, y=0.0, z=0.0, hollow=False) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.space import solid

        keep(cls, size=size, stretch=stretch, thickness=thickness, rounding=rounding, x=x, y=y, z=z)
        given = (core.as_field(each) for each in (size, stretch, thickness, rounding, x, y, z))
        return io.NodeOutput(solid(shape, *given, hollow=hollow))
