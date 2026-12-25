"""One circle, rectangle, polygon or star."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, SHAPES


class ProceduralShape(io.ComfyNode):
    """A simple closed shape."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralShape",
            display_name="Procedural Shape",
            search_aliases=["WASProceduralShape", "Procedural Shape", "circle", "rectangle", "polygon", "star", "sdf"],
            category="WAS Suite/Procedural/Shapes",
            description="Draw one circle, rectangle, polygon or star, to outline, fill, cover with points or use as a matte.",
            inputs=[
                io.Combo.Input("shape", options=["circle", "rectangle", "polygon", "star"], default="circle",
                               tooltip="The outline drawn: `polygon` and `star` take their corners from `sides`; `rectangle` takes `rounding`."),
                io.MultiType.Input(
                    io.Float.Input("size", default=0.6, min=0.001, max=10.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Height against the canvas: `0.6` = just over half; `1` = edge to edge."),
                io.MultiType.Input(
                    io.Float.Input("stretch", default=1.0, min=0.01, max=100.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Width against height: `1` = even; `2` = twice as wide."),
                io.Int.Input("sides", default=6, min=3, max=128, tooltip="Sides of a polygon or points of a star: `3` = triangle; `6` = hexagon."),
                io.MultiType.Input(
                    io.Float.Input("rounding", default=0.0, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Rounds a rectangle's corners: `0` = sharp; `1` = a pill."),
                io.MultiType.Input(
                    io.Float.Input("turn", default=0.0, min=-360.0, max=360.0, step=1.0), [FIELD, io.Image, io.Mask],
                    tooltip="Degrees turned clockwise, as `45` for a diamond."),
                io.MultiType.Input(
                    io.Float.Input("center_x", default=0.5, min=-2.0, max=3.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Centre across the canvas, 0 to 1."),
                io.MultiType.Input(
                    io.Float.Input("center_y", default=0.5, min=-2.0, max=3.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Centre down the canvas, 0 to 1."),
            ],
            outputs=[SHAPES.Output(display_name="shapes", tooltip="Its outline and inside, for drawing, filling with points or a matte.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, shape="circle", size=0.6, stretch=1.0, sides=6, rounding=0.0, turn=0.0, center_x=0.5,
                center_y=0.5) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import shapes

        keep(cls, shape=shape, size=size, stretch=stretch, sides=sides, rounding=rounding, turn=turn,
             center_x=center_x, center_y=center_y)
        return io.NodeOutput(shapes.simple(shape, size, stretch, sides, rounding, turn, center_x, center_y))
