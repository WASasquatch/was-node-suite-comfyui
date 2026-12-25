"""Shapes drawn as lines and fills."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, SHAPES


class ProceduralDrawShapes(io.ComfyNode):
    """Lines whose width may vary, and what fills them."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralDrawShapes",
            display_name="Procedural Draw Shapes",
            search_aliases=["WASProceduralDrawShapes", "Procedural Draw Shapes", "stroke", "outline", "engrave", "ink lines"],
            category="WAS Suite/Procedural/Draw",
            description=(
                "Draw shapes as lines, filled or not. Wire a photo into `width` and the lines swell in its shadows, "
                "as an engraver's do."
            ),
            inputs=[
                SHAPES.Input("shapes", tooltip="The shapes or contour lines."),
                io.MultiType.Input(
                    io.Float.Input("width", default=0.004, min=0.0, max=1.0, step=0.0005), [FIELD, io.Image, io.Mask],
                    tooltip="Line width in canvas heights: `0.001` = hairline; `0.01` = bold; `0` = none. Wire a field to vary it."),
                io.MultiType.Input(
                    io.String.Input("color", default="#111111"), [FIELD, io.Image],
                    tooltip="Line colour, as `#111111`, or a field read along the line."),
                io.MultiType.Input("fill", [FIELD, io.Image], optional=True,
                                   tooltip="What fills closed shapes, such as a pattern or a picture. Open lines have no inside."),
            ],
            outputs=[FIELD.Output(display_name="color", tooltip="The drawing, clear where nothing is drawn.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, shapes, width=0.004, color="#111111", fill=None) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields
        from ...modules.procedural.draw import strokes

        keep(cls, shapes=shapes, width=width, color=color, fill=fill)
        return io.NodeOutput(strokes(shapes, core.as_field(width), fields.color_of(color),
                                     None if fill is None else core.as_field(fill)))
