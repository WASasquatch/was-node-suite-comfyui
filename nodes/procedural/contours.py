"""Lines joining places of equal value."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, SHAPES


class ProceduralContours(io.ComfyNode):
    """A value drawn as map lines."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralContours",
            display_name="Procedural Contours",
            search_aliases=["WASProceduralContours", "Procedural Contours", "isolines", "engraving", "topographic",
                            "scanlines", "trace"],
            category="WAS Suite/Procedural/Shapes",
            description=(
                "Trace lines through places of equal value, like height lines on a map. Add depth to a position "
                "first and the lines wrap round the form, as in an engraving."
            ),
            inputs=[
                io.MultiType.Input("field", [FIELD, io.Image, io.Mask], tooltip="The value the lines follow."),
                io.MultiType.Input(
                    io.Int.Input("lines", default=40, min=1, max=1000), [FIELD, io.Image, io.Mask],
                    tooltip="Lines drawn, spread evenly from `low` to `high`."),
                io.MultiType.Input(
                    io.Float.Input("low", default=0.0, min=-1000.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="The lowest value given a line, as `0` for black."),
                io.MultiType.Input(
                    io.Float.Input("high", default=1.0, min=-1000.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="The highest value given a line, as `1` for white."),
            ],
            outputs=[SHAPES.Output(display_name="shapes", tooltip="The lines, for Procedural Draw Shapes or points along them.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, field, lines=40, low=0.0, high=1.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, shapes

        keep(cls, field=field, lines=lines, low=low, high=high)
        return io.NodeOutput(shapes.contours(core.as_field(field), lines, low, high))
