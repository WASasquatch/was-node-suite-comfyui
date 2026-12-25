"""A procedural value turned into colour."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralColorRamp(io.ComfyNode):
    """Colours spread along a value."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralColorRamp",
            display_name="Procedural Color Ramp",
            search_aliases=["WASProceduralColorRamp", "Procedural Color Ramp", "gradient map", "duotone", "palette",
                            "colour ramp", "thermal"],
            category="WAS Suite/Procedural/Fields",
            description="Turn any value into colour, blended or in flat bands, for duotones, heat maps and inks.",
            inputs=[
                io.MultiType.Input("field", [FIELD, io.Image, io.Mask, io.Float],
                                   tooltip="The value: 0 reads the first colour, 1 the last. A picture is read as its brightness."),
                io.String.Input(
                    "colors", default="#101430, #e0457b, #ffd9a0", multiline=True,
                    tooltip=(
                        "Colours from low to high, as `#101430, #ffd9a0`. Add a place to move one, as `#e0457b 30%`. "
                        "`#ffffff00` is clear."
                    ),
                ),
                io.Int.Input("steps", default=0, min=0, max=256,
                             tooltip="Flat bands instead of a blend: `0` = smooth; `4` = four inks."),
            ],
            outputs=[FIELD.Output(display_name="color", tooltip="The colour at every position.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, field, colors="#101430, #e0457b, #ffd9a0", steps=0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields

        keep(cls, field=field, colors=colors, steps=steps)
        return io.NodeOutput(fields.ramp(core.as_field(field), fields.parse_colors(colors), steps))
