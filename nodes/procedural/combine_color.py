"""Red, green and blue joined into a colour."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralCombineColor(io.ComfyNode):
    """A colour from its separate channels."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralCombineColor",
            display_name="Procedural Combine Color",
            search_aliases=["WASProceduralCombineColor", "Procedural Combine Color", "channels", "merge rgb", "chromatic aberration",
                            "rgb split"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Join red, green, blue and alpha into one colour, each from its own field. With Procedural Split it "
                "swaps channels, slides them apart for a colour fringe, or paints with three masks."
            ),
            inputs=[
                io.MultiType.Input(
                    io.Float.Input("red", default=1.0, min=0.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Red, `0` = none, `1` = full. Takes a field, mask or picture."),
                io.MultiType.Input(
                    io.Float.Input("green", default=1.0, min=0.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Green, `0` = none, `1` = full. Takes a field, mask or picture."),
                io.MultiType.Input(
                    io.Float.Input("blue", default=1.0, min=0.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Blue, `0` = none, `1` = full. Takes a field, mask or picture."),
                io.MultiType.Input(
                    io.Float.Input("alpha", default=1.0, min=0.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Where the colour shows: `1` = solid; `0` = clear. Takes a field or mask."),
            ],
            outputs=[FIELD.Output(display_name="color", tooltip="The four channels as one colour.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, red=1.0, green=1.0, blue=1.0, alpha=1.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields

        keep(cls, red=red, green=green, blue=blue, alpha=alpha)
        return io.NodeOutput(fields.join_color(*(core.as_field(each) for each in (red, green, blue, alpha))))
