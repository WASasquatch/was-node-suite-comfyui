"""Two procedural fields laid together."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralMix(io.ComfyNode):
    """One field over another through a matte."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralMix",
            display_name="Procedural Mix",
            search_aliases=["WASProceduralMix", "Procedural Mix", "composite", "layer", "blend", "mask", "dissolve"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Lay one field over another through a matte: drawn marks over a photo, one treatment inside a "
                "subject and another outside, or a dissolve between two."
            ),
            inputs=[
                io.MultiType.Input("under", [FIELD, io.Image, io.Mask], tooltip="Shown where `amount` is 0."),
                io.MultiType.Input("over", [FIELD, io.Image, io.Mask],
                                   tooltip="Shown where `amount` is 1. Clear parts of a colour stay clear."),
                io.MultiType.Input(
                    io.Float.Input("amount", default=1.0, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How much of `over` shows, 0 to 1. Wire a mask or any field to use it as a matte."),
                io.Combo.Input(
                    "blend", options=["normal", "add", "multiply", "screen", "overlay", "lighten", "darken", "difference"],
                    default="normal",
                    tooltip="How colours meet: `multiply` = ink on paper; `add` and `screen` = light; `overlay` = contrast. Colours only.",
                ),
            ],
            outputs=[FIELD.Output(display_name="field", tooltip="The two together.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, under, over, amount=1.0, blend="normal") -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields

        keep(cls, under=under, over=over, amount=amount, blend=blend)
        return io.NodeOutput(fields.mix(core.as_field(under), core.as_field(over), core.as_field(amount), blend))
