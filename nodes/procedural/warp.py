"""Any procedural field bent along a direction."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralWarp(io.ComfyNode):
    """A field read from moved positions."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralWarp",
            display_name="Procedural Warp",
            search_aliases=["WASProceduralWarp", "Procedural Warp", "displace", "distort", "refract", "ripple"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Bend a picture, a matte, noise or everything built so far along a direction. Ripples, glass, heat "
                "haze and melting all come from what is wired into `direction`."
            ),
            inputs=[
                io.MultiType.Input("field", [FIELD, io.Image, io.Mask], tooltip="What is bent."),
                io.MultiType.Input("direction", [FIELD],
                                   tooltip="The way each position is moved, such as Procedural Noise's `flow` or Slope."),
                io.MultiType.Input(
                    io.Float.Input("amount", default=0.05, min=-10.0, max=10.0, step=0.005), [FIELD, io.Image, io.Mask],
                    tooltip="How far, in canvas heights: `0` = none; `0.05` = a ripple; `0.5` = melted. Takes a field."),
            ],
            outputs=[FIELD.Output(display_name="field", tooltip="The bent field, still a value, direction or colour.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, field, direction, amount=0.05) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields

        keep(cls, field=field, direction=direction, amount=amount)
        return io.NodeOutput(fields.warp(core.as_field(field), direction, core.as_field(amount)))
