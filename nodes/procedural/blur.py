"""Any procedural field softened."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralBlur(io.ComfyNode):
    """A Gaussian blur whose radius may vary."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralBlur",
            display_name="Procedural Blur",
            search_aliases=["WASProceduralBlur", "Procedural Blur", "soften", "glow", "diffuse", "tilt shift"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Soften any field, by one radius or by a field that sets it place by place. Inside a loop it spreads "
                "whatever the loop remembers."
            ),
            inputs=[
                io.MultiType.Input("field", [FIELD, io.Image, io.Mask], tooltip="What is softened."),
                io.MultiType.Input(
                    io.Float.Input("radius", default=0.01, min=0.0, max=1.0, step=0.001), [FIELD, io.Image, io.Mask],
                    tooltip="Softness in canvas heights: `0` = none; `0.01` = soft; `0.1` = a glow. Takes a field."),
            ],
            outputs=[FIELD.Output(display_name="field", tooltip="The softened field.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, field, radius=0.01) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields

        keep(cls, field=field, radius=radius)
        return io.NodeOutput(fields.blur(core.as_field(field), core.as_field(radius)))
