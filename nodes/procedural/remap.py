"""A procedural value moved from one range to another."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralRemap(io.ComfyNode):
    """A range stretched onto another, straight or eased."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralRemap",
            display_name="Procedural Remap",
            search_aliases=["WASProceduralRemap", "Procedural Remap", "map range", "smoothstep", "threshold", "levels",
                            "invert"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Fit a value to the control it drives: noise into a size, brightness into a line width, distance "
                "into a soft edge. Put the output low above the high to turn it upside down."
            ),
            inputs=[
                io.MultiType.Input("field", [FIELD, io.Image, io.Mask, io.Float],
                                   tooltip="The value to move. A picture is read as its brightness, 0 to 1."),
                io.MultiType.Input(
                    io.Float.Input("in_low", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="The value that becomes `out_low`. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("in_high", default=1.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="The value that becomes `out_high`. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("out_low", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="The answer at `in_low`. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("out_high", default=1.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="The answer at `in_high`. Takes a field."),
                io.Combo.Input(
                    "path", options=["straight", "smooth", "ease in", "ease out", "step"], default="straight",
                    tooltip=(
                        "How it travels between them: `straight`; `smooth` = soft at both ends; `ease in` = slow start; "
                        "`ease out` = slow finish; `step` = one jump, halfway."
                    ),
                ),
                io.Boolean.Input("hold", default=True,
                                 tooltip="`true` = never leaves the output range; `false` = a straight path carries on past it."),
            ],
            outputs=[FIELD.Output(display_name="value", tooltip="The value in its new range.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, field, in_low=0.0, in_high=1.0, out_low=0.0, out_high=1.0, path="straight",
                hold=True) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields

        keep(cls, field=field, in_low=in_low, in_high=in_high, out_low=out_low, out_high=out_high, path=path,
             hold=hold)
        ends = [core.as_field(each) for each in (in_low, in_high, out_low, out_high)]
        return io.NodeOutput(fields.remap(core.as_field(field), *ends, path, hold))
