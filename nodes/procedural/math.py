"""Arithmetic on procedural fields."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralMath(io.ComfyNode):
    """One operation on two fields or numbers."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralMath",
            display_name="Procedural Math",
            search_aliases=["WASProceduralMath", "Procedural Math", "add", "multiply", "sine", "vector math"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Combine two fields, or a field and a number, at every position. A colour times or plus a number "
                "stays a colour; any other sum of the two uses its brightness."
            ),
            inputs=[
                io.Combo.Input(
                    "operation",
                    options=["add", "subtract", "multiply", "divide", "power", "minimum", "maximum", "difference",
                             "greater than", "remainder", "sine wave", "round to steps", "turn", "dot"],
                    default="multiply",
                    tooltip=(
                        "`sine wave` = a repeats b times as ripples; `remainder` = a repeats every b; `round to steps` "
                        "= b flat levels; `turn` = direction a turned b times round; `dot` = how far two directions agree."
                    ),
                ),
                io.MultiType.Input(
                    io.Float.Input("a", default=1.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="The first number, as `0.5`, or any field or picture wired in its place."),
                io.MultiType.Input(
                    io.Float.Input("b", default=1.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="The second number, as `2`, or any field or picture wired in its place."),
            ],
            outputs=[FIELD.Output(display_name="field", tooltip="The answer at every position.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, operation="multiply", a=1.0, b=1.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields

        keep(cls, operation=operation, a=a, b=b)
        return io.NodeOutput(fields.math_field(operation, core.as_field(a), core.as_field(b)))
