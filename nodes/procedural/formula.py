"""Arithmetic on procedural fields, written as text."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralFormula(io.ComfyNode):
    """One formula of up to eight fields."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralFormula",
            display_name="Procedural Formula",
            search_aliases=["WASProceduralFormula", "Procedural Formula", "expression", "equation", "math", "shader"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Write arithmetic in one line instead of wiring a chain of Procedural Math blocks. Its letters are the "
                "fields wired in, and it knows the place, the time and each point's random number."
            ),
            inputs=[
                io.String.Input("formula", default="0.5 + 0.5 * sin((distance - time * 0.2) * 40)", multiline=True,
                                tooltip="Such as `smooth(a, 0.2, 0.8) * b`. Knows a to h, x y z, across, down, wide, distance, reach, angle, time, progress, loop, random, random(1); and sin, abs, fract, min, max, mix, clamp, ramp, smooth, melt, length, way, turn, dot, hash."),
                io.MultiType.Input("a", [FIELD, io.Image, io.Mask, io.Float, io.Int], optional=True, tooltip="What `a` stands for in the formula: a field, a picture or a number."),
                io.MultiType.Input("b", [FIELD, io.Image, io.Mask, io.Float, io.Int], optional=True, tooltip="What `b` stands for in the formula: a field, a picture or a number."),
                io.MultiType.Input("c", [FIELD, io.Image, io.Mask, io.Float, io.Int], optional=True, tooltip="What `c` stands for in the formula: a field, a picture or a number."),
                io.MultiType.Input("d", [FIELD, io.Image, io.Mask, io.Float, io.Int], optional=True, tooltip="What `d` stands for in the formula: a field, a picture or a number."),
                io.MultiType.Input("e", [FIELD, io.Image, io.Mask, io.Float, io.Int], optional=True, tooltip="What `e` stands for in the formula: a field, a picture or a number."),
                io.MultiType.Input("f", [FIELD, io.Image, io.Mask, io.Float, io.Int], optional=True, tooltip="What `f` stands for in the formula: a field, a picture or a number."),
                io.MultiType.Input("g", [FIELD, io.Image, io.Mask, io.Float, io.Int], optional=True, tooltip="What `g` stands for in the formula: a field, a picture or a number."),
                io.MultiType.Input("h", [FIELD, io.Image, io.Mask, io.Float, io.Int], optional=True, tooltip="What `h` stands for in the formula: a field, a picture or a number."),
            ],
            outputs=[FIELD.Output(display_name="field", tooltip="The answer at every position. A colour times or plus a number stays a colour.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, formula="0.5", a=None, b=None, c=None, d=None, e=None, f=None, g=None, h=None) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.formula import formula as work

        wired = {"a": a, "b": b, "c": c, "d": d, "e": e, "f": f, "g": g, "h": h}
        keep(cls, **wired)
        return io.NodeOutput(work(formula, {name: core.as_field(value) for name, value in wired.items()
                                            if value is not None}))
