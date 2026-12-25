"""Looks drawn out in lines."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralStreaks(io.ComfyNode):
    """Motion, zoom and spin streaks, and rays of light."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralStreaks",
            display_name="Procedural Streaks",
            search_aliases=["WASProceduralStreaks", "Procedural Streaks", "directional blur", "motion blur", "radial blur",
                            "zoom blur", "spin blur", "god rays", "light rays", "anamorphic"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Draw a look out in lines: along a direction for speed, out from a centre for a zoom or rays of light, "
                "or round it for a spin. A field can set how far, place by place."
            ),
            inputs=[
                io.MultiType.Input("field", [FIELD, io.Image, io.Mask], tooltip="What is drawn out. For rays, wire only its bright parts and add the answer over it."),
                io.Combo.Input("path", options=["along", "zoom", "spin"], default="along",
                               tooltip="`along` = one way, set by `angle`; `zoom` = towards the centre; `spin` = round it."),
                io.MultiType.Input(
                    io.Float.Input("amount", default=0.15, min=-4.0, max=4.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How far: canvas heights for `along`, a share of the way to the centre for `zoom`, and turns for `spin`. `0.02` = a touch; `0.5` = a blast."),
                io.MultiType.Input(
                    io.Float.Input("angle", default=0.0, min=-100000.0, max=100000.0, step=1.0), [FIELD, io.Image, io.Mask],
                    tooltip="Degrees `along` runs at: `0` = across; `90` = down."),
                io.MultiType.Input(
                    io.Float.Input("center_x", default=0.5, min=-2.0, max=3.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Centre of `zoom` and `spin` across the canvas: `0` = left; `1` = right."),
                io.MultiType.Input(
                    io.Float.Input("center_y", default=0.5, min=-2.0, max=3.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Centre of `zoom` and `spin` down the canvas: `0` = top; `1` = bottom."),
                io.Float.Input("fade", default=0.0, min=0.0, max=4.0, step=0.05,
                               tooltip="`0` = even both ways, like a moving camera; `1` = trails off one way, like light."),
                io.Int.Input("quality", default=48, min=4, max=256,
                             tooltip="Places read along each line: `48` = usual; `128` = smooth for long streaks."),
            ],
            outputs=[
                FIELD.Output(display_name="field", tooltip="The look, drawn out."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, field, path="along", amount=0.15, angle=0.0, center_x=0.5, center_y=0.5, fade=0.0, quality=48) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields
        from ...modules.procedural.formula import formula

        keep(cls, field=field, amount=amount, angle=angle, center_x=center_x, center_y=center_y)
        far = core.as_field(amount)
        if path == "along":
            far = formula("way(a * cos(b * pi / 180), a * sin(b * pi / 180))", {"a": far, "b": core.as_field(angle)})
        elif path == "spin":
            far = formula("a * 360", {"a": far})
        return io.NodeOutput(fields.streak(core.as_field(field), path, far, core.as_field(center_x), core.as_field(center_y), fade,
                                           quality))
