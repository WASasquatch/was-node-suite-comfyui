"""Time as procedural fields."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralTime(io.ComfyNode):
    """The clock of the clip being drawn."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralTime",
            display_name="Procedural Time",
            search_aliases=["WASProceduralTime", "Procedural Time", "animate", "clock", "progress", "oscillator"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "The time of the frame being drawn, to animate any control. `progress` plays once from 0 to 1, "
                "and `wave` rises and falls so the clip loops without a jump."
            ),
            inputs=[
                io.Float.Input("cycles", default=1.0, min=0.0, max=1000.0, step=1.0,
                               tooltip="Times `wave` rises and falls over the clip. Whole numbers loop cleanly."),
            ],
            outputs=[
                FIELD.Output(display_name="progress", tooltip="0 on the first frame, 1 on the last."),
                FIELD.Output(display_name="wave", tooltip="0 to 1 and back, `cycles` times."),
                FIELD.Output(display_name="seconds", tooltip="Seconds since the clip began."),
                FIELD.Output(display_name="frame", tooltip="The frame number, from 0."),
                FIELD.Output(display_name="loop", tooltip="0 up to just short of 1, for turns and flights: a full turn times this ends where it began."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, cycles=1.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import fields

        keep(cls, cycles=cycles)
        made = fields.clock(cycles)
        return io.NodeOutput(made["progress"], made["wave"], made["seconds"], made["frame"],
                             made["loop"])
