"""Chosen stretches of a clip as procedural fields."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, TIMELINE


class ProceduralCue(io.ComfyNode):
    """A switch that is on for the shots written in it."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralCue",
            display_name="Procedural Cue",
            search_aliases=["WASProceduralCue", "Procedural Cue", "timeline", "shots", "scene", "in and out points",
                            "edit decision list"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Turn a look on for chosen shots and off for the rest. Wire `level` into Procedural Mix and one graph "
                "holds a treatment for every scene. It can follow a lane of Procedural Timeline, so both move together."
            ),
            inputs=[
                io.String.Input("shots", default="0-2, 4-6", multiline=True,
                                tooltip="Starts and ends in seconds, as `8.5-16.4, 21.5-24.6`, or `1:02-1:05`. An end that is the next start meets it exactly."),
                io.Float.Input("fade", default=0.0, min=0.0, max=60.0, step=0.01,
                               tooltip="Seconds to come in and to go: `0` = cuts; `0.25` = a quick dissolve."),
                TIMELINE.Input("timeline", optional=True,
                               tooltip="Takes the shots from the clips on one lane of Procedural Timeline, in place of `shots`."),
                io.Int.Input("lane", default=1, min=1, max=8, tooltip="The lane followed when `timeline` is wired: `1` = the first look's clips."),
            ],
            outputs=[
                FIELD.Output(display_name="level", tooltip="1 inside a shot, 0 outside."),
                FIELD.Output(display_name="progress", tooltip="0 at the start of a shot, rising to 1 at its end."),
                FIELD.Output(display_name="since", tooltip="Seconds since the shot began, for moves that start with it."),
                FIELD.Output(display_name="number", tooltip="Which shot this is: 1 for the first, 0 outside them all."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, shots="0-2, 4-6", fade=0.0, timeline=None, lane=1) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import fields

        keep(cls, shots=shots, fade=fade)
        made = fields.cue(fields.parse_cues(shots) if timeline is None else timeline.shots(lane), fade)
        return io.NodeOutput(made["level"], made["progress"], made["since"], made["number"])
