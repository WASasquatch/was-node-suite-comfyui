"""Drum patterns written as text."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.audio.synth import notes as score_of
from ...modules.compat.types import NOTES

REQUIRES = "audio"

#: A beat to start from.
DEFAULT = """kick:     X--- ---x --x- ----
snare:    ---- X--- ---- X--o
hat:      x-o- x-o- x-o- x-o-
open hat: ---- ---- ---- --x-"""


class SynthDrumPattern(io.ComfyNode):
    """A beat from a line of steps for each drum."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSynthDrumPattern",
            display_name="Synth Drum Pattern",
            search_aliases=["WASSynthDrumPattern", "Synth Drum Pattern", "drum machine", "step sequencer", "beat maker", "groove", "808",
                            "drum grid"],
            category="WAS Suite/Audio/Synth",
            description=(
                "Write a beat as a line of steps for each drum, as on a drum machine, and see it drawn. Lines of different lengths "
                "run round each other. Play it with Synth Drums."
            ),
            inputs=[
                io.String.Input("pattern", default=DEFAULT, multiline=True,
                                tooltip="A line for each drum: its name, a colon and its steps. `X` = loud, `x` = plain, `o` = soft, `-` = a rest. Drums: kick, snare, clap, rim, hat, open hat, low tom, mid tom, high tom, crash, ride, cowbell, shaker."),
                io.Float.Input("bpm", default=120.0, min=20.0, max=400.0, step=0.1, round=0.001,
                               tooltip="Beats a minute: `85` = hip hop; `124` = house; `174` = drum and bass."),
                io.Combo.Input("step", options=list(score_of.STEPS), default="1/16",
                               tooltip="How long one step lasts: `1/16` = sixteen to a bar, as drum machines count; `1/8 triplet` = a shuffle of twelve."),
                io.Int.Input("repeat", default=4, min=1, max=512, tooltip="Times it is played through: `1` = once; `4` = four bars of a one bar pattern."),
                io.Float.Input("swing", default=0.0, min=0.0, max=1.0, step=0.01,
                               tooltip="How far every second step is held back: `0` = straight; `0.25` = a groove; `0.66` = a shuffle."),
                io.Float.Input("humanize", default=0.15, min=0.0, max=1.0, step=0.01,
                               tooltip="How far time and strength stray: `0` = a machine; `0.15` = tight; `0.6` = loose."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Which way the straying goes: `0` is as good as any. Unused where `humanize` is 0."),
            ],
            outputs=[
                NOTES.Output(display_name="notes", tooltip="The strokes, for Synth Drums, Synth Noise and MIDI Save."),
                io.Float.Output(display_name="duration", tooltip="Seconds they last, rests at the end included."),
                io.String.Output(display_name="report", tooltip="How many strokes there are, on which drums, and how long they last."),
            ],
        )

    @classmethod
    def execute(cls, pattern=DEFAULT, bpm=120.0, step="1/16", repeat=4, swing=0.0, humanize=0.15, seed=0) -> io.NodeOutput:
        """Read the pattern and play it as asked.

        Raises:
            ValueError: A line could not be read, or it lasts too long.
        """
        from comfy_api.latest import ui

        long = score_of.STEPS[step]
        made = score_of.repeated(score_of.drum_pattern(pattern, bpm, long), repeat)
        made = score_of.touched(made, long, swing, 1.0, humanize, 0, seed)
        return io.NodeOutput(made, made.seconds, score_of.described(made), ui=ui.PreviewImage(score_of.picture(made), cls=cls))
