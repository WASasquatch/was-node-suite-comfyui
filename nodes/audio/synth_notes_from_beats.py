"""Notes that land where a song's beats do."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.audio.synth import notes as score_of
from ...modules.compat.types import BEAT_KEYS, BEATS, NOTES

REQUIRES = "audio"

#: What of a song may be followed.
LISTEN = ("beats", "downbeats", "kick", "snare", "hi-hat", "percussion", "notes")


class SynthNotesFromBeats(io.ComfyNode):
    """A note on every beat, drum hit or chosen moment of a song."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSynthNotesFromBeats",
            display_name="Synth Notes from Beats",
            search_aliases=["WASSynthNotesFromBeats", "Synth Notes from Beats", "beat to midi", "trigger", "drum replacement", "sync to music",
                            "layer drums"],
            category="WAS Suite/Audio/Synth",
            description=(
                "Put a drum or a note on every beat, kick or chosen moment of a real song, so synthesized drums, basses and "
                "whooshes land exactly with it. Mix the result with the song in Audio Mixer."
            ),
            inputs=[
                io.MultiType.Input("beats", [BEATS, BEAT_KEYS],
                                   tooltip="The song's beats from Audio Beat Map, or moments chosen with Beat Keys."),
                io.Combo.Input("listen", options=list(LISTEN), default="kick",
                               tooltip="What each note lands on: `beats` = the steady count; `downbeats` = the first of each bar; `kick`, `snare`, `hi-hat` = the drums. Unused for Beat Keys."),
                io.String.Input("play", default="kick",
                                tooltip="What is played, one after another: a drum such as `kick`, drums as `kick, snare`, notes as `C2 G2 A2`, or two at once as `C4+E4`."),
                io.Float.Input("length", default=1.0, min=0.01, max=64.0, step=0.01,
                               tooltip="Beats each note is held: `0.5` = short; `1` = a beat; `4` = a bar. Drums ignore it."),
                io.Float.Input("sensitivity", default=0.0, min=0.0, max=1.0, step=0.01,
                               tooltip="Softest hit followed: `0` = all; `0.5` = only the hard ones."),
                io.Float.Input("offset", default=0.0, min=-10.0, max=10.0, step=0.001, round=0.0001,
                               tooltip="Seconds every note is moved by: `0` = on the hit; `-0.3` = early, for a whoosh that peaks on it."),
            ],
            outputs=[
                NOTES.Output(display_name="notes", tooltip="The notes, as long as the song, for Synth Drums, Synth Instrument, Synth Noise and MIDI Save."),
                io.Float.Output(display_name="duration", tooltip="Seconds they last, the same as the song."),
                io.String.Output(display_name="report", tooltip="How many hits were followed, and at what tempo."),
            ],
        )

    @classmethod
    def execute(cls, beats, listen="kick", play="kick", length=1.0, sensitivity=0.0, offset=0.0) -> io.NodeOutput:
        """Place the notes.

        Raises:
            ValueError: ``play`` names nothing that can be played.
        """
        from comfy_api.latest import ui

        from ...modules.procedural.sound import moments

        times, strengths = moments(beats, listen)
        bpm = float(getattr(beats, "tempo", 0) or 120.0)
        made = score_of.placed(play, [(time + offset, strength) for time, strength in zip(times, strengths) if strength >= sensitivity],
                               bpm, float(beats.duration), length)
        return io.NodeOutput(made, made.seconds, score_of.described(made), ui=ui.PreviewImage(score_of.picture(made), cls=cls))
