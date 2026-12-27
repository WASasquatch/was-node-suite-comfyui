"""Notes and chords written as text."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.audio.synth import notes as score_of
from ...modules.compat.types import NOTES

REQUIRES = "audio"

#: A tune to start from.
DEFAULT = """C5 - G4 E4 | A4 - G4 - | F4 A4 C5 - | B4 - - .
C3 - - - | A2 - - - | F2 - - - | G2 - - -"""


class SynthNotes(io.ComfyNode):
    """A melody or a chord progression from text."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSynthNotes",
            display_name="Synth Notes",
            search_aliases=["WASSynthNotes", "Synth Notes", "melody", "chords", "chord progression", "arpeggio", "arpeggiator", "sequencer",
                            "piano roll", "compose", "write music"],
            category="WAS Suite/Audio/Synth",
            description=(
                "Write a melody, a bass line or a chord progression as plain text and see it drawn as a piano roll. Play the "
                "notes with Synth Instrument or Synth Voice, or keep them with MIDI Save."
            ),
            inputs=[
                io.String.Input("notes", default=DEFAULT, multiline=True,
                                tooltip="One word a step: `C4` a note, `C4+E4` two at once, `.` a rest, `-` a hold, `C4:2` two steps long, `C4!` loud, `C4?` soft. Each line plays at once. `//` begins a remark."),
                io.Combo.Input("read_as", options=["notes", "chords"], default="notes",
                               tooltip="`notes` = names such as `C4 F#3 Bb2`; `chords` = names such as `Am7 F G/B Csus4`, whose lines follow each other."),
                io.Float.Input("bpm", default=120.0, min=20.0, max=400.0, step=0.1, round=0.001,
                               tooltip="Beats a minute: `70` = slow; `120` = a march; `174` = drum and bass."),
                io.Combo.Input("step", options=list(score_of.STEPS), default="1/4",
                               tooltip="How long one word lasts: `1/4` = a beat; `1/8` = half of one; `1/1` = a whole bar, usual for chords."),
                io.Int.Input("octave", default=4, min=0, max=8,
                             tooltip="The octave of names without one, and of chords: `4` = around middle C; `2` = bass."),
                io.Int.Input("transpose", default=0, min=-48, max=48,
                             tooltip="Semitones everything is moved by: `12` = an octave up; `-2` = a whole tone down."),
                io.Combo.Input("style", options=list(score_of.STYLES), default="together",
                               tooltip="How chords are played: `strum` = one string after another; `up`, `down` = broken into an arpeggio; `pulse` = struck again and again. Unused for `notes`."),
                io.Combo.Input("arpeggio", options=list(score_of.STEPS), default="1/8",
                               tooltip="How long each note of a broken or pulsed chord lasts: `1/8` = two a beat; `1/16` = four."),
                io.Boolean.Input("smooth", default=True,
                                 tooltip="Turn chords over so their notes move least: `true` = as a pianist plays them; `false` = every chord from its root."),
                io.Int.Input("repeat", default=1, min=1, max=512, tooltip="Times it is played through: `1` = once; `4` = four times."),
                io.Float.Input("swing", default=0.0, min=0.0, max=1.0, step=0.01,
                               tooltip="How far every second step is held back: `0` = straight; `0.3` = laid back; `0.66` = a shuffle."),
                io.Float.Input("gate", default=0.95, min=0.05, max=2.0, step=0.01,
                               tooltip="Share of its length each note is held: `0.3` = short and dry; `0.95` = joined; `1.5` = running into the next."),
                io.Float.Input("humanize", default=0.0, min=0.0, max=1.0, step=0.01,
                               tooltip="How far time and strength stray: `0` = a machine; `0.4` = a player; `1` = a careless one."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Which way the straying goes: `0` is as good as any. Unused where `humanize` is 0."),
            ],
            outputs=[
                NOTES.Output(display_name="notes", tooltip="The notes, for Synth Instrument, Synth Voice, Synth Noise and MIDI Save."),
                io.Float.Output(display_name="duration", tooltip="Seconds they last, rests at the end included."),
                io.String.Output(display_name="report", tooltip="How many notes there are, how high they reach and how long they last."),
            ],
        )

    @classmethod
    def execute(cls, notes=DEFAULT, read_as="notes", bpm=120.0, step="1/4", octave=4, transpose=0, style="together", arpeggio="1/8",
                smooth=True, repeat=1, swing=0.0, gate=0.95, humanize=0.0, seed=0) -> io.NodeOutput:
        """Read the text and play it as asked.

        Raises:
            ValueError: A word could not be read, or it lasts too long.
        """
        from comfy_api.latest import ui

        long = score_of.STEPS[step]
        if read_as == "chords":
            made = score_of.chords(notes, bpm, long, octave, style, score_of.STEPS[arpeggio], smooth)
            long = score_of.STEPS[arpeggio]
        else:
            made = score_of.melody(notes, bpm, long, octave)
        made = score_of.touched(score_of.repeated(made, repeat), long, swing, gate, humanize, transpose, seed)
        return io.NodeOutput(made, made.seconds, score_of.described(made), ui=ui.PreviewImage(score_of.picture(made), cls=cls))
