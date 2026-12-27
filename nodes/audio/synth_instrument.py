"""Notes played by a ready-made instrument."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.audio import clip
from ...modules.audio.synth import serve, voices
from ...modules.compat.types import NOTES
from ...modules.interface.audio_sides import figures, panel_ui

REQUIRES = "audio"


class SynthInstrument(io.ComfyNode):
    """Play notes on one of a set of synthesized instruments."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSynthInstrument",
            display_name="Synth Instrument",
            search_aliases=["WASSynthInstrument", "Synth Instrument", "synthesizer", "piano", "bass", "strings", "pad", "midi to audio",
                            "play notes", "virtual instrument"],
            category="WAS Suite/Audio/Synth",
            description=(
                "Play notes on a piano, strings, a choir, a bass, a pad and more, all made on the spot with no samples and no "
                "model, so the sound carries nobody else's licence. A few controls shape any of them."
            ),
            is_output_node=True,
            inputs=[
                NOTES.Input("notes", tooltip="What is played, from Synth Notes, MIDI Load or Synth Notes from Beats."),
                io.Combo.Input("instrument", options=list(voices.INSTRUMENTS), default="electric piano",
                               tooltip="What plays them. `piano`, `guitar`, `harp`, `music box` and `bell` die away; `strings`, `organ` and `warm pad` last as long as the note is held."),
                io.Float.Input("brightness", default=0.5, min=0.0, max=1.0, step=0.01,
                               tooltip="`0` = dark and muffled; `0.5` = as made; `1` = bright and biting."),
                io.Float.Input("attack", default=0.0, min=0.0, max=20.0, step=0.01, round=0.0001,
                               tooltip="Seconds to full strength: `0` = the instrument's own; `0.5` = a swell."),
                io.Float.Input("release", default=0.0, min=0.0, max=20.0, step=0.01, round=0.0001,
                               tooltip="Seconds to silence once a note is let go: `0` = the instrument's own; `0.05` = dry; `3` = it hangs in the air."),
                io.Float.Input("vibrato", default=0.0, min=0.0, max=200.0, step=1.0,
                               tooltip="Cents of sway added to held instruments: `0` = their own; `20` = singing; `60` = seasick."),
                io.Float.Input("width", default=0.6, min=0.0, max=1.0, step=0.01,
                               tooltip="How far it spreads between the speakers: `0` = mono; `0.6` = natural; `1` = all the way."),
                io.Float.Input("volume_db", default=0.0, min=-60.0, max=24.0, step=0.1, round=0.01,
                               tooltip="Decibels added: `0` = as made; `-6` = half as loud. The whole is turned down where it would pass full level."),
                io.Combo.Input("ending", options=list(voices.ENDINGS), default="ring out",
                               tooltip="What rings on past the last beat: `ring out` = kept, so the clip runs longer; `cut at the end` = stops on the beat; `wrap round` = laid over the start, for a loop without a seam."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="The small differences between one stroke and the next: `0` is as good as any."),
                io.Combo.Input("sample_rate", options=["48000", "44100", "32000", "24000"], default="48000", advanced=True,
                               tooltip="Samples a second: `48000` = video; `44100` = music."),
            ],
            outputs=[
                io.Audio.Output(display_name="audio", tooltip="The sound, in stereo."),
                io.Float.Output(display_name="duration", tooltip="Seconds the sound lasts."),
            ],
        )

    @classmethod
    def execute(cls, notes, instrument="electric piano", brightness=0.5, attack=0.0, release=0.0, vibrato=0.0, width=0.6, volume_db=0.0,
                ending="ring out", seed=0, sample_rate="48000") -> io.NodeOutput:
        """Play the notes.

        Raises:
            ValueError: The notes are drums.
        """
        if instrument not in voices.INSTRUMENTS:
            raise ValueError(f"instrument {str(instrument)[:40]!r} is not one of {', '.join(voices.INSTRUMENTS)}")
        if notes.drums:
            raise ValueError("these notes are drums. Wire them into Synth Drums, or wire the melody in here")
        rate = int(sample_rate)
        touch = voices.Touch(brightness, attack or None, release or None, width, vibrato)
        sound = voices.played(
            notes, lambda note, hold, made, before: voices.instrument(instrument, note, hold, rate, touch, made, before),
            rate, ending, seed, serve.stepping(len(notes.notes)))
        wave, facts = serve.finished(sound, volume_db)
        return io.NodeOutput(clip.make(wave, rate), clip.duration(wave, rate),
                             ui=panel_ui([("out", wave, rate)], {"out": figures(wave, rate), "synth": {"name": instrument, **facts}}))
