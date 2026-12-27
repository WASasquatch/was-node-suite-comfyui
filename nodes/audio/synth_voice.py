"""Notes played by a voice built from waves, a filter and envelopes."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.audio import clip
from ...modules.audio.synth import serve, tools, voices
from ...modules.compat.types import NOTES
from ...modules.interface.audio_sides import figures, panel_ui

REQUIRES = "audio"


class SynthVoice(io.ComfyNode):
    """A subtractive and frequency modulation synthesizer."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSynthVoice",
            display_name="Synth Voice",
            search_aliases=["WASSynthVoice", "Synth Voice", "synthesizer", "oscillator", "adsr", "envelope", "subtractive", "fm synthesis",
                            "analog synth", "sound design", "unison", "supersaw"],
            category="WAS Suite/Audio/Synth",
            description=(
                "Build a sound of its own from two waves, layered copies, a ringing filter and envelopes, as on an analogue "
                "synthesizer, and play notes with it. Synth Instrument has sounds ready made."
            ),
            is_output_node=True,
            inputs=[
                NOTES.Input("notes", tooltip="What is played, from Synth Notes, MIDI Load or Synth Notes from Beats."),
                io.Combo.Input("wave", options=list(tools.WAVES), default="saw",
                               tooltip="The first wave: `saw` = rich and buzzing; `square` = hollow; `pulse` = thin and nasal; `triangle` = soft; `sine` = pure."),
                io.Combo.Input("second_wave", options=list(tools.WAVES), default="square",
                               tooltip="The wave blended in: `saw`, `square` and the rest as for `wave`."),
                io.Float.Input("blend", default=0.3, min=0.0, max=1.0, step=0.01,
                               tooltip="How much of the second wave there is: `0` = none; `0.5` = as much as the first; `1` = nothing else."),
                io.Float.Input("interval", default=0.0, min=-36.0, max=36.0, step=0.01,
                               tooltip="Semitones the second wave stands above the first: `0` = together; `7` = a fifth; `12` = an octave."),
                io.Int.Input("voices", default=3, min=1, max=16, tooltip="Copies played at once: `1` = lean; `3` = warm; `7` = a wall of sound."),
                io.Float.Input("detune", default=14.0, min=0.0, max=200.0, step=0.5,
                               tooltip="Cents the copies are spread over: `0` = none; `14` = a chorus; `40` = rough."),
                io.Float.Input("sub", default=0.2, min=0.0, max=1.0, step=0.01, tooltip="Level of a sine an octave below: `0` = none; `0.4` = weight for a bass."),
                io.Float.Input("noise", default=0.0, min=0.0, max=1.0, step=0.01, tooltip="Level of breath: `0` = none; `0.1` = air; `0.6` = mostly wind."),
                io.Float.Input("cutoff", default=1200.0, min=30.0, max=20000.0, step=1.0,
                               tooltip="Hertz above which the filter takes sound away, for middle C: `300` = dull; `1200` = warm; `20000` = open."),
                io.Float.Input("resonance", default=0.2, min=0.0, max=1.0, step=0.01,
                               tooltip="How much the filter rings at its cutoff: `0` = smooth; `0.4` = vocal; `0.9` = squelching."),
                io.Float.Input("sweep", default=1.5, min=-6.0, max=6.0, step=0.05,
                               tooltip="Octaves the filter opens on each note before it falls back: `0` = still; `1.5` = lively; `4` = a pluck. Below 0 it closes."),
                io.Float.Input("sweep_time", default=0.35, min=0.005, max=20.0, step=0.005, round=0.0001,
                               tooltip="Seconds the filter takes to fall back: `0.1` = a snap; `0.35` = round; `3` = a slow close."),
                io.Float.Input("attack", default=0.01, min=0.0, max=20.0, step=0.005, round=0.0001,
                               tooltip="Seconds to full strength: `0.005` = struck; `0.2` = bowed; `2` = a swell."),
                io.Float.Input("decay", default=0.4, min=0.005, max=20.0, step=0.005, round=0.0001,
                               tooltip="Seconds from full strength to `sustain`: `0.1` = short; `1` = slow."),
                io.Float.Input("sustain", default=0.7, min=0.0, max=1.0, step=0.01,
                               tooltip="Strength while a note is held: `0` = it dies away; `0.7` = it stays; `1` = no fall at all."),
                io.Float.Input("release", default=0.2, min=0.0, max=20.0, step=0.005, round=0.0001,
                               tooltip="Seconds to silence once a note is let go: `0.05` = dry; `0.2` = natural; `3` = it hangs in the air."),
                io.Float.Input("vibrato", default=0.0, min=0.0, max=200.0, step=1.0, tooltip="Cents the pitch sways by once it has settled: `0` = none; `15` = singing."),
                io.Float.Input("glide", default=0.0, min=0.0, max=5.0, step=0.005, round=0.0001,
                               tooltip="Seconds each note slides from the one before: `0` = none; `0.06` = a slur; `0.4` = a long slide."),
                io.Float.Input("drive", default=0.0, min=0.0, max=1.0, step=0.01, tooltip="How hard it is pushed: `0` = clean; `0.3` = warm; `1` = fuzz."),
                io.Float.Input("modulation", default=0.0, min=0.0, max=4.0, step=0.01, advanced=True,
                               tooltip="Turns a sine pushes the first wave by, as on an FM synthesizer: `0` = none; `0.3` = glassy; `2` = metal. Best with `sine`."),
                io.Float.Input("ratio", default=2.0, min=0.05, max=32.0, step=0.01, advanced=True,
                               tooltip="Pitch of that sine against the note's: `1` or `2` = musical; `3.5` = a bell; `1.41` = a gong."),
                io.Float.Input("pulse_width", default=0.3, min=0.02, max=0.98, step=0.01, advanced=True,
                               tooltip="Share of a `pulse` wave that is up: `0.5` = a square; `0.25` = reedy; `0.1` = thin."),
                io.Float.Input("width", default=0.6, min=0.0, max=1.0, step=0.01,
                               tooltip="How far the copies spread between the speakers: `0` = mono; `0.6` = natural; `1` = all the way."),
                io.Float.Input("volume_db", default=0.0, min=-60.0, max=24.0, step=0.1, round=0.01,
                               tooltip="Decibels added: `0` = as made; `-6` = half as loud. The whole is turned down where it would pass full level."),
                io.Combo.Input("ending", options=list(voices.ENDINGS), default="ring out",
                               tooltip="What rings on past the last beat: `ring out` = kept, so the clip runs longer; `cut at the end` = stops on the beat; `wrap round` = laid over the start, for a loop without a seam."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Where the copies stand against each other: `0` is as good as any."),
                io.Combo.Input("sample_rate", options=["48000", "44100", "32000", "24000"], default="48000", advanced=True,
                               tooltip="Samples a second: `48000` = video; `44100` = music."),
            ],
            outputs=[
                io.Audio.Output(display_name="audio", tooltip="The sound, in stereo."),
                io.Float.Output(display_name="duration", tooltip="Seconds the sound lasts."),
            ],
        )

    @classmethod
    def execute(cls, notes, wave="saw", second_wave="square", blend=0.3, interval=0.0, voices=3, detune=14.0, sub=0.2, noise=0.0,
                cutoff=1200.0, resonance=0.2, sweep=1.5, sweep_time=0.35, attack=0.01, decay=0.4, sustain=0.7, release=0.2, vibrato=0.0,
                glide=0.0, drive=0.0, modulation=0.0, ratio=2.0, pulse_width=0.3, width=0.6, volume_db=0.0, ending="ring out", seed=0,
                sample_rate="48000") -> io.NodeOutput:
        """Build the voice and play the notes with it.

        Raises:
            ValueError: The notes are drums.
        """
        from ...modules.audio.synth import voices as engine

        if notes.drums:
            raise ValueError("these notes are drums. Wire them into Synth Drums, or wire the melody in here")
        rate = int(sample_rate)
        patch = engine.Patch(
            wave=wave, other=second_wave, blend=blend, interval=interval, width=pulse_width, voices=voices, detune=detune, sub=sub,
            breath=noise, modulation=modulation, ratio=ratio, cutoff=cutoff, sweep=sweep, closing=sweep_time, resonance=resonance,
            attack=attack, decay=decay, sustain=sustain, release=release, vibrato=vibrato, glide=glide, drive=drive, level=0.42)
        touch = engine.Touch(width=width)
        sound = engine.played(notes, lambda note, hold, made, before: engine.voiced(patch, note, hold, rate, touch, made, before),
                              rate, ending, seed, serve.stepping(len(notes.notes)))
        out, facts = serve.finished(sound, volume_db)
        return io.NodeOutput(clip.make(out, rate), clip.duration(out, rate),
                             ui=panel_ui([("out", out, rate)], {"out": figures(out, rate), "synth": {"name": wave, **facts}}))
