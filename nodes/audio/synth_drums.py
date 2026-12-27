"""A drum pattern played by a synthesized kit."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.audio import clip
from ...modules.audio.synth import drums, serve, voices
from ...modules.compat.types import NOTES
from ...modules.interface.audio_sides import figures, panel_ui

REQUIRES = "audio"


class SynthDrums(io.ComfyNode):
    """Play drum notes on a kit made of tones and noise."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSynthDrums",
            display_name="Synth Drums",
            search_aliases=["WASSynthDrums", "Synth Drums", "drum kit", "drum machine", "kick", "snare", "hi hat", "808", "909", "percussion"],
            category="WAS Suite/Audio/Synth",
            description=(
                "Play a drum pattern on a kit made from tones and noise, from a tight studio set to an 808 style boom or film "
                "trailer drums. No samples and no model, so the sound carries nobody else's licence."
            ),
            is_output_node=True,
            inputs=[
                NOTES.Input("notes", tooltip="What is played, from Synth Drum Pattern, the `drums` of MIDI Load or Synth Notes from Beats."),
                io.Combo.Input("kit", options=list(drums.KITS), default="studio",
                               tooltip="`studio` = a real set in a room; `house` = punchy; `boom` = long low kicks; `dusty` = an old record; `cinematic` = huge and slow; `chip` = a game console."),
                io.Float.Input("tune", default=0.0, min=-24.0, max=24.0, step=0.1,
                               tooltip="Semitones the drums are tuned by: `0` = as made; `-5` = deep; `7` = small and tight."),
                io.Float.Input("length", default=1.0, min=0.1, max=4.0, step=0.01,
                               tooltip="How long each drum rings: `0.5` = damped; `1` = as made; `2` = open."),
                io.Float.Input("room", default=0.0, min=0.0, max=1.0, step=0.01,
                               tooltip="Room added round the kit: `0` = only the kit's own; `0.3` = a live room; `1` = a hall."),
                io.Float.Input("width", default=0.6, min=0.0, max=1.0, step=0.01,
                               tooltip="How far the drums stand apart: `0` = mono; `0.6` = natural; `1` = all the way."),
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
                io.Audio.Output(display_name="audio", tooltip="The drums, in stereo."),
                io.Float.Output(display_name="duration", tooltip="Seconds the sound lasts."),
            ],
        )

    @classmethod
    def execute(cls, notes, kit="studio", tune=0.0, length=1.0, room=0.0, width=0.6, volume_db=0.0, ending="ring out", seed=0,
                sample_rate="48000") -> io.NodeOutput:
        """Play the drums.

        Raises:
            ValueError: The notes are a melody.
        """
        if kit not in drums.KITS:
            raise ValueError(f"kit {str(kit)[:40]!r} is not one of {', '.join(drums.KITS)}")
        if not notes.drums:
            raise ValueError("these notes are a melody. Wire them into Synth Instrument, or wire a drum pattern in here")
        rate = int(sample_rate)
        sound = drums.kit_played(notes, drums.KITS[kit], rate, 2.0 ** (tune / 12), length, room, width, ending, seed,
                                 serve.stepping(len(notes.notes)))
        wave, facts = serve.finished(sound, volume_db)
        return io.NodeOutput(clip.make(wave, rate), clip.duration(wave, rate),
                             ui=panel_ui([("out", wave, rate)], {"out": figures(wave, rate), "synth": {"name": f"{kit} kit", **facts}}))
