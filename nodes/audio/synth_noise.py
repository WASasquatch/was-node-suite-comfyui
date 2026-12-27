"""Weather, atmospheres and film effects from noise."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.audio import clip
from ...modules.audio.synth import noises, serve, voices
from ...modules.compat.types import NOTES
from ...modules.interface.audio_sides import figures, panel_ui

REQUIRES = "audio"


class SynthNoise(io.ComfyNode):
    """A background or an effect, once or on every note."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSynthNoise",
            display_name="Synth Noise",
            search_aliases=["WASSynthNoise", "Synth Noise", "white noise", "pink noise", "wind", "rain", "ocean", "riser", "whoosh", "impact",
                            "sound effects", "sfx", "ambience", "foley"],
            category="WAS Suite/Audio/Synth",
            description=(
                "Make wind, rain, sea, fire and other backgrounds of any length, or film effects such as risers, whooshes and "
                "impacts. Wire notes in to set one off on each, so effects land on cuts and beats."
            ),
            is_output_node=True,
            inputs=[
                io.Combo.Input("sound", options=list(noises.NOISES), default="wind",
                               tooltip="Backgrounds such as `wind`, `rain`, `sea` and `vinyl crackle` go on; `riser`, `whoosh`, `impact`, `thunder` and `bubbles` happen once over the duration."),
                io.Float.Input("duration", default=8.0, min=0.05, max=1800.0, step=0.01, round=0.0001,
                               tooltip="Seconds it lasts, each time where notes are wired: `1` = a whoosh; `4` = a riser; `60` = a background."),
                io.Float.Input("amount", default=0.5, min=0.0, max=1.0, step=0.01,
                               tooltip="How much there is: `0` = a breeze, a drizzle, a tap; `0.5` = plain; `1` = a gale, a downpour, a blow."),
                io.Float.Input("brightness", default=0.5, min=0.0, max=1.0, step=0.01,
                               tooltip="`0` = dark, heard through a wall; `0.5` = as made; `1` = bright and close."),
                io.Float.Input("motion", default=0.5, min=0.0, max=1.0, step=0.01,
                               tooltip="How much it changes as it goes: `0` = steady; `0.5` = natural; `1` = restless. A `whoosh` crosses from left to right."),
                NOTES.Input("notes", optional=True,
                            tooltip="Set one off on each of these notes, as loud as it is struck, such as whooshes from Synth Notes from Beats. Unwired = once, from the start."),
                io.Boolean.Input("seamless", default=False,
                                 tooltip="`true` = its end runs into its start, for a loop without a seam; `false` = as it falls. Unused with notes."),
                io.Float.Input("width", default=1.0, min=0.0, max=1.0, step=0.01, tooltip="How far it spreads between the speakers: `0` = mono; `1` = all around."),
                io.Float.Input("volume_db", default=0.0, min=-60.0, max=24.0, step=0.1, round=0.01,
                               tooltip="Decibels added: `0` = as made; `-6` = half as loud. The whole is turned down where it would pass full level."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=io.ControlAfterGenerate.fixed,
                             tooltip="Which gusts, drops and crackles fall: `0` is as good as any. Another seed gives another take."),
                io.Combo.Input("sample_rate", options=["48000", "44100", "32000", "24000"], default="48000", advanced=True,
                               tooltip="Samples a second: `48000` = video; `44100` = music."),
            ],
            outputs=[
                io.Audio.Output(display_name="audio", tooltip="The sound, in stereo."),
                io.Float.Output(display_name="duration", tooltip="Seconds the sound lasts."),
            ],
        )

    @classmethod
    def execute(cls, sound="wind", duration=8.0, amount=0.5, brightness=0.5, motion=0.5, notes=None, seamless=False, width=1.0,
                volume_db=0.0, seed=0, sample_rate="48000") -> io.NodeOutput:
        """Make the sound, once or on every note.

        Raises:
            ValueError: ``sound`` is not one this node makes.
        """
        if sound not in noises.NOISES:
            raise ValueError(f"sound {str(sound)[:40]!r} is not one of {', '.join(noises.NOISES)}")
        rate = int(sample_rate)
        count = max(64, clip.samples_at(duration, rate))
        if notes is None:
            wave = noises.once(sound, count, rate, amount, brightness, motion, seed, seamless)
        else:
            wave = voices.played(
                notes, lambda note, hold, made, before: noises.made(sound, count, rate, amount, brightness, motion, made) * note.strength,
                rate, "ring out", seed, serve.stepping(len(notes.notes)))
        middle = wave.mean(0, keepdim=True)
        wave, facts = serve.finished(middle + (wave - middle) * width, volume_db)
        return io.NodeOutput(clip.make(wave, rate), clip.duration(wave, rate),
                             ui=panel_ui([("out", wave, rate)], {"out": figures(wave, rate), "synth": {"name": sound, **facts}}))
