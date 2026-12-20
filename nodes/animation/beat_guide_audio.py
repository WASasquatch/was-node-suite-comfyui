"""Render beat keys or a strength curve into a guide track: punches, claps, a whoosh or a tone."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import BEAT_KEYS
from ...modules.interface.audio_sides import figures, panel_ui
from ...modules.media import guide_audio


class BeatGuideAudio(io.ComfyNode):
    """A synthetic guide track timed to beat keys or a curve, for steering MiniMax H3's timing."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASBeatGuideAudio",
            display_name="Beat Guide Audio",
            search_aliases=[
                "WASBeatGuideAudio", "Beat Guide Audio", "event curve", "guide audio", "timing guide",
                "synthetic audio", "audio guide", "beat synth",
            ],
            category="WAS Suite/Animation",
            is_output_node=True,
            description=(
                "Turn beat keys or a strength curve into a guide track: a punch or clap on every key, or a whoosh "
                "or tone that swells with the curve. Held in a MiniMax H3 clip's sound by H3 Audio Guide, it times "
                "the action to the hits. Chain several to layer them."
            ),
            inputs=[
                BEAT_KEYS.Input("keys", tooltip="Keys from Beat Keys, or a curve from Beat Curve, that the guide follows."),
                io.Combo.Input(
                    "sound", options=list(guide_audio.SOUNDS), default="punch",
                    tooltip=(
                        "`punch` = a low thump on each key, for steps, hits and landings; `clap` = a sharp burst on "
                        "each key; `whoosh` = noise swelling with the curve, for swings and rushes; `tone` = a tone "
                        "swelling with it."
                    ),
                ),
                io.Float.Input(
                    "pitch", default=70.0, min=20.0, max=4000.0, step=1.0,
                    tooltip="Hertz: `70` = a deep punch; `220` = a lighter knock; a whoosh's brightness; a tone's pitch.",
                ),
                io.Float.Input(
                    "gain", default=0.9, min=0.0, max=1.0, step=0.05,
                    tooltip="Peak level of this guide: `0.9` = default; `0.3` = under another guide or a song.",
                ),
                io.Int.Input(
                    "seed", default=0, min=0, max=0xFFFFFFFF,
                    tooltip="Noise seed for claps and whooshes: `0` = default; another number gives another texture.",
                ),
                io.Audio.Input(
                    "audio", optional=True,
                    tooltip="A track this guide is mixed over, such as another Beat Guide Audio or the song. Unwired = the guide alone.",
                ),
            ],
            outputs=[
                io.Audio.Output(display_name="audio", tooltip="The guide track, for H3 Audio Guide or the next Beat Guide Audio."),
                io.String.Output(display_name="report", tooltip="The sound, the track's length and how many keys it strikes."),
            ],
        )

    @classmethod
    def execute(cls, keys, sound, pitch, gain, seed, audio=None) -> io.NodeOutput:
        """Render the guide."""
        rendered = guide_audio.render(keys, sound, pitch, gain, seed, audio)
        report = guide_audio.describe(keys, sound, rendered)
        wave, rate = rendered["waveform"], int(rendered["sample_rate"])
        return io.NodeOutput(rendered, report, ui=panel_ui([("out", wave, rate)], {"out": figures(wave, rate)}))
