"""Shape a beat map curve, or a curve drawn on the node, into a strength envelope carried as beat keys."""

from __future__ import annotations

from comfy_api.latest import io, ui

from ...modules.compat.types import BEAT_KEYS, BEATS
from ...modules.media import beat_curve


class BeatCurve(io.ComfyNode):
    """A strength curve over a clip from a song's loudness, drums or bands, or drawn points."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASBeatCurve",
            display_name="Beat Curve",
            search_aliases=[
                "WASBeatCurve", "Beat Curve", "audio curve", "strength curve", "keyframe curve", "envelope follower",
                "audio reactive", "dial curve", "sidechain",
            ],
            category="WAS Suite/Animation",
            is_output_node=True,
            description=(
                "Turn a song's loudness, drums or bass, mid and treble bands, or a curve drawn on the node, into a "
                "strength over the clip, shaped by gain, offset, threshold, attack, release and invert. Feeds H3 "
                "Apply Dial, Beat Masks and any node that takes beat keys."
            ),
            inputs=[
                BEATS.Input("beats", tooltip="The beat map, from Audio Beat Map; it sets the clip's length and frame rate."),
                io.Combo.Input(
                    "source", options=list(beat_curve.SOURCES), default="loudness",
                    tooltip=(
                        "`drawn` = the curve on the node; `loudness`; `onsets`; `kick`, `snare`, `hi-hat`, `notes`; "
                        "`beat`, `downbeat`; `low`, `mid`, `high` = bands; `builds` = a rise into each drop; `drops` = "
                        "each drop at full."
                    ),
                ),
                io.String.Input(
                    "points", default="",
                    tooltip=(
                        "The `drawn` curve, set on the node: across = the clip's start to end, up = 0 to 1. Text form "
                        "`0,0;128,255;255,0`; empty = a rise from 0 to 1."
                    ),
                ),
                io.Combo.Input(
                    "interp", options=list(beat_curve.INTERPOLATIONS), default="smooth",
                    tooltip="How drawn points join: `smooth` = as drawn, never past a point; `linear` = straight lines; `step` = held until the next point.",
                ),
                io.Float.Input(
                    "gain", default=1.0, min=-20.0, max=20.0, step=0.05,
                    tooltip="Multiplier on the shaped curve: `1.0` = 0 to 1; `2.0` = up to twice a dial's strength; `-1.0` = the other way.",
                ),
                io.Float.Input(
                    "offset", default=0.0, min=-20.0, max=20.0, step=0.05,
                    tooltip="Added after the gain: `0.0` = silence gives 0; `-0.5` = quiet parts push the other way.",
                ),
                io.Float.Input(
                    "threshold", default=0.0, min=0.0, max=0.99, step=0.01,
                    tooltip="Values below it become 0 and the rest stretch back to 0 to 1: `0.0` = off; `0.4` = only the louder hits.",
                ),
                io.Float.Input(
                    "attack", default=0.0, min=0.0, max=10.0, step=0.01,
                    tooltip="Seconds the curve takes to rise: `0.0` = at once; `0.05` = a soft edge.",
                ),
                io.Float.Input(
                    "release", default=0.0, min=0.0, max=10.0, step=0.01,
                    tooltip="Seconds the curve takes to fall: `0.0` = at once; `0.3` = each hit fades over about a third of a second.",
                ),
                io.Boolean.Input(
                    "invert", default=False,
                    tooltip="`false` = as it is; `true` = upside down, before threshold and gain, so loud parts give 0.",
                ),
                BEAT_KEYS.Input(
                    "modulate", optional=True,
                    tooltip=(
                        "Another curve, from Beat Curve or Beat Keys, that this one is multiplied by: a drawn rise or "
                        "the `builds` curve makes the hits swell. Unwired = unchanged."
                    ),
                ),
            ],
            outputs=[
                BEAT_KEYS.Output(
                    display_name="keys",
                    tooltip="The strength as an envelope, with keys at its peaks, for H3 Apply Dial, Beat Masks or Beat Keys.",
                ),
                io.Image.Output(display_name="plot", tooltip="The strip drawn on the node: the strength over the song's loudness."),
                io.String.Output(display_name="report", tooltip="The source, the strength's range and mean, and how many keys."),
            ],
        )

    @classmethod
    def execute(cls, beats, source, points, interp, gain, offset, threshold, attack, release,
                invert, modulate=None) -> io.NodeOutput:
        """Shape the curve and draw it."""
        shaped, strength = beat_curve.curve(beats, source, points, interp, gain, offset, threshold, attack, release,
                                            bool(invert), modulate)
        keys = beat_curve.keys_of(beats, source, shaped, strength)
        picture = beat_curve.plot(beats, shaped, strength, keys)
        report = beat_curve.describe(source, strength, keys, float(beats.fps))
        shown = ui.PreviewImage(picture, cls=cls).as_dict()
        return io.NodeOutput(keys, picture, report, ui={**shown, "text": [report]})
