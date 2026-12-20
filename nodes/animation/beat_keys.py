"""Pick the moments of a beat map a video is keyed to: bar lines, beats, beat divisions, drum hits or sections."""

from __future__ import annotations

from comfy_api.latest import io, ui

from ...modules.compat.types import BEAT_KEYS, BEATS
from ...modules.media import beat_keys


class BeatKeys(io.ComfyNode):
    """Choose moments from a beat map by source, pattern, section and density."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASBeatKeys",
            display_name="Beat Keys",
            search_aliases=[
                "WASBeatKeys", "Beat Keys", "beat pattern", "keyframes on beats", "beat sync",
                "music video", "osu", "audio reactive envelope", "drum keys",
            ],
            category="WAS Suite/Animation",
            is_output_node=True,
            description=(
                "Pick the moments of a song a video lands on: bar lines, beats or their divisions, kick, "
                "snare or hi-hat hits, note starts, section starts or drops, narrowed by a one-bar pattern, "
                "by section and by density. Chain several to combine them. The strip marks each key over "
                "the beat map."
            ),
            inputs=[
                BEATS.Input("beats", tooltip="The beat map, from Audio Beat Map."),
                io.Combo.Input(
                    "source", options=list(beat_keys.SOURCES), default=beat_keys.SOURCES[0],
                    tooltip=(
                        "Where keys come from: `downbeats` = default, the first beat of every bar; `beats`; "
                        "`1/2 beats` to `1/8 beats` = divisions of each beat; `kick`, `snare`, `hi-hat`, "
                        "`percussion` = every drum hit, `notes` = note starts; `section starts`; `drops`."
                    ),
                ),
                io.Int.Input(
                    "every", default=1, min=1, max=256,
                    tooltip="Keep every this many: `1` = default, all; `2` = every other; `4` = every fourth.",
                ),
                io.Int.Input(
                    "offset", default=0, min=0, max=256,
                    tooltip="Moments skipped before the first key: `0` = default; `1` = start on the second.",
                ),
                io.String.Input(
                    "pattern", default="",
                    tooltip=(
                        "One bar as steps, `x` keys and `.` skips, spread evenly over the bar: empty = "
                        "default, no pattern; `x...x...` = beats 1 and 3 of a 4/4 bar on 1/2 beats; "
                        "`x..x..x.` = a 3-3-2 rhythm."
                    ),
                ),
                io.String.Input(
                    "only_in", default="",
                    tooltip=(
                        "Sections a key must fall in, by letter or level: empty = default, anywhere; "
                        "`B, D`; `loud`; `drop`; `quiet, build`."
                    ),
                ),
                io.Float.Input(
                    "start", default=0.0, min=0.0, max=86400.0, step=0.01,
                    tooltip="Seconds into the map before which nothing is keyed: `0.0` = default.",
                ),
                io.Float.Input(
                    "end", default=0.0, min=0.0, max=86400.0, step=0.01,
                    tooltip="Seconds into the map after which nothing is keyed: `0.0` = default, the end.",
                ),
                io.Float.Input(
                    "min_strength", default=0.0, min=0.0, max=1.0, step=0.01,
                    tooltip="Weakest hit kept: `0.0` = default, all; `0.5` = the harder half of the hits.",
                ),
                io.Float.Input(
                    "min_gap", default=0.0, min=0.0, max=60.0, step=0.01,
                    tooltip=(
                        "Seconds two keys must be apart, the stronger kept: `0.0` = default; `0.5` = at most "
                        "two a second."
                    ),
                ),
                io.Int.Input(
                    "most", default=0, min=0, max=100000,
                    tooltip="Most keys, the strongest kept: `0` = default, no limit; `16` = the 16 hardest.",
                ),
                io.Int.Input(
                    "shift_frames", default=0, min=-240, max=240,
                    tooltip=(
                        "Frames every key moves: `0` = default, on the moment; `-3` = three frames early, so "
                        "motion peaks on the beat."
                    ),
                ),
                io.Float.Input(
                    "attack", default=0.0, min=0.0, max=10.0, step=0.01,
                    tooltip="Envelope seconds rising into each key: `0.0` = default, instant.",
                ),
                io.Float.Input(
                    "hold", default=0.0, min=0.0, max=10.0, step=0.01,
                    tooltip="Envelope seconds held at full after each key: `0.0` = default.",
                ),
                io.Float.Input(
                    "release", default=0.25, min=0.0, max=10.0, step=0.01,
                    tooltip="Envelope seconds falling after the hold: `0.25` = default; `1.0` = a slow fade.",
                ),
                BEAT_KEYS.Input(
                    "keys", optional=True,
                    tooltip="Keys from another Beat Keys, joined with these; a moment in both is kept once.",
                ),
                io.Combo.Input(
                    "curve", options=list(beat_keys.CURVES), default=beat_keys.CURVES[0],
                    tooltip=(
                        "Shape of the envelope's rise and fall: `linear` = default; `ease out` = fast then gentle; "
                        "`ease in` = gentle then fast; `ease in-out` = gentle at both ends; `exponential` = a sharp "
                        "strike with a long tail."
                    ),
                ),
            ],
            outputs=[
                BEAT_KEYS.Output(
                    display_name="keys",
                    tooltip="The keys, their frames and strengths and the envelope, for the next Beat Keys or an H3 node.",
                ),
                io.String.Output(display_name="frames", tooltip="Each key's video frame, comma separated."),
                io.Int.Output(display_name="count", tooltip="Keys picked."),
                io.Image.Output(display_name="plot", tooltip="The strip drawn on the node."),
            ],
        )

    @classmethod
    def execute(cls, beats, source, every, offset, pattern, only_in, start, end, min_strength, min_gap, most,
                shift_frames, attack, hold, release, curve="linear", keys=None) -> io.NodeOutput:
        """Pick keys and join them with any wired in."""
        picked = beat_keys.select(beats, source, every, offset, pattern, only_in, start, end, min_strength, min_gap,
                                  most, shift_frames, attack, hold, release, curve)
        joined = beat_keys.merged(keys, picked)
        picture = beat_keys.plot(beats, joined)
        shown = ui.PreviewImage(picture, cls=cls).as_dict()
        return io.NodeOutput(joined, ", ".join(str(f) for f in joined.frames), len(joined.frames), picture,
                             ui={**shown, "was_beat_frames": [int(f) for f in joined.frames],
                                 "was_beat_map": [beat_keys.summary(beats, joined)]})
