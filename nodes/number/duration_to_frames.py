"""Turn a duration into a frame count at a frame rate."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.interface import run_result
from ...modules.media import durations, subtitles

NODE_NAME = "Duration to Frames"


class DurationToFrames(io.ComfyNode):
    """A frame count for a duration, a sound or a clip, snapped to a video model's frame rule."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASDurationToFrames",
            display_name=NODE_NAME,
            search_aliases=[
                "WASDurationToFrames", NODE_NAME, "seconds to frames", "time to frames",
                "frame count", "length", "fps", "4n+1",
            ],
            category="WAS Suite/Number",
            description=(
                "Turns seconds, or the length of a sound or clip, into a frame count at a frame "
                "rate, snapped to the 4n + 1 or 8n + 1 counts video models take. Wire the same "
                "time into several nodes so a video, its sound and its edits all run the same "
                "length."
            ),
            inputs=[
                io.Float.Input(
                    "seconds",
                    default=5.0,
                    min=0.0,
                    max=durations.MAX_SECONDS,
                    step=0.001,
                    tooltip="The duration. 5 at 24 fps = 120 frames. Ignored when length_from is wired.",
                ),
                io.Float.Input(
                    "fps",
                    default=24.0,
                    min=0.001,
                    max=1000.0,
                    step=0.001,
                    tooltip=(
                        "Frames a second: 24, 25, 30. 23.976, 29.97 and 59.94 are read as the "
                        "exact 1000/1001 rates."
                    ),
                ),
                io.Combo.Input(
                    "frame_rule",
                    options=list(durations.FRAME_RULES),
                    default="any",
                    tooltip=(
                        "Counts allowed. any = every count; 4n+1 = 1, 5 ... 121, for MiniMax H3, "
                        "Wan and Kandinsky 6; 8n+1 = 1, 9 ... 121, for LTX Video."
                    ),
                ),
                io.Combo.Input(
                    "rounding",
                    options=list(durations.ROUNDING),
                    default="nearest",
                    tooltip=(
                        "nearest, up or down: 5 s at 24 fps with 4n+1 gives 121 for nearest and "
                        "up, 117 for down. up never plays shorter than the duration, down never "
                        "longer."
                    ),
                ),
                io.MultiType.Input(
                    "length_from",
                    [io.Audio, io.Video],
                    optional=True,
                    tooltip="A sound or clip whose length replaces seconds.",
                ),
            ],
            outputs=[
                io.Int.Output("frames", tooltip="The frame count."),
                io.Float.Output(
                    "seconds",
                    tooltip=(
                        "How long that many frames play at fps: 5.042 for 121 frames at 24. "
                        "Wire it into a sound trim to match the video exactly."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(cls, seconds, fps, frame_rule="any", rounding="nearest", length_from=None) -> io.NodeOutput:
        rate = subtitles.clip_rate(fps, NODE_NAME)
        origin = "seconds"
        if length_from is not None:
            seconds, kind = durations.source_seconds(length_from)
            origin = f"the {kind}"
        frames = durations.frames_for(seconds, rate, rounding, frame_rule)
        played = durations.seconds_for(frames, rate)
        rule = "any count" if frame_rule == "any" else f"{frame_rule}, {rounding}"
        run_result.publish(
            summary=f"{float(seconds):.3f} s at {float(rate):.6g} fps is {frames} frames",
            counts={"frames": frames, "seconds played": round(played, 3)},
            facts={"length asked": f"{float(seconds):.3f} s, from {origin}",
                   "frames play": durations.clock(played), "rule": rule},
        )
        return io.NodeOutput(frames, played)
