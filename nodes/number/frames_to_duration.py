"""Turn a frame count into a duration at a frame rate."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.interface import run_result
from ...modules.media import durations, subtitles, timecode

NODE_NAME = "Frames to Duration"


class FramesToDuration(io.ComfyNode):
    """How long a frame count or an image batch plays at a frame rate."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASFramesToDuration",
            display_name=NODE_NAME,
            search_aliases=[
                "WASFramesToDuration", NODE_NAME, "frames to seconds", "frames to time",
                "duration", "length", "fps", "timecode",
            ],
            category="WAS Suite/Number",
            description=(
                "Turns a frame count, or the length of an image batch, into seconds, "
                "milliseconds, a clock time and a timecode at a frame rate. Wire the time into "
                "sound, subtitle and edit nodes so they line up with the video."
            ),
            inputs=[
                io.Int.Input(
                    "frames",
                    default=121,
                    min=0,
                    max=100000000,
                    tooltip="The frame count. 121 at 24 fps = 5.042 seconds. Ignored when images is wired.",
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
                io.Image.Input(
                    "images",
                    optional=True,
                    tooltip="Frames whose count replaces frames.",
                ),
            ],
            outputs=[
                io.Float.Output("seconds", tooltip="How long the frames play, in seconds."),
                io.Int.Output("milliseconds", tooltip="The same length in whole milliseconds, rounded."),
                io.String.Output("clock", tooltip="The length as HH:MM:SS.mmm: 00:00:05.042."),
                io.String.Output(
                    "timecode",
                    tooltip=(
                        "The length as SMPTE HH:MM:SS:FF, drop-frame (;) at 29.97 and 59.94: "
                        "00:00:05:01 for 121 frames at 24."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(cls, frames, fps, images=None) -> io.NodeOutput:
        rate = subtitles.clip_rate(fps, NODE_NAME)
        count = int(images.shape[0]) if images is not None else int(frames)
        seconds = durations.seconds_for(count, rate)
        shown = durations.clock(seconds)
        code = timecode.label(count, rate)
        run_result.publish(
            summary=f"{count} frames at {float(rate):.6g} fps play {shown}",
            counts={"frames": count, "seconds": round(seconds, 3)},
            facts={"timecode": code, "count from": "the image batch" if images is not None else "frames"},
        )
        return io.NodeOutput(seconds, int(round(seconds * 1000)), shown, code)
