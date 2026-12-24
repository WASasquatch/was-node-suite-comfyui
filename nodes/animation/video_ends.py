"""Take the ends off a video."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat import limits
from ...modules.media import sampling

NODE_NAME = "Video Ends"


class VideoEnds(io.ComfyNode):
    """A video's first and last frames as images, and the video without either end."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASVideoEnds",
            display_name=NODE_NAME,
            search_aliases=["WASVideoEnds", NODE_NAME, "get first frame", "get last frame", "get first and last frame",
                            "first frame", "last frame", "first and last frame", "first last frame",
                            "video first frame", "video last frame", "first frame of video", "last frame of video",
                            "middle frame", "get middle frame",
                            "extract first frame", "extract last frame", "frame from video", "video to image",
                            "end frames", "trim first frame", "trim last frame", "drop first frame",
                            "drop last frame", "extend video", "continue video"],
            category="WAS Suite/Animation",
            description=(
                "Take the ends off a video: its first, middle and last frames as images, the first and last `count` "
                "frames, the video without its first or last frame, and the frame count. Only the frames handed "
                "back as images are decoded."
            ),
            inputs=[
                io.Video.Input("video", tooltip="The video to take the ends off."),
                io.Int.Input("count", default=1, min=1, max=limits.max_resolution(),
                             tooltip="Frames first_n and last_n give back: `1` = one each; `8` = the opening and "
                                     "closing eight. More than the video holds gives every frame."),
            ],
            outputs=[
                io.Image.Output(display_name="first", tooltip="Frame 0 as an image, such as an image to video "
                                                              "model's first frame."),
                io.Image.Output(display_name="last", tooltip="The closing frame as an image, to carry a clip on "
                                                             "from where it stopped."),
                io.Image.Output(display_name="first_n", tooltip="The opening `count` frames, in order."),
                io.Image.Output(display_name="last_n", tooltip="The closing `count` frames, in order."),
                io.Video.Output(display_name="without_first", tooltip="The video from frame 1 on, its sound "
                                                                      "trimmed with it."),
                io.Video.Output(display_name="without_last", tooltip="The video up to its next to last frame, "
                                                                     "its sound trimmed with it."),
                io.Int.Output(display_name="frame_count", tooltip="Frames the video holds, numbered 0 to "
                                                                  "frame_count - 1."),
                io.Image.Output(display_name="middle", tooltip="The frame at the centre, number frame_count // 2, "
                                                               "as an image: 62 of 124."),
            ],
        )

    @classmethod
    def execute(cls, video, count=1) -> io.NodeOutput:
        """Decode the end frames and trim the video at each end."""
        total = int(video.get_frame_count())
        if total <= 0:
            raise ValueError(f"{NODE_NAME} was given a video with no frames, so it has no first or last frame. "
                             "Check the node feeding it: a file that failed to load gives an empty video.")
        rate = float(video.get_frame_rate()) or 24.0
        wanted = max(1, min(int(count), total))
        centre = total // 2
        indices = sorted(set(range(wanted)) | set(range(total - wanted, total)) | {centre})
        frames = sampling.decode_frames(video, indices, NODE_NAME).get_components().images
        position = {number: slot for slot, number in enumerate(indices)}
        head = frames[[position[n] for n in range(wanted)]]
        tail = frames[[position[n] for n in range(total - wanted, total)]]
        if total > 1:
            without_first = video.as_trimmed(1.0 / rate, (total - 1) / rate, strict_duration=False) or video
            without_last = video.as_trimmed(0.0, (total - 1) / rate, strict_duration=False) or video
        else:
            without_first = without_last = video
        middle = frames[position[centre]:position[centre] + 1]
        return io.NodeOutput(head[:1], tail[-1:], head, tail, without_first, without_last, total, middle)
