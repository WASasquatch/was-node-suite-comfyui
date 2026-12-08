"""The size, shape and frame count of an image batch."""

from __future__ import annotations

import math

from comfy_api.latest import io

from ...modules.convert.tensors import image_planes
from ...modules.interface import run_result


def _measure(image) -> dict:
    """Width, height, frames and channels of an IMAGE tensor.

    Args:
        image: An ``IMAGE`` tensor, batched or single.

    Returns:
        ``width``, ``height``, ``frames``, ``channels`` and ``bytes``.
    """
    planes = image_planes(image)
    first = planes[0]
    height, width = int(first.shape[0]), int(first.shape[1])
    channels = int(first.shape[2]) if first.ndim >= 3 else 1
    return {"width": width, "height": height, "frames": len(planes), "channels": channels,
            "bytes": int(image.numel()) * int(image.element_size())}


def _size_text(count: int) -> str:
    """A byte count in MB or GB, as ``24.9 MB``."""
    if count >= 1024 ** 3:
        return f"{count / 1024 ** 3:.2f} GB"
    return f"{count / 1024 ** 2:.1f} MB"


class ImageSizeStats(io.ComfyNode):
    """Measure an image batch's size, shape and length."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASImageSizeStats",
            display_name="Image Size Stats",
            search_aliases=[
                "Image Size Stats", "get image size", "image size", "image dimensions",
                "width height", "batch size", "frame count", "longest side", "megapixels",
                "resolution",
            ],
            category="WAS Suite/Number/Operations",
            description=(
                "Measure an image or a batch of frames: width, height, frame count, channels, "
                "longest and shortest side, pixel count, megapixels, aspect ratio, orientation "
                "and, at a frame rate, how long the frames play. Each figure leaves on its own "
                "socket to size a latent, a resize, a crop or a loop."
            ),
            inputs=[
                io.Image.Input(
                    "image",
                    tooltip="The picture or frames to measure; nothing about them is changed.",
                ),
                io.Float.Input(
                    "fps",
                    default=24.0,
                    min=0.01,
                    max=1000.0,
                    step=0.01,
                    advanced=True,
                    tooltip=(
                        "Frames a second the batch plays at, for duration: `24` = film; `25` "
                        "= PAL; `30` = most phone video. Changes no other output."
                    ),
                ),
            ],
            outputs=[
                io.Int.Output(display_name="width", tooltip="Width of each frame in pixels, as `1920`."),
                io.Int.Output(display_name="height", tooltip="Height of each frame in pixels, as `1080`."),
                io.Int.Output(
                    display_name="batch_size",
                    tooltip="Frames in the batch: `1` = a single picture; `121` = a 121-frame clip.",
                ),
                io.Int.Output(
                    display_name="channels",
                    tooltip="Channels per pixel: `3` = RGB; `4` = RGB with alpha; `1` = greyscale.",
                ),
                io.Int.Output(
                    display_name="longest_side",
                    tooltip="The larger of width and height, as `1920` for 1920x1080, for a resize to a longest edge.",
                ),
                io.Int.Output(
                    display_name="shortest_side",
                    tooltip="The smaller of width and height, as `1080` for 1920x1080.",
                ),
                io.Int.Output(
                    display_name="pixels",
                    tooltip="Pixels in one frame, width times height, as `2073600` for 1920x1080.",
                ),
                io.Float.Output(
                    display_name="megapixels",
                    tooltip="Pixels in one frame in millions, as `2.07` for 1920x1080.",
                ),
                io.Float.Output(
                    display_name="aspect_ratio",
                    tooltip="Width divided by height: `1.778` = 16:9; `1.0` = square; `0.5625` = 9:16.",
                ),
                io.String.Output(
                    display_name="orientation",
                    tooltip="`landscape`, `portrait` or `square`, ready for a prompt or a file name.",
                ),
                io.Boolean.Output(
                    display_name="has_alpha",
                    tooltip="`true` where the frames carry a fourth, alpha channel.",
                ),
                io.Float.Output(
                    display_name="duration",
                    tooltip="Seconds the frames play at fps, as `5.04` for 121 frames at 24.",
                ),
                io.String.Output(
                    display_name="summary",
                    tooltip="Every figure on one line, as `1920x1080 16:9 landscape, 2.07 MP, 121 frames, RGB`.",
                ),
            ],
        )

    @classmethod
    def execute(cls, image, fps=24.0) -> io.NodeOutput:
        """Measure the batch and report it on the node's panel."""
        size = _measure(image)
        width, height, frames, channels = (size["width"], size["height"], size["frames"],
                                           size["channels"])
        longest, shortest = max(width, height), min(width, height)
        pixels = width * height
        megapixels = pixels / 1_000_000
        aspect = width / height if height else 0.0
        orientation = "landscape" if width > height else "portrait" if height > width else "square"
        divisor = math.gcd(width, height) or 1
        ratio = f"{width // divisor}:{height // divisor}"
        mode = {1: "greyscale", 3: "RGB", 4: "RGBA"}.get(channels, f"{channels} channels")
        duration = frames / float(fps) if fps else 0.0
        length = "1 frame" if frames == 1 else f"{frames} frames"
        summary = f"{width}x{height} {ratio} {orientation}, {megapixels:.2f} MP, {length}, {mode}"

        run_result.publish(
            summary=summary,
            counts={"width": width, "height": height, "frames": frames,
                    "megapixels": round(megapixels, 3)},
            facts={
                "shape": f"{ratio}, {aspect:.4f}, {orientation}",
                "sides": f"longest {longest}, shortest {shortest}",
                "pixels": f"{pixels:,} a frame, {pixels * frames:,} in all",
                "channels": f"{channels}, {mode}",
                "duration": f"{duration:.2f} s at {fps:g} fps",
                "memory": _size_text(size["bytes"]),
            },
        )
        return io.NodeOutput(width, height, frames, channels, longest, shortest, pixels,
                             megapixels, aspect, orientation, channels == 4, duration, summary)
