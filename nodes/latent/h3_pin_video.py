"""A source video held in place on each window of a MiniMax H3 extend loop."""

from __future__ import annotations

from comfy_api.latest import io, ui

from ...modules import log
from ...modules.compat import limits
from ...modules.image import sizing

logger = log.get_logger("nodes.h3_pin_video")

NODE_NAME = "H3 Pin Video"


class H3PinVideo(io.ComfyNode):
    """Hold a source video in one area of every window an H3 extend loop samples."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3PinVideo",
            display_name=NODE_NAME,
            search_aliases=[
                "WASH3PinVideo", NODE_NAME,
                "side by side",
                "pin source",
                "latent pinning",
                "video to video",
                "minimax h3",
            ],
            category="WAS Suite/Latent/Video",
            description=(
                "Hold a source video in one area of every window a MiniMax H3 extend loop "
                "samples, such as the original clip in the top strip of a side-by-side canvas, "
                "so the sampler redraws only the rest of the frame while following its motion. "
                "Place it between H3 Extend Window and the sampler."
            ),
            inputs=[
                io.Latent.Input(
                    "window",
                    tooltip=(
                        "The window this pass samples, from H3 Extend Window. Its place on the "
                        "finished clip picks the video's frames; a latent with no place reads "
                        "from frame 0."
                    ),
                ),
                io.Vae.Input("vae", tooltip="The H3 video VAE, which encodes the held frames."),
                io.MultiType.Input(
                    "video",
                    [io.Video, io.Image],
                    tooltip=(
                        "The source: a VIDEO, such as Load Video's video output, read one "
                        "window at a time at 24 fps; or a whole IMAGE batch at 24 fps. Frame 0 "
                        "lines up with the clip's frame 0; past its end the last frame holds."
                    ),
                ),
                io.Int.Input(
                    "x",
                    default=0,
                    min=-limits.max_resolution(),
                    max=limits.max_resolution(),
                    tooltip=(
                        "Left edge of the video on the canvas in pixels, as `342` to centre a "
                        "788 wide video on a 1472 wide canvas."
                    ),
                ),
                io.Int.Input(
                    "y",
                    default=0,
                    min=-limits.max_resolution(),
                    max=limits.max_resolution(),
                    tooltip=(
                        "Top edge of the video on the canvas in pixels: `0` = the top strip. "
                        "The held area runs out to whole 16 pixel cells."
                    ),
                ),
                io.Int.Input(
                    "width",
                    default=0,
                    min=0,
                    max=limits.max_resolution(),
                    tooltip="Width the video is held at: `0` = its own; `788` = a 788 wide box.",
                ),
                io.Int.Input(
                    "height",
                    default=0,
                    min=0,
                    max=limits.max_resolution(),
                    tooltip="Height the video is held at: `0` = its own; `444` = a 444 high box.",
                ),
                io.Combo.Input(
                    "fit",
                    options=list(sizing.MODES),
                    default=sizing.FILL_AND_CROP,
                    tooltip=(
                        "How a frame meets width and height: `fill and crop` fills the box and "
                        "trims the overhang, which also drops letterbox bars; `fit and pad` "
                        "keeps the whole frame on black."
                    ),
                ),
                io.Int.Input(
                    "divider",
                    default=0,
                    min=0,
                    max=64,
                    tooltip=(
                        "White line drawn across the canvas under the video, in pixels: `0` = none; "
                        "`4` = a thin split line, as a side-by-side prompt that names one expects."
                    ),
                ),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip=(
                        "Canvas-sized area to hold: `0` = held as laid out, the video on black; `1` = "
                        "redrawn; `0.5` = half redrawn. A batch is read one plane per clip frame at 24 "
                        "fps, such as Beat Masks. Unwired = the video's own area."
                    ),
                ),
            ],
            outputs=[
                io.Latent.Output(
                    display_name="window",
                    tooltip="The window with the video held, for the sampler's latent input.",
                ),
                io.String.Output(
                    display_name="report",
                    tooltip="Which frames of the video the window holds, and where.",
                ),
            ],
        )

    @classmethod
    def execute(cls, window, vae, video, x=0, y=0, width=0, height=0,
                fit=sizing.FILL_AND_CROP, divider=0, mask=None) -> io.NodeOutput:
        """Encode the window's stretch of the video into the area held.

        Raises:
            ValueError: The window is not an H3 latent, the video holds no frames or lies off
                the canvas, the mask holds nothing, or the VAE answers another shape.
        """
        from ...modules.latent import h3_pin

        held, info = h3_pin.pinned(window, vae, video, int(x), int(y), mask, int(width),
                                   int(height), fit, int(divider))
        report = h3_pin.describe(info)
        logger.info("%s: %s", NODE_NAME, report)
        return io.NodeOutput(held, report, ui=ui.PreviewImage(info["preview"]))
