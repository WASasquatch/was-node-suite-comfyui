"""Redraw pictures as SVG markup with Unlimited-SVG, and draw the markup back to a picture."""

from __future__ import annotations

import time

from comfy_api.latest import io

from ....modules import log
from ....modules.compat.types import UNLIMITED_SVG_MODEL
from ....modules.interface import progress

logger = log.get_logger("nodes.image.vector")

#: Longest side of the unfinished drawing shown on the node while markup is written.
PREVIEW_SIDE = 384

#: Least seconds between two unfinished drawings, and how many times the last one's cost to wait.
PREVIEW_SECONDS = 2.0
PREVIEW_COST_FACTOR = 4.0

#: Most tokens one picture may take.
MAX_TOKENS = 30000


def _preview(loaded, ids, width: int, height: int):
    """The markup written so far, closed and drawn small, or ``None`` when there is nothing to draw."""
    from ....modules.image import svg_markup, svg_raster

    text = loaded.tokenizer.decode(ids, skip_special_tokens=True)
    try:
        svg, _closed = svg_markup.extract(text, True)
    except ValueError:
        return None
    scale = PREVIEW_SIDE / max(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    picture, _renderer = svg_raster.render(svg, *size, engine="built-in")
    return picture


class ImageToSVG(io.ComfyNode):
    """Turn each frame into SVG markup with Unlimited-SVG."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASImageToSVG",
            display_name="Image to SVG",
            search_aliases=["WASImageToSVG", "Image to SVG", "vectorize", "vectorise", "trace", "raster to vector",
                            "Unlimited-SVG", "svg"],
            category="WAS Suite/Image/Vector",
            description=(
                "Redraws each picture as editable SVG markup with Unlimited-SVG, and draws that markup back to a "
                "picture the size of the source. Diagrams, logos, icons and illustrations come out cleanest. A "
                "batch gives one SVG per frame."
            ),
            inputs=[
                UNLIMITED_SVG_MODEL.Input("model", tooltip="The Unlimited-SVG model from Image to SVG Model Loader."),
                io.Image.Input(
                    "image",
                    tooltip="The picture to redraw. Transparent parts are laid on white; each frame of a batch is "
                            "redrawn on its own.",
                ),
                io.Int.Input(
                    "max_tokens", default=16384, min=64, max=MAX_TOKENS, step=16,
                    tooltip=(
                        "Most tokens the markup may take: `4096` = a simple icon; `16384` = a detailed "
                        "illustration; `30000` = the most the model was trained for. Longer takes longer."
                    ),
                ),
                io.Float.Input(
                    "temperature", default=0.0, min=0.0, max=2.0, step=0.05,
                    tooltip=(
                        "`0` = always the likeliest token, the same markup every run; `0` to `0.3` = CAD, "
                        "diagrams, charts, logos; `0.5` to `0.8` = photos and natural scenes, which avoids "
                        "repeating loops."
                    ),
                ),
                io.Float.Input(
                    "top_p", default=1.0, min=0.05, max=1.0, step=0.01,
                    tooltip="When temperature is above 0: `1.0` = sample from every token; `0.9` = only from the "
                            "likeliest that make up 90% of the chance.",
                ),
                io.Int.Input(
                    "seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True,
                    tooltip="Seed for sampling when temperature is above 0. Frame n of a batch uses seed + n.",
                ),
                io.Boolean.Input(
                    "close_truncated", default=True,
                    tooltip=(
                        "`true` = markup cut off by max_tokens has its open tags closed and is kept; `false` = "
                        "the run stops with an error instead."
                    ),
                ),
                io.Boolean.Input(
                    "cuda_graphs", default=True, advanced=True,
                    tooltip=(
                        "`true` = each token is replayed as a captured CUDA graph on an NVIDIA GPU, the fast "
                        "path; `false` = every token is launched step by step, slower, for a driver that "
                        "refuses graphs."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(
                    display_name="image",
                    tooltip="Each SVG drawn back to a picture the size of its frame, transparent parts on white.",
                ),
                io.String.Output(
                    display_name="svg",
                    is_output_list=True,
                    tooltip="The SVG markup, one per frame, for Save SVG or any text node.",
                ),
                io.String.Output(
                    display_name="report",
                    tooltip="One line per frame: tokens written, whether the markup finished or was closed, "
                            "seconds, tokens per second and which drawer drew it.",
                ),
            ],
        )

    @classmethod
    def execute(cls, model, image, max_tokens=16384, temperature=0.0, top_p=1.0, seed=0,
                close_truncated=True, cuda_graphs=True) -> io.NodeOutput:
        """Generate, extract and draw the markup of every frame.

        Raises:
            ValueError: A frame's answer holds no SVG, or stops early with close_truncated off.
        """
        import numpy as np
        import torch

        from ....modules.image import svg_markup, svg_raster
        from ....modules.model import unlimited_svg

        frames, height, width = int(image.shape[0]), int(image.shape[1]), int(image.shape[2])
        limit = int(max_tokens)
        bar = progress.progress_bar(frames * limit)
        svgs, pictures, lines = [], [], []
        for index in range(frames):
            pixels = unlimited_svg.preprocess(image[index], model.config)
            settings = unlimited_svg.Settings(max_tokens=limit, temperature=float(temperature), top_p=float(top_p),
                                              seed=(int(seed) + index) & 0xFFFFFFFFFFFFFFFF,
                                              graphs=bool(cuda_graphs))
            base = index * limit
            shown = {"at": 0.0, "cost": 0.0}

            def on_tokens(count, ids, base=base, shown=shown):
                try:
                    import comfy.model_management

                    comfy.model_management.throw_exception_if_processing_interrupted()
                except ImportError:
                    pass
                picture = None
                now = time.monotonic()
                if now - shown["at"] >= max(PREVIEW_SECONDS, PREVIEW_COST_FACTOR * shown["cost"]):
                    try:
                        picture = _preview(model, ids, width, height)
                    except Exception as error:
                        logger.debug("the unfinished markup was not drawn (%s)", error)
                    shown["cost"] = time.monotonic() - now
                    shown["at"] = time.monotonic()
                bar.update(base + count - bar.done, preview=picture)

            result = unlimited_svg.generate(model, pixels, settings, on_tokens)
            try:
                svg, closed = svg_markup.extract(result.text, bool(close_truncated))
            except ValueError as error:
                raise ValueError(_refusal(index, frames, result, str(error), limit)) from None
            try:
                picture, renderer = svg_raster.render(svg, width, height)
            except ValueError as error:
                opening = " ".join(svg[:160].split())
                raise ValueError(
                    f"Image to SVG, frame {index + 1} of {frames}: the markup could not be drawn ({error}) "
                    f"after {result.tokens} tokens. It opens with: {opening}"
                ) from None
            bar.update(base + limit - bar.done, preview=picture)
            svgs.append(svg)
            pictures.append(torch.from_numpy(np.asarray(picture, dtype=np.float32) / 255.0))
            ending = f"closed with {closed} end tag(s)" if closed else "complete"
            if not result.finished:
                ending = f"stopped at max_tokens, {ending}"
            lines.append(
                f"frame {index + 1}: {result.tokens} tokens, {ending}, {result.seconds:.1f} s, "
                f"{result.tokens_per_second:.0f} tokens/s, {result.path}, drawn by {renderer}"
                + (f" ({result.note})" if result.note and result.path != "graph decode" else "")
            )
            logger.info("Image to SVG frame %d of %d: %d tokens in %.1f s", index + 1, frames, result.tokens,
                        result.seconds)
        return io.NodeOutput(torch.stack(pictures), svgs, "\n".join(lines))


def _refusal(index: int, frames: int, result, reason: str, limit: int) -> str:
    """The error for a frame whose answer could not be used, naming the setting to change."""
    where = f"Image to SVG, frame {index + 1} of {frames}: {reason} after {result.tokens} tokens."
    if "before </svg>" in reason:
        return (f"{where} The markup reached max_tokens ({limit}) before it finished. Raise max_tokens, up to "
                f"{MAX_TOKENS}, or turn close_truncated on to keep the markup with its open tags closed.")
    if result.finished:
        return (f"{where} The model ended without writing an SVG. Try temperature 0.5 to 0.8, or a picture with "
                f"clearer shapes.")
    return (f"{where} The model wrote no complete <svg> start tag within max_tokens ({limit}). Raise max_tokens, "
            f"or set temperature to 0.5 to 0.8 if it is repeating itself.")
