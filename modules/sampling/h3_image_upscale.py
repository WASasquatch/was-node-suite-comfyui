"""A MiniMax H3 Image upscale: enlarge, encode, two low-noise steps on a lightened model, decode.

Sizes are pixels. Latents are ``[B, 24, 1, h, w]`` at 16 pixels per cell.
"""

from __future__ import annotations

import dataclasses
import time

import torch

from .. import log
from . import h3_image, h3_skip_blocks, h3_sparse_attention, tile_refine, tiles

__all__ = ["ATTENTION", "SKIPS", "Settings", "upscale"]

logger = log.get_logger("h3_image_upscale")

#: Blocks a full 50-block model skips in the two steps, by choice.
SKIPS = {"14 blocks": "10-22, 25", "22 blocks": "4-25", "none": ""}

#: How attention runs in the two steps.
ATTENTION = ("sol-attn", "dense")

#: Blocks a full H3 Image model has.
FULL_BLOCKS = 50

#: Pixels per latent cell, and the multiple a sampled side is held to.
CELL = 16
MULTIPLE = 32

#: Sampler steps the schedule is built for, and the step the upscale pass starts at.
SCHEDULE_STEPS = 6
FIRST_STEP = 4

#: Highest sigma the block skip covers.
SKIP_BELOW = 0.55

#: How each pass enlarges the picture before encoding it, by name: core's resampler.
ENLARGE = {"bilinear": "bilinear", "lanczos": "lanczos"}

#: Pixels neighbouring tiles share.
TILE_OVERLAP = 512


@dataclasses.dataclass(frozen=True)
class Settings:
    """One upscale.

    Attributes:
        scale_by: Output size over input size.
        supersample: Sample at twice the output size and shrink back.
        skip: A key of :data:`SKIPS`.
        attention: One of :data:`ATTENTION`.
        seed: Noise seed.
        noise_scale: Strength of the fresh noise before the last step.
        tile_megapixels: Largest sampled area in one piece; larger samples run in tiles.
        low_vram: Run blocks in head and token slices.
        enlarge: A key of :data:`ENLARGE`.
    """

    scale_by: float = 2.0
    supersample: bool = False
    skip: str = "none"
    attention: str = "dense"
    seed: int = 0
    noise_scale: float = 1.0
    tile_megapixels: float = 80.0
    low_vram: bool = True
    enlarge: str = "bilinear"


#: Largest enlargement one pass makes.
PASS_FACTOR = 2.0


def _sizes(height: int, width: int, settings: Settings) -> tuple[tuple[int, int], list[tuple[int, int]]]:
    """The output size, and each pass's size, enlarging by equal factors up to :data:`PASS_FACTOR`."""
    import math

    target = (max(MULTIPLE, round(height * settings.scale_by)), max(MULTIPLE, round(width * settings.scale_by)))
    total = settings.scale_by * (2 if settings.supersample else 1)
    count = max(1, math.ceil(math.log(max(total, 1.0)) / math.log(PASS_FACTOR) - 1e-9))
    step = total ** (1.0 / count)
    renders = []
    for index in range(1, count + 1):
        factor = step ** index
        renders.append(tuple(max(MULTIPLE, round(side * factor / MULTIPLE) * MULTIPLE) for side in (height, width)))
    return target, renders


def _resized(image: torch.Tensor, height: int, width: int, method: str) -> torch.Tensor:
    """``[N, H, W, C]`` resized with core's resampler."""
    import comfy.utils

    if tuple(image.shape[1:3]) == (height, width):
        return image
    return comfy.utils.common_upscale(image.movedim(-1, 1), width, height, method, "disabled").movedim(1, -1)


def _tile(height: int, width: int, megapixels: float) -> tuple[int, int]:
    """The tile size covering a render in the fewest even tiles of at most ``megapixels``."""
    import math

    longest = math.sqrt(megapixels * 1e6)
    sizes = []
    for side in (height, width):
        count = max(1, math.ceil((side - TILE_OVERLAP) / max(MULTIPLE, longest - TILE_OVERLAP)))
        sizes.append(math.ceil((side + (count - 1) * TILE_OVERLAP) / count / MULTIPLE) * MULTIPLE)
    return sizes[0], sizes[1]


def _model(model, settings: Settings) -> tuple[object, str, str]:
    """The model lightened for the pass, with what was skipped and how attention runs."""
    from ..model import h3_low_vram

    count = len(h3_sparse_attention.blocks_of(model))
    if settings.low_vram:
        model = h3_low_vram.configure(model, h3_low_vram.Options(4, 4, 8192))
    skipped = "none"
    if count == FULL_BLOCKS and SKIPS.get(settings.skip):
        blocks = h3_skip_blocks.parse_blocks(SKIPS[settings.skip], count)
        model = h3_skip_blocks.skip(model, blocks, SKIP_BELOW)
        skipped = f"{len(blocks)} of {count}"
    elif count != FULL_BLOCKS:
        skipped = f"none, the model has {count} blocks"
    attention = "dense"
    if settings.attention == "sol-attn":
        problem = h3_sparse_attention.kernel_problem(method="sol-attn")
        if problem is None:
            plan = h3_sparse_attention.parse_plan(h3_sparse_attention.PRESETS["fastest"], 1.0, count, "sol-attn")
            model = h3_sparse_attention.sparse(model, plan, "sol-attn", 0.0, 1.0)
            attention = "sol-attn"
        else:
            attention = f"dense, {problem}"
            logger.warning("H3 Image Upscale runs dense attention: %s", problem)
    return model, skipped, attention


def upscale(model, vae, image: torch.Tensor, positive: list, settings: Settings, decode_vae=None) -> tuple:
    """Upscale pictures with two low-noise MiniMax H3 Image steps.

    Args:
        model: A MiniMax H3 Image model patcher.
        vae: The H3 Image VAE, which encodes.
        image: ``[N, H, W, C]`` in ``[0, 1]``.
        positive: CONDITIONING describing the picture.
        settings: The upscale.
        decode_vae: The VAE that decodes, or ``None`` for ``vae``.

    Returns:
        ``(pictures, samples, facts, counts)``: ``[N, h, w, 3]`` at the output size, the sampled
        latent, named strings saying what ran, and each phase's seconds.

    Raises:
        ValueError: The model is not MiniMax H3.
    """
    import comfy.sample
    import comfy.samplers
    import comfy.utils
    import latent_preview

    height, width = int(image.shape[1]), int(image.shape[2])
    (target_h, target_w), renders = _sizes(height, width, settings)
    lightened, skipped, attention = _model(model, settings)
    negative = [[torch.zeros_like(tokens), {key: (torch.zeros_like(value) if key == "pooled_output"
                                                 and isinstance(value, torch.Tensor) else value)
                                           for key, value in options.items()}]
                for tokens, options in positive]
    sampler = comfy.samplers.KSAMPLER(h3_image.sample, {"renoise_steps": 1, "noise_scale": float(settings.noise_scale)})
    seconds = {"encode s": 0.0, "sample s": 0.0, "decode s": 0.0}
    pictures, samples, tiles_used = image[..., :3], None, 1
    for index, (work_h, work_w) in enumerate(renders):
        last = index == len(renders) - 1
        started = time.perf_counter()
        pixels = _resized(pictures, work_h, work_w, ENLARGE.get(settings.enlarge, "bilinear"))
        tile_refine.release(vae)
        latent = vae.encode(pixels)
        del pixels
        encoded = time.perf_counter()

        patched, pass_positive, pass_negative = lightened, positive, negative
        if work_h * work_w > settings.tile_megapixels * 1e6:
            grid = tiles.plan(tuple(latent.shape[-2:]), CELL, _tile(work_h, work_w, settings.tile_megapixels),
                              TILE_OVERLAP)
            tile_masks = tiles.masks(grid, tuple(latent.shape[2:]))
            pass_positive = tiles.tiled_conditioning(positive, grid, tile_masks)
            pass_negative = tiles.tiled_conditioning(negative, grid, tile_masks)
            patched = tiles.tiled_model(lightened, grid)
            tiles_used = max(tiles_used, len(grid.boxes()))
        sampling = patched.get_model_object("model_sampling")
        sigmas = comfy.samplers.calculate_sigmas(sampling, "simple", SCHEDULE_STEPS)[FIRST_STEP:]
        seed = int(settings.seed) + index
        noise = comfy.sample.prepare_noise(latent, seed)
        callback = latent_preview.prepare_callback(patched, int(sigmas.shape[-1]) - 1)
        samples = comfy.sample.sample_custom(patched, noise, 1.0, sampler, sigmas, pass_positive, pass_negative,
                                             latent, callback=callback,
                                             disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)
        sampled = time.perf_counter()

        decoder = decode_vae if (last and decode_vae is not None) else vae
        tile_refine.release(decoder, vae)
        pictures = decoder.decode(samples) if decoder is vae else decoder.decode_tiled(samples)
        if pictures.ndim == 5:
            pictures = pictures.reshape(-1, *pictures.shape[-3:])
        pictures = pictures[..., :3].clamp(0.0, 1.0)
        decoded = time.perf_counter()
        seconds["encode s"] += encoded - started
        seconds["sample s"] += sampled - encoded
        seconds["decode s"] += decoded - sampled

    pictures = _resized(pictures, target_h, target_w, "area").clamp(0.0, 1.0)
    facts = {
        "input": f"{width} x {height}",
        "output": f"{target_w} x {target_h}",
        "sampled": " then ".join(f"{w} x {h}" for h, w in renders) + (", supersampled" if settings.supersample else ""),
        "passes": str(len(renders)),
        "tiles": str(tiles_used),
        "skipped": skipped,
        "attention": attention,
        "decode": "H3 Steppe VAE" if decode_vae is not None else "H3 Image VAE",
    }
    counts = {name: round(value, 1) for name, value in seconds.items()}
    return pictures, samples, facts, counts
