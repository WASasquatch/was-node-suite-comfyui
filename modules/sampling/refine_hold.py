"""A refine whose broad layout is held to the latent it starts from, easing off as the noise falls.

Each step keeps its own fine detail and takes the source's broader shapes, on the video stream only.
"""

from __future__ import annotations

import math

from .. import log
from ..lora.schedule import RUN_SIGMAS
from .tile_refine import _detail

__all__ = ["KEY", "install", "weight_at"]

logger = log.get_logger("sampling.refine_hold")

#: The name the hold's sampler wrapper is filed under on a model.
KEY = "was_refine_hold"

#: The ``transformer_options`` key a chained window pass files its spans under.
SPANS = "was_h3_window_spans"

#: The axis of a video latent that runs through time.
TIME = 2


def weight_at(progress: float, strength: float, until: float) -> float:
    """The hold's weight at a point of the run.

    Args:
        progress: How far the noise has fallen, 0 at the first level, 1 at the last.
        strength: The weight at the first level, 0 to 1.
        until: The progress the weight reaches 0 at, above 0 to 1.

    Returns:
        ``strength`` times a half cosine from 1 at the start to 0 at ``until``.
    """
    if strength <= 0.0 or until <= 0.0 or progress >= until:
        return 0.0
    return float(strength) * 0.5 * (1.0 + math.cos(math.pi * max(0.0, progress) / until))


def _progress(sigma, options: dict) -> float | None:
    """How far a call's noise level sits between the run's first and last levels, or None."""
    levels = options.get(RUN_SIGMAS)
    if levels is None:
        levels = options.get("sample_sigmas")
    if levels is None:
        return None
    try:
        listed = [float(level) for level in levels.flatten().tolist()]
    except AttributeError:
        listed = [float(level) for level in levels]
    if len(listed) < 2 or listed[0] <= listed[-1]:
        return None
    level = float(sigma.max()) if hasattr(sigma, "max") else float(sigma)
    return min(1.0, max(0.0, (listed[0] - level) / (listed[0] - listed[-1])))


class _Hold:
    """The source latents of the sampling passes running, and the hook holding each step to them."""

    def __init__(self, strength: float, cells: float, until: float, node: str):
        self.strength = float(strength)
        self.cells = float(cells)
        self.until = float(until)
        self.node = node
        self.sources: list[tuple] = []
        self.broad: dict = {}
        self.told: set = set()

    def _tell(self, key: str, message: str, *values) -> None:
        if key not in self.told:
            self.told.add(key)
            logger.info(message, *values)

    def wrapper(self, executor, guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask,
                disable_pbar):
        """Record the latent a sampling pass starts from for the length of the pass."""
        import torch

        shapes = getattr(guider.inner_model, "latent_shapes", None)
        usable = latent_image is not None and bool(torch.count_nonzero(latent_image))
        if not usable:
            self._tell("empty", "%s: the sampler starts from an empty latent, so there is no picture to hold "
                       "and the run is left as it is. Wire the latent being refined into the sampler.", self.node)
        self.sources.append((latent_image if usable else None, list(shapes) if shapes else None))
        try:
            return executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
        finally:
            self.sources.pop()
            self.broad.clear()

    def _target(self, denoised, shapes, options, device):
        """The source's broad video shapes under this call, or None where the call is not over the source."""
        import comfy.utils
        import torch

        source, source_shapes = self.sources[-1]
        if source is None:
            return None
        span = None
        if tuple(source.shape) != tuple(denoised.shape) or (source_shapes or None) != (shapes or None):
            spans = options.get(SPANS)
            if not spans or not source_shapes:
                self._tell("shape", "%s: a sampling pass handed the model a latent of another size than it "
                           "started from, so that pass is not held.", self.node)
                return None
            span = (int(spans[0][0]), int(spans[0][1]))
        tag = (id(source), span, device)
        if tag not in self.broad:
            video = comfy.utils.unpack_latents(source, source_shapes)[0] if source_shapes else source
            if span is not None:
                video = video.narrow(TIME, span[0], span[1] - span[0])
            video = video.to(device=device, dtype=torch.float32)
            self.broad[tag] = video - _detail(video, self.cells)
        return self.broad[tag]

    def hook(self, args):
        """Pull a step's clean estimate toward the source's broad shapes."""
        import comfy.utils
        import torch

        denoised = args["denoised"]
        if not self.sources:
            return denoised
        options = (args.get("model_options") or {}).get("transformer_options", {}) or {}
        progress = _progress(args["sigma"], options)
        if progress is None:
            self._tell("levels", "%s: the sampler hands over no schedule, so the hold stays at full strength "
                       "for every step.", self.node)
            progress = 0.0
        weight = weight_at(progress, self.strength, self.until)
        if weight <= 0.0:
            return denoised
        shapes = getattr(args["model"], "latent_shapes", None)
        multi = bool(shapes) and len(shapes) > 1
        parts = list(comfy.utils.unpack_latents(denoised, shapes)) if multi else [denoised]
        video = parts[0]
        target = self._target(denoised, shapes, options, video.device)
        if target is None or video.ndim != target.ndim or video.ndim not in (4, 5):
            return denoised
        rows = min(int(video.shape[TIME]), int(target.shape[TIME])) if video.ndim == 5 else None
        part = video.narrow(TIME, 0, rows).float() if rows is not None else video.float()
        target = target.narrow(TIME, 0, rows) if rows is not None else target
        if tuple(part.shape) != tuple(target.shape):
            self._tell("grid", "%s: the source is %s and the sampled latent %s, so the hold is off for this "
                       "pass. Refine the latent the sampler starts from at its own size.", self.node,
                       tuple(target.shape), tuple(part.shape))
            return denoised
        moved = part + (target - (part - _detail(part, self.cells))) * weight
        out = video.clone()
        if rows is not None:
            out.narrow(TIME, 0, rows).copy_(moved.to(out.dtype))
        else:
            out.copy_(moved.to(out.dtype))
        if not multi:
            return out
        parts[0] = out
        return comfy.utils.pack_latents(parts)[0].to(denoised.dtype)


def install(model, strength: float, cells: float, until: float, node: str = "Refine Hold"):
    """A copy of a model whose refines hold their broad layout to the latent they start from.

    Args:
        model: The model patcher.
        strength: The hold's weight at the first level, 0 to 1.
        cells: Latent cells finer than this are drawn freely; broader shapes are held.
        until: The share of the run, by noise level, the hold has eased off to nothing by.
        node: The display name log lines are written against.

    Returns:
        The patched copy.
    """
    import comfy.patcher_extension

    hold = _Hold(strength, max(1.0, float(cells)), max(1e-3, float(until)), node)
    patched = model.clone()
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, KEY, hold.wrapper)
    patched.set_model_sampler_post_cfg_function(hold.hook)
    return patched
