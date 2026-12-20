"""A guide track held clean in a MiniMax H3 window's sound for the first share of the steps, then let go.

Past ``end_at`` the guide's audio steps are freed in the sampler's mask and in the mask the model reads.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .. import log
from ..latent import h3_extend, h3_soundtrack

__all__ = ["AUDIO_FPS", "Guide", "apply", "describe", "prepare"]

logger = log.get_logger("sampling.h3_audio_guide")

#: Audio latent steps a second.
AUDIO_FPS = h3_extend.AUDIO_LATENT_FPS

#: The transformer_options key a model's guide rides under, and its model wrapper's key.
GUIDE_KEY = "was_h3_audio_guide"
WRAPPER_KEY = "was_h3_audio_guide"


@dataclass
class Guide:
    """Where a guide sits in a window and how long it holds.

    Attributes:
        columns: The window's audio steps the guide holds.
        end_at: Share of the sampling steps it holds for, ``0`` to ``1``.
        report: What laying the guide did.
    """

    columns: list[int] = field(default_factory=list)
    end_at: float = 0.5
    report: str = ""


def prepare(window: dict, audio: dict, audio_vae, offset_seconds: float, strength: float,
            end_at: float) -> tuple[dict, Guide]:
    """Lay the guide into a window and note the audio steps it holds.

    Args:
        window: An H3 joint latent, opening the clip or placed by H3 Extend Window.
        audio: The guide track, a ComfyUI audio.
        audio_vae: The H3 audio VAE.
        offset_seconds: Where the guide starts on the finished clip.
        strength: How firmly it is held while it holds, ``0`` to ``1``.
        end_at: Share of the steps it holds for.

    Returns:
        ``(window, guide)``: the window carrying the guide, and the guide.

    Raises:
        ValueError: The window is not an H3 joint latent, or the audio VAE is not H3's.
    """
    encoded, _ = h3_soundtrack.track_for(audio_vae, audio)
    _, before = h3_soundtrack._masks(window, *h3_extend.split(window))
    laid, report = h3_soundtrack.lay(window, encoded, offset_seconds, strength, h3_extend.AUDIO_RELEASE,
                                     h3_soundtrack.MODEL_SOUND)
    _, after = h3_soundtrack._masks(laid, *h3_extend.split(laid))
    steps = int(after.shape[-1])
    changed = (before.reshape(-1, steps) != after.reshape(-1, steps)).any(dim=0)
    columns = [int(i) for i in torch.nonzero(changed).flatten().tolist()]
    return laid, Guide(columns, max(0.0, min(1.0, float(end_at))), report)


def _position(sigmas, sigma) -> float:
    """How far through a schedule's model steps a sigma sits, 0 at the first step and 1 at the last."""
    if sigmas is None or len(sigmas) < 3:
        return 0.0
    s = float(sigma.flatten()[0])
    values = [float(v) for v in sigmas]
    count = len(values) - 1
    for k in range(count):
        high, low = values[k], values[k + 1]
        if abs(s - high) <= 1e-5 * max(1.0, abs(high)):
            return k / (count - 1)
        if high > s > low:
            return (k + (high - s) / (high - low)) / (count - 1)
    return 1.0


def _released(guide: Guide, sigmas, sigma) -> bool:
    """Whether the guide has let go by this sigma."""
    return _position(sigmas, sigma) > guide.end_at + 1e-6


def _free_audio(packed: torch.Tensor, shapes, columns: list[int]) -> torch.Tensor:
    """A packed mask with the guide's audio steps set free."""
    import comfy.utils

    parts = comfy.utils.unpack_latents(packed, shapes)
    sound = parts[1].clone()
    sound[..., columns] = 1.0
    parts[1] = sound
    return comfy.utils.pack_latents(parts)[0]


def _mask_function(guide: Guide, previous):
    """A sampler mask function freeing the guide's audio steps once it lets go."""

    def free(sigma, denoise_mask, extra_options):
        if previous is not None:
            denoise_mask = previous(sigma, denoise_mask, extra_options)
        model = extra_options.get("model")
        base = getattr(model, "inner_model", None)
        shapes = getattr(base, "latent_shapes", None)
        if not guide.columns or shapes is None or len(shapes) < 2:
            return denoise_mask
        if not _released(guide, extra_options.get("sigmas"), sigma):
            return denoise_mask
        return _free_audio(denoise_mask, shapes, guide.columns)

    free.was_h3_audio_guide = True
    return free


def _wrapper(executor, x, sigma, c_concat, c_crossattn, control, transformer_options, **kwargs):
    """Run a model call, its read audio mask freed on the guide's steps once the guide lets go."""
    guide = transformer_options.get(GUIDE_KEY)
    held = kwargs.get("audio_denoise_mask")
    if guide is not None and guide.columns and held is not None and _released(
            guide, transformer_options.get("sample_sigmas"), sigma):
        freed = held.clone()
        freed[..., guide.columns] = 1.0
        kwargs = dict(kwargs, audio_denoise_mask=freed)
    return executor(x, sigma, c_concat, c_crossattn, control, transformer_options, **kwargs)


def apply(model, guide: Guide):
    """A clone of an H3 model that lets the guide go after its share of the steps."""
    import comfy.patcher_extension

    patched = model.clone()
    options = dict(patched.model_options.get("transformer_options", {}))
    options[GUIDE_KEY] = guide
    patched.model_options["transformer_options"] = options
    previous = patched.model_options.get("denoise_mask_function")
    if getattr(previous, "was_h3_audio_guide", False):
        previous = None
    patched.model_options["denoise_mask_function"] = _mask_function(guide, previous)
    patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, WRAPPER_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, WRAPPER_KEY, _wrapper)
    return patched


def describe(guide: Guide) -> str:
    """One line on the guide's hold."""
    return f"{guide.report}; holds for the first {guide.end_at * 100:.0f}% of the steps, then lets go"
