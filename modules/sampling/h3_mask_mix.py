"""A guider sampling MiniMax H3 under two conditionings at once, their predictions mixed by a mask per frame.

A mixed step answers ``scene + mask * strength * (effect - scene)`` on the video; the sound follows the scene.
"""

from __future__ import annotations

import torch

import comfy.samplers
import comfy.utils

__all__ = ["MaskMixGuider", "mix_weights"]


def mix_weights(mask, start_frame: int, video_shape, audio_shape=None, strength: float = 1.0) -> torch.Tensor:
    """The per-element weight of the effect prediction, in the sampler's packed latent layout.

    Args:
        mask: ``[N, H, W]`` or ``[H, W]``; plane ``n`` is clip frame ``n`` at 24 fps, the last plane holding past
            the end.
        start_frame: The clip frame the sampled latent starts on.
        video_shape: ``(B, C, T, H, W)`` of the video half.
        audio_shape: Shape of the audio half, or None for a latent with no sound.
        strength: Multiplier on the mask.

    Returns:
        A float32 tensor on the CPU, shaped like the packed latent.
    """
    from ..latent import h3_pin

    batch, channels, tokens, high, wide = (int(size) for size in video_shape)
    cells = h3_pin.redraw_cells(mask, int(start_frame), tokens, high, wide) * float(strength)
    video = cells.clamp(0.0, 1.0)[None, None].expand(batch, channels, tokens, high, wide)
    if audio_shape is None:
        return video.contiguous()
    audio = torch.zeros(tuple(int(size) for size in audio_shape), dtype=torch.float32)
    return comfy.utils.pack_latents([video.contiguous(), audio])[0]


class MaskMixGuider(comfy.samplers.CFGGuider):
    """Runs the scene and the effect conditioning on each mixed step and blends them where the mask is white."""

    def __init__(self, model_patcher, mask, strength: float, end_at: float, start_frame: int):
        super().__init__(model_patcher)
        self.mask = mask
        self.strength = float(strength)
        self.end_at = float(end_at)
        self.start_frame = int(start_frame)
        self._weights = {}

    def set_conds(self, positive, effect):
        """Set the scene and the effect conditioning."""
        self.inner_set_conds({"positive": positive, "effect": effect})

    def _mixing(self, timestep, model_options) -> bool:
        """Whether this step falls inside the share of steps the mix covers."""
        if self.strength <= 0.0 or self.end_at <= 0.0:
            return False
        sigmas = (model_options.get("transformer_options") or {}).get("sample_sigmas")
        if sigmas is None or len(sigmas) < 2:
            return True
        sigma = float(timestep.flatten()[0])
        values = [float(s) for s in sigmas]
        step = min(range(len(values)), key=lambda k: abs(values[k] - sigma))
        return step < max(1, round(self.end_at * (len(values) - 1)))

    def _weight(self, x) -> torch.Tensor:
        """The mask in the packed layout of ``x``, kept for the run."""
        key = (tuple(x.shape), str(x.device), str(x.dtype))
        if key not in self._weights:
            shapes = getattr(self.inner_model, "latent_shapes", None)
            if shapes and len(shapes) > 1:
                weight = mix_weights(self.mask, self.start_frame, shapes[0], shapes[1], self.strength)
            else:
                weight = mix_weights(self.mask, self.start_frame, x.shape, None, self.strength)
            if tuple(weight.shape) != tuple(x.shape):
                raise ValueError(
                    f"MiniMax H3 Mask Mix Guider: the mask was laid out as {tuple(weight.shape)} and the sampler's "
                    f"latent is {tuple(x.shape)}. Sample a MiniMax H3 video latent with this guider"
                )
            self._weights = {key: weight.to(device=x.device, dtype=x.dtype)}
        return self._weights[key]

    def predict_noise(self, x, timestep, model_options={}, seed=None):
        """The scene prediction, with the effect prediction mixed in where the mask is white on a mixed step."""
        scene = comfy.samplers.sampling_function(self.inner_model, x, timestep, None, self.conds["positive"], 1.0,
                                                 model_options=model_options, seed=seed)
        if not self._mixing(timestep, model_options):
            return scene
        effect = comfy.samplers.sampling_function(self.inner_model, x, timestep, None, self.conds["effect"], 1.0,
                                                  model_options=model_options, seed=seed)
        return scene + self._weight(x) * (effect - scene)
