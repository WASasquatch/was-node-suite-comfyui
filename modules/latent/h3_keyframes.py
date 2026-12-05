"""MiniMax H3 keyframe latents fitted to the grid of the video latent they condition."""

from __future__ import annotations

__all__ = ["fit", "grid", "stale"]


def grid(height: int, width: int) -> tuple[int, int]:
    """The ``(height, width)`` a keyframe latent takes beside a video latent of this size."""
    return (int(height) + 1) // 2 * 2, (int(width) + 1) // 2 * 2


def _resample(latent, height: int, width: int):
    """A ``[B, C, T, H, W]`` latent resampled frame by frame to ``height`` x ``width``."""
    import torch.nn.functional as functional

    batch, channels, frames, old_h, old_w = latent.shape
    flat = latent.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, old_h, old_w).float()
    if height >= old_h and width >= old_w:
        flat = functional.interpolate(flat, size=(height, width), mode="bicubic", align_corners=False)
    else:
        flat = functional.interpolate(flat, size=(height, width), mode="area")
    return flat.reshape(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4).contiguous().to(latent.dtype)


def stale(blocks, height: int, width: int) -> list[tuple[int, int]]:
    """The ``(height, width)`` of each keyframe latent in ``blocks`` that does not fit the grid."""
    import torch

    wanted = grid(height, width)
    return [
        tuple(int(side) for side in block["latent"].shape[-2:])
        for block in blocks or ()
        if isinstance(block, dict) and torch.is_tensor(block.get("latent")) and block["latent"].ndim == 5
        and tuple(block["latent"].shape[-2:]) != wanted
    ]


def fit(blocks, height: int, width: int) -> tuple[list, list[tuple[int, int]]]:
    """Keyframe blocks with each latent resampled and padded to the grid of a video latent.

    Args:
        blocks: A conditioning entry's ``minimax_keyframes``.
        height: Height of the video latent, in latents.
        width: Width of the video latent, in latents.

    Returns:
        ``(blocks, sizes)``: new blocks, and the ``(height, width)`` each changed latent had.
    """
    import torch

    import comfy.ldm.common_dit

    wanted = grid(height, width)
    fitted, sizes = [], []
    for block in blocks or ():
        latent = block.get("latent") if isinstance(block, dict) else None
        if torch.is_tensor(latent) and latent.ndim == 5 and tuple(latent.shape[-2:]) != wanted:
            sizes.append(tuple(int(side) for side in latent.shape[-2:]))
            if tuple(latent.shape[-2:]) != (int(height), int(width)):
                latent = _resample(latent, int(height), int(width))
            block = {**block, "latent": comfy.ldm.common_dit.pad_to_patch_size(latent, (1, 2, 2))}
        fitted.append(block)
    return fitted, sizes
