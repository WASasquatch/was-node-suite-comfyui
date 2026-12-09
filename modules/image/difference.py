"""Pictures of where two frame batches differ, with figures for how far apart they are.

Frames are ``(frames, height, width, channels)`` in ``[0, 1]`` or uint8, or masks
``(frames, height, width)``. Renderings and fields are float32 in ``[0, 1]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..audio.spectrogram import paint

__all__ = [
    "COLOUR_MAPS",
    "IDENTICAL_DB",
    "RENDERS",
    "Difference",
    "compare",
    "draw",
    "gain_for",
    "luma",
    "measure",
    "rgb",
    "structure",
]

#: Renderings, in menu order.
RENDERS = ("heatmap", "signed", "absolute", "overlay", "changed", "structure", "ghost")

#: Colour maps, in menu order.
COLOUR_MAPS = ("inferno", "magma", "viridis", "greyscale")

#: Share of the field below the top of the colours when the gain is automatic.
PEAK_QUANTILE = 0.999

#: Most field values the automatic gain is read from.
PEAK_SAMPLES = 1 << 20

#: Pixels compared at once.
CHUNK_PIXELS = 1 << 23

#: PSNR answered for identical inputs, and the most any comparison answers.
IDENTICAL_DB = 100.0

#: Rec. 709 luma weights.
LUMA = (0.2126, 0.7152, 0.0722)

#: Colours the signed rendering gives a fall and a rise in brightness from a to b.
FALL = (0.25, 0.55, 1.0)
RISE = (1.0, 0.4, 0.1)

#: Brightness of the source drawn under the overlay and changed renderings.
BACKDROP = 0.5

#: The structure window's Gaussian sigma and radius, and the SSIM stabilisers.
SSIM_SIGMA = 1.5
SSIM_RADIUS = 5
SSIM_C1 = 0.01 ** 2
SSIM_C2 = 0.03 ** 2


@dataclass
class Difference:
    """What a comparison answers.

    Attributes:
        pictures: The rendering, ``(frames, height, width, 3)``.
        field: The quantity drawn, after the gain, ``(frames, height, width)``.
        mean: Mean absolute difference per channel; 0 for identical inputs.
        psnr: Peak signal to noise ratio in dB; :data:`IDENTICAL_DB` for identical inputs.
        gain: The gain the field was multiplied by.
        resized: Whether b was resized to a's size.
    """

    pictures: torch.Tensor
    field: torch.Tensor
    mean: float
    psnr: float
    gain: float
    resized: bool


def rgb(frames: torch.Tensor, device=None) -> torch.Tensor:
    """Frames as float32 RGB in ``[0, 1]``.

    Args:
        frames: An image batch, uint8 codes or a mask batch.
        device: Where the answer is placed, or ``None`` to keep the frames' own.

    Returns:
        A ``(frames, height, width, 3)`` tensor. One or two channels are read as grey; a fourth
        is dropped.
    """
    picture = frames if device is None else frames.to(device)
    picture = picture.float() / 255.0 if picture.dtype == torch.uint8 else picture.float()
    if picture.ndim == 3:
        picture = picture[..., None]
    channels = int(picture.shape[-1])
    if channels < 3:
        return picture[..., :1].expand(*picture.shape[:-1], 3)
    return picture[..., :3]


def luma(picture: torch.Tensor) -> torch.Tensor:
    """Rec. 709 luma of an RGB batch, ``(frames, height, width)``."""
    weights = torch.tensor(LUMA, dtype=picture.dtype, device=picture.device)
    return (picture * weights).sum(dim=-1)


def _blur(planes: torch.Tensor) -> torch.Tensor:
    """A separable Gaussian blur of ``(frames, 1, height, width)`` planes, edges repeated."""
    offsets = torch.arange(-SSIM_RADIUS, SSIM_RADIUS + 1, dtype=planes.dtype, device=planes.device)
    kernel = torch.exp(-(offsets ** 2) / (2.0 * SSIM_SIGMA ** 2))
    kernel = kernel / kernel.sum()
    pad = SSIM_RADIUS
    planes = torch.nn.functional.pad(planes, (pad, pad, pad, pad), mode="replicate")
    planes = torch.nn.functional.conv2d(planes, kernel.view(1, 1, 1, -1))
    return torch.nn.functional.conv2d(planes, kernel.view(1, 1, -1, 1))


def structure(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """One minus the local SSIM of two luma batches.

    Args:
        first: ``(frames, height, width)`` in ``[0, 1]``.
        second: The same shape.

    Returns:
        ``(frames, height, width)`` in ``[0, 1]``: 0 where the structure matches.
    """
    x, y = first[:, None], second[:, None]
    mean_x, mean_y = _blur(x), _blur(y)
    var_x = _blur(x * x) - mean_x ** 2
    var_y = _blur(y * y) - mean_y ** 2
    covariance = _blur(x * y) - mean_x * mean_y
    similarity = ((2.0 * mean_x * mean_y + SSIM_C1) * (2.0 * covariance + SSIM_C2)) / (
        (mean_x ** 2 + mean_y ** 2 + SSIM_C1) * (var_x + var_y + SSIM_C2)
    )
    return (1.0 - similarity).clamp(0.0, 1.0)[:, 0]


def measure(a: torch.Tensor, b: torch.Tensor, render: str) -> torch.Tensor:
    """The field a rendering draws, before any gain.

    Args:
        a: RGB batch.
        b: RGB batch of the same shape.
        render: A name from :data:`RENDERS`.

    Returns:
        ``(frames, height, width)``: luma of b minus luma of a for ``signed``, one minus SSIM
        for ``structure``, otherwise the RMS difference across the channels.
    """
    if render == "signed":
        return luma(b) - luma(a)
    if render == "structure":
        return structure(luma(a), luma(b))
    return (a - b).square().mean(dim=-1).sqrt()


def _backdrop(a: torch.Tensor) -> torch.Tensor:
    """The source as dimmed grey, ``(frames, height, width, 3)``."""
    grey = luma(a) * BACKDROP
    return grey[..., None].expand(*grey.shape, 3)


def draw(a, b, raw, gain: float, render: str, colours: str, threshold: float):
    """Paint one stretch of a field.

    Args:
        a: RGB batch.
        b: RGB batch of the same shape.
        raw: The field :func:`measure` answered for them.
        gain: What the field is multiplied by before it is painted.
        render: A name from :data:`RENDERS`.
        colours: A colour map name.
        threshold: The smallest raw difference ``changed`` marks.

    Returns:
        ``(pictures, field)``: the rendering and the field after the gain, in ``[0, 1]``.
    """
    if render == "signed":
        level = (raw * gain).clamp(-1.0, 1.0)
        fall = torch.tensor(FALL, dtype=torch.float32, device=raw.device)
        rise = torch.tensor(RISE, dtype=torch.float32, device=raw.device)
        pictures = (-level).clamp(min=0.0)[..., None] * fall + level.clamp(min=0.0)[..., None] * rise
        return pictures, level.abs()
    if render == "changed":
        marked = raw > float(threshold)
        top = paint(torch.ones(1, device=raw.device), colours)[0]
        return torch.where(marked[..., None], top, _backdrop(a)), marked.float()
    level = (raw * gain).clamp(0.0, 1.0)
    if render == "absolute":
        return ((a - b).abs() * gain).clamp(0.0, 1.0), level
    if render == "ghost":
        first, second = luma(a), luma(b)
        return torch.stack((first, second, second), dim=-1), level
    if render == "overlay":
        share = level[..., None]
        return _backdrop(a) * (1.0 - share) + paint(level, colours) * share, level
    return paint(level, colours), level


def gain_for(samples, gain: float) -> float:
    """The gain a field is painted with.

    Args:
        samples: Tensors of absolute field values, read when ``gain`` is 0.
        gain: The gain asked for; 0 for automatic.

    Returns:
        ``gain`` itself, or the gain taking the :data:`PEAK_QUANTILE` of the samples to 1.
    """
    if gain > 0:
        return float(gain)
    values = torch.cat([sample.reshape(-1).float().cpu() for sample in samples]) if samples else None
    if values is None or values.numel() == 0:
        return 1.0
    if values.numel() > PEAK_SAMPLES:
        values = values[:: values.numel() // PEAK_SAMPLES + 1]
    peak = float(torch.quantile(values, PEAK_QUANTILE))
    return 1.0 / peak if peak > 1e-6 else 1.0


def _pair(a, b, indices, height: int, width: int, device):
    """Frames ``indices`` of both batches as RGB at a's size, a shorter batch holding its last frame."""
    first = rgb(a[[min(i, int(a.shape[0]) - 1) for i in indices]], device)
    second = rgb(b[[min(i, int(b.shape[0]) - 1) for i in indices]], device)
    if tuple(second.shape[1:3]) != (height, width):
        shrinking = int(second.shape[1]) * int(second.shape[2]) > height * width
        second = torch.nn.functional.interpolate(
            second.permute(0, 3, 1, 2).contiguous(), size=(height, width), mode="bilinear",
            align_corners=False, antialias=shrinking,
        ).permute(0, 2, 3, 1).clamp(0.0, 1.0)
    return first, second


def compare(a, b, render: str, colours: str, gain: float, threshold: float, device,
            step=None, name: str = "Difference") -> Difference:
    """Draw where two frame batches differ, pair by pair, at a's size.

    Args:
        a: The first batch.
        b: The second batch; resized to a's size where it differs.
        render: A name from :data:`RENDERS`.
        colours: A name from :data:`COLOUR_MAPS`.
        gain: What the field is multiplied by; 0 for automatic.
        threshold: The smallest raw difference ``changed`` marks.
        device: Where the arithmetic runs.
        step: Optional progress callable, called once per stretch measured and once per stretch
            painted.
        name: The node, for a refusal.

    Returns:
        A :class:`Difference` as long as the longer batch.

    Raises:
        MemoryError: The rendering fits neither in memory nor on a scratch drive.
    """
    from . import scratch

    count = max(int(a.shape[0]), int(b.shape[0]))
    height, width = int(a.shape[1]), int(a.shape[2])
    per = max(1, CHUNK_PIXELS // max(1, height * width))
    advice = "Compare a shorter clip or smaller frames."
    field = scratch.allocate((count, height, width), torch.float32, node=name, advice=advice)
    pictures = scratch.allocate((count, height, width, 3), torch.float32, node=name, advice=advice)
    stride = max(1, count * height * width // PEAK_SAMPLES)
    absolute = squared = 0.0
    samples = []
    stretches = [range(start, min(count, start + per)) for start in range(0, count, per)]
    for indices in stretches:
        first, second = _pair(a, b, indices, height, width, device)
        delta = first - second
        absolute += float(delta.abs().sum(dtype=torch.float64))
        squared += float(delta.square().sum(dtype=torch.float64))
        raw = measure(first, second, render)
        field[indices.start:indices.stop] = raw.cpu()
        samples.append(raw.abs().reshape(-1)[::stride].cpu())
        if step is not None:
            step()
    scale = gain_for(samples, gain)
    for indices in stretches:
        first, second = _pair(a, b, indices, height, width, device)
        raw = field[indices.start:indices.stop].to(device)
        painted, level = draw(first, second, raw, scale, render, colours, threshold)
        pictures[indices.start:indices.stop] = painted.cpu()
        field[indices.start:indices.stop] = level.cpu()
        if step is not None:
            step()
    values = float(count * height * width * 3)
    mse = squared / values
    psnr = IDENTICAL_DB if mse <= 0.0 else min(IDENTICAL_DB, 10.0 * math.log10(1.0 / mse))
    return Difference(
        pictures=pictures,
        field=field,
        mean=absolute / values,
        psnr=psnr,
        gain=scale,
        resized=tuple(b.shape[1:3]) != (height, width),
    )
