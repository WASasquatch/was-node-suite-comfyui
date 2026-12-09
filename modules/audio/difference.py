"""Where two clips' sound differs, drawn on their spectrograms, and the residual left by subtracting one.

Pictures are float32 ``(clips, height, width, 3)`` in ``[0, 1]``, high frequencies at the top. A
waveform is ``(batch, channels, samples)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..image import difference
from . import clip, spectrogram

__all__ = ["FFT", "FLOOR_DB", "SCALE", "AudioDifference", "compare", "residual"]

#: Analysis window, frequency axis and the level drawn darkest, in dB below a full-scale sine.
FFT = 2048
SCALE = "log"
FLOOR_DB = -90.0


@dataclass
class AudioDifference:
    """What a comparison of two clips answers.

    Attributes:
        pictures: The rendering, one per clip pair.
        field: The quantity drawn, after the gain, ``(clips, height, width)``.
        sources: a's spectrogram in the same colours, one per clip pair.
        residual: a minus b, ``(clips, channels, samples)``.
        rate: Samples per second of the residual, which is a's.
        mean: Mean absolute sample difference; 0 for identical clips.
        snr: a's level over the residual's, in dB; :data:`difference.IDENTICAL_DB` for identical clips.
        gain: The gain the field was multiplied by.
    """

    pictures: torch.Tensor
    field: torch.Tensor
    sources: torch.Tensor
    residual: torch.Tensor
    rate: int
    mean: float
    snr: float
    gain: float


def _paired(audio_a, audio_b, name: str):
    """Both clips at a's rate, as many channels as the wider, as long as the longer, batch for batch."""
    waves, rate, channels = clip.matched([audio_a, audio_b], ["a", "b"])
    count = max(int(wave.shape[0]) for wave in waves)
    length = max(int(wave.shape[-1]) for wave in waves)
    clip.check_size(count, channels, length, name)
    paired = []
    for wave in waves:
        held = wave[[min(i, int(wave.shape[0]) - 1) for i in range(count)]]
        paired.append(torch.nn.functional.pad(held, (0, length - int(held.shape[-1]))))
    return paired[0], paired[1], rate


def residual(audio_a, audio_b, name: str = "Difference") -> dict:
    """a minus b as an ``AUDIO``, at a's rate, as long as the longer clip.

    Args:
        audio_a: The first ``AUDIO``.
        audio_b: The second ``AUDIO``.
        name: The node, for a refusal.

    Returns:
        The ``AUDIO`` mapping.
    """
    first, second, rate = _paired(audio_a, audio_b, name)
    return clip.make(first - second, rate)


def _shades(waves: torch.Tensor, rate: int, width: int, height: int) -> torch.Tensor:
    """Each clip's spectrogram as 0 at :data:`FLOOR_DB` and 1 at full scale, ``(clips, height, width)``."""
    return torch.stack([
        spectrogram.shade(spectrogram.levels(wave, rate, width, height, FFT, SCALE), FLOOR_DB).clamp(0.0, 1.0)
        for wave in waves
    ])


def _grey(shades: torch.Tensor) -> torch.Tensor:
    """Shades as a grey RGB batch."""
    return shades[..., None].expand(*shades.shape, 3)


def compare(audio_a, audio_b, render: str, colours: str, gain: float, threshold: float, width: int,
            height: int, name: str = "Difference") -> AudioDifference:
    """Draw where two clips differ on their spectrograms, clip by clip.

    Args:
        audio_a: The first ``AUDIO``.
        audio_b: The second ``AUDIO``; brought to a's rate.
        render: A name from :data:`difference.RENDERS`. ``absolute`` draws the residual's own
            spectrogram.
        colours: A name from :data:`difference.COLOUR_MAPS`.
        gain: What the field is multiplied by; 0 for automatic.
        threshold: The smallest difference ``changed`` marks, as a share of the levels drawn.
        width: Picture width; time runs left to right.
        height: Picture height; frequency runs bottom to top.
        name: The node, for a refusal.

    Returns:
        An :class:`AudioDifference`.
    """
    first, second, rate = _paired(audio_a, audio_b, name)
    left = first - second
    shades_a = _shades(first, rate, width, height)
    shades_b = _shades(second, rate, width, height)
    if render == "absolute":
        raw = _shades(left, rate, width, height)
    else:
        raw = difference.measure(_grey(shades_a), _grey(shades_b), render)
    scale = difference.gain_for([raw.abs()], gain)
    if render == "absolute":
        field = (raw * scale).clamp(0.0, 1.0)
        pictures = spectrogram.paint(field, colours)
    else:
        pictures, field = difference.draw(
            _grey(shades_a), _grey(shades_b), raw, scale, render, colours, threshold,
        )
    signal = float(first.double().square().sum())
    noise = float(left.double().square().sum())
    ceiling = difference.IDENTICAL_DB
    if noise <= 0.0:
        snr = ceiling
    elif signal <= 0.0:
        snr = -ceiling
    else:
        snr = max(-ceiling, min(ceiling, 10.0 * math.log10(signal / noise)))
    return AudioDifference(
        pictures=pictures.contiguous(),
        field=field.contiguous(),
        sources=spectrogram.paint(shades_a, colours),
        residual=left,
        rate=rate,
        mean=float(left.abs().mean()) if left.numel() else 0.0,
        snr=snr,
        gain=scale,
    )
