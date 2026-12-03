"""Placing a replacement take on a soundtrack's timeline, and lowering the soundtrack under it.

Times are seconds; a take is trimmed in its own seconds, then placed in the soundtrack's.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import clip, curves, edit

__all__ = [
    "MAX_SPEED",
    "MIN_SPEED",
    "Placement",
    "placed",
]

#: Slowest and fastest a take is played at.
MIN_SPEED = 0.5
MAX_SPEED = 2.0

#: Most samples, across channels, a stretched take is retimed in at once.
MAX_STRETCHED = 1 << 26


@dataclass
class Placement:
    """A take placed on a soundtrack.

    Attributes:
        soundtrack: ``(batch, channels, samples)``, the soundtrack with the take in it.
        take: The same length, the placed take alone.
        start: Seconds into the soundtrack the take starts.
        end: Seconds into the soundtrack it ends.
        kept: Seconds of the take that play, after trimming, stretching and the soundtrack's end.
    """

    soundtrack: torch.Tensor
    take: torch.Tensor
    start: float
    end: float
    kept: float


def _stretched(wave: torch.Tensor, rate: int, speed: float) -> torch.Tensor:
    """A take played at ``speed``, its pitch kept.

    Raises:
        ValueError: The take is longer than :data:`MAX_STRETCHED` samples across its channels.
    """
    length = int(wave.shape[-1])
    out_length = max(1, int(round(length / speed)))
    if abs(speed - 1.0) < 1e-6:
        return wave
    held = int(wave.shape[0]) * int(wave.shape[1]) * max(length, out_length)
    if held > MAX_STRETCHED:
        raise ValueError(
            f"Audio Overdub stretches {held:,} samples across the take's channels, past the "
            f"{MAX_STRETCHED:,} it retimes at once. Trim the take, or set speed to 1."
        )
    from ..media.audio_timeline import retimed

    out = retimed(clip.make(wave, rate), out_length / rate, lambda at: at * speed, 1.0)["waveform"]
    return out[..., :out_length].to(wave.dtype).contiguous()


def placed(
    soundtrack: torch.Tensor,
    take: torch.Tensor,
    rate: int,
    offset: float,
    trim_start: float,
    trim_end: float,
    speed: float,
    original_level: float,
    take_db: float,
    fade: float,
) -> Placement:
    """Trim, stretch and place a take, and lower the soundtrack while it plays.

    Args:
        soundtrack: ``(batch, channels, samples)`` at ``rate``.
        take: ``(1 or batch, channels, samples)`` at the same rate and channel count.
        rate: Samples per second.
        offset: Seconds into the soundtrack the take's first kept sample lands.
        trim_start: Seconds into the take its kept part starts.
        trim_end: Seconds into the take its kept part ends, ``0`` for its end.
        speed: ``MIN_SPEED`` to ``MAX_SPEED``; ``2`` plays the kept part in half the time.
        original_level: Soundtrack gain under the take, ``0`` silent to ``1`` unchanged.
        take_db: Take gain in decibels.
        fade: Seconds the take fades in and out over, the soundtrack falling and rising with it.

    Returns:
        The :class:`Placement`.

    Raises:
        ValueError: The trim keeps nothing, or the take starts past the soundtrack's end.
    """
    length = int(soundtrack.shape[-1])
    total = length / rate
    take_total = int(take.shape[-1]) / rate
    if float(trim_end) > 0 and float(trim_end) <= float(trim_start):
        raise ValueError(
            f"Audio Overdub's trim_end ({trim_end:.3f} s) is at or before trim_start "
            f"({trim_start:.3f} s); 0 keeps the take to its end."
        )
    if float(trim_start) >= take_total:
        raise ValueError(
            f"Audio Overdub's trim_start is {trim_start:.3f} s, at or past the end of the "
            f"{take_total:.3f} s take."
        )
    if float(offset) >= total:
        raise ValueError(
            f"Audio Overdub's offset is {offset:.3f} s, at or past the end of the {total:.3f} s "
            f"soundtrack. Set it inside the soundtrack."
        )
    first, last = edit.span_of(rate, int(take.shape[-1]), trim_start, trim_end)
    part = take[..., first:last]
    speed = min(MAX_SPEED, max(MIN_SPEED, float(speed)))
    part = _stretched(part, rate, speed)
    begin = clip.samples_at(offset, rate)
    part = part[..., : max(0, length - begin)]
    count = int(part.shape[-1])
    ramp = min(clip.samples_at(fade, rate), count // 2)
    part = edit.faded(part, ramp, ramp, curves.DEFAULT_CURVE, curves.DEFAULT_CURVE)
    part = part * (10.0 ** (float(take_db) / 20.0))

    alone = torch.zeros(
        (max(int(soundtrack.shape[0]), int(part.shape[0])), int(soundtrack.shape[1]), length),
        dtype=soundtrack.dtype, device=soundtrack.device,
    )
    alone[..., begin:begin + count] = part.to(alone)

    level = max(0.0, min(1.0, float(original_level)))
    gain = torch.ones(length, dtype=soundtrack.dtype, device=soundtrack.device)
    if count:
        gain[begin:begin + count] = level
        if ramp:
            falling = curves.falling(ramp).to(gain)
            rising = curves.rising(ramp).to(gain)
            gain[begin:begin + ramp] = level + (1.0 - level) * falling
            gain[begin + count - ramp:begin + count] = level + (1.0 - level) * rising
    mixed = soundtrack * gain + alone
    return Placement(
        soundtrack=mixed,
        take=alone,
        start=begin / rate,
        end=(begin + count) / rate,
        kept=count / rate,
    )
