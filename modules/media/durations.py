"""Durations and frame counts converted at a frame rate, with the frame-count rules of video models.

Rates are exact fractions from :func:`modules.media.subtitles.rate_of`, so 23.976 is 24000/1001.
"""

from __future__ import annotations

import math
from fractions import Fraction

__all__ = ["FRAME_RULES", "ROUNDING", "clock", "frames_for", "seconds_for", "source_seconds"]

#: Frame-count rules as ``(step, offset)``: a count is ``step * n + offset``.
FRAME_RULES = {
    "any": (1, 0),
    "4n+1": (4, 1),
    "8n+1": (8, 1),
}

#: How a duration that falls between two allowed counts is settled.
ROUNDING = ("nearest", "up", "down")

#: Longest duration converted, in seconds: 24 hours.
MAX_SECONDS = 86400.0


def frames_for(seconds: float, rate: Fraction, rounding: str = "nearest", rule: str = "any") -> int:
    """The frame count that plays for a duration at a rate.

    Args:
        seconds: The duration, 0 to :data:`MAX_SECONDS`.
        rate: Frames a second.
        rounding: One of :data:`ROUNDING`.
        rule: One of :data:`FRAME_RULES`.

    Returns:
        The count, never below the rule's smallest: 120 for 5 seconds at 24 with ``any``,
        121 with ``4n+1``.

    Raises:
        ValueError: The duration is negative, too long or not a number, or a name is unknown.
    """
    value = float(seconds)
    if not math.isfinite(value) or value < 0.0 or value > MAX_SECONDS:
        raise ValueError(f"a duration from 0 to {MAX_SECONDS:g} seconds is needed, not {seconds}")
    if rule not in FRAME_RULES:
        raise ValueError(f"frame_rule must be one of {', '.join(FRAME_RULES)}, not {rule}")
    if rounding not in ROUNDING:
        raise ValueError(f"rounding must be one of {', '.join(ROUNDING)}, not {rounding}")
    step, offset = FRAME_RULES[rule]
    exact = (Fraction(repr(value)) * rate - offset) / step
    if rounding == "up":
        steps = math.ceil(exact)
    elif rounding == "down":
        steps = math.floor(exact)
    else:
        steps = math.floor(exact + Fraction(1, 2))
    return max(0, steps) * step + offset


def seconds_for(frames: int, rate: Fraction) -> float:
    """How long a frame count plays at a rate, in seconds."""
    return float(Fraction(int(frames)) / rate)


def clock(seconds: float) -> str:
    """A duration as ``HH:MM:SS.mmm``, rounded to the millisecond: 125.5 is ``00:02:05.500``."""
    total = int(round(float(seconds) * 1000))
    hours, rest = divmod(total, 3600000)
    minutes, rest = divmod(rest, 60000)
    whole, millis = divmod(rest, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole:02d}.{millis:03d}"


def source_seconds(source) -> tuple[float, str]:
    """The length of an AUDIO or VIDEO value.

    Args:
        source: An AUDIO dict with ``waveform`` and ``sample_rate``, or a VIDEO.

    Returns:
        ``(seconds, kind)``, ``kind`` being ``"audio"`` or ``"video"``.

    Raises:
        ValueError: The value is neither, or its length cannot be read.
    """
    if isinstance(source, dict) and "waveform" in source and "sample_rate" in source:
        rate = int(source["sample_rate"])
        if rate <= 0:
            raise ValueError("the audio has no sample rate, so its length is unknown")
        return int(source["waveform"].shape[-1]) / float(rate), "audio"
    duration = getattr(source, "get_duration", None)
    if callable(duration):
        return float(duration()), "video"
    raise ValueError(f"length_from takes AUDIO or VIDEO, not {type(source).__name__}")
