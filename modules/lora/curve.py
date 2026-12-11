"""A LoRA row's strength curve over sampling progress.

Text as the curve editor writes it, ``0,255;255,0``: points on 0-255, input as progress, output
as the share of the row's strength. Empty text is flat at full strength.
"""

from __future__ import annotations

import numpy as np

from ..image import curves

__all__ = ["FLAT", "points", "progress_of_sigma", "share"]

#: The points of a flat curve at full strength.
FLAT = ((0, curves.MAX_LEVEL), (curves.MAX_LEVEL, curves.MAX_LEVEL))


def points(text: str) -> tuple[tuple[int, int], ...] | None:
    """The control points a row's curve text holds.

    Args:
        text: ``x,y;x,y`` on a 0-255 scale, or empty.

    Returns:
        The points sorted by input, or None for empty text and for a flat line at full
        strength. Malformed text answers None.
    """
    body = str(text or "").strip()
    if not body:
        return None
    pairs = []
    for item in body.split(curves.POINT):
        x, _, y = item.partition(curves.PAIR)
        pairs.append((x.strip(), y.strip()))
    cleaned = curves._clean(pairs)
    if cleaned == curves.DEFAULT_POINTS and body.replace(" ", "") != "0,0;255,255":
        return None
    if all(y == curves.MAX_LEVEL for _, y in cleaned):
        return None
    return cleaned


def share(curve: tuple[tuple[int, int], ...] | None, progress: float) -> float:
    """The share of a row's strength its curve gives at one point of the run.

    Args:
        curve: Control points from :func:`points`, or None for flat.
        progress: 0 at the first step to 1 at the last.

    Returns:
        A value in 0-1, the monotone cubic the editor draws, read at ``progress``.
    """
    if curve is None:
        return 1.0
    xs = np.array([x for x, _ in curve], dtype=np.float64)
    ys = np.array([y for _, y in curve], dtype=np.float64)
    x = min(max(float(progress), 0.0), 1.0) * curves.MAX_LEVEL
    if x <= xs[0]:
        return float(ys[0]) / curves.MAX_LEVEL
    if x >= xs[-1]:
        return float(ys[-1]) / curves.MAX_LEVEL
    slot = int(np.searchsorted(xs, x, side="right") - 1)
    slot = min(max(slot, 0), len(xs) - 2)
    span = xs[slot + 1] - xs[slot]
    step = (x - xs[slot]) / span
    if len(xs) == curves.MIN_POINTS:
        value = ys[0] + (ys[1] - ys[0]) * step
    else:
        tangents = curves._slopes(xs, ys)
        step2 = step * step
        step3 = step2 * step
        value = (
            (2 * step3 - 3 * step2 + 1) * ys[slot]
            + (step3 - 2 * step2 + step) * span * tangents[slot]
            + (-2 * step3 + 3 * step2) * ys[slot + 1]
            + (step3 - step2) * span * tangents[slot + 1]
        )
    return min(max(float(value) / curves.MAX_LEVEL, 0.0), 1.0)


def progress_of_sigma(model_sampling, sigma: float) -> float:
    """How far through the noise range a level sits, as core's start and end percents count it.

    Args:
        model_sampling: The model's sampling object, with ``percent_to_sigma``.
        sigma: The noise level.

    Returns:
        0 at the model's highest noise to 1 at none, found by bisection on
        ``percent_to_sigma``.
    """
    low, high = 0.0, 1.0
    level = float(sigma)
    for _ in range(40):
        middle = (low + high) / 2.0
        if float(model_sampling.percent_to_sigma(middle)) > level:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0
