"""Scalar weights of LiteCa's history forecasters: Taylor, Hermite, exponential average and reuse.

A forecast is the weighted sum of the cached anchors. Steps are positions on the sampling schedule.
"""

from __future__ import annotations

from math import factorial

import torch

__all__ = ["HERMITE_SCALE", "METHODS", "weights"]

#: The forecasters, each linear in the cached anchors.
METHODS = ("taylor", "hermite", "ema", "reuse")

#: Scale of the Hermite polynomial argument.
HERMITE_SCALE = 0.5


def _derivatives(values, steps, order: int, warmup: int) -> list:
    """Finite-difference derivatives at the newest anchor, lowest degree first."""
    current, current_steps = list(values), tuple(steps)
    result = [current[-1]]
    for degree in range(1, min(order, len(steps) - 1) + 1):
        if steps[-degree] < warmup - 1:
            break
        current = [
            (right - left) / (b - a)
            for left, right, a, b in zip(current, current[1:], current_steps, current_steps[1:])
        ]
        current_steps = current_steps[1:]
        result.append(current[-1])
    return result


def _taylor(values, steps, query, order, warmup):
    derivatives = _derivatives(values, steps, order, warmup)
    lag = query - steps[-1]
    result = derivatives[0].clone()
    for degree, derivative in enumerate(derivatives[1:], 1):
        result = result + derivative * (lag ** degree / factorial(degree))
    return result


def _hermite(values, steps, query, order, warmup, scale):
    derivatives = _derivatives(values, steps, order, warmup)
    lag = query - steps[-1]
    result = derivatives[0].clone()
    previous_taylor = derivatives[0]
    x, h_previous, h_current = lag * scale, 1.0, 2.0 * lag * scale
    for degree, derivative in enumerate(derivatives[1:], 1):
        current_taylor = previous_taylor + derivative * (lag ** degree / factorial(degree))
        polynomial = h_current if degree == 1 else 2 * x * h_current - 2 * (degree - 1) * h_previous
        result.add_(current_taylor - previous_taylor, alpha=polynomial * scale ** degree / lag ** degree)
        previous_taylor = current_taylor
        if degree >= 2:
            h_previous, h_current = h_current, polynomial
    return result


def _ema(values, order, alpha):
    recent = values[-(order + 1):]
    smoothed = recent[0].clone()
    for value in recent[1:]:
        smoothed.lerp_(value, alpha)
    return smoothed


def weights(method: str, steps, query: float, max_order: int, warmup_steps: int,
            ema_alpha: float = 0.5, scale: float = HERMITE_SCALE) -> list[float]:
    """Weights that turn the cached anchors into the forecast at ``query``.

    Args:
        method: One of :data:`METHODS`.
        steps: Schedule positions of the anchors, increasing.
        query: Schedule position of the forecast, at or after the last anchor.
        max_order: Highest derivative Taylor and Hermite use; anchors past ``max_order + 1`` the
            average ignores.
        warmup_steps: Leading steps of the run that all sample in full.
        ema_alpha: Weight of each newer anchor in the average.
        scale: Scale of the Hermite polynomial argument.

    Returns:
        One weight per anchor.

    Raises:
        ValueError: ``method`` is not a forecaster, or the positions are out of order.
    """
    steps = tuple(float(step) for step in steps)
    if method not in METHODS:
        raise ValueError(f"`{method}` is not a forecaster; choose one of {', '.join(METHODS)}.")
    if not steps or any(b <= a for a, b in zip(steps, steps[1:])) or query < steps[-1]:
        raise ValueError("anchor positions must increase and the forecast must not precede the last one")
    values = tuple(torch.eye(len(steps), dtype=torch.float64).unbind(0))
    if query == steps[-1] or method == "reuse":
        result = values[-1]
    elif method == "taylor":
        result = _taylor(values, steps, query, max_order, warmup_steps)
    elif method == "hermite":
        result = _hermite(values, steps, query, max_order, warmup_steps, scale)
    else:
        result = _ema(values, max_order, ema_alpha)
    return [float(value) for value in result.tolist()]
