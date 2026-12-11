"""LoRA strength lists, and the sampling step a model call belongs to."""

from __future__ import annotations

import math
from typing import Any

from ..util.numbers import as_number

__all__ = [
    "MAX_VALUES",
    "RUN_SIGMAS",
    "step_of",
    "strength_at",
    "strength_list",
]

#: The transformer option holding a whole run's noise levels while a part of it is sampled.
RUN_SIGMAS = "was_run_sigmas"

#: Most values one strength list holds.
MAX_VALUES = 10000

#: Share of a sigma a level has to fall below to count as the next step.
SIGMA_TOLERANCE = 1e-6


def strength_list(value: Any, node: str = "Power LoRA Loader") -> list[float] | None:
    """A strength list out of what arrived on a strength input.

    Args:
        value: A number, or a list or tuple of numbers or of text holding them.
        node: The display name the exception is written against.

    Returns:
        The values in order, or ``None`` for a single number.

    Raises:
        ValueError: The list is empty, too long, or holds an entry that is not a number.
    """
    if not isinstance(value, (list, tuple)):
        return None
    if not value:
        raise ValueError(
            f"{node} received an empty list on strength, so there is no strength for any step. "
            f"Check the node wired into strength, or disconnect it to type one strength."
        )
    if len(value) > MAX_VALUES:
        raise ValueError(
            f"{node} received {len(value):,} values on strength and takes at most "
            f"{MAX_VALUES:,}, one per sampling step. Shorten the list."
        )
    numbers = []
    for position, entry in enumerate(value, 1):
        number = as_number(entry)
        if number is None:
            raise ValueError(
                f"{node} could not read value {position} of the strength list, "
                f"{str(entry)[:40]!r}, as a number. Every entry has to be a strength, as 0.8."
            )
        numbers.append(number)
    return numbers


def step_of(sigma: Any, sample_sigmas: Any) -> tuple[int, int] | None:
    """The sampling step a model call belongs to.

    Args:
        sigma: The noise level of the call, a number or a tensor.
        sample_sigmas: The sampler's schedule, ending on its last level, or ``None``.

    Returns:
        ``(index, steps)``, the index counted from 0, or ``None`` without a schedule. A call
        between two levels belongs to the step that started above it.
    """
    if sample_sigmas is None:
        return None
    try:
        levels = [float(level) for level in sample_sigmas.flatten().tolist()]
    except AttributeError:
        levels = [float(level) for level in sample_sigmas]
    steps = len(levels) - 1
    if steps < 1:
        return None
    level = float(sigma.max()) if hasattr(sigma, "max") else float(sigma)
    index = next(
        (step for step in range(steps) if levels[step + 1] < level * (1.0 - SIGMA_TOLERANCE)),
        steps - 1,
    )
    return index, steps


def strength_at(values: list[float], index: int, steps: int) -> float:
    """The strength a list gives one step.

    Args:
        values: The strength list.
        index: The step, from 0.
        steps: Steps in the run.

    Returns:
        ``values[index]`` when the list holds one value per step. Otherwise the list is
        stretched across the run and read between its two nearest entries.
    """
    if len(values) == steps or steps <= 1 or len(values) == 1:
        return values[min(max(index, 0), len(values) - 1)]
    place = index * (len(values) - 1) / (steps - 1)
    below = min(int(math.floor(place)), len(values) - 1)
    above = min(below + 1, len(values) - 1)
    return values[below] + (values[above] - values[below]) * (place - below)
