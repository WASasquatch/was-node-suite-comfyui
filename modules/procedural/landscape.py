"""A drawn landscape, standing in where no picture is wired."""

from __future__ import annotations

from .core import Field, as_field, constant
from .fields import math_field, mix, noise, parse_colors, ramp
from .formula import formula

__all__ = ["landscape"]

#: Hills from the farthest to the nearest: how high they stand, how rough, their colours, and how fast they pass.
HILLS = ((0.50, 2.2, "#7d6fa8, #b79ac0", 0.01), (0.62, 3.1, "#4a4f86, #7a6a9e", 0.02), (0.75, 4.2, "#22345c, #3f5580", 0.04),
         (0.90, 5.5, "#0d1a30, #1f3450", 0.08))


def landscape(mask=None) -> Field:
    """Hills under an evening sky, drifting slowly.

    Args:
        mask: ``(n, height, width)`` where it shows, or ``None`` for everywhere.
    """
    made = ramp(formula("down + 0.5"), parse_colors("#2b3a78 0%, #8a5a9c 30%, #ff8a5c 52%, #ffd08a 66%"))
    sun = formula("ramp(0.09 - length(way(x - wide * 0.66, y - 0.40)), 0, 0.004) + 0.45 * exp(-9 * length(way(x - wide * 0.66, y - 0.40)))")
    made = mix(made, ramp(constant(0.0), parse_colors("#fff0c4")), sun)
    for number, (level, rough, colors, speed) in enumerate(HILLS):
        ridge = noise("smooth", rough, 6, 0.48, where=formula("way(x + time * s, 0)", {"s": constant(speed)}), seed=11 + number)[0]
        height = formula("y - l + (r - 0.5) * 0.55", {"l": constant(level), "r": ridge})
        color = ramp(formula("clamp(h * 5, 0, 1)", {"h": height}), parse_colors(",".join(reversed(colors.split(",")))))
        made = mix(made, color, formula("ramp(h, 0, 0.003)", {"h": height}))
    return made if mask is None else math_field("multiply", made, as_field(mask))
