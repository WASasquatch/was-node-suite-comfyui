"""Working a width and a height out of an aspect ratio, or a frame, and one measurement.

The shape is fixed by the ratio or the frame, and the scale by an edge in pixels or an area
in megapixels.
"""

from __future__ import annotations

import math
import re

__all__ = [
    "DRIVERS",
    "MEGAPIXEL",
    "RATIOS",
    "REALWORLD_MEGAPIXEL",
    "SCALE_MODES",
    "megapixel_unit",
    "nearest_ratios",
    "parse_ratio",
    "ratio_in",
    "resolve",
    "scale_to_total",
]

#: Every shape offered, width:height, sorted by the first number and then the second.
RATIOS: tuple[str, ...] = (
    "1:1", "1:1.43", "1:1.66", "1:1.85", "1:2", "1:2.2", "1:2.39", "1:3",
    "1.43:1", "1.66:1", "1.85:1",
    "2:1", "2:3", "2.2:1", "2.39:1",
    "3:1", "3:2", "3:4",
    "4:3", "4:5",
    "5:4",
    "9:16", "9:21",
    "10:16",
    "16:9", "16:10",
    "21:9",
)

#: Which measurement is being given, and so what the other one is worked out from. The area
#: comes first, then the edges set by hand.
DRIVERS: tuple[str, ...] = ("megapixels", "long edge", "short edge", "width", "height")

#: Largest side either edge may reach, which keeps a mistyped figure from asking for a
#: latent that cannot be allocated.
MAX_EDGE = 16384

#: Pixels in one megapixel, 1024 by 1024, as ComfyUI counts it.
MEGAPIXEL = 1024 * 1024

#: Pixels in one megapixel counted as a round million.
REALWORLD_MEGAPIXEL = 1_000_000

#: Which way :func:`scale_to_total` may move a frame. ``downscale_only`` leaves a frame already
#: at or under the area alone, ``upscale_only`` one already at or over it.
SCALE_MODES: tuple[str, ...] = ("always", "downscale_only", "upscale_only")


def megapixel_unit(realworld: bool) -> int:
    """Pixels in one megapixel: :data:`REALWORLD_MEGAPIXEL` when ``realworld``, else :data:`MEGAPIXEL`."""
    return REALWORLD_MEGAPIXEL if realworld else MEGAPIXEL


def parse_ratio(text: str) -> tuple[float, float]:
    """Read an aspect ratio written as two numbers.

    Args:
        text: ``"16:9"``, ``"1.85:1"``, ``"16/9"`` or a bare number meaning width over one.

    Returns:
        ``(width, height)`` as positive floats, ``(1.0, 1.0)`` for anything unreadable.
    """
    cleaned = str(text or "").strip().replace("x", ":").replace("/", ":").replace(",", ".")
    if not cleaned:
        return 1.0, 1.0
    parts = [part.strip() for part in cleaned.split(":") if part.strip()]
    if not parts:
        return 1.0, 1.0
    try:
        if len(parts) == 1:
            wide, high = float(parts[0]), 1.0
        else:
            wide, high = float(parts[0]), float(parts[1])
    except ValueError:
        return 1.0, 1.0
    if not (wide > 0 and high > 0) or math.isinf(wide) or math.isinf(high):
        return 1.0, 1.0
    return wide, high


#: Two numbers written as a shape inside a menu entry, as ``16:9`` in ``16:9 (Widescreen)``.
_SHAPE = re.compile(r"(\d+(?:\.\d+)?)\s*[:x\u00d7/]\s*(\d+(?:\.\d+)?)")


def ratio_in(entry: str) -> float | None:
    """Width over height of the first shape written in a menu entry, or None where it names none.

    Args:
        entry: A menu entry, as ``16:9``, ``1.85:1`` or ``3:4 (Portrait Standard)``.
    """
    found = _SHAPE.search(str(entry or ""))
    if found is None:
        return None
    wide, high = float(found.group(1)), float(found.group(2))
    return wide / high if wide > 0 and high > 0 else None


def nearest_ratios(width: int, height: int, choices) -> list[tuple[str, float]]:
    """Menu entries ordered from the closest shape to a frame's to the farthest.

    Args:
        width: The frame's width in pixels.
        height: The frame's height in pixels.
        choices: Menu entries; one naming no shape is left out.

    Returns:
        ``(entry, off)`` pairs, ``off`` the share by which the entry's shape is wider or
        narrower than the frame's, ``0.0`` for an exact match. Ties keep menu order.
    """
    frame = max(1, int(width)) / max(1, int(height))
    ranked = []
    for order, entry in enumerate(choices):
        shape = ratio_in(entry)
        if shape is not None:
            ranked.append((abs(math.log(shape / frame)), order, str(entry)))
    ranked.sort()
    return [(entry, math.exp(distance) - 1.0) for distance, _, entry in ranked]


def _snap(value: float, multiple: int) -> int:
    """The nearest whole step of ``multiple``, never below one step and never past the cap."""
    step = max(1, int(multiple))
    snapped = int(round(float(value) / step)) * step
    return max(step, min(snapped, (MAX_EDGE // step) * step))


def resolve(
    ratio: str,
    driver: str = "megapixels",
    size: int = 1024,
    megapixels: float = 1.0,
    multiple: int = 64,
    megapixel: int = MEGAPIXEL,
) -> tuple[int, int]:
    """The width and height a ratio and one measurement come to.

    Args:
        ratio: An entry from :data:`RATIOS`, or anything :func:`parse_ratio` reads, width first.
        driver: An entry from :data:`DRIVERS`, naming the measurement being given.
        size: The measurement in pixels, read by every driver but ``megapixels``.
        megapixels: The measurement in megapixels, read by ``megapixels`` alone.
        multiple: Step both sides land on, in pixels.
        megapixel: Pixels in one megapixel, from :func:`megapixel_unit`.

    Returns:
        ``(width, height)``, both a whole number of steps and both at least one step.
    """
    wide, high = parse_ratio(ratio)
    shape = wide / high

    if driver == "megapixels":
        area = max(float(megapixels), 0.0) * max(1, int(megapixel))
        width = math.sqrt(area * shape) if area > 0 else 0.0
        height = width / shape if shape > 0 else 0.0
    else:
        edge = max(float(size), 0.0)
        if driver == "width" or (driver == "long edge" and shape >= 1.0) \
                or (driver == "short edge" and shape < 1.0):
            width, height = edge, edge / shape
        else:
            height, width = edge, edge * shape

    return _snap(width, multiple), _snap(height, multiple)


def scale_to_total(
    width: int,
    height: int,
    megapixels: float = 1.0,
    step: int = 1,
    megapixel: int = MEGAPIXEL,
    mode: str = "always",
) -> tuple[int, int, bool]:
    """The size a frame comes to when scaled to an area, its shape kept.

    Args:
        width: The frame's width in pixels.
        height: The frame's height in pixels.
        megapixels: The area wanted, in megapixels.
        step: Step both sides land on, rounded to the nearest whole step and never below one.
        megapixel: Pixels in one megapixel, from :func:`megapixel_unit`.
        mode: An entry from :data:`SCALE_MODES`.

    Returns:
        ``(width, height, scaled)``. ``scaled`` is False where ``mode`` left the frame at its
        own size, which is then returned unchanged and unsnapped.
    """
    width, height = max(1, int(width)), max(1, int(height))
    area = width * height
    target = max(float(megapixels), 0.0) * max(1, int(megapixel))
    if (mode == "downscale_only" and area <= target) or (mode == "upscale_only" and area >= target):
        return width, height, False
    scale = math.sqrt(target / area)
    unit = max(1, int(step))
    return (
        max(unit, int(round(width * scale / unit)) * unit),
        max(unit, int(round(height * scale / unit)) * unit),
        True,
    )
