"""Blocks that place, move and relate points."""

from __future__ import annotations

import math

import torch

from .core import COLOR, VALUE, VECTOR, Field, Outline, Place, Points, PointSet, Shapes, as_field, way
from .fields import hashed

__all__ = ["LAYOUTS", "MOST_POINTS", "move", "connected", "neighbours", "on_shapes", "place_of", "scatter", "set_attribute"]

#: Arrangements points are laid out in.
LAYOUTS = ("grid", "brick", "hex", "spiral", "even", "random")

#: Points one block may lay out.
MOST_POINTS = 4_000_000

#: Points lines may be drawn between.
MOST_JOINED = 40_000

#: Pairs of points compared at once.
PAIRS = 16_000_000


def place_of(run, points: PointSet) -> Place:
    """Where a control is evaluated once per point."""
    span = float(points.attrs["spacing"].median()) if len(points) else 0.0
    return Place(run, points.xy, 1 / run.height, points.attrs, span)


def _checked(count: float, spacing: float) -> None:
    if count > MOST_POINTS:
        raise ValueError(f"a spacing of {spacing:g} lays out {int(count):,} points, and {MOST_POINTS:,} is the "
                         f"most one block holds. Raise the spacing")


def scatter(layout: str = "grid", spacing=0.02, turn=0.0, jitter=0.0,
            density: Field | None = None, seed: int = 0) -> Points:
    """Points laid over the canvas. Its measures are numbers, or fields read at the middle of the canvas.

    Args:
        layout: One of :data:`LAYOUTS`.
        spacing: Distance between neighbours, in canvas heights.
        turn: Degrees the layout is turned about the canvas centre.
        jitter: Random movement, as a share of the spacing.
        density: The chance each point is kept, or ``None`` to keep them all.
        seed: The random movement and thinning drawn.

    Raises:
        ValueError: The spacing lays out too many points.
    """
    given = tuple(as_field(each) for each in (spacing, turn, jitter))

    def body(run):
        aspect, device = run.aspect, run.device
        gap, turn, jitter = (run.number(each) for each in given)
        gap = max(1e-4, gap)
        reach = 0.5 * math.hypot(aspect, 1) + gap if turn else 0.0
        half_x, half_y = (reach, reach) if turn else (aspect / 2 + gap, 0.5 + gap)
        _checked(4 * half_x * half_y / (gap * gap), gap)
        if layout == "spiral":
            count = int(math.pi * (math.hypot(aspect, 1) / 2 + gap) ** 2 / (gap * gap))
            index = torch.arange(count, device=device, dtype=torch.float64)
            radius = gap * ((index + 0.5) / math.pi).sqrt()
            angle = index * math.pi * (3 - math.sqrt(5))
            cells = (index.long(), torch.zeros_like(index).long())
            xy = torch.stack((radius * angle.cos(), radius * angle.sin()), -1).float()
        else:
            down = gap * (math.sqrt(3) / 2 if layout == "hex" else 1.0)
            columns, rows = math.ceil(half_x / gap), math.ceil(half_y / down)
            row, column = torch.meshgrid(torch.arange(-rows, rows + 1, device=device),
                                         torch.arange(-columns, columns + 1, device=device), indexing="ij")
            row, column = row.reshape(-1), column.reshape(-1)
            x = column * gap
            if layout in ("brick", "hex"):
                x = x + (row % 2) * gap / 2
            cells = (column, row)
            xy = torch.stack((x, row * down), -1).float()
        loose = {"even": 0.9, "random": 6.0}.get(layout, 0.0) + float(jitter)
        if loose:
            shift = torch.stack((hashed(*cells, seed=seed + 11), hashed(*cells, seed=seed + 12)), -1) - 0.5
            xy = xy + shift * gap * loose
        if turn:
            cos, sin = math.cos(math.radians(turn)), math.sin(math.radians(turn))
            xy = torch.stack((xy[:, 0] * cos - xy[:, 1] * sin, xy[:, 0] * sin + xy[:, 1] * cos), -1)
        xy = xy + xy.new_tensor((aspect / 2, 0.5))
        points = PointSet(xy, {"spacing": xy.new_full((len(xy), 1), gap),
                               "random": hashed(*cells, seed=seed + 5)[:, None]})
        keep = ((xy[:, 0] > -gap) & (xy[:, 0] < aspect + gap) & (xy[:, 1] > -gap) & (xy[:, 1] < 1 + gap))
        if density is not None:
            keep = keep & (hashed(*cells, seed=seed + 6) < density.at(place_of(run, points), VALUE)[:, 0])
        points = points.kept(keep)
        return points.having("id", torch.arange(len(points), device=device, dtype=torch.float32)[:, None])

    return Points(body, (density, *given))


def set_attribute(points: Points, name: str, field: Field, kind: str | None = None) -> Points:
    """Points carrying a named value, evaluated at each of them.

    Args:
        points: The points.
        name: The attribute, made or replaced.
        field: What it is set to.
        kind: The kind to keep it as, or ``None`` for the field's own.
    """
    def body(run):
        held = points.now(run)
        values = field.at(place_of(run, held), kind or field.kind)
        return held.having(name, values.expand(len(held), values.shape[-1]).clone())

    return Points(body, (points, field))


def move(points: Points, by: Field, amount: Field) -> Points:
    """Points moved along a direction evaluated at each of them.

    Args:
        points: The points.
        by: The direction.
        amount: Canvas heights moved for a direction of length 1.
    """
    def body(run):
        held = points.now(run)
        place = place_of(run, held)
        return held.moved(held.xy + (by.at(place, VECTOR) * amount.at(place, VALUE))[..., :2])

    return Points(body, (points, by, amount))


def neighbours(points: Points, matched: bool = False) -> dict[str, Field]:
    """How each position stands to a set of points.

    Args:
        points: The points looked for.
        matched: Look for the point with the same number rather than the nearest, starting again
            past the last.

    Returns:
        ``toward`` (the way to it in canvas heights), ``distance``, ``color`` and ``random`` of it.
    """
    def found(place):
        held = points.now(place.run)
        if not len(held):
            return None, None
        flat = place.xy.reshape(-1, 2)
        if matched and "id" in place.attrs:
            index = place.attrs["id"][:, 0].long() % len(held)
        else:
            step = max(1, PAIRS // len(held))
            index = torch.cat([torch.cdist(part, held.xy).argmin(1) for part in flat.split(step)])
        return held, index

    def once(place):
        key = (points, "found")
        if key not in place.memo:
            place.memo[key] = found(place)
        return place.memo[key]

    def toward(place):
        held, index = once(place)
        if held is None:
            return way(*torch.zeros_like(place.xy).unbind(-1))
        return way(*(held.xy[index] - place.xy.reshape(-1, 2)).reshape(place.xy.shape).unbind(-1))

    def carried(name, kind, width):
        def body(place):
            held, index = once(place)
            if held is None or name not in held.attrs:
                return place.xy.new_zeros((*place.xy.shape[:-1], width))
            values = held.attrs[name]
            return values[index].expand(-1, width).reshape(*place.xy.shape[:-1], width)
        return Field(kind, body, (points,))

    there = Field(VECTOR, toward, (points,))
    return {
        "toward": there,
        "distance": Field(VALUE, lambda place: there.at(place, VALUE), (points,)),
        "color": carried("color", COLOR, 4),
        "random": carried("random", VALUE, 1),
    }


def connected(points: Points, reach=0.12, most: int = 4) -> Shapes:
    """Lines between points that stand near one another.

    Args:
        points: The points.
        reach: Canvas heights apart at which two points let go, a number or a field.
        most: Neighbours each point reaches for.

    Returns:
        Lines carrying the mean of what the points at their ends carry, ``random``, and ``strength`` from 0 at the
        reach to 1 where they meet.

    Raises:
        ValueError: There are too many points.
    """
    apart = as_field(reach)

    def body(run):
        held, far = points.now(run), max(1e-6, run.number(apart))
        count = len(held)
        if count > MOST_JOINED:
            raise ValueError(f"lines are drawn between at most {MOST_JOINED:,} points, and there are {count:,}. Lay out fewer, "
                             f"with a larger spacing")
        near = min(max(1, int(most)), count - 1)
        if near < 1:
            return Outline(held.xy.new_zeros((0, 2, 2)))
        gaps, others = [], []
        for part in torch.arange(count, device=run.device).split(max(1, PAIRS // count)):
            away = torch.cdist(held.xy[part], held.xy, compute_mode="donot_use_mm_for_euclid_dist")
            away[torch.arange(len(part), device=run.device), part] = torch.inf
            found = away.topk(near, 1, largest=False)
            gaps.append(found.values)
            others.append(found.indices)
        gap, other = torch.cat(gaps), torch.cat(others)
        one = torch.arange(count, device=run.device)[:, None].expand_as(other)[gap < far]
        two = other[gap < far]
        pairs = torch.unique(torch.minimum(one, two) * count + torch.maximum(one, two))
        one, two = pairs // count, pairs % count
        lines = torch.stack((held.xy[one], held.xy[two]), 1)
        attrs = {name: (values[one] + values[two]) / 2 for name, values in held.attrs.items() if name != "id"}
        number = held.attrs["id"][:, 0].long()
        first, last = torch.minimum(number[one], number[two]), torch.maximum(number[one], number[two])
        attrs |= {"random": hashed(first, last, seed=71)[:, None],
                  "strength": (1 - (lines[:, 1] - lines[:, 0]).norm(dim=-1, keepdim=True) / far).clamp(0, 1)}
        return Outline(lines, None, attrs)

    return Shapes(body, (points, apart))


def on_shapes(shapes: Shapes, spacing: float = 0.01, filling: bool = False, jitter: float = 0.0,
              seed: int = 0) -> Points:
    """Points along the lines of shapes, or filling them.

    Args:
        shapes: The shapes.
        spacing: Distance between neighbours, in canvas heights.
        filling: Fill the inside rather than follow the lines.
        jitter: Random movement, as a share of the spacing.
        seed: The random movement drawn.

    Raises:
        ValueError: The shapes have no inside to fill, or the spacing lays out too many points.
    """
    gap = max(1e-4, float(spacing))
    laid = scatter("hex", gap, 0.0, jitter, None, seed)

    def body(run):
        drawn = shapes.now(run)
        if filling:
            if drawn.inside is None:
                raise ValueError("these shapes are open lines, with no inside to fill. Set the points to follow "
                                 "the lines, or wire closed shapes such as Procedural Text")
            held = laid.now(run)
            held = held.kept(drawn.inside.at(place_of(run, held), VALUE)[:, 0] > 0.5)
            return held.having("id", torch.arange(len(held), device=run.device, dtype=torch.float32)[:, None])
        lines = drawn.lines
        if not len(lines):
            return PointSet(torch.zeros(0, 2, device=run.device))
        along = (lines[:, 1] - lines[:, 0]).norm(dim=-1)
        ends = along.cumsum(0)
        _checked(float(ends[-1]) / gap, gap)
        spots = torch.arange(gap / 2, max(float(ends[-1]), gap), gap, device=run.device)
        piece = torch.searchsorted(ends, spots).clamp(max=len(lines) - 1)
        share = ((spots - (ends[piece] - along[piece])) / along[piece].clamp_min(1e-9)).clamp(0, 1)[:, None]
        start, stop = lines[piece, 0], lines[piece, 1]
        xy = start + (stop - start) * share
        cells = (torch.arange(len(xy), device=run.device), piece)
        if jitter:
            shift = torch.stack((hashed(*cells, seed=seed + 11), hashed(*cells, seed=seed + 12)), -1) - 0.5
            xy = xy + shift * gap * float(jitter)
        heading = torch.atan2(stop[:, 1:] - start[:, 1:], stop[:, :1] - start[:, :1]) / math.tau
        # Whatever a line carries goes on to the points along it.
        return PointSet(xy, {**{name: values[piece] for name, values in drawn.attrs.items()},
                             "spacing": xy.new_full((len(xy), 1), gap), "angle": heading,
                             "share": (spots / ends[-1].clamp_min(1e-9))[:, None],
                             "random": hashed(*cells, seed=seed + 5)[:, None]})

    return Points(body, (shapes,))
