"""Blocks that make and change fields."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .core import COLOR, VALUE, VECTOR, Field, Place, as_field, constant, convert, decode, encode, sample, way

__all__ = [
    "BLENDS", "MATHS", "MEASURES", "NOISES", "PATHS", "PATTERNS", "STREAKS", "attribute", "blur", "clock", "color_of",
    "cue", "join", "join_color", "math_field", "measured", "mix", "motion", "noise", "parse_colors", "parse_cues",
    "pattern", "position", "ramp", "relief", "remap", "repeat", "slope", "split", "streak", "transform", "turns_of", "warp",
]

MASK32 = 0xFFFFFFFF


def hashed(*cells, seed: int = 0):
    """A repeatable number in ``[0, 1)`` for whole-numbered cells.

    Args:
        cells: ``int64`` tensors of one shape.
        seed: Changes every number.
    """
    held = torch.full_like(cells[0], (int(seed) * 0x9E3779B1 + 0x85EBCA6B) & MASK32)
    for cell in cells:
        held = ((held ^ (cell & MASK32)) * 0x27D4EB2D) & MASK32
        held = ((held ^ (held >> 15)) * 0x05EBCA6B) & MASK32
        held = ((held ^ (held >> 13)) * 0x42B2AE35) & MASK32
        held = held ^ (held >> 16)
    return held.to(torch.float32) / 4294967296.0


#: Cells of random numbers one pattern holds, and patterns held at once.
_TABLE_CELLS, _TABLES = 3_000_000, 24


def _looked_up(run, name: str, cells, seed: int, make):
    """Random numbers of whole-numbered cells and their neighbours, worked out once each.

    Args:
        run: The run holding them.
        name: The kind of numbers.
        cells: ``int64`` x, y and z of the lowest cell at each position.
        seed: The pattern drawn.
        make: Given x, y and z of cells, answers a tuple of their numbers.

    Returns:
        A function of three lists of whole steps, -1 to 1, answering ``make``'s numbers for the cells that far on, one
        row for each step.
    """
    def fresh(*steps):
        """The numbers without a table."""
        steps = [torch.tensor(step, device=run.device).view(-1, *[1] * cells[0].ndim) for step in steps]
        return make(*(cell[None] + step for cell, step in zip(cells, steps)))

    if not cells[0].numel():
        return fresh
    ends = torch.stack([torch.stack(torch.aminmax(part)) for part in cells]).tolist()
    low, high = [int(end[0]) - 1 for end in ends], [int(end[1]) + 1 for end in ends]
    key = (name, int(seed))
    held = run.tables.pop(key, None)
    if held is None or any(a < b for a, b in zip(low, held[0])) or any(a > b for a, b in zip(high, held[1])):
        wide = [b - a + 1 for a, b in zip(low, high)]
        if wide[0] * wide[1] * wide[2] > _TABLE_CELLS or wide[0] * wide[1] * wide[2] > cells[0].numel() * 8:
            if held is not None:
                run.tables[key] = held
            return fresh
        # Room is left around, as what is asked for next is seldom far away.
        for axis in range(3):
            more = max(1, wide[axis] // 4)
            grown = wide[axis] + 2 * more
            if wide[0] * wide[1] * wide[2] // wide[axis] * grown <= _TABLE_CELLS:
                low[axis], high[axis], wide[axis] = low[axis] - more, high[axis] + more, grown
        axes = [torch.arange(a, b + 1, device=run.device) for a, b in zip(low, high)]
        whole = [part.reshape(-1) for part in torch.meshgrid(*axes, indexing="ij")]
        held = (low, high, torch.stack(make(*whole), -1))
    run.tables[key] = held
    while len(run.tables) > _TABLES:
        run.tables.pop(next(iter(run.tables)))
    low, high, table = held
    deep, tall = high[2] - low[2] + 1, high[1] - low[1] + 1
    start = ((cells[0] - low[0]) * tall + cells[1] - low[1]) * deep + cells[2] - low[2]

    def read(*steps):
        """The numbers from the table."""
        dx, dy, dz = (torch.tensor(step, device=run.device) for step in steps)
        return table[start[None] + ((dx * tall + dy) * deep + dz).view(-1, *[1] * start.ndim)].unbind(-1)

    return read


def _wrapped(cell, end):
    """A whole-numbered cell held inside a repeat, ``end`` being ``None`` or 0 for no repeat."""
    if end is None:
        return cell
    end = end.long() if torch.is_tensor(end) else torch.full_like(cell, int(end))
    return torch.where(end > 0, torch.remainder(cell, end.clamp_min(1)), cell)


def _ends(counts, turns, finer, flat, like):
    """Cells after which each axis repeats, time last or in the place of depth on the canvas, or ``None``."""
    if counts is None and not turns:
        return None
    none = torch.zeros_like(like)
    across, down, ahead = (none, none, none) if counts is None else (count * finer for count in counts)
    moment = none + turns * finer
    return (across, down, moment) if flat else (across, down, ahead, moment)


def _turns(pattern: str, speed: float, loop: float) -> int:
    """Whole cells of time a noise passes in one loop, 0 where it never comes back."""
    if not speed or loop <= 0:
        return 0
    # Cells go once round their middles in two.
    step = 2 if pattern in ("cells", "cell edges", "plates", "crystals", "spots") else 1
    return max(1, round(speed * loop / step)) * step


def _deep_noise(x, y, z, moment, seed, ends=None):
    """Smooth noise in space that changes with time."""
    parts, held = (x, y, z, moment), [part.floor() for part in (x, y, z, moment)]
    near = [part - low for part, low in zip(parts, held)]
    cells, fade = [low.long() for low in held], [t * t * t * (t * (t * 6 - 15) + 10) for t in near]
    total = torch.zeros_like(x)
    for corner in range(16):
        bits = [corner >> axis & 1 for axis in range(4)]
        turn = hashed(*(_wrapped(cell + bit, end) for cell, bit, end in zip(cells, bits, ends or (None,) * 4)), seed=seed) * 32
        zero, signs, dot = (turn / 8).floor(), turn % 8, 0.0
        for axis in range(4):
            # Each gradient leans along three of the four axes.
            order = (axis - zero - 1) % 4
            sign = 1 - 2 * ((signs / 2 ** order.clamp(max=2)).floor() % 2)
            dot = dot + torch.where(order < 3, sign, torch.zeros_like(sign)) * (near[axis] - bits[axis])
        for axis in range(4):
            dot = dot * (fade[axis] if bits[axis] else 1 - fade[axis])
        total = total + dot
    return total * 0.6


def _deep_cells(run, x, y, z, moment, seed, edges, ends=None):
    """Cells filling space, their middles circling with time."""
    ix, iy, iz = x.floor().long(), y.floor().long(), z.floor().long()
    first, second = torch.full_like(x, 9.0), torch.full_like(x, 9.0)
    def numbers(*cell):
        return hashed(*cell, seed=seed), 0.45 * hashed(*cell, seed=seed + 3).sqrt(), hashed(*cell, seed=seed + 5) - 0.5

    own = _looked_up(run, "cells", (ix, iy, iz), seed, numbers) if ends is None else \
        _repeating((ix, iy, iz), ends[:3], numbers)
    for layer in range(-1, 2):
        steps = [[step % 3 - 1 for step in range(9)], [step // 3 - 1 for step in range(9)], [layer] * 9]
        cx, cy, cz = (cell + torch.tensor(step, device=x.device).view(-1, *[1] * x.ndim)
                      for cell, step in zip((ix, iy, iz), steps))
        turn, reach, lift = own(*steps)
        turn = (turn + moment * 0.5) * math.tau
        away = ((cx + 0.5 + reach * turn.cos() - x) ** 2 + (cy + 0.5 + reach * turn.sin() - y) ** 2
                + (cz + 0.5 + 0.8 * lift - z) ** 2).sqrt()
        nearest = torch.cat((away, first[None], second[None])).topk(2, 0, largest=False).values
        first, second = nearest[0], nearest[1]
    return second - first if edges else first


def _leaning(*cell, seed):
    """The gradient of noise at whole-numbered cells."""
    turn = hashed(*cell, seed=seed) * 256
    angle, lift = turn.floor() * (math.tau / 256), turn.frac() * 2 - 1
    flat = (1 - lift * lift).clamp_min(0).sqrt()
    return angle.cos() * flat, angle.sin() * flat, lift


def _repeating(cells, ends, make):
    """As ``_looked_up`` answers, for cells that repeat."""
    def read(*steps):
        steps = [torch.tensor(step, device=cells[0].device).view(-1, *[1] * cells[0].ndim) for step in steps]
        return make(*(_wrapped(cell[None] + step, end) for cell, step, end in zip(cells, steps, ends)))

    return read


def _pieces(x, y, z, moment, seed, sort: str, ends=None):
    """Noise made of separate pieces, one to a cell: ``plates``, ``crystals`` or ``spots``. ``z`` may be ``None``."""
    axes = (x, y) if z is None else (x, y, z)
    low = [axis.floor().long() for axis in axes]
    ends = (ends or (None,) * 4)[:len(axes)]
    first, answer = torch.full_like(x, 9.0), torch.zeros_like(x)
    for corner in range(3 ** len(axes)):
        cell = [part + corner // 3 ** index % 3 - 1 for index, part in enumerate(low)]
        own = [_wrapped(part, end) for part, end in zip(cell, ends)]
        turn = (hashed(*own, seed=seed) + moment * 0.5) * math.tau
        reach = 0.45 * hashed(*own, seed=seed + 3).sqrt()
        middle = [reach * turn.cos(), reach * turn.sin()]
        if z is not None:
            middle.append(0.8 * (hashed(*own, seed=seed + 5) - 0.5))
        ways = [part + 0.5 + shift - axis for part, shift, axis in zip(cell, middle, axes)]
        if sort == "crystals":
            # A pyramid to a cell, each turned its own way.
            lean = hashed(*own, seed=seed + 7) * math.tau
            ways[:2] = ways[0] * lean.cos() - ways[1] * lean.sin(), ways[0] * lean.sin() + ways[1] * lean.cos()
            first = torch.minimum(first, torch.stack([part.abs() for part in ways]).amax(0))
            continue
        away = torch.stack([part * part for part in ways]).sum(0).sqrt()
        if sort == "spots":
            size = 0.12 + 0.38 * hashed(*own, seed=seed + 7)
            answer = torch.maximum(answer, ((size - away) / 0.06 + 0.5).clamp(0, 1))
            continue
        nearer = away < first
        first = torch.where(nearer, away, first)
        answer = torch.where(nearer, hashed(*own, seed=seed + 9), answer)
    return first if sort == "crystals" else answer


def _scratches(x, y, moment, seed, ends=None):
    """Fine marks at every angle, slightly bent."""
    ix, iy, best = x.floor().long(), y.floor().long(), torch.zeros_like(x)
    ends = ends or (None, None)
    for corner in range(25):
        cx, cy = ix + corner % 5 - 2, iy + corner // 5 - 2
        own = _wrapped(cx, ends[0]), _wrapped(cy, ends[1])
        turn = (hashed(*own, seed=seed) + 0.05 * torch.sin((moment + hashed(*own, seed=seed + 8)) * math.tau)) * math.pi
        dx, dy = x - cx - hashed(*own, seed=seed + 1), y - cy - hashed(*own, seed=seed + 2)
        along, off = dx * turn.cos() + dy * turn.sin(), dy * turn.cos() - dx * turn.sin()
        length = 0.4 + 1.2 * hashed(*own, seed=seed + 3)
        off = off + 0.10 * (hashed(*own, seed=seed + 4) - 0.5) * along * along
        body = (1 - off.abs() / 0.022).clamp(0, 1) * (1 - (along / length) ** 2).clamp(0, 1).sqrt()
        best = torch.maximum(best, body * (0.25 + 0.75 * hashed(*own, seed=seed + 6)))
    return best


def _gradient_noise(run, x, y, z, seed, ends=None):
    x0, y0, z0 = x.floor(), y.floor(), z.floor()
    fx, fy, fz = x - x0, y - y0, z - z0
    ix, iy, iz = x0.long(), y0.long(), z0.long()
    def numbers(*cell):
        return _leaning(*cell, seed=seed)

    own = _looked_up(run, "smooth", (ix, iy, iz), seed, numbers) if ends is None else \
        _repeating((ix, iy, iz), ends[:3], numbers)
    steps = [[corner >> axis & 1 for corner in range(8)] for axis in range(3)]
    lean_x, lean_y, lean_z = own(*steps)
    dx, dy, dz = (x.new_tensor(step).view(-1, *[1] * x.ndim) for step in steps)
    dot = lean_x * (fx - dx) + lean_y * (fy - dy) + lean_z * (fz - dz)
    # The eight corners are blended along x, then y, then z.
    for near in (fx, fy, fz):
        fade = near * near * near * (near * (near * 6 - 15) + 10)
        dot = torch.lerp(dot[0::2], dot[1::2], fade)
    return dot[0]


def _cell_noise(x, y, z, seed, edges, ends=None):
    ix, iy = x.floor().long(), y.floor().long()
    ends = ends or (None, None)
    first, second = torch.full_like(x, 9.0), torch.full_like(x, 9.0)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cx, cy = ix + dx, iy + dy
            held = _wrapped(cx, ends[0]), _wrapped(cy, ends[1])
            turn = (hashed(*held, seed=seed) + z * 0.5) * math.tau
            reach = 0.45 * hashed(*held, seed=seed + 3).sqrt()
            away = ((cx + 0.5 + reach * turn.cos() - x) ** 2 + (cy + 0.5 + reach * turn.sin() - y) ** 2).sqrt()
            second = torch.minimum(second, torch.maximum(first, away))
            first = torch.minimum(first, away)
    return second - first if edges else first


def held_seconds(run, hold: int) -> float:
    """Seconds into the clip, moving on once every ``hold`` frames."""
    return run.frame // max(1, int(hold)) * max(1, int(hold)) / run.fps


#: Noise patterns.
NOISES = ("smooth", "ridged", "cells", "cell edges", "random", "billow", "warped", "plates", "crystals", "spots",
          "scratches")

#: What each noise averages out to, taken where its grain is finer than what is being drawn.
_AVERAGE = {"smooth": 0.5, "ridged": 0.7, "cells": 0.45, "cell edges": 0.2, "random": 0.5,
            "billow": 0.3, "warped": 0.5, "plates": 0.5, "crystals": 0.35, "spots": 0.25, "scratches": 0.1}


def noise(pattern: str = "smooth", scale=4.0, detail: int = 4, roughness=0.5, speed: float = 0.0, seed: int = 0,
          where: Field | None = None, hold: int = 1, evolve: Field | None = None, tile: float = 0.0,
          loop: float = 0.0, stretch: float = 1.0) -> tuple[Field, Field]:
    """Seeded noise filling space without end.

    Args:
        pattern: One of :data:`NOISES`.
        scale: Features across one canvas height, a number or a field.
        detail: Layers added, each twice as fine.
        roughness: Strength of each layer against the one before it, a number or a field.
        speed: Changes a second.
        seed: The pattern drawn.
        where: Positions read instead of the canvas's own, or ``None``.
        hold: Frames each moment of it stays up.
        evolve: How far it has changed, added to what ``speed`` makes of the clock.
        tile: Canvases after which it repeats each way, 0 for never. Into the picture, canvas heights.
        loop: Seconds after which it is back where it began, 0 for never.
        stretch: Its grain's width against its height.

    Returns:
        ``(value, flow)``: 0 to 1, and a direction that swirls without gathering.
    """
    size, rough = as_field(scale), as_field(roughness)
    parents, lively = (where, size, rough, evolve), bool(speed) or evolve is not None
    turns = _turns(pattern, speed, loop)
    speed = turns / loop if turns else speed
    given = {"pattern": pattern, "size": size, "rough": rough, "detail": max(1, int(detail)), "speed": speed,
             "seed": int(seed), "where": where, "hold": hold, "evolve": evolve, "lively": lively,
             "tile": float(tile), "turns": turns, "stretch": max(1e-3, float(stretch))}
    thin = 1 / given["stretch"]

    def raw(place, x, y, z, big, offset=0):
        """The noise at positions, ``z`` being ``None`` on the canvas."""
        moment = torch.full_like(x, held_seconds(place.run, hold) * speed)
        if evolve is not None:
            moment = moment + evolve.at(place, VALUE)[..., 0]
        counts = None
        if tile > 0:
            # Whole cells fit each repeat, the grain stretched by a hair where they would not.
            wide = (place.run.aspect * tile, tile, tile)
            counts = [(big * each * part).round().clamp_min(1) for each, part in zip(wide, (thin, 1, 1))]
            x, y, z = (None if part is None else part * count / each for part, count, each in zip((x, y, z), counts, wide))
        else:
            x, y, z = x * big * thin, y * big, None if z is None else z * big
        soft = rough.at(place, VALUE)[..., 0]
        total, weight, strength = torch.zeros_like(x), torch.zeros_like(x), torch.ones_like(x)
        for layer in range(max(1, int(detail)) if pattern != "random" else 1):
            own, finer, sharp = int(seed) + offset + layer * 1013, 2.0 ** layer, None
            ends = _ends(counts, turns, finer, z is None, x)
            if place.spread is not None:
                sharp = (2 - place.spread * big * finer * 3).clamp(0, 1)
                if not bool((sharp > 0).any()):
                    total, weight = total + _AVERAGE[pattern] * strength, weight + strength
                    strength = strength * soft
                    continue
            if pattern in ("smooth", "ridged", "billow", "warped"):
                if pattern == "warped":
                    # The same noise, read where two others push it.
                    at = (x * finer, y * finer, (moment if z is None else z) * finer)
                    push = [_gradient_noise(place.run, *at, own + 400 + axis, ends) for axis in (0, 1)]
                    value = _gradient_noise(place.run, at[0] + push[0] * 3.2, at[1] + push[1] * 3.2, at[2], own, ends)
                elif z is None or not lively:
                    value = _gradient_noise(place.run, x * finer, y * finer, (moment if z is None else z) * finer, own, ends)
                else:
                    value = _deep_noise(x * finer, y * finer, z * finer, moment * finer, own, ends)
                bent = (value * 2).abs()
                value = {"ridged": 1 - bent, "billow": bent}.get(pattern, value * 0.9 + 0.5)
            elif pattern == "scratches":
                value = _scratches(x * finer, y * finer, moment * finer, own, ends)
            elif pattern in ("plates", "crystals", "spots"):
                value = _pieces(x * finer, y * finer, None if z is None else z * finer, moment * finer, own, pattern, ends)
            elif pattern == "random":
                cells = [part.floor().long() for part in ((x, y, moment) if z is None else (x, y, moment, z))]
                if ends is not None:
                    order = (ends[0], ends[1], ends[2]) if z is None else (ends[0], ends[1], ends[3], ends[2])
                    cells = [_wrapped(cell, end) for cell, end in zip(cells, order)]
                value = hashed(*cells, seed=own)
            elif z is None:
                value = _cell_noise(x * finer, y * finer, moment * finer, own, pattern == "cell edges", ends)
            else:
                value = _deep_cells(place.run, x * finer, y * finer, z * finer, moment * finer, own, pattern == "cell edges",
                                    ends)
            if sharp is not None:
                value = _AVERAGE[pattern] + (value - _AVERAGE[pattern]) * sharp
            total, weight, strength = total + value * strength, weight + strength, strength * soft
        # Scratches lie over one another, where all else is averaged.
        return (total if pattern == "scratches" else total / weight).clamp(0, 1)

    def spot(place):
        """``(x, y, z, scale)``, ``z`` being ``None`` where it is 0 everywhere."""
        big = size.at(place, VALUE)[..., 0].clamp_min(1e-3)
        if where is None:
            return place.xy[..., 0], place.xy[..., 1], place.z, big
        read = where.at(place, VECTOR)
        return read[..., 0], read[..., 1], read[..., 2] if bool(read[..., 2].any()) else None, big

    def flow(place):
        x, y, z, big = spot(place)
        step = 0.08 / big

        def climb(axis, offset):
            ends = []
            for side in (step, -step):
                parts = [x, y, z]
                parts[axis] = parts[axis] + side
                ends.append(raw(place, *parts, big, offset))
            return (ends[0] - ends[1]) / (2 * step * big)

        if z is None:
            return way(climb(1, 77), -climb(0, 77))
        return way(climb(1, 77) - climb(2, 277), climb(2, 177) - climb(0, 77), climb(0, 277) - climb(1, 177))

    return (Field(VALUE, lambda place: raw(place, *spot(place))[..., None], parents, timed=bool(speed), op=("noise", {**given, "flow": False})),
            Field(VECTOR, flow, parents, timed=bool(speed), op=("noise", {**given, "flow": True})))


def _fitted(name: str, big, aspect: float, tile: float):
    """A pattern's scale each way, and the cells each way after which it repeats, or ``None``."""
    if tile <= 0:
        return big[..., None].expand(*big.shape, 3), None
    # Cells to one unit of the pattern, and how many go before two edges look alike.
    size = {"bricks": (0.5, 1.0, 1.0), "hexagons": (1.0, 1 / math.sqrt(3), 1.0),
            "triangles": (1.0, 2 / math.sqrt(3), 1.0)}.get(name, (1.0, 1.0, 1.0))
    step = {"bricks": (1, 2, 1), "checker": (2, 2, 2), "herringbone": (4, 4, 1), "weave": (2, 2, 1),
            "triangles": (1, 2, 1)}.get(name, (1, 1, 1))
    grown, ends = [], []
    for wide, unit, each in zip((aspect * tile, tile, tile), size, step):
        count = (big * wide * unit / each).round().clamp_min(1) * each
        grown.append(count / (wide * unit))
        ends.append(count * (2 if (name, len(ends)) in (("hexagons", 0), ("hexagons", 1), ("scales", 1)) else 1))
    return torch.stack(grown, -1), torch.stack(ends, -1)


#: Endless patterns.
PATTERNS = ("stripes", "waves", "rings", "checker", "grid", "dots", "bricks", "hexagons", "herringbone", "weave",
            "scales", "triangles")


def pattern(name: str = "stripes", scale=8.0, width=0.5, softness=0.0, where: Field | None = None,
            tile: float = 0.0) -> dict[str, Field]:
    """A pattern filling space without end.

    Args:
        name: One of :data:`PATTERNS`.
        scale: Repeats across one canvas height, a number or a field.
        width: Share of each repeat that is filled, a number or a field.
        softness: Share of a repeat its edges fade over, a number or a field.
        where: Positions read instead of the canvas's own, or ``None``.
        tile: Canvases after which it repeats each way, 0 to leave its scale as it is.

    Returns:
        ``value`` (1 where filled), ``random`` (each piece's own number), ``inside`` (the way from the middle of the
        piece, -0.5 to 0.5) and ``edge`` (0 at its border, 1 at its middle) fields.
    """
    size, wide, soft = as_field(scale), as_field(width), as_field(softness)
    token = object()

    def found(place):
        """``(distance from each piece's middle, cells, inside)``, the distance 0 to 0.5."""
        if token in place.memo:
            return place.memo[token]
        big = size.at(place, VALUE)[..., 0].clamp_min(1e-3)
        if where is None:
            spot = way(place.xy[..., 0] - place.run.aspect / 2, place.xy[..., 1] - 0.5, place.deep())
        else:
            spot = where.at(place, VECTOR)
        grown, ends = _fitted(name, big, place.run.aspect, tile)
        x, y, z = (spot * grown).unbind(-1)
        flat = torch.zeros_like(x)
        if name in ("stripes", "waves"):
            cells = (x.round(), flat, flat)
            inside = way(x - cells[0], flat)
            away = inside[..., 0].abs()
        elif name == "rings":
            far = (x * x + y * y + z * z).sqrt()
            cells = (far.round(), flat, flat)
            inside = way(far - cells[0], flat)
            away = inside[..., 0].abs()
        elif name == "hexagons":
            tall = math.sqrt(3)
            options = []
            for shift in (0.0, 0.5):
                cx, cy = (x - shift).round() + shift, (y / tall - shift).round() + shift
                options.append((cx, cy * tall, x - cx, y - cy * tall))
            first, second = options
            closer = first[2] ** 2 + first[3] ** 2 < second[2] ** 2 + second[3] ** 2
            cx, cy, dx, dy = (torch.where(closer, one, other) for one, other in zip(first, second))
            cells = ((cx * 2).round(), (cy * 2 / tall).round(), z.round())
            inside = way(dx, dy, z - cells[2])
            away = torch.maximum(dx.abs(), dx.abs() * 0.5 + dy.abs() * tall / 2)
        elif name == "herringbone":
            ix, iy = x.floor(), y.floor()
            u, v, part = x - ix, y - iy, torch.remainder(ix - iy, 4)
            lying = part < 2
            late = torch.where(lying, part == 1, part == 2).to(x.dtype)
            along, over = (torch.where(lying, u, v) + late) / 2 - 0.5, torch.where(lying, v, u) - 0.5
            cells = (ix - late * lying, iy - late * ~lying, lying.to(x.dtype))
            inside = way(along, over)
            away = torch.maximum(0.5 - (0.5 - along.abs()) * 2, over.abs())
        elif name == "weave":
            ix, iy = x.floor(), y.floor()
            over = torch.remainder(ix + iy, 2) > 0.5
            u, v = x - ix - 0.5, y - iy - 0.5
            along, off = torch.where(over, u, v), torch.where(over, v, u)
            cells = (torch.where(over, flat, ix), torch.where(over, iy, flat), over.to(x.dtype) + 1)
            inside, away = way(along, off), off.abs()
        elif name == "scales":
            row = (y * 2).floor()
            away, cells, inside = torch.full_like(x, 0.5), (flat, flat, flat), way(flat, flat)
            for step in (1, 0, -1):
                # Rows higher up lie over the ones below.
                each = row + step
                shift = 0.5 * torch.remainder(each, 2)
                column = (x - shift).round()
                dx, dy = x - column - shift, y - each * 0.5
                far = (dx * dx + dy * dy).sqrt()
                here = far < 0.5
                away = torch.where(here, far, away)
                cells = tuple(torch.where(here, one, other) for one, other in zip((column, each, flat), cells))
                inside = torch.where(here[..., None], way(dx, dy), inside)
        elif name == "triangles":
            skew, tall = x - y / math.sqrt(3), y * 2 / math.sqrt(3)
            ix, iy = skew.floor(), tall.floor()
            u, v = skew - ix, tall - iy
            upper = u + v > 1
            parts = torch.stack((torch.where(upper, 1 - u, u), torch.where(upper, 1 - v, v), (u + v - 1).abs()))
            middle = (1 + upper.to(x.dtype)) / 3
            cells = (ix + (iy / 2).floor(), iy, upper.to(x.dtype))
            away = 0.5 - parts.amin(0) * 1.5
            inside = way(u - middle + (v - middle) * 0.5, (v - middle) * math.sqrt(3) / 2)
        else:
            if name == "bricks":
                x, y = x * 0.5, y
                x = x + 0.5 * (y.round() % 2)
            cells = (x.round(), y.round(), z.round())
            inside = way(x - cells[0], y - cells[1], z - cells[2])
            if name == "dots":
                away = inside.norm(dim=-1)
            else:
                away = inside.abs()
                # Bricks are twice as long as they are tall, and their joints as wide each way.
                away = torch.stack((0.5 - (0.5 - away[..., 0]) * 2, away[..., 1], away[..., 2]), -1) \
                    if name == "bricks" else away
                away = away.amax(-1)
        if ends is not None:
            cells = tuple(torch.where(end > 0, torch.remainder(cell, end.clamp_min(1)), cell)
                          for cell, end in zip(cells, ends.unbind(-1)))
        place.memo[token] = (away, cells, inside, big)
        return place.memo[token]

    def value(place):
        away, cells, _, big = found(place)
        fine = (place.pixel if place.spread is None else place.spread) * big
        if name == "checker":
            filled = torch.remainder(cells[0] + cells[1] + cells[2], 2)
            # Edges take one pixel, and squares smaller than one turn grey.
            edge = ((0.5 - away) / torch.as_tensor(fine, device=away.device).clamp_min(1e-6)).clamp(0, 0.5) + 0.5
            return (0.5 + (filled - 0.5) * (2 * edge - 1))[..., None]
        if name == "waves":
            return (0.5 + 0.5 * torch.cos(away * math.tau))[..., None]
        if name == "weave":
            along = found(place)[2][..., 0]
            thread = (away * 2 / wide.at(place, VALUE)[..., 0].clamp_min(0.05)).clamp(0, 1)
            return ((1 - thread * thread).sqrt() * (0.62 + 0.38 * torch.cos(along * math.tau)))[..., None]
        reach = wide.at(place, VALUE)[..., 0] * 0.5
        blend = torch.maximum(soft.at(place, VALUE)[..., 0] * 0.5, torch.as_tensor(fine, device=away.device) * 0.5)
        blend = blend.clamp_min(1e-6)
        inner = ((reach - away) / blend * 0.5 + 0.5).clamp(0, 1)
        if name == "grid":
            inner = ((away - 0.5 + reach) / blend * 0.5 + 0.5).clamp(0, 1)
        return (inner * inner * (3 - 2 * inner))[..., None]

    def number(place):
        return hashed(*(cell.long() for cell in found(place)[1]), seed=17)[..., None]

    parents = (size, wide, soft, where)
    given = {"name": name, "size": size, "wide": wide, "soft": soft, "where": where, "tile": float(tile)}
    return {"value": Field(VALUE, value, parents, op=("pattern", {**given, "which": "value"})), "random": Field(VALUE, number, parents, op=("pattern", {**given, "which": "random"})),
            "inside": Field(VECTOR, lambda place: found(place)[2], parents, op=("pattern", {**given, "which": "inside"})),
            "edge": Field(VALUE, lambda place: (1 - 2 * found(place)[0]).clamp(0, 1)[..., None], parents, op=("pattern", {**given, "which": "edge"}))}


def position(center_x=0.5, center_y=0.5, turn=0.0, center_z=0.0) -> dict[str, Field]:
    """Where each position is, measured from a centre in canvas heights.

    Args:
        center_x: Centre across the canvas, 0 to 1, a number or a field.
        center_y: Centre down the canvas, 0 to 1, a number or a field.
        turn: Degrees the axes are turned, a number or a field.
        center_z: Centre into the picture, in canvas heights, a number or a field.

    Returns:
        ``x``, ``y``, ``distance`` (across and down), ``angle`` (0 to 1 round), ``position``, ``z`` and ``reach``
        (the distance through space) fields.
    """
    given = tuple(as_field(each) for each in (center_x, center_y, turn, center_z))

    def local(place):
        across, down, angle, ahead = (each.at(place, VALUE)[..., 0] for each in given)
        angle = angle * (math.pi / 180)
        cos, sin = angle.cos(), angle.sin()
        x, y = place.xy[..., 0] - across * place.run.aspect, place.xy[..., 1] - down
        return way(x * cos + y * sin, y * cos - x * sin, place.deep() - ahead)

    def angle(place):
        spot = local(place)
        return (torch.atan2(spot[..., 1:2], spot[..., :1]) / math.tau) % 1.0

    return {
        "x": Field(VALUE, lambda place: local(place)[..., :1], given, op=("position", {"given": given, "which": "x"})),
        "y": Field(VALUE, lambda place: local(place)[..., 1:2], given, op=("position", {"given": given, "which": "y"})),
        "distance": Field(VALUE, lambda place: local(place)[..., :2].norm(dim=-1, keepdim=True), given, op=("position", {"given": given, "which": "distance"})),
        "angle": Field(VALUE, angle, given, op=("position", {"given": given, "which": "angle"})),
        "position": Field(VECTOR, local, given, op=("position", {"given": given, "which": "position"})),
        "z": Field(VALUE, lambda place: local(place)[..., 2:], given, op=("position", {"given": given, "which": "z"})),
        "reach": Field(VALUE, lambda place: local(place).norm(dim=-1, keepdim=True), given, op=("position", {"given": given, "which": "reach"})),
    }


def clock(cycles: float = 1.0) -> dict[str, Field]:
    """Time as fields.

    Args:
        cycles: Times ``wave`` rises and falls over the clip.

    Returns:
        ``seconds``, ``progress`` (0 to 1 over the clip), ``frame``, ``wave`` (0 to 1 and back, meeting itself
        where the clip repeats) and ``loop`` (0 to just short of 1, the first frame following the last).
    """
    def of(which, read):
        return Field(VALUE, lambda place: place.xy.new_full((*place.xy.shape[:-1], 1), read(place.run)), timed=True, plain=True,
                     op=("clock", {"which": which, "cycles": cycles}))

    return {
        "seconds": of("seconds", lambda run: run.seconds),
        "progress": of("progress", lambda run: run.frame / max(1, run.frames - 1)),
        "frame": of("frame", lambda run: float(run.frame)),
        "loop": of("loop", lambda run: run.frame % run.frames / run.frames),
        "wave": of("wave", lambda run: 0.5 - 0.5 * math.cos(math.tau * cycles * run.frame / run.frames)),
    }


def parse_cues(text: str) -> list[tuple[float, float]]:
    """Stretches of time written as ``0-1.2, 8.5-16.4``.

    Args:
        text: Starts and ends in seconds, or as ``1:02.5``, separated by commas or lines.

    Returns:
        ``(start, end)`` pairs, in order.

    Raises:
        ValueError: A stretch cannot be read, or none is written.
    """
    def seconds(word):
        total = 0.0
        for part in word.strip().split(":"):
            total = total * 60 + float(part)
        return total

    found = []
    for entry in str(text).replace("\n", ",").split(","):
        if not entry.strip():
            continue
        try:
            start, end = (seconds(word) for word in entry.split("-"))
        except ValueError:
            raise ValueError(f"`{entry.strip()[:40]}` is not a stretch of time. Write a start and an end in seconds, "
                             f"as `8.5-16.4`") from None
        found.append((min(start, end), max(start, end)))
    if not found:
        raise ValueError("No stretch of time is written. Write at least one, as `8.5-16.4`")
    return sorted(found)


def cue(cues: list[tuple[float, float]], fade: float = 0.0) -> dict[str, Field]:
    """Chosen stretches of a clip.

    Args:
        cues: What :func:`parse_cues` answers.
        fade: Seconds taken to come in and to go, inside each stretch.

    Returns:
        ``level`` (1 inside, 0 outside), ``progress`` (0 to 1 through a stretch), ``since`` (seconds
        since it began) and ``number`` (1 in the first, 0 outside) fields.
    """
    def read(which):
        def body(place):
            now, answer = place.run.seconds, 0.0
            for index, (start, end) in enumerate(cues):
                # Half a frame of room, so a stretch meets the next without a gap or an overlap.
                if start - 0.5 / place.run.fps <= now < end - 0.5 / place.run.fps:
                    into, left = max(0.0, now - start), end - now
                    edge = max(1e-6, float(fade))
                    answer = {"level": min(1.0, (into + 1 / place.run.fps) / edge, left / edge) if fade else 1.0,
                              "progress": into / max(1e-6, end - start), "since": into,
                              "number": index + 1.0}[which]
                    break
            return place.xy.new_full((*place.xy.shape[:-1], 1), answer)
        return Field(VALUE, body, timed=True, plain=True, op=("cue", {"cues": cues, "fade": fade, "which": which}))

    return {name: read(name) for name in ("level", "progress", "since", "number")}


def _power(a, b):
    """A power. Below 0 only whole ones have an answer, and the rest are 0."""
    a, b = torch.broadcast_tensors(a, b)
    size = torch.where(a == 0, (b == 0).to(a.dtype), a.abs().clamp_min(1e-30) ** b)
    under = torch.where(b == b.round(), torch.where(torch.remainder(b, 2) == 1, -size, size), torch.zeros_like(size))
    return torch.where(a < 0, under, size)


def _nonzero(values):
    return torch.where(values.abs() < 1e-8, torch.full_like(values, 1e-8), values)


#: Operations on two fields, by name.
MATHS = {
    "add": lambda a, b: a + b,
    "subtract": lambda a, b: a - b,
    "multiply": lambda a, b: a * b,
    "divide": lambda a, b: a / _nonzero(b),
    "power": lambda a, b: _power(a, b),
    "minimum": torch.minimum,
    "maximum": torch.maximum,
    "difference": lambda a, b: (a - b).abs(),
    "greater than": lambda a, b: (a > b).to(a.dtype),
    "remainder": lambda a, b: torch.remainder(a, _nonzero(b)),
    "sine wave": lambda a, b: torch.sin(a * b * math.tau),
    "round to steps": lambda a, b: (a * _nonzero(b)).round() / _nonzero(b),
    "turn": None,
    "dot": None,
}


def _wider(*kinds: str) -> str:
    return max(kinds, key=(VALUE, VECTOR, COLOR).index)


def math_field(operation: str, a: Field, b: Field) -> Field:
    """Arithmetic on two fields.

    Args:
        operation: A name in :data:`MATHS`.
        a: The first field.
        b: The second field.

    Returns:
        A field of the wider kind of the two. ``dot`` answers a value, ``turn`` a direction. A
        colour multiplied, divided or rounded by a value, or with one added to it, stays a colour. It otherwise meets it as
        brightness.
    """
    if operation == "turn":
        def turned(place):
            direction, angle = a.at(place, VECTOR), b.at(place, VALUE)[..., 0] * math.tau
            cos, sin = angle.cos(), angle.sin()
            return way(direction[..., 0] * cos - direction[..., 1] * sin,
                       direction[..., 0] * sin + direction[..., 1] * cos, direction[..., 2])
        return Field(VECTOR, turned, (a, b), plain=True, op=("math", {"operation": operation, "a": a, "b": b}))
    if operation == "dot":
        return Field(VALUE, lambda place: (a.at(place, VECTOR) * b.at(place, VECTOR)).sum(-1, keepdim=True), (a, b), plain=True, op=("math", {"operation": operation, "a": a, "b": b}))
    if operation == "round to steps" and a.kind == COLOR and b.kind == VALUE:
        def flat(place):
            held, steps = a.at(place), _nonzero(b.at(place))
            cover = held[..., 3:]
            codes = encode(held[..., :3] / cover.clamp_min(1e-6))
            return torch.cat((decode((codes * steps).round() / steps) * cover, cover), -1)
        return Field(COLOR, flat, (a, b), plain=True, op=("math", {"operation": operation, "a": a, "b": b}))
    if operation == "add" and {a.kind, b.kind} == {COLOR, VALUE}:
        color, light = (a, b) if a.kind == COLOR else (b, a)

        def lighter(place):
            held, more = color.at(place), light.at(place)
            low = held[..., 3:].clamp(0, 1)
            return torch.cat((decode(encode(held[..., :3]) + more), low + (1 - low) * more.clamp(0, 1)), -1)
        return Field(COLOR, lighter, (a, b), plain=True, op=("lighter", {"color": color, "light": light}))
    apply, kind = MATHS[operation], _wider(a.kind, b.kind)
    if {a.kind, b.kind} == {COLOR, VALUE} and operation not in ("multiply", "divide"):
        kind = VALUE

    def read(field, place):
        # A plain number acts on each part of a colour or a direction as it is.
        if field.kind == VALUE and kind != VALUE:
            held = field.at(place)
            return held.expand(*held.shape[:-1], 4 if kind == COLOR else 3)
        return field.at(place, kind)

    def body(place):
        made = apply(read(a, place), read(b, place))
        # However bright a colour is made, it covers at most what is there.
        return torch.cat((made[..., :3], made[..., 3:].clamp(0, 1)), -1) if kind == COLOR else made

    return Field(kind, body, (a, b), plain=True, op=("math", {"operation": operation, "a": a, "b": b}))


def join(x: Field, y: Field, z: Field | None = None) -> Field:
    """Two or three values as one direction."""
    z = constant(0.0) if z is None else z
    return Field(VECTOR, lambda place: torch.cat([part.at(place, VALUE) for part in (x, y, z)], -1), (x, y, z), plain=True, op=("join", {"parts": (x, y, z)}))


def join_color(red: Field, green: Field, blue: Field, alpha: Field) -> Field:
    """Red, green and blue picture codes and a coverage, as one colour."""
    def body(place):
        codes = torch.cat([channel.at(place, VALUE) for channel in (red, green, blue)], -1)
        cover = alpha.at(place, VALUE).clamp(0, 1)
        return torch.cat((decode(codes.clamp_min(0)) * cover, cover), -1)

    return Field(COLOR, body, (red, green, blue, alpha), plain=True, op=("join_color", {"parts": (red, green, blue, alpha)}))


#: Ways a range is travelled.
PATHS = ("straight", "smooth", "ease in", "ease out", "step")


def remap(field: Field, in_low: Field, in_high: Field, out_low: Field, out_high: Field, path: str = "straight",
          hold: bool = True) -> Field:
    """A value moved from one range to another.

    Args:
        field: The value.
        in_low: Read as ``out_low``.
        in_high: Read as ``out_high``.
        out_low: The answer at ``in_low``.
        out_high: The answer at ``in_high``.
        path: One of :data:`PATHS`.
        hold: Keep a straight path inside the output range.
    """
    def body(place):
        low = in_low.at(place, VALUE)
        t = (field.at(place, VALUE) - low) / _nonzero(in_high.at(place, VALUE) - low)
        if hold or path != "straight":
            t = t.clamp(0, 1)
        if path == "smooth":
            t = t * t * (3 - 2 * t)
        elif path == "ease in":
            t = t * t * t
        elif path == "ease out":
            t = 1 - (1 - t) ** 3
        elif path == "step":
            t = (t >= 0.5).to(t.dtype)
        start = out_low.at(place, VALUE)
        return start + (out_high.at(place, VALUE) - start) * t

    return Field(VALUE, body, (field, in_low, in_high, out_low, out_high), plain=True, op=("remap", {"parts": (field, in_low, in_high, out_low, out_high), "path": path, "hold": hold}))


def warp(field: Field, by: Field, amount: Field) -> Field:
    """Any field read from moved positions.

    Args:
        field: What is bent.
        by: The direction each position is read from.
        amount: Canvas heights moved for a direction of length 1.
    """
    def body(place):
        return field.at(place.shifted(by.at(place, VECTOR) * amount.at(place, VALUE)))

    return Field(field.kind, body, (field, by, amount), op=("warp", {"field": field, "by": by, "amount": amount}))


def transform(field: Field, move: Field, turn: Field, tilt: Field, pan: Field, scale: Field,
              center_x: Field, center_y: Field) -> Field:
    """Any field moved, turned and scaled in space.

    Args:
        field: What is moved.
        move: Canvas heights moved right, down and into the picture.
        turn: Degrees turned clockwise as seen.
        tilt: Degrees its top leans away.
        pan: Degrees its right side turns away.
        scale: Its size against what it was.
        center_x: Centre it turns and grows about across the canvas, 0 to 1.
        center_y: Centre it turns and grows about down the canvas, 0 to 1.
    """
    def body(place):
        x, y = place.xy[..., 0], place.xy[..., 1]
        middle_x, middle_y = center_x.at(place, VALUE)[..., 0] * place.run.aspect, center_y.at(place, VALUE)[..., 0]
        by, size = move.at(place, VECTOR), scale.at(place, VALUE)[..., 0]
        size = torch.where(size.abs() < 1e-4, torch.full_like(size, 1e-4), size)
        x, y, z = x - middle_x - by[..., 0], y - middle_y - by[..., 1], place.deep() - by[..., 2]
        angles = [each.at(place, VALUE)[..., 0] * (math.pi / 180) for each in (turn, tilt, pan)]
        cos, sin = zip(*((each.cos(), each.sin()) for each in angles))
        x, y = x * cos[0] + y * sin[0], y * cos[0] - x * sin[0]
        y, z = y * cos[1] - z * sin[1], z * cos[1] + y * sin[1]
        x, z = x * cos[2] + z * sin[2], z * cos[2] - x * sin[2]
        x, y, z = x / size + middle_x, y / size + middle_y, z / size
        flat = place.z is None and not bool(z.any())
        there = Place(place.run, torch.stack((x, y), -1), place.pixel, place.attrs, place.span, None if flat else z,
                      None if place.spread is None else place.spread / size.abs(), place.rooms)
        return field.at(there)

    return Field(field.kind, body, (field, move, turn, tilt, pan, scale, center_x, center_y), op=("transform", {"field": field, "move": move, "parts": (turn, tilt, pan, scale, center_x, center_y)}))


def repeat(field: Field, gaps: tuple[Field, Field, Field], mirror: bool = False,
           copies: int = 0) -> tuple[Field, Field]:
    """Any field repeated through space, about the middle of the canvas.

    Args:
        field: What is repeated.
        gaps: Canvas heights from one copy to the next across, down and into the picture, 0 for one copy.
        mirror: Turn every other copy round, for edges that meet.
        copies: Copies to each side of the first, 0 without end.

    Returns:
        ``(field, random)``: the copies, each seen with its own ``random`` and ``id``, and that ``random``.
    """
    def cells(place):
        spot = way(place.xy[..., 0] - place.run.aspect / 2, place.xy[..., 1] - 0.5, place.deep())
        apart = torch.cat([gap.at(place, VALUE) for gap in gaps], -1)
        used = apart > 1e-4
        number = torch.where(used, spot / apart.clamp_min(1e-4), torch.zeros_like(spot)).round()
        if copies > 0:
            number = number.clamp(-copies, copies)
        return spot, apart, used, number

    def own(number):
        return hashed(*(part.long() for part in number.unbind(-1)), seed=29)[..., None]

    def body(place):
        spot, apart, used, number = cells(place)
        apart = torch.where(used, apart, torch.zeros_like(apart))

        def one(number, spot, some=None):
            """The copy with a number, at every position or some of them."""
            local = spot - number * (apart if some is None else apart[some])
            if mirror:
                local = local * (1 - 2 * (number % 2))
            pick = (lambda held: held) if some is None else \
                (lambda held: held[some] if held is not None and len(held) == len(used) else held)
            z = local[..., 2]
            given = {**{name: pick(held) for name, held in place.attrs.items()}, "random": own(number),
                     "id": (number * number.new_tensor((1, 101, 10007))).sum(-1, keepdim=True)}
            flat = place.z is None and not bool(z.any())
            xy = torch.stack((local[..., 0] + place.run.aspect / 2, local[..., 1] + 0.5), -1)
            return field.at(Place(place.run, xy, place.pixel, given, place.span, None if flat else z,
                                  pick(place.spread), place.rooms))

        if place.rooms is None or field.kind != VALUE or spot.ndim != 2:
            return one(number, spot)
        # The distance to a solid is the distance to the nearest copy, which may stand in the next cell.
        near = one(number, spot).expand(len(spot), 1).clone()
        local = spot - number * apart
        side = torch.where(local >= 0, 1.0, -1.0)
        left = torch.where(used, apart * 0.5 - local.abs(), torch.full_like(local, 1e6))
        far = torch.where(used, apart, torch.full_like(apart, 1e6)).amin(-1)
        for step in range(1, 8):
            bits = near.new_tensor([step >> axis & 1 for axis in range(3)])
            gone = (left.clamp_min(0) * bits).norm(dim=-1)
            next_ = number + side * bits
            if copies > 0:
                next_ = next_.clamp(-copies, copies)
            some = torch.nonzero(gone < near[:, 0].clamp(max=1e5))[:, 0]
            if len(some):
                near[some] = torch.minimum(near[some], one(next_[some], spot[some], some))
        place.rooms.append(far * 0.5)
        return near

    return Field(field.kind, body, (field, *gaps), op=("repeat", {"field": field, "gaps": gaps, "mirror": mirror, "copies": copies, "which": "field"})), Field(VALUE, lambda place: own(cells(place)[3]), gaps, op=("repeat", {"field": field, "gaps": gaps, "mirror": mirror, "copies": copies, "which": "random"}))


def blurred(raster, radius: float):
    """``(height, width, channels)`` blurred by a Gaussian of ``radius`` pixels."""
    planes = raster.permute(2, 0, 1)[None]
    whole = radius
    while radius > 8 and min(planes.shape[-2:]) > 16:
        planes, radius = F.avg_pool2d(planes, 2, ceil_mode=True), radius / 2
    if radius > 0.05:
        reach = min(max(1, math.ceil(radius * 3)), min(planes.shape[-2:]) - 1)
        steps = torch.arange(-reach, reach + 1, device=raster.device, dtype=raster.dtype)
        kernel = torch.exp(-0.5 * (steps / radius) ** 2)
        count = planes.shape[1]
        kernel = (kernel / kernel.sum()).view(1, 1, 1, -1).expand(count, 1, 1, -1)
        planes = F.conv2d(F.pad(planes, (reach, reach, 0, 0), mode="replicate"), kernel, groups=count)
        planes = F.conv2d(F.pad(planes, (0, 0, reach, reach), mode="replicate"), kernel.transpose(2, 3), groups=count)
    if radius != whole:
        planes = F.interpolate(planes, size=raster.shape[:2], mode="bilinear", align_corners=False)
    return planes[0].permute(1, 2, 0)


def blur(field: Field, radius: Field) -> Field:
    """A field softened, by a radius that may vary.

    Args:
        field: What is softened.
        radius: Softness in canvas heights.
    """
    def make(run, rows):
        whole = run.drawn(field, rows)
        wide = run.drawn(radius, rows, VALUE).clamp_min(0) * whole.shape[0]
        most, least = float(wide.max()), float(wide.min())
        if most - least < 0.05:
            return blurred(whole, most)
        # Blends between neighbouring strengths, each half as strong as the next.
        strengths = [0.0] + [most / 2 ** power for power in range(5, -1, -1)]
        layers = [whole] + [blurred(whole, strength) for strength in strengths[1:]]
        out = whole
        for low, high, near, far in zip(strengths, strengths[1:], layers, layers[1:]):
            share = ((wide - low) / max(1e-6, high - low)).clamp(0, 1)
            out = torch.where(wide >= low, near + (far - near) * share, out)
        return out

    def body(place):
        rows = rows_for(place)
        return sample(place.run.once(result, rows, lambda: make(place.run, rows)), place.xy, place.run.aspect)

    result = Field(field.kind, body, (field, radius), op=("blur", {"field": field, "radius": radius, "draw": lambda run: run.once(result, run.height, lambda: make(run, run.height))}))
    return result


#: Ways a streak runs.
STREAKS = ("along", "zoom", "spin")


def streak(field: Field, how: str, amount: Field, center_x: Field, center_y: Field, fade: float = 0.0,
           looks: int = 48) -> Field:
    """A look drawn out in lines: along a direction, out from a centre, or round it.

    Args:
        field: What is drawn out.
        how: One of :data:`STREAKS`.
        amount: How far: a direction in canvas heights for ``along``, a share of the way to the centre for ``zoom``, and
            degrees for ``spin``.
        center_x: The centre across the canvas, 0 to 1.
        center_y: The centre down the canvas, 0 to 1.
        fade: 0 to spread evenly both ways, more to trail off one way as light does.
        looks: Places read along each line.
    """
    def body(place):
        run, count = place.run, max(2, int(looks))
        raster = run.drawn(field, rows_for(place))
        middle = torch.stack((center_x.at(place, VALUE)[..., 0] * run.aspect, center_y.at(place, VALUE)[..., 0]), -1)
        by, total, weight = amount.at(place, VECTOR if how == "along" else VALUE), 0.0, 0.0
        for index in range(count):
            step = (index + 0.5) / count
            share = 1.0 if fade <= 0 else (1 - step) ** (2 * fade)
            step = step if fade > 0 else step - 0.5
            off = place.xy - middle
            if how == "along":
                xy = place.xy + by[..., :2] * step
            elif how == "zoom":
                xy = place.xy - off * by * step
            else:
                turn = by[..., 0] * step * (math.pi / 180)
                cos, sin = turn.cos(), turn.sin()
                xy = middle + torch.stack((off[..., 0] * cos - off[..., 1] * sin, off[..., 0] * sin + off[..., 1] * cos), -1)
            total, weight = total + sample(raster, xy, run.aspect) * share, weight + share
        return total / weight

    return Field(field.kind, body, (field, amount, center_x, center_y), op=("streak", {
        "field": field, "how": how, "amount": amount, "centre": (center_x, center_y), "fade": float(fade),
        "looks": max(2, int(looks))}))


#: What a matte's place on the canvas is given as.
MEASURES = ("center_x", "center_y", "left", "right", "top", "bottom", "width", "height", "share")


def measured(field: Field, level: float = 0.5) -> dict[str, Field]:
    """Where a matte stands on the canvas, the same at every position.

    Args:
        field: The matte.
        level: What counts as part of it.

    Returns:
        :data:`MEASURES`: places from 0 to 1 over the canvas, sizes in canvas heights, and the share of the canvas
        filled. An empty matte stands in the middle.
    """
    def read(run):
        def make():
            held = run.drawn(field, 180, VALUE)[..., 0] > level
            tall, wide = held.shape
            rows, columns = held.any(1).nonzero()[:, 0], held.any(0).nonzero()[:, 0]
            if not len(rows):
                return dict.fromkeys(MEASURES[:6], 0.5) | dict.fromkeys(MEASURES[6:], 0.0)
            left, right = float(columns[0]) / wide, float(columns[-1] + 1) / wide
            top, bottom = float(rows[0]) / tall, float(rows[-1] + 1) / tall
            weight = held.float()
            count = float(weight.sum())
            steps = [torch.arange(size, device=held.device) + 0.5 for size in (wide, tall)]
            across, down = (float((weight.sum(axis) * step).sum()) / count / len(step) for axis, step in enumerate(steps))
            return {"left": left, "right": right, "top": top, "bottom": bottom, "center_x": across, "center_y": down,
                    "width": (right - left) * run.aspect, "height": bottom - top, "share": count / (tall * wide)}

        return run.once(holder, "measured", make)

    def one(name):
        made = Field(VALUE, lambda place: place.xy.new_full((*place.xy.shape[:-1], 1), read(place.run)[name]), (field,))
        made.even = not made.slots
        return made

    holder = Field(VALUE, None, (field,))
    return {name: one(name) for name in MEASURES}


def relief(height: Field, depth: Field, reach: float = 0.03) -> dict[str, Field]:
    """What a height map says of a surface.

    Args:
        height: The height, 0 to 1.
        depth: Canvas heights a height of 1 stands out.
        reach: Canvas heights around each place that shade it.

    Returns:
        ``normal`` (a direction: right, down and towards the viewer), ``occlusion`` (1 in the open, 0 shut in) and
        ``curvature`` (0.5 where flat, more on edges, less in hollows).
    """
    step, rings, ways = 0.0012, 3, 10
    token = object()

    def facing(place):
        up, parts = depth.at(place, VALUE)[..., 0], []
        for axis in range(2):
            by = place.xy.new_tensor([step if each == axis else 0.0 for each in range(3)]).expand(*place.xy.shape[:-1], 3)
            rise = height.at(place.shifted(by), VALUE) - height.at(place.shifted(-by), VALUE)
            parts.append(rise[..., 0] * up / (2 * step))
        return F.normalize(torch.stack((-parts[0], -parts[1], torch.ones_like(up)), -1), dim=-1)

    def around(place):
        if token not in place.memo:
            up, here = depth.at(place, VALUE)[..., 0], height.at(place, VALUE)[..., 0]
            shut, mean = torch.zeros_like(here), torch.zeros_like(here)
            for index in range(rings * ways):
                far = reach * (index // ways + 1) / rings
                turn = (index % ways + 0.5 * (index // ways)) / ways * math.tau
                by = place.xy.new_tensor((math.cos(turn) * far, math.sin(turn) * far, 0.0)).expand(*place.xy.shape[:-1], 3)
                rise = (height.at(place.shifted(by), VALUE)[..., 0] - here) * up / far
                shut, mean = shut + (rise / (1 + rise * rise).sqrt()).clamp(0, 1), mean + rise
            place.memo[token] = shut / (rings * ways), mean / (rings * ways)
        return place.memo[token]

    parents, given = (height, depth), {"height": height, "depth": depth, "reach": float(reach)}
    return {
        "normal": Field(VECTOR, facing, parents, op=("relief", {**given, "which": "normal"})),
        "occlusion": Field(VALUE, lambda place: ((1 - around(place)[0]) ** 2)[..., None], parents,
                           op=("relief", {**given, "which": "occlusion"})),
        "curvature": Field(VALUE, lambda place: (0.5 - around(place)[1] * 0.8).clamp(0, 1)[..., None], parents,
                           op=("relief", {**given, "which": "curvature"})),
    }


def rows_for(place) -> int:
    """The canvas height a block that needs a whole picture draws at for a request."""
    return max(16, min(8192, round(1 / place.pixel)))


def slope(field: Field, reach: float = 0.004) -> tuple[Field, Field]:
    """The direction a value climbs in.

    Args:
        field: The value.
        reach: Distance it is compared over, in canvas heights.

    Returns:
        ``(direction, steepness)``: length 1, or 0 where flat, and the climb per canvas height.
    """
    def climb(place):
        parts = []
        for axis in range(2 if place.z is None else 3):
            by = place.xy.new_tensor([reach if each == axis else 0.0 for each in range(3)])
            by = by.expand(*place.xy.shape[:-1], 3)
            parts.append((field.at(place.shifted(by), VALUE) - field.at(place.shifted(-by), VALUE))[..., 0])
        return way(*parts) / (2 * reach)

    whole = Field(VECTOR, climb, (field,), op=("slope", {"field": field, "reach": reach, "which": "whole"}))

    def direction(place):
        found = whole.at(place)
        length = found.norm(dim=-1, keepdim=True)
        return torch.where(length > 1e-5, found / length.clamp_min(1e-5), torch.zeros_like(found))

    return Field(VECTOR, direction, (field,), op=("slope", {"field": field, "reach": reach, "which": "direction"})), Field(VALUE, lambda place: whole.at(place, VALUE), (field,), op=("slope", {"field": field, "reach": reach, "which": "steepness"}))


#: Ways a layer is laid over another.
BLENDS = ("normal", "add", "multiply", "screen", "overlay", "lighten", "darken", "difference")


def mix(under: Field, over: Field, amount: Field, blend: str = "normal") -> Field:
    """Two fields joined.

    Args:
        under: Shown where ``amount`` is 0.
        over: Shown where ``amount`` is 1. A colour's own transparency is kept.
        amount: The share of ``over``.
        blend: One of :data:`BLENDS`, for colours.

    Returns:
        A field of the wider kind of the two.
    """
    kind = _wider(under.kind, over.kind)

    def plain(place):
        low, high = under.at(place, kind), over.at(place, kind)
        return low + (high - low) * amount.at(place, VALUE)

    def layered(place):
        share = amount.at(place, VALUE).clamp(0, 1)
        # A layer that shows nowhere is not worked out.
        if not bool((share > 0).any()):
            return under.at(place, COLOR)
        above = over.at(place, COLOR) * share
        if blend == "normal" and bool((above[..., 3] >= 1).all()):
            return above
        below = under.at(place, COLOR)
        s, cover = above[..., :3], above[..., 3:]
        d, base = below[..., :3], below[..., 3:]
        apart = s * (1 - base) + d * (1 - cover)
        if blend == "normal":
            rgb = s + d * (1 - cover)
        elif blend == "add":
            rgb = s + d
        elif blend == "screen":
            rgb = s + d - s * d
        elif blend == "multiply":
            rgb = s * d + apart
        elif blend == "lighten":
            rgb = torch.maximum(s * base, d * cover) + apart
        elif blend == "darken":
            rgb = torch.minimum(s * base, d * cover) + apart
        elif blend == "difference":
            rgb = s + d - 2 * torch.minimum(s * base, d * cover)
        else:
            rgb = torch.where(2 * d <= base, 2 * s * d, cover * base - 2 * (base - d) * (cover - s)) + apart
        return torch.cat((rgb, cover + base * (1 - cover)), -1)

    return Field(kind, layered if kind == COLOR else plain, (under, over, amount), plain=True, op=("mix", {"under": under, "over": over, "amount": amount, "blend": blend}))


def parse_colors(text: str) -> list[tuple]:
    """Colours written as ``#112233, #ff8800 40%, #ffffff``.

    Args:
        text: Colours separated by commas or lines, each with an optional place along the ramp.

    Returns:
        ``(place or None, (red, green, blue, alpha))`` per colour, as codes in ``[0, 1]``.

    Raises:
        ValueError: A colour cannot be read, or none is written.
    """
    from PIL import ImageColor

    found = []
    for entry in str(text).replace("\n", ",").split(","):
        words = entry.split()
        if not words:
            continue
        try:
            spot = float(words.pop()[:-1]) / 100 if len(words) > 1 and words[-1].endswith("%") else None
            code = ImageColor.getcolor(" ".join(words), "RGBA")
        except ValueError:
            raise ValueError(f"`{entry.strip()[:40]}` is not a colour. Write it as `#ff8800` or `orange`, "
                             f"with a place along the ramp if wanted, as `#ff8800 40%`") from None
        found.append((spot, tuple(channel / 255 for channel in code)))
    if not found:
        raise ValueError("No colour is written. Write at least one, as `#ff8800`")
    return found


def ramp(field: Field, colors, steps: int = 0) -> Field:
    """A value turned into colour.

    Args:
        field: 0 reads the first colour, 1 the last.
        colors: What :func:`parse_colors` answers.
        steps: Flat bands instead of a blend, ``0`` for none.
    """
    count = len(colors)
    placed = sorted(((index / max(1, count - 1) if spot is None else spot), code)
                    for index, (spot, code) in enumerate(colors))

    def body(place):
        t = field.at(place, VALUE)[..., 0].clamp(0, 1)
        if steps > 1:
            t = (t * steps).floor().clamp(max=steps - 1) / (steps - 1)
        table = t.new_tensor([code for _, code in placed])
        soft = torch.cat((table[:, :3] * table[:, 3:], table[:, 3:]), -1)
        if count == 1:
            blend = soft[0].expand(*t.shape, 4)
        else:
            stops = t.new_tensor([spot for spot, _ in placed])
            right = torch.searchsorted(stops, t.contiguous()).clamp(1, count - 1)
            low = stops[right - 1]
            share = ((t - low) / (stops[right] - low).clamp_min(1e-6)).clamp(0, 1)[..., None]
            blend = soft[right - 1] + (soft[right] - soft[right - 1]) * share
        cover = blend[..., 3:]
        return torch.cat((decode(blend[..., :3] / cover.clamp_min(1e-6)) * cover, cover), -1)

    return Field(COLOR, body, (field,), plain=True, op=("ramp", {"field": field, "placed": placed, "steps": steps}))


def color_of(value) -> Field:
    """A colour input as a field: a written colour, a picture or a field.

    Raises:
        ValueError: A written colour cannot be read.
    """
    return ramp(constant(0.0), parse_colors(value)[:1]) if isinstance(value, str) else as_field(value)


def turns_of(angle: Field) -> Field:
    """An angle in turns. A direction answers the way it points."""
    if angle.kind != VECTOR:
        return angle

    def body(place):
        held = angle.at(place)
        return torch.atan2(held[..., 1:2], held[..., :1]) / math.tau

    return Field(VALUE, body, (angle,), plain=True, op=("turns", {"field": angle}))


def split(field: Field) -> tuple[Field, Field, Field, Field]:
    """The channels of a field: x, y and z of a direction, or colour codes and coverage."""
    def channel(index):
        def body(place):
            held = field.at(place)
            if field.kind == COLOR:
                cover = held[..., 3:]
                return cover if index == 3 else encode(held[..., index:index + 1] / cover.clamp_min(1e-6))
            if index < held.shape[-1]:
                return held[..., index:index + 1]
            return held.new_full((*held.shape[:-1], 1), 1.0 if index == 3 else 0.0)
        return Field(VALUE, body, (field,), plain=True, op=("split", {"field": field, "index": index}))

    return channel(0), channel(1), channel(2), channel(3)


def attribute(name: str, default: float = 0.0) -> tuple[Field, Field, Field]:
    """An attribute points carry, read where a control is evaluated per point.

    Args:
        name: The attribute.
        default: Answered where nothing carries it.

    Returns:
        ``(value, direction, color)`` readings of it.
    """
    def read(wanted, width):
        def body(place):
            held = place.attrs.get(name)
            if held is None:
                return place.xy.new_full((*place.xy.shape[:-1], width), default)
            return convert(held, {1: VALUE, 3: VECTOR, 4: COLOR}[held.shape[-1]], wanted)
        return Field(wanted, body, op=("attribute", {"name": name, "default": default}))

    return read(VALUE, 1), read(VECTOR, 3), read(COLOR, 4)


def motion(measured) -> tuple[Field, Field]:
    """How a clip moves, as a direction in canvas heights a second.

    Args:
        measured: A ``modules.image.motion.Motion``.

    Returns:
        ``(direction, speed)``. Still on the first frame, at a cut and past the last frame.
    """
    height, width = measured.size
    cuts = measured.cuts()

    def load(run):
        index = run.frame
        if index < 1 or index >= measured.count or cuts[index - 1]:
            return torch.zeros(height, width, 3, device=run.device)
        flow = -measured.backward[index - 1].to(run.device, torch.float32) / height * run.fps
        return way(flow[0], flow[1])

    def body(place):
        run = place.run
        shape = run.aspect * height / width
        x = (place.xy[..., 0] / run.aspect - 0.5) * min(1.0, shape) + 0.5
        y = (place.xy[..., 1] - 0.5) / max(1.0, shape) + 0.5
        return sample(run.once(field, "flow", lambda: load(run)), torch.stack((x, y), -1), 1.0) * max(1.0, shape)

    field = Field(VECTOR, body, timed=True)
    return field, Field(VALUE, lambda place: field.at(place, VALUE), (field,))
