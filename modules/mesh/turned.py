"""Solids made by turning a profile round an axis or drawing one along a path, and the plain shapes.

Profiles are ``(M, 2)`` float64 places with y up. Solids face outwards.
"""

from __future__ import annotations

import math

import torch

from . import outline, planar
from .build import Built, creased, joined, volume

__all__ = ["ENDS", "PLAIN", "lathed", "lengths", "plain", "spaced", "stroked", "swept"]

#: Which part of a solid a triangle belongs to.
WALL, CAP = 0, 1

#: How the ends of a sweep close.
ENDS = ("flat", "round", "open")

#: Shapes :func:`plain` makes.
PLAIN = ("box", "sphere", "cylinder", "cone", "capsule", "torus", "pipe", "plane")


def _sheet(places, uvs, wrap: bool) -> Built:
    """Squares between ``(rows, columns, 3)`` places as triangles.

    Args:
        places: The places. With ``wrap`` the last column runs on to the first.
        uvs: ``(rows, columns, 2)`` texture coordinates, one more column than the places with ``wrap``.
        wrap: Whether the columns close into a ring.
    """
    rows, columns = places.shape[:2]
    across = columns if wrap else columns - 1
    row = torch.arange(rows - 1)[:, None]
    column = torch.arange(across)[None]
    after = (column + 1) % columns
    square = torch.stack([(row * columns + column), (row * columns + after), ((row + 1) * columns + after), ((row + 1) * columns + column)], -1).reshape(-1, 4)
    wide = uvs.shape[1]
    texture = torch.stack([(row * wide + column), (row * wide + column + 1), ((row + 1) * wide + column + 1), ((row + 1) * wide + column)], -1).reshape(-1, 4)
    flat, spread = places.reshape(-1, 3), uvs.reshape(-1, 2)
    corner = flat[square]
    short = (corner[:, 0] - corner[:, 2]).norm(dim=-1) <= (corner[:, 1] - corner[:, 3]).norm(dim=-1) * (1 + 1e-9)
    one, two = torch.tensor([[0, 1, 2], [0, 2, 3]]), torch.tensor([[1, 2, 3], [1, 3, 0]])
    faces = torch.where(short[:, None, None], square[:, one], square[:, two]).reshape(-1, 3)
    named = torch.where(short[:, None, None], texture[:, one], texture[:, two]).reshape(-1, 3)
    return Built(flat, faces, places.new_zeros((len(faces), 3, 3)), spread[named], torch.zeros(len(faces), dtype=torch.int64))


def _finished(pieces: list[Built], crease: float, outward: bool) -> Built:
    """Pieces as one, turned to face outwards and given their directions."""
    made = joined(pieces)
    if outward and volume(made) < 0:
        made.faces, made.uvs = made.faces.flip(-1), made.uvs.flip(1)
    made.normals = creased(made.places, made.faces, crease)
    return made


def lengths(places, closed: bool):
    """How far along a line each place is, with the way round to the first where it is closed."""
    ahead = torch.cat((places, places[:1])) if closed else places
    return torch.cat((places.new_zeros(1), (ahead[1:] - ahead[:-1]).norm(dim=-1).cumsum(0)))


def stroked(line: torch.Tensor, closed: bool, thickness: float, steps: int = 6) -> list[torch.Tensor]:
    """The rings round a line drawn with a width.

    Args:
        line: ``(M, 2)`` places.
        closed: The last place joins the first.
        thickness: The width.
        steps: Pieces the round end of the line is made of.
    """
    half = float(thickness) / 2
    if closed:
        rings = [_offset(line, half), _offset(line.flip(0), half)]
        return [ring if (outline.area(ring) > 0) == (index == 0) else ring.flip(0)
                for index, ring in enumerate(sorted(rings, key=lambda ring: -abs(outline.area(ring))))]
    way = torch.nn.functional.normalize(line[1:] - line[:-1], dim=-1)
    ends = []
    for place, along in ((line[-1], way[-1]), (line[0], -way[0])):
        turn = torch.arange(1, max(1, int(steps)), dtype=torch.float64) * math.pi / max(1, int(steps)) - math.pi / 2
        side = torch.stack((-along[1], along[0]))
        ends.append(place + half * (turn.cos()[:, None] * along + turn.sin()[:, None] * side))
    right, left = _offset(line, half, closed=False), _offset(line.flip(0), half, closed=False)
    ring = torch.cat((right, ends[0], left, ends[1]))
    return [ring if outline.area(ring) > 0 else ring.flip(0)]


def _offset(line, away: float, closed: bool = True):
    """A line moved to its right by a distance, its corners drawn to a point."""
    way = torch.nn.functional.normalize(line.roll(-1, 0) - line, dim=-1)
    before = way.roll(1, 0)
    if not closed:
        way[-1], before[0] = way[-2], way[0]
    out, last = torch.stack((way[:, 1], -way[:, 0]), -1), torch.stack((before[:, 1], -before[:, 0]), -1)
    mean = out + last
    return line + mean * (away * 2 / mean.square().sum(-1).clamp_min(0.5))[:, None]


def lathed(line: torch.Tensor, closed: bool, segments: int = 96, angle: float = 360.0, crease: float = 40.0, faced: bool = True) -> Built:
    """A profile turned round the upright axis at x = 0.

    Args:
        line: ``(M, 2)`` places, x the distance from the axis. Whatever lies past the axis is left out.
        closed: The profile is an outline, not a line.
        segments: Pieces round a full turn.
        angle: Degrees it is turned.
        crease: Folds below this many degrees are smooth.
        faced: Close a part turn with a flat face at either end.

    Returns:
        The solid, kind 1 where a part turn is closed with a flat face.

    Raises:
        ValueError: The whole profile lies past the axis.
    """
    line = _right(line.double(), closed)
    if len(line) < 2:
        raise ValueError("the profile has nothing to one side of the axis. Draw it to the right of the middle of the canvas")
    if closed and bool((line[0] == line[-1]).all()):
        line = line[:-1]
    rows = torch.cat((line, line[:1])) if closed else line
    whole = angle >= 360
    count = max(1, round(segments * min(angle, 360.0) / 360))
    count = max(3, count) if whole else count
    turn = torch.arange(count if whole else count + 1, dtype=torch.float64) * (math.radians(min(angle, 360.0)) / count)
    along = lengths(line, closed)
    wide = 2 * math.pi * float(line[:, 0].amax())
    v = along / max(wide, 1e-9)
    if not closed and float(line[-1, 1]) > float(line[0, 1]):
        v = v.amax() - v
    u = torch.arange(count + 1, dtype=torch.float64) / count * min(angle, 360.0) / 360
    # Turned from the viewer's side, so the join of the texture lies at the back.
    places = torch.stack((-rows[:, :1] * turn.sin(), rows[:, 1:].expand(-1, len(turn)), -rows[:, :1] * turn.cos()), -1)
    places = torch.where(rows[:, None, :1] == 0, places.new_tensor((0.0, 1.0, 0.0)) * places, places) + 0.0
    pieces = [_sheet(places, torch.stack((u.expand(len(rows), -1), v[:, None].expand(-1, count + 1)), -1), whole)]
    if not whole and faced:
        flat = line if closed or float(line[[0, -1], 0].amax()) == 0 else torch.cat((line, line.new_tensor([[0.0, float(line[-1, 1])], [0.0, float(line[0, 1])]])))
        faces = planar.fill(flat, [list(range(len(flat)))])
        for index in (0, -1):
            spot = torch.stack((-flat[:, 0] * turn[index].sin(), flat[:, 1], -flat[:, 0] * turn[index].cos()), -1)
            spot = torch.where(flat[:, :1] == 0, spot.new_tensor((0.0, 1.0, 0.0)) * spot, spot) + 0.0
            held = faces if index else faces.flip(-1)
            pieces.append(Built(spot, held, spot.new_zeros((len(held), 3, 3)), flat[held] / max(wide, 1e-9), torch.ones(len(held), dtype=torch.int64)))
        pieces = _agreeing(pieces)
    return _finished(pieces, crease, True)


def _agreeing(pieces: list[Built]) -> list[Built]:
    """A wall and its caps with every shared edge run both ways."""
    wall, *caps = pieces
    held = joined(pieces)
    count = len(held.faces)
    edges = torch.cat([held.faces[:, [0, 1]], held.faces[:, [1, 2]], held.faces[:, [2, 0]]])
    if len(torch.unique(edges, dim=0)) == 3 * count:
        return pieces
    return [wall, *(Built(cap.places, cap.faces.flip(-1), cap.normals, cap.uvs.flip(1), cap.kinds) for cap in caps)]


def _right(line, closed: bool):
    """The part of a line at or right of x = 0, mirrored there first where most of it lies left."""
    if float(line[:, 0].mean()) < 0:
        line = line * line.new_tensor((-1.0, 1.0))
    near = 1e-6 * max(1e-9, float(line.abs().amax()))
    line = torch.where((line[:, :1].abs() < near) & line.new_tensor((True, False), dtype=torch.bool), 0.0, line)
    if bool((line[:, 0] >= 0).all()):
        return line
    kept = []
    many = len(line)
    for index in range(many if closed else many - 1):
        a, b = line[index], line[(index + 1) % many]
        if float(a[0]) >= 0:
            kept.append(a)
        if (float(a[0]) >= 0) != (float(b[0]) >= 0):
            cut = a + (b - a) * (a[0] / (a[0] - b[0]))
            kept.append(torch.stack((cut[0] * 0, cut[1])))
    if not closed and float(line[-1, 0]) >= 0:
        kept.append(line[-1])
    return torch.stack(kept) if kept else line[:0]


def _frames(path, closed: bool, upright):
    """Directions that follow a path without spinning: ``(ahead, side, over, stretch, bend)``."""
    after = torch.cat((path[1:], path[:1])) - path
    way = torch.nn.functional.normalize(after, dim=-1)
    before = way.roll(1, 0)
    if not closed:
        way[-1] = way[-2]
        before[0] = way[0]
    ahead = torch.nn.functional.normalize(way + before, dim=-1)
    sharp = ahead.square().sum(-1) < 0.5
    ahead[sharp] = way[sharp]
    first = upright - ahead[0] * (upright * ahead[0]).sum()
    if float(first.norm()) < 1e-3:
        spare = path.new_tensor((0.0, 1.0, 0.0))
        first = spare - ahead[0] * (spare * ahead[0]).sum()
    over = [torch.nn.functional.normalize(first, dim=0)]
    places, forward = path.tolist(), ahead.tolist()

    def carried(held, a, b, one, two):
        # Two mirrors take one frame to the next with no turn of its own.
        across = [q - p for p, q in zip(a, b)]
        size = sum(each * each for each in across)
        if size <= 0:
            return held
        first_ = 2 / size * sum(p * q for p, q in zip(across, held))
        second_ = 2 / size * sum(p * q for p, q in zip(across, one))
        held = [p - first_ * q for p, q in zip(held, across)]
        one = [p - second_ * q for p, q in zip(one, across)]
        across = [q - p for p, q in zip(one, two)]
        size = sum(each * each for each in across)
        if size <= 1e-30:
            return held
        turn_ = 2 / size * sum(p * q for p, q in zip(across, held))
        return [p - turn_ * q for p, q in zip(held, across)]

    held, made = over[0].tolist(), [over[0].tolist()]
    for index in range(1, len(places)):
        held = carried(held, places[index - 1], places[index], forward[index - 1], forward[index])
        made.append(held)
    over = torch.nn.functional.normalize(torch.tensor(made, dtype=torch.float64), dim=-1)
    if closed:
        last = torch.tensor(carried(held, places[-1], places[0], forward[-1], forward[0]), dtype=torch.float64)
        side = torch.linalg.cross(over[0], ahead[0])
        gap = math.atan2(float((last * side).sum()), float((last * over[0]).sum()))
        turn = torch.arange(len(places), dtype=torch.float64) / len(places) * gap
        beside = torch.linalg.cross(over, ahead)
        over = over * turn.cos()[:, None] - beside * turn.sin()[:, None]
    side = torch.linalg.cross(over, ahead)
    bend = torch.nn.functional.normalize(way - before, dim=-1)
    half = ((way * before).sum(-1).clamp(-1, 1) / 2 + 0.5).clamp_min(1e-6).sqrt()
    return ahead, side, over, (1 / half).clamp_max(3.0), bend


def spaced(path, closed: bool, steps: int):
    """A path with places added so no gap is longer than its length over ``steps``."""
    ahead = torch.cat((path, path[:1])) if closed else path
    way = ahead[1:] - ahead[:-1]
    long = way.norm(dim=-1)
    many = (long / max(1e-12, float(long.sum()) / max(1, steps)) - 1e-6).ceil().long().clamp_min(1)
    index = torch.repeat_interleave(torch.arange(len(way)), many)
    share = (torch.arange(len(index)) - torch.repeat_interleave(many.cumsum(0) - many, many)).double() / many[index]
    made = ahead[index] + way[index] * share[:, None]
    return made if closed else torch.cat((made, path[-1:]))


def swept(path: torch.Tensor, closed: bool, profile: list[torch.Tensor], size, twist=None, steps: int = 128, ends: str = "round",
          crease: float = 40.0) -> Built:
    """A profile drawn along a path.

    Args:
        path: ``(N, 3)`` places.
        closed: The last place joins the first.
        profile: Rings round the path, in shares of ``size``: x to its side and y up.
        size: Answers how large the profile is for ``(rows,)`` shares of the way along.
        twist: Answers the turns the profile has made for the same shares, or ``None``.
        steps: Pieces along the path at least.
        ends: One of :data:`ENDS`.
        crease: Folds below this many degrees are smooth.

    Returns:
        The solid, kind 1 on its ends.
    """
    path = spaced(path.double(), closed, steps)
    along = lengths(path, closed)
    total = max(float(along[-1]), 1e-12)
    share = along[:len(path)] / total
    ahead, side, over, stretch, bend = _frames(path, closed, path.new_tensor((0.0, 0.0, 1.0)))
    grown = size(share).double().clamp_min(0)
    turned = (twist(share).double() if twist is not None else torch.zeros_like(share)) * 2 * math.pi
    if closed:
        turned = turned - (turned[0] if len(turned) else 0)
    rows = [(path, ahead, side, over, stretch, bend, grown, turned, along[:len(path)])]
    if ends == "round" and not closed:
        lift = torch.arange(1, 9, dtype=torch.float64) / 8 * math.pi / 2
        for at, sign in ((0, -1.0), (-1, 1.0)):
            order = lift.flip(0) if sign < 0 else lift
            count = len(order)
            radius = float(grown[at])
            if radius <= 0:
                continue
            tail = (path[at] + ahead[at] * (sign * radius * order.sin())[:, None], ahead[at].expand(count, 3), side[at].expand(count, 3),
                    over[at].expand(count, 3), torch.ones(count, dtype=torch.float64), bend[at].expand(count, 3), radius * order.cos().clamp_min(0),
                    turned[at].expand(count), along[:len(path)][at] + sign * radius * order.sin())
            tail[6][order >= math.pi / 2 - 1e-9] = 0
            rows.insert(0, tail) if sign < 0 else rows.append(tail)
    path, ahead, side, over, stretch, bend, grown, turned, along_ = (torch.cat(each) for each in zip(*rows))
    around = 2 * math.pi * max(float(grown.mean()), 1e-9)
    pieces, rims = [], []
    for ring in profile:
        ring = ring.double()
        x = ring[:, 0] * turned.cos()[:, None] - ring[:, 1] * turned.sin()[:, None]
        y = ring[:, 0] * turned.sin()[:, None] + ring[:, 1] * turned.cos()[:, None]
        away = (x[..., None] * side[:, None] + y[..., None] * over[:, None]) * grown[:, None, None]
        # At a bend the profile is stretched to meet itself on the slant.
        lean = (away * bend[:, None]).sum(-1, keepdim=True)
        away = away + lean * (stretch - 1)[:, None, None] * bend[:, None]
        places = path[:, None] + away
        about = lengths(ring, True)
        u = (about / about[-1]).expand(len(path), -1)
        v = (along_ / around)[:, None].expand(-1, len(ring) + 1)
        if closed:
            places = torch.cat((places, places[:1]))
            u, v = torch.cat((u, u[:1])), torch.cat((v, torch.full_like(v[:1], total / around)))
        pieces.append(_sheet(places, torch.stack((u, v), -1), True))
        rims.append((places[0], places[-1]))
    if ends == "flat" and not closed:
        spots, numbered, count = torch.cat([ring.double() for ring in profile]), [], 0
        for ring in profile:
            numbered.append(list(range(count, count + len(ring))))
            count += len(ring)
        faces = planar.fill(spots, numbered)
        for index, held in ((0, faces), (1, faces.flip(-1))):
            if float(grown[-index]) > 0:
                pieces.append(Built(torch.cat([rim[index] for rim in rims]), held, spots.new_zeros((len(held), 3, 3)), spots[held], torch.ones(len(held), dtype=torch.int64)))
        pieces = _agreeing([joined(pieces[:len(profile)]), *pieces[len(profile):]])
    return _finished(pieces, crease, True)


def _circle(sides: int, turn: float = 0.0):
    angle = torch.arange(sides, dtype=torch.float64) * (2 * math.pi / sides) + turn
    return torch.stack((angle.cos(), angle.sin()), -1)


def plain(shape: str, wide: float, tall: float, deep: float, bevel: float = 0.0, inner: float = 0.5, detail: int = 48,
          crease: float = 40.0) -> Built:
    """One plain shape, centred on the middle.

    Args:
        shape: One of :data:`PLAIN`.
        wide: Its size across.
        tall: Its size upwards.
        deep: Its size towards the viewer.
        bevel: How far its edges are rounded.
        inner: The hole of a pipe, or the thickness of a torus, as a share of its size.
        detail: Pieces round a full turn.
        crease: Folds below this many degrees are smooth.
    """
    wide, tall, deep = (max(1e-6, float(each)) for each in (wide, tall, deep))
    detail = max(3, int(detail))
    if shape == "plane":
        side = max(1, detail // 4)
        x, y = torch.linspace(-0.5, 0.5, side + 1, dtype=torch.float64), torch.linspace(-0.5, 0.5, side + 1, dtype=torch.float64)
        down, across = torch.meshgrid(y, x, indexing="ij")
        places = torch.stack((across * wide, down * tall, torch.zeros_like(across)), -1)
        return _finished([_sheet(places, torch.stack((across + 0.5, 0.5 - down), -1), False)], crease, False)
    if shape == "box":
        return _box(wide, tall, deep, min(float(bevel), 0.499 * min(wide, tall, deep)), max(1, detail // 8), crease)
    around = lambda low, high, count: torch.linspace(math.radians(low), math.radians(high), count + 1, dtype=torch.float64)
    half = max(2, detail // 2)
    if shape == "sphere":
        turn = around(-90, 90, half)
        line = torch.stack((turn.cos() * 0.5, turn.sin() * 0.5), -1)
        line[[0, -1], 0] = 0
        made = lathed(line, False, detail, 360.0, crease)
        return _finished([made.moved(made.places * made.places.new_tensor((wide, tall, deep)))], crease, True)
    if shape == "torus":
        thick = wide / 2 * min(0.98, max(0.01, float(inner))) / 2
        turn = around(0, 360, half)[:-1]
        line = torch.stack((wide / 2 - thick + turn.cos() * thick, turn.sin() * thick), -1)
        made = lathed(line, True, detail, 360.0, crease)
        return _finished([made.moved(made.places * made.places.new_tensor((1.0, tall / (2 * thick), deep / wide)))], crease, True)
    radius, up = wide / 2, tall / 2
    if shape == "capsule":
        cap = min(radius, up)
        turn = around(0, 90, max(2, detail // 4))
        top = torch.stack((turn.cos() * radius, up - cap + turn.sin() * cap), -1)
        top[-1, 0] = 0
        line = torch.cat((top.flip(0) * top.new_tensor((1.0, -1.0)), top))
    else:
        hole = radius * min(0.98, max(0.01, float(inner))) if shape == "pipe" else 0.0
        top = 0.0 if shape == "cone" else radius
        corners = [(hole, -up), (radius, -up), (top, up), (hole, up)] if shape != "cone" else [(0.0, -up), (radius, -up), (0.0, up)]
        line = _rounded(corners, float(bevel), max(2, detail // 8), shape == "pipe")
    made = lathed(line, shape == "pipe", detail, 360.0, crease)
    if deep != wide:
        made = _finished([made.moved(made.places * made.places.new_tensor((1.0, 1.0, deep / wide)))], crease, True)
    return made


def _rounded(corners, radius: float, steps: int, closed: bool):
    """Corners joined by straight lines, each off the axis drawn as an arc."""
    made = []
    many = len(corners)
    for index, spot in enumerate(corners):
        if radius <= 0 or (spot[0] <= 0) or (not closed and index in (0, many - 1)):
            made.append(spot)
            continue
        before, after = corners[index - 1], corners[(index + 1) % many]
        one, two = (tuple(p - q for p, q in zip(other, spot)) for other in (before, after))
        long = [math.hypot(*each) for each in (one, two)]
        one, two = (tuple(p / size for p in each) for each, size in zip((one, two), long))
        half = math.acos(max(-1.0, min(1.0, one[0] * two[0] + one[1] * two[1]))) / 2
        reach = min(radius / math.tan(half), 0.49 * min(long)) if half > 1e-6 else 0
        if reach <= 0:
            made.append(spot)
            continue
        size = reach * math.tan(half)
        middle = tuple(p + (a + b) / math.hypot(one[0] + two[0], one[1] + two[1]) * size / math.sin(half) for p, a, b in zip(spot, one, two))
        start = math.atan2(spot[1] + one[1] * reach - middle[1], spot[0] + one[0] * reach - middle[0])
        end = math.atan2(spot[1] + two[1] * reach - middle[1], spot[0] + two[0] * reach - middle[0])
        sweep = (end - start + math.pi) % (2 * math.pi) - math.pi
        made += [(middle[0] + size * math.cos(start + sweep * step / steps), middle[1] + size * math.sin(start + sweep * step / steps))
                 for step in range(steps + 1)]
    return torch.tensor(made, dtype=torch.float64)


def _box(wide: float, tall: float, deep: float, radius: float, steps: int, crease: float) -> Built:
    """A box, its edges and corners rounded."""
    half = torch.tensor((wide, tall, deep), dtype=torch.float64) / 2
    pieces = []
    for axis in range(3):
        one, two = (axis + 1) % 3, (axis + 2) % 3
        lines = []
        for each in (one, two):
            size = float(half[each])
            if radius > 0:
                turn = (torch.arange(steps + 1, dtype=torch.float64) / steps * math.pi / 4).tan()
                end = size - radius + radius * turn
                end[-1] = size
                lines.append(torch.cat((-end.flip(0), end)))
            else:
                lines.append(torch.tensor((-size, size), dtype=torch.float64))
        b, a = torch.meshgrid(lines[1], lines[0], indexing="ij")
        for sign in (1.0, -1.0):
            places = torch.zeros(*a.shape, 3, dtype=torch.float64)
            places[..., axis], places[..., one], places[..., two] = sign * half[axis], a, b
            flat = [a / (2 * half[one]) + 0.5, b / (2 * half[two]) + 0.5]
            # Each side is seen upright, its picture the right way round.
            if axis == 0:
                u, v = (1 - flat[1] if sign > 0 else flat[1]), 1 - flat[0]
            elif axis == 1:
                u, v = flat[1], (flat[0] if sign > 0 else 1 - flat[0])
            else:
                u, v = (flat[0] if sign > 0 else 1 - flat[0]), 1 - flat[1]
            if radius > 0:
                core = torch.maximum(torch.minimum(places, half - radius), radius - half)
                places = core + torch.nn.functional.normalize(places - core, dim=-1) * radius
                places = (places * 2 ** 40).round() / 2 ** 40
            made = _sheet(places, torch.stack((u, v), -1), False)
            if sign < 0:
                made = Built(made.places, made.faces.flip(-1), made.normals, made.uvs.flip(1), made.kinds)
            pieces.append(made)
    return _finished(pieces, crease, True)
