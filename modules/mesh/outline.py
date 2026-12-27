"""Closed outlines traced from drawn values, and the lines a shape is made of.

Rings are ``(M, 2)`` float64 places with y up, the solid on their left: counter-clockwise outside, clockwise round a hole.
"""

from __future__ import annotations

import math

import torch

__all__ = ["area", "chains", "grouped", "simplified", "strung", "trace", "widened"]


def area(ring: torch.Tensor) -> float:
    """The area inside a ring, below 0 where it runs clockwise."""
    ahead = ring.roll(-1, 0)
    return float((ring[:, 0] * ahead[:, 1] - ahead[:, 0] * ring[:, 1]).sum()) / 2


def trace(values: torch.Tensor, level: float, corner=(0.0, 0.0), step: float = 1.0) -> list[torch.Tensor]:
    """The rings round everything above a level.

    Args:
        values: ``(rows, columns)`` numbers, the first row the lowest. The outermost ones must lie below the level.
        level: The value the rings follow.
        corner: The place of the first number.
        step: How far apart the numbers stand.

    Returns:
        The rings, every crossing kept.
    """
    held = values.double() - float(level)
    rows, columns = held.shape
    corners = held[:-1, :-1], held[:-1, 1:], held[1:, 1:], held[1:, :-1]
    filled = [each > 0 for each in corners]
    count = sum(each.long() for each in filled)
    y, x = torch.nonzero((count > 0) & (count < 4), as_tuple=True)
    if not len(y):
        return []
    four = torch.stack([each[y, x] for each in corners], -1)
    solid = four > 0
    leaving = solid & ~solid.roll(-1, -1)
    entering = ~solid & solid.roll(-1, -1)
    saddle = leaving.sum(-1) == 2
    joined = saddle & (four.mean(-1) > 0)
    # Each cell side by its own number: along x from a corner is even, along y is odd.
    base = 2 * (y * columns + x)
    names = torch.stack((base, base + 3, base + 2 * columns, base + 1), -1)
    starts, ends = [], []
    for side in range(4):
        for other in range(4):
            if other == side:
                continue
            pair = leaving[:, side] & entering[:, other]
            pair &= ~saddle | (joined & (other == (side + 1) % 4)) | (~joined & (other == (side - 1) % 4))
            starts.append(names[pair, side])
            ends.append(names[pair, other])
    starts, ends = torch.cat(starts), torch.cat(ends)
    low = starts // 2
    upward = starts % 2
    first = held.reshape(-1)[low]
    second = held.reshape(-1)[low + torch.where(upward == 1, columns, 1)]
    share = (first / (first - second)).clamp(0, 1)
    places = torch.stack((low % columns + share * (upward == 0), torch.div(low, columns, rounding_mode="floor") + share * (upward == 1)), -1)
    places = places * float(step) + places.new_tensor(corner)
    following = dict(zip(starts.tolist(), ends.tolist()))
    index = {name: number for number, name in enumerate(starts.tolist())}
    rings = []
    while following:
        begin, name = next(iter(following.items()))
        ring = [index[begin]]
        del following[begin]
        while name != begin:
            ring.append(index[name])
            name = following.pop(name)
        rings.append(places[torch.tensor(ring, device=places.device)].cpu())
    return rings


def _bare(places, first: int, last: int, tolerance: float) -> list[int]:
    """The numbers between two places needed to keep a line within a tolerance, both ends left out."""
    import numpy

    kept, waiting = [], [(first, last)]
    while waiting:
        a, b = waiting.pop()
        if b - a < 2:
            continue
        start, way = places[a], places[b] - places[a]
        square = float((way * way).sum())
        away = places[a + 1:b] - start
        if square > 0:
            along = numpy.clip((away * way).sum(1) / square, 0, 1)
            away = away - along[:, None] * way
        far = (away * away).sum(1)
        most = int(far.argmax())
        if far[most] > tolerance * tolerance:
            middle = a + 1 + most
            kept.append(middle)
            waiting += [(a, middle), (middle, b)]
    return kept


def simplified(ring: torch.Tensor, tolerance: float, closed: bool = True) -> torch.Tensor:
    """A line with every place it does not need left out.

    Args:
        ring: ``(M, 2)`` places, or more numbers to each where the line is open.
        tolerance: How far the line may move.
        closed: The last place joins the first.

    Returns:
        ``(K, 2)`` places, corners cut short by the tracing drawn out to their point.
    """
    import numpy

    places = ring.double().numpy()
    if len(places) < 4:
        return ring.double()
    if not closed:
        kept = sorted([0, *_bare(places, 0, len(places) - 1, tolerance), len(places) - 1])
        return torch.from_numpy(places[kept].copy())
    middle = places.mean(0)
    begin = int(((places - middle) ** 2).sum(1).argmax())
    places = numpy.roll(places, -begin, 0)
    far = int(((places - places[0]) ** 2).sum(1).argmax())
    round_ = numpy.concatenate((places, places[:1]))
    kept = sorted({0, far, *_bare(round_, 0, far, tolerance), *_bare(round_, far, len(places), tolerance)})
    places = places[kept]
    # A short piece between two long ones is a corner the grid cut off.
    limit, changed = tolerance * 12, True
    while changed and len(places) > 3:
        changed = False
        sides = numpy.roll(places, -1, 0) - places
        length = numpy.hypot(sides[:, 0], sides[:, 1])
        for index in numpy.nonzero(length < limit)[0].tolist():
            before, after = (index - 1) % len(places), (index + 1) % len(places)
            if min(length[before], length[after]) < 4 * length[index] or length[index] <= 0:
                continue
            one, two = sides[before] / length[before], sides[after] / length[after]
            cross = one[0] * two[1] - one[1] * two[0]
            first = one[0] * sides[index][1] - one[1] * sides[index][0]
            second = sides[index][0] * two[1] - sides[index][1] * two[0]
            if abs(cross) < 0.26 or first * cross <= 0 or second * cross <= 0:
                continue
            reach = second / cross
            if reach > limit:
                continue
            places[index] = places[index] + one * reach
            places = numpy.delete(places, after, 0)
            changed = True
            break
    return torch.from_numpy(places.copy())


def grouped(rings: list[torch.Tensor]) -> list[tuple[torch.Tensor, list[torch.Tensor]]]:
    """Rings as solid pieces, each an outer ring with the holes in it."""
    outer = [ring for ring in rings if area(ring) > 0]
    holes = [ring for ring in rings if area(ring) < 0]
    sizes = [area(ring) for ring in outer]
    found: list[list[torch.Tensor]] = [[] for _ in outer]
    for hole in holes:
        # The smallest piece round one of its places owns it.
        best = None
        for index, ring in enumerate(outer):
            if (best is None or sizes[index] < sizes[best]) and _holds(ring, hole):
                best = index
        if best is not None:
            found[best].append(hole)
    return list(zip(outer, found))


def _holds(ring, other) -> bool:
    ahead = ring.roll(-1, 0)
    low, high = ring.amin(0), ring.amax(0)
    if bool((other[0] < low).any()) or bool((other[0] > high).any()):
        return False
    votes = 0
    for spot in other[:: max(1, len(other) // 3)][:3]:
        over = (ring[:, 1] > spot[1]) != (ahead[:, 1] > spot[1])
        across = ring[:, 0] + (spot[1] - ring[:, 1]) / (ahead[:, 1] - ring[:, 1] + ((ahead[:, 1] == ring[:, 1]) * 1.0)) * (ahead[:, 0] - ring[:, 0])
        votes += 1 if int((over & (across > spot[0])).sum()) % 2 else -1
    return votes > 0


def chains(lines: torch.Tensor, tolerance: float = 1e-5) -> list[tuple[torch.Tensor, bool]]:
    """Straight pieces joined end to end.

    Args:
        lines: ``(n, 2, 2)`` pieces, each a start and an end.
        tolerance: Ends this close are one place.

    Returns:
        ``(places, closed)`` for each line, in the order and direction the pieces came.
    """
    lines = lines.detach().cpu().double()
    lines = lines[(lines[:, 0] - lines[:, 1]).norm(dim=-1) > 0]
    if not len(lines):
        return []
    ends = lines.reshape(-1, 2)
    # Places a hair apart may round to two names, so a place joins the first one near it.
    names, seen, places = [], {}, []
    for x, y in ends.tolist():
        cell = (math.floor(x / tolerance), math.floor(y / tolerance))
        found = next((seen[cell[0] + i, cell[1] + j] for i in (0, -1, 1) for j in (0, -1, 1) if (cell[0] + i, cell[1] + j) in seen), None)
        if found is None:
            found = seen[cell] = len(places)
            places.append((x, y))
        names.append(found)
    pieces = [(names[2 * index], names[2 * index + 1]) for index in range(len(lines))]
    return [(torch.tensor([places[each] for each in chain], dtype=torch.float64), closed) for chain, closed in strung(pieces)]


def strung(pieces: list[tuple[int, int]]) -> list[tuple[list[int], bool]]:
    """Pairs of numbers joined end to end, a chain ending wherever more or fewer than two meet.

    Returns:
        ``(numbers, closed)`` for each chain, in the order and direction the pairs came.
    """
    from collections import deque

    pieces = [piece for piece in pieces if piece[0] != piece[1]]
    at: dict = {}
    for number, (a, b) in enumerate(pieces):
        at.setdefault(a, []).append(number)
        at.setdefault(b, []).append(number)
    used, made = [False] * len(pieces), []
    order = sorted(range(len(pieces)), key=lambda number: (len(at[pieces[number][0]]) == 2, number))
    for number in order:
        if used[number]:
            continue
        used[number] = True
        chain = deque(pieces[number])
        for front in (False, True):
            while chain[0] != chain[-1]:
                end = chain[0] if front else chain[-1]
                follow = [each for each in at[end] if not used[each]]
                if len(at[end]) != 2 or not follow:
                    break
                used[follow[0]] = True
                a, b = pieces[follow[0]]
                (chain.appendleft if front else chain.append)(b if a == end else a)
        closed = len(chain) > 3 and chain[0] == chain[-1]
        if closed:
            chain.pop()
        made.append((list(chain), closed))
    return made


def widened(values: torch.Tensor, low: float = 0.0) -> torch.Tensor:
    """Numbers with a rim of ``low`` round them, so every ring closes."""
    return torch.nn.functional.pad(values, (1, 1, 1, 1), value=float(low))
