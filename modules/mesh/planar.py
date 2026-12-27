"""Triangles inside flat outlines, kept to every line given.

Positions are ``(x, y)`` pairs with y up. Triangles run counter-clockwise.
"""

from __future__ import annotations

from fractions import Fraction

import torch

__all__ = ["constrained", "enclosed", "fill", "turn"]

#: Rounding a turn may carry, for each unit of its two products.
ROUNDING = 8.9e-16


def turn(a, b, c) -> float:
    """Above 0 where ``a``, ``b``, ``c`` turn left, below 0 where they turn right and exactly 0 on one line."""
    left, right = (b[0] - a[0]) * (c[1] - a[1]), (b[1] - a[1]) * (c[0] - a[0])
    if abs(left - right) > ROUNDING * (abs(left) + abs(right)):
        return left - right
    ax, ay, bx, by, cx, cy = map(Fraction, (*a, *b, *c))
    exact = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    return 1.0 if exact > 0 else -1.0 if exact < 0 else 0.0


def _within(a, b, c, d) -> bool:
    """Whether ``d`` lies inside the circle through the left turning ``a``, ``b``, ``c``."""
    ax, ay, bx, by, cx, cy = a[0] - d[0], a[1] - d[1], b[0] - d[0], b[1] - d[1], c[0] - d[0], c[1] - d[1]
    aa, bb, cc = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    first, second, third = bx * cy - by * cx, ax * cy - ay * cx, ax * by - ay * bx
    size = aa * (abs(bx * cy) + abs(by * cx)) + bb * (abs(ax * cy) + abs(ay * cx)) + cc * (abs(ax * by) + abs(ay * bx))
    return aa * first - bb * second + cc * third > 1e-12 * size


class _Net:
    """Triangles held as the corner across from each directed edge."""

    def __init__(self, places, faces):
        self.places, self.across, self.near = places, {}, {}
        for a, b, c in faces:
            self.add(a, b, c)

    def add(self, a, b, c):
        self.across[a, b], self.across[b, c], self.across[c, a] = c, a, b
        self.near[a], self.near[b], self.near[c] = b, c, a

    def settle(self):
        """Turn or drop triangles too thin for their corners to run the right way round."""
        waiting = [(a, b, c) for (a, b), c in self.across.items() if a < b and a < c]
        spins = 0
        while waiting and spins < 1_000_000:
            spins += 1
            a, b, c = waiting.pop()
            if self.across.get((a, b)) != c or turn(self.places[a], self.places[b], self.places[c]) > 0:
                continue
            sides = [((self.places[p][0] - self.places[q][0]) ** 2 + (self.places[p][1] - self.places[q][1]) ** 2, p, q)
                     for p, q in ((a, b), (b, c), (c, a))]
            _, p, q = max(sides)
            if (q, p) in self.across:
                r, s = self.flip(p, q)
                waiting += [(p, s, r), (s, q, r)]
            else:
                for edge in ((a, b), (b, c), (c, a)):
                    del self.across[edge]
        self.near = {a: b for a, b in self.across}

    def flip(self, a, b):
        """Turn the edge between two triangles into the other way across them, answered as ``(c, d)``."""
        c, d = self.across.pop((a, b)), self.across.pop((b, a))
        self.add(a, d, c)
        self.add(d, b, c)
        return c, d

    def star(self, a):
        """The triangles round a corner as ``(b, c)`` pairs."""
        begin = self.near[a]
        b, turned = begin, False
        while True:
            c = self.across.get((a, b))
            if c is None:
                if turned:
                    return
                # An open rim: carry on from the other side of the start.
                turned, b = True, begin
                while (b, a) in self.across:
                    b = self.across[b, a]
                    yield b, self.across[a, b]
                return
            yield b, c
            b = c
            if b == begin:
                return

    def crossed(self, a, b):
        """The edges a line from ``a`` passes, and the corner it first meets, ``b`` or one before it."""
        at, places = self.places[a], self.places
        end = places[b]
        for p, q in self.star(a):
            if p == b or q == b:
                return [], b
            right, left = turn(at, end, places[p]), turn(at, end, places[q])
            ahead = (places[p][0] - at[0]) * (end[0] - at[0]) + (places[p][1] - at[1]) * (end[1] - at[1])
            if right == 0 and ahead > 0:
                return [], p
            ahead = (places[q][0] - at[0]) * (end[0] - at[0]) + (places[q][1] - at[1]) * (end[1] - at[1])
            if left == 0 and ahead > 0:
                return [], q
            if right < 0 < left and turn(places[p], places[q], at) > 0:
                break
        else:
            raise ValueError("an outline could not be followed through its triangles")
        passed = [(p, q)]
        while True:
            r = self.across.get((q, p))
            if r is None:
                raise ValueError("an outline runs outside its triangles")
            if r == b:
                return passed, b
            side = turn(at, end, places[r])
            if side == 0:
                return passed, r
            if side > 0:
                q = r
            else:
                p = r
            passed.append((p, q))

    def lay(self, a, b, kept):
        """Make a line run along edges, answered as the edges it became."""
        laid = []
        while a != b:
            passed, stop = self.crossed(a, b)
            if any((min(edge), max(edge)) in kept for edge in passed):
                raise ValueError("an outline crosses itself and cannot be filled")
            here, there = self.places[a], self.places[stop]
            waiting, spins = passed, 0
            while waiting:
                p, q = waiting.pop(0)
                r, s = self.across[p, q], self.across[q, p]
                one, two = self.places[r], self.places[s]
                # Only a pair bulging outwards all round can be turned.
                if turn(two, self.places[q], one) <= 0 or turn(one, self.places[p], two) <= 0:
                    waiting.append((p, q))
                    spins += 1
                    if spins > 4 * len(waiting) * len(waiting) + 64:
                        raise ValueError("an outline crosses itself and cannot be filled")
                    continue
                spins = 0
                self.flip(p, q)
                if a not in (r, s) and stop not in (r, s) and turn(here, there, one) * turn(here, there, two) < 0:
                    waiting.append((r, s))
            laid.append((a, stop))
            a = stop
        return laid


def constrained(points: torch.Tensor, lines, soft=()) -> tuple[torch.Tensor, list]:
    """Delaunay triangles over places, bent only where a line has to be kept.

    Args:
        points: ``(N, 2)`` places, no two the same.
        lines: ``(a, b)`` numbers of places that must share an edge.
        soft: Lines kept as well where they cross none of the others.

    Returns:
        ``(faces, runs)``: ``(T, 3)`` int64 triangles over everything the places surround, and for each line the edges
        it became, lower number first.

    Raises:
        ValueError: Fewer than three places, places all on one line, or lines that cross.
    """
    import numpy
    from scipy.spatial import Delaunay, QhullError

    places = points.detach().cpu().double().numpy()
    if len(places) < 3:
        raise ValueError("an outline needs at least three corners")
    middle = (places.min(0) + places.max(0)) / 2
    places = (places - middle) / max(1e-300, float(numpy.abs(places - middle).max()))
    held = [tuple(each) for each in places.tolist()]
    if len(places) == 3:
        faces = [(0, 1, 2) if turn(*held) > 0 else (0, 2, 1)]
    else:
        try:
            faces = Delaunay(places).simplices.tolist()
        except QhullError as error:
            raise ValueError("an outline is flat, with nothing inside it") from error
    net = _Net(held, faces)
    net.settle()
    lines = [(int(a), int(b)) for a, b in lines]
    if {a for line in lines for a in line} - net.near.keys():
        raise ValueError("an outline has corners too close together to tell apart")
    kept, bent, runs = set(), [], []
    for number, (a, b) in enumerate([*lines, *soft]):
        try:
            run = [(a, b)] if (a, b) in net.across or (b, a) in net.across else net.lay(a, b, kept)
        except ValueError:
            if number < len(lines):
                raise
            continue
        runs.append([(min(edge), max(edge)) for edge in run])
        kept.update(runs[-1])
        for p, q in run if run != [(a, b)] else ():
            for way in ((p, q), (q, p)):
                if way in net.across:
                    bent += [(way[1], net.across[way]), (net.across[way], way[0])]
    # Back to Delaunay round the lines that were laid.
    spins = 0
    while bent and spins < 400_000:
        spins += 1
        a, b = bent.pop()
        if (min(a, b), max(a, b)) in kept or (a, b) not in net.across or (b, a) not in net.across:
            continue
        c, d = net.across[a, b], net.across[b, a]
        if (_within(held[a], held[b], held[c], held[d]) and turn(held[d], held[b], held[c]) > 0
                and turn(held[c], held[a], held[d]) > 0):
            net.flip(a, b)
            bent += [(a, d), (d, b), (b, c), (c, a)]
    faces = [(a, b, c) for (a, b), c in net.across.items() if a < b and a < c]
    return torch.tensor(faces, dtype=torch.int64).reshape(-1, 3), runs


def enclosed(faces: torch.Tensor, outline: set) -> torch.Tensor:
    """Which triangles an even and odd count of outline edges puts inside.

    Args:
        faces: ``(T, 3)`` triangles from :func:`constrained`.
        outline: Edges of the outline, lower number first.

    Returns:
        ``(T,)`` bool.
    """
    beside: dict = {}
    listed = faces.tolist()
    for index, (a, b, c) in enumerate(listed):
        for edge in ((a, b), (b, c), (c, a)):
            beside.setdefault((min(edge), max(edge)), []).append(index)
    state = [None] * len(listed)
    waiting = []
    for edge, found in beside.items():
        if len(found) == 1 and state[found[0]] is None:
            state[found[0]] = edge in outline
            waiting.append(found[0])
        while waiting:
            index = waiting.pop()
            a, b, c = listed[index]
            for side in ((a, b), (b, c), (c, a)):
                side = (min(side), max(side))
                for other in beside[side]:
                    if state[other] is None:
                        state[other] = state[index] != (side in outline)
                        waiting.append(other)
    return torch.tensor([bool(each) for each in state], dtype=torch.bool)


def fill(points: torch.Tensor, rings, extra=(), soft=()) -> torch.Tensor:
    """Triangles filling closed rings, a ring inside another being a hole.

    Args:
        points: ``(N, 2)`` places.
        rings: Lists of place numbers, each closed from its last to its first.
        extra: ``(a, b)`` lines kept as edges as well.
        soft: Lines kept where they cross none of the others.

    Returns:
        ``(T, 3)`` int64 triangles.
    """
    lines = [(ring[index - 1], ring[index]) for ring in rings for index in range(len(ring))]
    faces, runs = constrained(points, [*lines, *extra], soft)
    outline: set = set()
    for run in runs[:len(lines)]:
        outline ^= set(run)
    return faces[enclosed(faces, outline)]
