"""Closed solids joined, cut and overlapped on their own triangles, by the method of J. Smith, *Towards Topologically
Robust Boundary Operations* (2009), which the Manifold library also follows.
"""

# A tie between two places is broken as if the first solid had grown a hair, or shrunk one where it is cut.

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import planar, topology

__all__ = ["OPERATIONS", "Solid", "combine", "openings", "solid_of", "united"]

#: What two solids can be asked for, with ``(first, second, overlap)`` weights of their insides.
OPERATIONS = {"join": (1, 1, -1), "cut": (1, 0, -1), "overlap": (0, 0, 1)}

#: Pairs looked at in one go.
AT_ONCE = 6_000_000

#: Corners a loop may have to be cut up with the others of its size, over which it is cut up on its own.
SMALL = 12


@dataclass
class Solid:
    """Closed triangles.

    Attributes:
        places: ``(V, 3)`` float64 places.
        faces: ``(F, 3)`` int64 places of each triangle, counter-clockwise seen from outside.
        source: ``(F,)`` int64, a number each triangle keeps through every operation.
        flipped: ``(F,)`` bool, whether it was turned inside out on the way.
    """

    places: torch.Tensor
    faces: torch.Tensor
    source: torch.Tensor
    flipped: torch.Tensor

    def moved(self, device) -> Solid:
        """The same solid on another device."""
        return Solid(*(getattr(self, name).to(device) for name in ("places", "faces", "source", "flipped")))


@dataclass
class _Edges:
    """The edges of a solid, each once.

    Attributes:
        start: ``(E,)`` its lower numbered end.
        end: ``(E,)`` its other end.
        left: ``(E,)`` the triangle that runs along it.
        right: ``(E,)`` the triangle that runs against it.
        of: ``(F, 3)`` the edge on each side of a triangle.
        along: ``(F, 3)`` bool, whether the triangle runs along that edge.
    """

    start: torch.Tensor
    end: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    of: torch.Tensor
    along: torch.Tensor


def _edges(solid: Solid) -> _Edges:
    faces = solid.faces
    count = len(faces)
    starts, ends = faces.reshape(-1), faces[:, [1, 2, 0]].reshape(-1)
    owner = torch.arange(count, device=faces.device).repeat_interleave(3)
    along = starts < ends
    name = torch.minimum(starts, ends) * len(solid.places) + torch.maximum(starts, ends)
    one, two = (torch.nonzero(along).squeeze(1), torch.nonzero(~along).squeeze(1))
    one, two = one[name[one].argsort(stable=True)], two[name[two].argsort(stable=True)]
    if len(one) != len(two) or not bool((name[one] == name[two]).all()):
        raise ValueError("a solid is open")
    of = torch.empty(3 * count, dtype=torch.int64, device=faces.device)
    number = torch.arange(len(one), device=faces.device)
    of[one], of[two] = number, number
    return _Edges(starts[one], ends[one], owner[one], owner[two], of.reshape(-1, 3), along.reshape(-1, 3))


# ---------------------------------------------------------------------------------------------
# Which boxes touch


def _spread(value):
    for shift, mask in ((16, 0x030000FF), (8, 0x0300F00F), (4, 0x030C30C3), (2, 0x09249249)):
        value = (value | (value << shift)) & mask
    return value


class _Boxes:
    """Boxes in a tree four wide."""

    def __init__(self, low, high):
        middle = (low + high) / 2
        first, size = middle.amin(0), (middle.amax(0) - middle.amin(0)).clamp_min(1e-300)
        cell = ((middle - first) / size * 1023).long().clamp(0, 1023)
        self.order = (_spread(cell[:, 0]) | _spread(cell[:, 1]) << 1 | _spread(cell[:, 2]) << 2).argsort()
        self.levels = [(low[self.order], high[self.order])]
        while len(self.levels[-1][0]) > 1:
            self.levels.append(self._above(*self.levels[-1]))

    @staticmethod
    def _above(low, high):
        spare = -len(low) % 4
        if spare:
            low = torch.cat((low, low.new_full((spare, 3), float("inf"))))
            high = torch.cat((high, high.new_full((spare, 3), float("-inf"))))
        return low.reshape(-1, 4, 3).amin(1), high.reshape(-1, 4, 3).amax(1)


def _touching(one: _Boxes, two: _Boxes, flat: bool = False):
    """Every pair of boxes that meet or touch, as ``(first, second)`` numbers.

    Args:
        one: Boxes.
        two: Boxes.
        flat: Compare x and y only.
    """
    device = one.order.device
    axes = 2 if flat else 3
    deep = [len(one.levels) - 1, len(two.levels) - 1]
    pairs = torch.zeros((1, 2), dtype=torch.int64, device=device)
    # What each pair opens into on the way down.
    none, four = torch.zeros(1, dtype=torch.int64, device=device), torch.arange(4, device=device)
    while deep != [0, 0]:
        below = [max(0, each - 1) for each in deep]
        child = torch.cartesian_prod(four if deep[0] else none, four if deep[1] else none)
        grow = torch.tensor([4 if deep[0] else 1, 4 if deep[1] else 1], device=device)
        (low_one, high_one), (low_two, high_two) = one.levels[below[0]], two.levels[below[1]]
        kept = []
        for part in pairs.split(AT_ONCE // len(child)):
            a, b = (part[:, None] * grow + child).reshape(-1, 2).unbind(-1)
            real = (a < len(low_one)) & (b < len(low_two))
            a, b = a[real], b[real]
            meet = (low_one[a, :axes] <= high_two[b, :axes]).all(-1) & (low_two[b, :axes] <= high_one[a, :axes]).all(-1)
            kept.append(torch.stack((a[meet], b[meet]), -1))
        pairs, deep = torch.cat(kept), below
    return one.order[pairs[:, 0]], two.order[pairs[:, 1]]


# ---------------------------------------------------------------------------------------------
# Comparisons that agree


def _between(low, high, x):
    """The other two numbers of a line at ``x``, measured from its nearer end."""
    from_low, from_high = x - low[:, 0], x - high[:, 0]
    way = high - low
    near = from_low.abs() < from_high.abs()
    share = torch.where(near, from_low, from_high) / way[:, 0]
    made = share[:, None] * way[:, 1:] + torch.where(near[:, None], low[:, 1:], high[:, 1:])
    fine = share.isfinite() & way[:, 1:].isfinite().all(-1)
    return torch.where(fine[:, None], made, low[:, 1:])


def _crossing(a_low, a_high, b_low, b_high):
    """Where two lines over the same span of x meet in y, as ``(x, y, z of a, z of b)``."""
    low, high = b_low[:, 1] - a_low[:, 1], b_high[:, 1] - a_high[:, 1]
    near = low.abs() < high.abs()
    share = torch.where(near, low, high) / (low - high)
    share = torch.where(share.isfinite(), share, 0.0)
    x = share * (a_high[:, 0] - a_low[:, 0]) + torch.where(near, a_low[:, 0], a_high[:, 0])
    a_rise, b_rise = a_high[:, 1] - a_low[:, 1], b_high[:, 1] - b_low[:, 1]
    use = a_rise.abs() < b_rise.abs()
    y = share * torch.where(use, a_rise, b_rise) + torch.where(
        near, torch.where(use, a_low[:, 1], b_low[:, 1]), torch.where(use, a_high[:, 1], b_high[:, 1]))
    a_z = share * (a_high[:, 2] - a_low[:, 2]) + torch.where(near, a_low[:, 2], a_high[:, 2])
    b_z = share * (b_high[:, 2] - b_low[:, 2]) + torch.where(near, b_low[:, 2], b_high[:, 2])
    return torch.stack((x, y, a_z, b_z), -1)


def _below(p, q, way):
    """Whether ``p`` lies below ``q``, a tie going by which way ``p`` is nudged."""
    return torch.where(p == q, way < 0, p < q)


class _Ends:
    """The two ends of the span two things share, picked up as they are found."""

    def __init__(self, count: int, *widths, device):
        self.many = torch.zeros(count, dtype=torch.int64, device=device)
        self.on = torch.zeros(count, dtype=torch.bool, device=device)
        self.held = [torch.zeros((count, 2, width), dtype=torch.float64, device=device) for width in widths]

    def offer(self, sign, fine, *values):
        """One end or the other must lie over, but not both."""
        take = fine & (self.many < 2) & ((self.many == 0) | ((sign != 0) != self.on))
        rows = torch.nonzero(take).squeeze(1)
        self.on[rows] = sign[rows] != 0
        for held, value in zip(self.held, values):
            held[rows, self.many[rows]] = value[rows]
        self.many[rows] += 1


class _Meeting:
    """Where the parts of one solid pass those of another. ``grow`` is 1 or -1, which way the first is nudged."""

    def __init__(self, first: Solid, second: Solid, grow: float):
        self.solids = first, second
        self.places = first.places, second.places
        self.edges = _edges(first), _edges(second)
        way = topology.face_normals(first.places, first.faces)
        weights = topology.corner_angles(first.places, first.faces)
        normal = torch.zeros_like(first.places)
        normal.index_add_(0, first.faces.reshape(-1), (way[:, None] * weights[..., None]).reshape(-1, 3))
        self.nudge = torch.nn.functional.normalize(normal, dim=-1) * float(grow)

    def spot_edge(self, spot, edge, swapped: bool):
        """Whether an edge passes above a corner in y, ``(sign, y and z on the edge)``. ``swapped``: the edge is the first solid's."""
        points, lines = (self.places[1], self.places[0]) if swapped else self.places
        held = self.edges[0 if swapped else 1]
        start, end = held.start[edge], held.end[edge]
        at = points[spot]
        if swapped:
            sign = _below(lines[start, 0], at[:, 0], self.nudge[start, 0]).long() - _below(lines[end, 0], at[:, 0], self.nudge[end, 0]).long()
        else:
            sign = _below(at[:, 0], lines[end, 0], self.nudge[spot, 0]).long() - _below(at[:, 0], lines[start, 0], self.nudge[spot, 0]).long()
        rest = _between(lines[start], lines[end], at[:, 0])
        rest = torch.where((sign != 0)[:, None], rest, torch.nan)
        if swapped:
            near = (lines[start] - at).square().sum(-1) < (lines[end] - at).square().sum(-1)
            over = _below(rest[:, 0], at[:, 1], torch.where(near, self.nudge[start, 1], self.nudge[end, 1]))
        else:
            over = _below(at[:, 1], rest[:, 0], self.nudge[spot, 1])
        return torch.where(over, sign, 0), rest

    def edge_edge(self, one, two):
        """Whether an edge of the second solid passes above one of the first in z, ``(sign, x, y, z on one, z on two)``."""
        first, second = self.edges
        ends = _Ends(len(one), 3, 3, device=one.device)
        total = torch.zeros(len(one), dtype=torch.int64, device=one.device)
        for step, spot in ((-1, first.start[one]), (1, first.end[one])):
            sign, rest = self.spot_edge(spot, two, False)
            fine = rest[:, 0].isfinite()
            total += torch.where(fine, sign * step, 0)
            at = self.places[0][spot]
            ends.offer(sign, fine, at, torch.cat((at[:, :1], rest), -1))
        for step, spot in ((-1, second.start[two]), (1, second.end[two])):
            sign, rest = self.spot_edge(spot, one, True)
            fine = rest[:, 0].isfinite()
            total += torch.where(fine, sign * step, 0)
            at = self.places[1][spot]
            ends.offer(sign, fine, torch.cat((at[:, :1], rest), -1), at)
        a, b = ends.held
        made = _crossing(a[:, 0], a[:, 1], b[:, 0], b[:, 1])
        start, end = first.start[one], first.end[one]
        near = (self.places[0][start] - made[:, :3]).square().sum(-1) < (self.places[0][end] - made[:, :3]).square().sum(-1)
        over = _below(made[:, 2], made[:, 3], torch.where(near, self.nudge[start, 2], self.nudge[end, 2]))
        made = torch.where((total != 0)[:, None], made, torch.nan)
        return torch.where(over, total, 0), made

    def spot_face(self, spot, face, swapped: bool):
        """Whether a triangle passes above a corner in z, ``(sign, z on the triangle)``. ``swapped``: the triangle is the first solid's."""
        held = self.edges[0 if swapped else 1]
        points, corners = (self.places[1], self.places[0]) if swapped else self.places
        at = points[spot]
        ends = _Ends(len(spot), 3, device=spot.device)
        total = torch.zeros(len(spot), dtype=torch.int64, device=spot.device)
        best = torch.full((len(spot),), torch.inf, dtype=torch.float64, device=spot.device)
        nearest = torch.zeros_like(spot)
        for side in range(3):
            edge, along = held.of[face, side], held.along[face, side]
            if swapped:
                corner = held.start[edge]
                away = (at - corners[corner]).square().sum(-1)
                nearest, best = torch.where(away < best, corner, nearest), torch.minimum(best, away)
            sign, rest = self.spot_edge(spot, edge, swapped)
            fine = rest[:, 0].isfinite()
            total += torch.where(fine, torch.where(along != swapped, -sign, sign), 0)
            ends.offer(sign, fine, torch.cat((rest, rest[:, 1:]), -1))
        lines = ends.held[0]
        z = _between(lines[:, 0], lines[:, 1], at[:, 1])[:, 0]
        if swapped:
            over = _below(z, at[:, 2], self.nudge[nearest, 2])
        else:
            over = _below(at[:, 2], z, self.nudge[spot, 2])
        return torch.where(over, total, 0), torch.where(total != 0, z, torch.nan)

    def edge_face(self, edge, face, swapped: bool):
        """Whether an edge passes through a triangle, ``(sign, place)``. ``swapped``: the triangle is the first solid's."""
        lines, sheets = (self.edges[1], self.edges[0]) if swapped else self.edges
        points = self.places[1 if swapped else 0]
        ends = _Ends(len(edge), 3, 3, device=edge.device)
        total = torch.zeros(len(edge), dtype=torch.int64, device=edge.device)
        for first, spot in ((True, lines.start[edge]), (False, lines.end[edge])):
            sign, z = self.spot_face(spot, face, swapped)
            fine = z.isfinite()
            total += torch.where(fine, sign if first != swapped else -sign, 0)
            at = points[spot][:, [0, 2, 1]]
            ends.offer(sign, fine, at, torch.stack((at[:, 0], z, at[:, 2]), -1))
        for side in range(3):
            other, along = sheets.of[face, side], sheets.along[face, side]
            sign, made = self.edge_edge(other, edge) if swapped else self.edge_edge(edge, other)
            fine = made[:, 0].isfinite()
            total -= torch.where(fine, torch.where(along, sign, -sign), 0)
            on_first, on_second = made[:, [0, 2, 1]], made[:, [0, 3, 1]]
            ends.offer(sign, fine, *((on_second, on_first) if swapped else (on_first, on_second)))
        a, b = ends.held
        made = _crossing(a[:, 0], a[:, 1], b[:, 0], b[:, 1])
        return total, made[:, [0, 2, 1]]

    def crossings(self, swapped: bool):
        """Every place an edge of one solid passes through the other, ``(edge, triangle, sign, place)``."""
        lines, points = self.edges[1 if swapped else 0], self.places[1 if swapped else 0]
        sheet = self.solids[0 if swapped else 1]
        corner = sheet.places[sheet.faces]
        start, end = points[lines.start], points[lines.end]
        edges, faces = _touching(_Boxes(torch.minimum(start, end), torch.maximum(start, end)), _Boxes(corner.amin(1), corner.amax(1)))
        found = []
        for edge, face in zip(edges.split(AT_ONCE // 8), faces.split(AT_ONCE // 8)):
            sign, made = self.edge_face(edge, face, swapped)
            on = sign != 0
            found.append((edge[on], face[on], sign[on], made[on]))
        return [torch.cat(each) for each in zip(*found)] if found else [edges, faces, edges, points[:0]]

    def inside(self, swapped: bool, crossed):
        """How many times each corner of one solid lies inside the other."""
        lines, points = self.edges[1 if swapped else 0], self.places[1 if swapped else 0]
        sheet = self.solids[0 if swapped else 1]
        # Corners joined by an edge nothing passes through share an answer.
        free = torch.ones(len(lines.start), dtype=torch.bool, device=points.device)
        free[crossed] = False
        group = topology.union_find(len(points), lines.start[free], lines.end[free])
        names, group = torch.unique(group, return_inverse=True)
        asked = torch.full((len(names),), len(points), dtype=torch.int64, device=points.device)
        asked.scatter_reduce_(0, group, torch.arange(len(points), device=points.device), "amin")
        corner = sheet.places[sheet.faces]
        spots, faces = _touching(_Boxes(points[asked], points[asked]), _Boxes(corner.amin(1), corner.amax(1)), flat=True)
        total = torch.zeros(len(asked), dtype=torch.int64, device=points.device)
        for spot, face in zip(spots.split(AT_ONCE // 4), faces.split(AT_ONCE // 4)):
            sign, _ = self.spot_face(asked[spot], face, swapped)
            total.index_add_(0, spot, -sign if swapped else sign)
        return total[group]


# ---------------------------------------------------------------------------------------------
# Putting the answer together


def _paired(group, place, first, spot):
    """Ends on the same line joined into pieces, each start with the end that follows it.

    Args:
        group: ``(n,)`` the line each end lies on.
        place: ``(n,)`` how far along it is.
        first: ``(n,)`` bool, whether it starts a piece.
        spot: ``(n,)`` its corner in the answer.

    Returns:
        ``(line, start, end)`` of each piece.
    """
    made = []
    for which in (first, ~first):
        rows = torch.nonzero(which).squeeze(1)
        rows = rows[place[rows].argsort(stable=True)]
        made.append(rows[group[rows].argsort(stable=True)])
    one, two = made
    if len(one) != len(two) or not bool((group[one] == group[two]).all()):
        raise ValueError("the solids could not be told apart where they meet")
    return group[one], spot[one], spot[two]


def combine(first: Solid, second: Solid, operation: str) -> Solid:
    """Two solids as one.

    Args:
        first: A closed solid.
        second: A closed solid.
        operation: One of :data:`OPERATIONS`.

    Returns:
        A closed solid, empty where nothing is left.

    Raises:
        ValueError: A solid is open.
    """
    keep_first, keep_second, weight = OPERATIONS[operation]
    device = first.places.device
    meeting = _Meeting(first, second, 1.0 if operation == "join" else -1.0)
    solids = first, second
    crossings = [meeting.crossings(swapped) for swapped in (False, True)]
    kept = [base + weight * meeting.inside(swapped, crossings[index][0])
            for index, (swapped, base) in enumerate(((False, keep_first), (True, keep_second)))]
    # The corners of the answer: those kept, as often as they are kept, then the new ones.
    places, begins, so_far = [], [], 0
    for index in range(2):
        many = kept[index].abs()
        begins.append(so_far + many.cumsum(0) - many)
        places.append(solids[index].places.repeat_interleave(many, 0))
        so_far += int(many.sum())
    new = []
    for edge, face, sign, made in crossings:
        many = (weight * sign).abs()
        new.append(so_far + many.cumsum(0) - many)
        places.append(made.repeat_interleave(many, 0))
        so_far += int(many.sum())
    places = torch.cat(places)
    sheets = len(first.faces)
    rims = []  # (triangle, start, end), the triangles of the second solid after those of the first
    joints = []  # (line where two triangles meet, which end, corner)
    for index in range(2):
        edge, face, sign, _ = crossings[index]
        lines, solid = meeting.edges[index], solids[index]
        sign = weight * sign
        many = sign.abs()
        rows = torch.repeat_interleave(torch.arange(len(edge), device=device), many)
        spot = new[index][rows] + torch.arange(len(rows), device=device) - torch.repeat_interleave(many.cumsum(0) - many, many)
        starts = sign[rows] < 0
        for sides, turned in ((lines.right, index == 1), (lines.left, index == 0)):
            own, other = sides[edge[rows]], face[rows]
            pair = (own, other) if index == 0 else (other, own)
            joints.append((pair[0] * len(second.faces) + pair[1], starts != turned, spot))
        # The parts of an edge that are left between the places something passed through it.
        cut = torch.zeros(len(lines.start), dtype=torch.bool, device=device)
        cut[edge] = True
        ends = [(edge[rows], starts, spot)]
        for corner, begin in ((lines.start, True), (lines.end, False)):
            held = torch.nonzero(cut).squeeze(1)
            value = kept[index][corner[held]]
            again = torch.repeat_interleave(torch.arange(len(held), device=device), value.abs())
            step = torch.arange(len(again), device=device) - torch.repeat_interleave(value.abs().cumsum(0) - value.abs(), value.abs())
            ends.append((held[again], (value[again] > 0) == begin, begins[index][corner[held[again]]] + step))
        line, first_, spot = (torch.cat(each) for each in zip(*ends))
        way = solid.places[lines.end[line]] - solid.places[lines.start[line]]
        line, start, end = _paired(line, (places[spot] * way).sum(-1), first_, spot)
        base = sheets * index
        rims += [(base + lines.left[line], start, end), (base + lines.right[line], end, start)]
        # The edges nothing passed through.
        held = torch.nonzero(~cut).squeeze(1)
        value = kept[index][lines.start[held]]
        again = torch.repeat_interleave(torch.arange(len(held), device=device), value.abs())
        step = torch.arange(len(again), device=device) - torch.repeat_interleave(value.abs().cumsum(0) - value.abs(), value.abs())
        line, back = held[again], value[again] < 0
        start, end = begins[index][lines.start[line]] + step, begins[index][lines.end[line]] + step
        start, end = torch.where(back, end, start), torch.where(back, start, end)
        rims += [(base + lines.left[line], start, end), (base + lines.right[line], end, start)]
    line, starts, spot = (torch.cat(each) for each in zip(*joints))
    if len(line):
        names, group = torch.unique(line, return_inverse=True)
        low, high = (torch.full((len(names), 3), value, dtype=torch.float64, device=device) for value in (torch.inf, -torch.inf))
        index = group[:, None].expand(-1, 3)
        low.scatter_reduce_(0, index, places[spot], "amin")
        high.scatter_reduce_(0, index, places[spot], "amax")
        longest = (high - low).argmax(-1)
        group, start, end = _paired(group, places[spot, longest[group]], starts, spot)
        rims += [(names[group] // len(second.faces), start, end), (sheets + names[group] % len(second.faces), end, start)]
    face, start, end = (torch.cat(each) for each in zip(*rims))
    solid = start != end
    return _tidied(_filled(places, face[solid], start[solid], end[solid], first, second, operation == "cut"))


def _laid_flat(places, way):
    """Places seen square on from the end of their own direction, as ``(..., 2)``."""
    axis = way.abs().argmax(-1)
    one, two = (axis + 1) % 3, (axis + 2) % 3
    back = way.gather(-1, axis[..., None])[..., 0] < 0
    one, two = torch.where(back, two, one), torch.where(back, one, two)
    index = torch.stack((one, two), -1)[:, None].expand(-1, places.shape[1], -1)
    return places.gather(-1, index)


def _filled(places, face, start, end, first: Solid, second: Solid, turned: bool) -> Solid:
    """Triangles inside the loops each old triangle was left with."""
    device = places.device
    order = face.argsort(stable=True)
    face, start, end = face[order], start[order], end[order]
    owner, many = torch.unique_consecutive(face, return_counts=True)
    begin = many.cumsum(0) - many
    corners = torch.cat((first.places[first.faces], second.places[second.faces]))
    way = torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    if turned:
        way[len(first.faces):] *= -1
    faces, owners, hard = [], [], [torch.nonzero(many > SMALL).squeeze(1)]
    for size in range(3, SMALL + 1):
        chosen = torch.nonzero(many == size).squeeze(1)
        for part in chosen.split(max(1, AT_ONCE // size ** 3)):
            rows = begin[part][:, None] + torch.arange(size, device=device)
            ring, fine = _followed(start[rows], end[rows])
            hard.append(part[~fine])
            part, ring = part[fine], ring[fine]
            if size > 3:
                ring = _clipped(ring, _laid_flat(places[ring], way[owner[part]]))
            faces.append(ring.reshape(-1, 3))
            owners.append(owner[part].repeat_interleave(size - 2))
    for index in torch.cat(hard).tolist():
        rows = slice(int(begin[index]), int(begin[index] + many[index]))
        made = _cut_up(places, start[rows], end[rows], way[owner[index]])
        faces.append(made)
        owners.append(owner[index].expand(len(made)))
    faces, owners = torch.cat(faces), torch.cat(owners)
    used, faces = torch.unique(faces, return_inverse=True)
    source = torch.cat((first.source, second.source))[owners]
    flipped = torch.cat((first.flipped, second.flipped ^ turned))[owners]
    return Solid(places[used], faces, source, flipped)


def _tidied(solid: Solid) -> Solid:
    """A solid with corners too close to tell apart made one, and sheets folded flat on each other taken out."""
    if not len(solid.faces):
        return solid
    places, faces = solid.places, solid.faces
    least = float((places.amax(0) - places.amin(0)).max()) * 2e-7
    starts, ends = faces.reshape(-1), faces[:, [1, 2, 0]].reshape(-1)
    short = (starts < ends) & ((places[starts] - places[ends]).square().sum(-1) < least * least)
    if bool(short.any()):
        faces = topology.union_find(len(places), starts[short], ends[short])[faces]
    whole = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    # Two triangles on the same three corners, one facing each way.
    names, index = torch.unique(torch.where(whole[:, None], faces.sort(-1).values, -1), dim=0, return_inverse=True)
    even = ((faces[:, 1] > faces[:, 0]).long() + (faces[:, 2] > faces[:, 1]).long() + (faces[:, 0] > faces[:, 2]).long()) == 2
    total = torch.zeros(len(names), dtype=torch.int64, device=faces.device).index_add_(0, index, torch.where(even, 1, -1))
    count = torch.bincount(index, minlength=len(names))
    whole &= ~((count[index] == 2) & (total[index] == 0))
    used, faces = torch.unique(faces[whole], return_inverse=True)
    return Solid(places[used], faces, solid.source[whole], solid.flipped[whole])


def _followed(start, end):
    """Edges in the order they are met, as ``(corners, whole)``, ``whole`` where one loop takes in all of them."""
    size = start.shape[1]
    ring, left = [start[:, 0]], torch.ones_like(start, dtype=torch.bool)
    left[:, 0] = False
    here, fine = end[:, 0], torch.ones(len(start), dtype=torch.bool, device=start.device)
    for _ in range(size - 1):
        found = (start == here[:, None]) & left
        fine &= found.sum(-1) == 1
        index = found.long().argmax(-1, keepdim=True)
        ring.append(here)
        left.scatter_(1, index, False)
        here = end.gather(1, index)[:, 0]
    return torch.stack(ring, -1), fine & (here == start[:, 0])


def _clipped(ring, flat):
    """Loops of one size cut into triangles, the best shaped corner taken off each time.

    Args:
        ring: ``(loops, corners)`` numbers.
        flat: ``(loops, corners, 2)`` places, the inside on the left.

    Returns:
        ``(loops, corners - 2, 3)`` numbers.
    """
    made = []
    size = ring.shape[1]

    def side(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

    while size > 3:
        a, b, c = flat.roll(1, 1), flat, flat.roll(-1, 1)
        area = side(a, b, c)
        long = (b - a).square().sum(-1) + (c - b).square().sum(-1) + (a - c).square().sum(-1)
        shape = area / long.clamp_min(1e-300)
        others = flat[:, None]
        pa, pb, pc = a[:, :, None], b[:, :, None], c[:, :, None]
        within = (side(pa, pb, others) >= 0) & (side(pb, pc, others) >= 0) & (side(pc, pa, others) >= 0)
        own = (others == pa).all(-1) | (others == pb).all(-1) | (others == pc).all(-1)
        number = torch.arange(size, device=ring.device)
        away = (number[None] - number[:, None]) % size
        blocked = (within & ~own & (away > 1) & (away < size - 1)).any(-1)
        index = torch.where(blocked, shape - 4, shape).argmax(-1)
        rows = torch.arange(len(ring), device=ring.device)
        made.append(torch.stack((ring[rows, (index - 1) % size], ring[rows, index], ring[rows, (index + 1) % size]), -1))
        keep = number != index[:, None]
        size -= 1
        ring, flat = ring[keep].reshape(-1, size), flat[keep].reshape(-1, size, 2)
    made.append(ring)
    return torch.stack(made, 1)


def _cut_up(places, start, end, way):
    """The loops of one triangle cut into triangles, however many there are."""
    used, index = torch.unique(torch.cat((start, end)), return_inverse=True)
    flat = _laid_flat(places[used][None], way[None])[0].cpu()
    index = index.cpu()
    pairs = list(zip(index[:len(start)].tolist(), index[len(start):].tolist()))
    # Two edges running against each other close on themselves.
    against: dict = {}
    for pair in pairs:
        against[pair] = against.get(pair, 0) + 1
    pairs = [(a, b) for (a, b), count in against.items() for _ in range(max(0, count - against.get((b, a), 0)))]
    if not pairs:
        return start.new_zeros((0, 3))
    try:
        faces, runs = planar.constrained(flat, pairs)
        outline: set = set()
        for run in runs:
            outline ^= set(run)
        faces = faces[planar.enclosed(faces, outline)]
        sides = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])).tolist()
        seen = {}
        for a, b in sides:
            if (b, a) in seen:
                del seen[b, a]
            else:
                seen[a, b] = True
        if seen.keys() == set(pairs) and len(seen) == len(pairs):
            return used[faces.to(used.device)]
    except ValueError:
        pass
    return used[_forced(flat, pairs).to(used.device)]


def _forced(flat, pairs):
    """Loops cut into triangles whether or not they lie flat, every edge used once."""
    spots = flat.tolist()
    out: dict = {}
    for a, b in pairs:
        out.setdefault(a, []).append(b)
    rings = []
    while out:
        begin = next(iter(out))
        ring, here = [begin], begin
        while True:
            choices = out[here]
            if len(choices) > 1 and len(ring) > 1:
                back = spots[ring[-2]]
                at = spots[here]

                def swing(b):
                    import math

                    turned = math.atan2(back[1] - at[1], back[0] - at[0]) - math.atan2(spots[b][1] - at[1], spots[b][0] - at[0])
                    return turned % (2 * math.pi)

                following = min(choices, key=swing)
            else:
                following = choices[0]
            choices.remove(following)
            if not choices:
                del out[here]
            here = following
            if here == begin:
                break
            ring.append(here)
        rings.append(ring)
    rings = [ring for ring in rings if len(ring) > 2]
    if not rings:
        return torch.zeros((0, 3), dtype=torch.int64)

    def area(ring):
        return sum(spots[ring[index - 1]][0] * spots[ring[index]][1] - spots[ring[index]][0] * spots[ring[index - 1]][1] for index in range(len(ring))) / 2

    outer = [ring for ring in rings if area(ring) >= 0] or [max(rings, key=lambda ring: abs(area(ring)))]
    for hole in sorted((ring for ring in rings if not any(ring is each for each in outer)), key=lambda ring: -max(spots[each][0] for each in ring)):
        # A hole is joined to the nearest corner of a loop by a cut run both ways.
        best = min(((spots[a][0] - spots[b][0]) ** 2 + (spots[a][1] - spots[b][1]) ** 2, which, i, j)
                   for which, ring in enumerate(outer) for i, a in enumerate(ring) for j, b in enumerate(hole))
        _, which, i, j = best
        ring = outer[which]
        outer[which] = ring[:i + 1] + hole[j:] + hole[:j + 1] + ring[i:]
    made = []
    for ring in outer:
        held = torch.tensor(ring)[None]
        made.append(held if len(ring) == 3 else _clipped(held, flat[held]).reshape(-1, 3))
    return torch.cat(made)


# ---------------------------------------------------------------------------------------------
# What goes in


def openings(faces: torch.Tensor, count: int) -> int:
    """How many edges have no triangle on their other side."""
    starts, ends = faces.reshape(-1), faces[:, [1, 2, 0]].reshape(-1)
    name = torch.minimum(starts, ends) * count + torch.maximum(starts, ends)
    names, index = torch.unique(name, return_inverse=True)
    total = torch.zeros(len(names), dtype=torch.int64, device=faces.device)
    total.index_add_(0, index, torch.where(starts < ends, 1, -1))
    return int(total.abs().sum())


def solid_of(places: torch.Tensor, faces: torch.Tensor, source: torch.Tensor | None = None) -> tuple[Solid, int]:
    """Triangles as a solid, corners standing together shared.

    Args:
        places: ``(V, 3)`` places.
        faces: ``(F, 3)`` places of each triangle.
        source: ``(F,)`` numbers to keep through every operation, their own order where ``None``.

    Returns:
        ``(solid, open)``: the solid, and how many of its edges are open.
    """
    source = torch.arange(len(faces), device=faces.device) if source is None else source
    places = places.double()
    size = float((places.amax(0) - places.amin(0)).max()) if len(places) else 1.0
    found = None
    for apart in (0.0, 1e-7 * size, 1e-5 * size):
        spots = places if apart == 0 else (places / apart).round()
        _, index = torch.unique(spots, dim=0, return_inverse=True)
        count = int(index.max()) + 1 if len(index) else 0
        first = torch.full((count,), len(places), dtype=torch.int64, device=places.device)
        first.scatter_reduce_(0, index, torch.arange(len(places), device=places.device), "amin")
        held = index[faces]
        solid = (held[:, 0] != held[:, 1]) & (held[:, 1] != held[:, 2]) & (held[:, 2] != held[:, 0])
        held = held[solid]
        gaps = openings(held, count)
        if found is None or gaps < found[1]:
            found = Solid(places[first], held, source[solid], torch.zeros(len(held), dtype=torch.bool, device=faces.device)), gaps
        if not gaps:
            break
    return found


def united(solid: Solid) -> Solid:
    """A solid whose own pieces no longer run through each other, one turned inside out being a hollow."""
    group = topology.union_find(len(solid.places), solid.faces[:, [0, 1]].reshape(-1), solid.faces[:, [1, 2]].reshape(-1))
    names, piece = torch.unique(group[solid.faces[:, 0]], return_inverse=True)
    count = len(names)
    a, b, c = (solid.places[solid.faces[:, index]] for index in range(3))
    size = torch.zeros(count, dtype=torch.float64, device=a.device).index_add_(0, piece, (a * torch.linalg.cross(b, c)).sum(-1))
    if bool((size <= 0).all()):
        solid = Solid(solid.places, solid.faces.flip(-1), solid.source, ~solid.flipped)
        size = -size
    if count == 1:
        return solid
    low, high = (torch.full((count, 3), value, dtype=torch.float64, device=a.device) for value in (torch.inf, -torch.inf))
    index = piece[:, None].expand(-1, 3)
    for corner in (a, b, c):
        low.scatter_reduce_(0, index, corner, "amin")
        high.scatter_reduce_(0, index, corner, "amax")
    order = size.argsort(descending=True).tolist()
    first, second = _touching(_Boxes(low, high), _Boxes(low, high))
    beside: dict = {}
    for one, two in zip(first.tolist(), second.tolist()):
        if one != two:
            beside.setdefault(one, set()).add(two)
    sizes, low, high = size.tolist(), low.tolist(), high.tolist()
    owner: dict = {}
    for each in reversed(order):
        if sizes[each] < 0:
            round_ = [other for other in beside.get(each, ()) if sizes[other] > 0
                      and all(low[other][axis] <= low[each][axis] and high[each][axis] <= high[other][axis] for axis in range(3))]
            if round_:
                owner[each] = min(round_, key=lambda other: sizes[other])
    # Pieces that touch nothing in a layer go into it, and each layer is joined to those before.
    layer: dict = {}
    for each in order:
        if each not in owner:
            taken = {layer[other] for other in beside.get(each, ()) if other in layer}
            layer[each] = next(number for number in range(len(taken) + 1) if number not in taken)
    for each, held in owner.items():
        layer[each] = layer[held]
    of = torch.tensor([layer[each] for each in range(count)], device=piece.device)[piece]
    made = None
    for number in range(max(layer.values()) + 1):
        chosen = of == number
        part = Solid(solid.places, solid.faces[chosen], solid.source[chosen], solid.flipped[chosen])
        used, faces = torch.unique(part.faces, return_inverse=True)
        part = Solid(solid.places[used], faces, part.source, part.flipped)
        made = part if made is None else combine(made, part, "join")
    return made
