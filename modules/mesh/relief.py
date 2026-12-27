"""Flat outlines raised into solids with shaped edges.

Outlines are rings as `outline.trace` answers them, in units where x runs right and y up. The solid is centred on z = 0
with its face towards +z.
"""

from __future__ import annotations

import math

import torch

from . import outline, planar
from .build import Built, creased, joined

__all__ = ["BEVELS", "FACE", "BACK", "BEVEL", "SIDES", "inset", "raised"]

#: Edge shapes a solid can have.
BEVELS = ("round", "flat", "cove", "chisel")

#: Which part of a solid a triangle belongs to.
FACE, BACK, BEVEL, SIDES = 0, 1, 2, 3

#: Distances worked out at once.
AT_ONCE = 60_000_000


def _profile(shape: str, steps: int) -> list[tuple[float, float, float]]:
    """``(inwards, up, slope)`` from the outline to the face, each from 0 to 1, the slope an angle from flat."""
    if shape in ("flat", "chisel"):
        return [(0.0, 0.0, math.pi / 4), (1.0, 1.0, math.pi / 4)]
    made = []
    for index in range(max(1, int(steps)) + 1):
        turn = math.pi / 2 * index / max(1, int(steps))
        made.append((1 - math.cos(turn), math.sin(turn), math.pi / 2 - turn) if shape == "round"
                    else (math.sin(turn), 1 - math.cos(turn), turn))
    return made


class _Sides:
    """The straight pieces round an outline, and how far places lie from them."""

    def __init__(self, rings, device):
        self.start = torch.cat(rings).to(device)
        self.way = torch.cat([ring.roll(-1, 0) for ring in rings]).to(device) - self.start
        self.square = self.way.square().sum(-1).clamp_min(1e-300)

    def near(self, spots):
        """``(distance, piece)`` for ``(count, 2)`` places, the distance below 0 outside."""
        far, which = [], []
        for part in spots.split(max(1, AT_ONCE // len(self.start) // 8)):
            gap = part[:, None] - self.start
            along = ((gap * self.way).sum(-1) / self.square).clamp(0, 1)
            away = (gap - along[..., None] * self.way).square().sum(-1)
            best = away.min(-1)
            over = (gap[..., 1] < 0) != (gap[..., 1] < self.way[..., 1])
            left = (self.way[:, 0] * gap[..., 1] - self.way[:, 1] * gap[..., 0]) * self.way[:, 1].sign()
            inside = (over & (left > 0)).sum(-1) % 2 == 1
            far.append(best.values.sqrt() * torch.where(inside, 1.0, -1.0))
            which.append(best.indices)
        return torch.cat(far), torch.cat(which)

    def from_piece(self, spots, piece):
        """``(distance, direction)`` from one piece to each place."""
        gap = spots - self.start[piece]
        way = self.way[piece]
        along = ((gap * way).sum(-1) / self.square[piece]).clamp(0, 1)
        gap = gap - along[:, None] * way
        far = gap.norm(dim=-1)
        return far, gap / far[:, None].clamp_min(1e-300)


def inset(rings: list[torch.Tensor], sides: _Sides, levels: list[float], detail: int, step=None):
    """Lines running inside an outline at set distances.

    Args:
        rings: One solid piece: its outer ring and its holes.
        sides: The same as pieces.
        levels: Distances from the outline, rising.
        detail: Cells along the longest side of the piece.
        step: Called between portions of work.

    Returns:
        The rings at each level.
    """
    device = sides.start.device
    low, high = torch.cat(rings).amin(0), torch.cat(rings).amax(0)
    gap = min(b - a for a, b in zip((0.0, *levels), levels))
    span = float((high - low).max())
    cell = max(min(gap / 3, span / 400), span / max(400, int(detail)))
    block = 8
    shape = [-(-int(math.ceil(float(each) / cell) + 3) // block) * block + 1 for each in (high - low).tolist()]
    corner = low - cell * 1.5
    most = levels[-1] + cell * 3
    # Blocks far from the outline are filled in whole.
    spots = torch.stack(torch.meshgrid(*(torch.arange((size - 1) // block, device=device) for size in shape), indexing="ij"), -1)
    middle = corner.to(device) + (spots.reshape(-1, 2) * block + block / 2) * cell
    far, _ = sides.near(middle)
    rough = far.reshape(spots.shape[:2])
    held = rough.repeat_interleave(block, 0).repeat_interleave(block, 1)
    held = torch.nn.functional.pad(held[None], (0, 1, 0, 1), mode="replicate")[0].clone()
    held = torch.where(held > 0, held.new_tensor(levels[-1] * 4 + cell * 8), held.new_tensor(-cell))
    reach = block * cell * 0.75
    used = torch.nonzero((far > -reach - cell) & (far < most + reach)).squeeze(1)
    inside = torch.stack(torch.meshgrid(*(torch.arange(block + 1, device=device),) * 2, indexing="ij"), -1).reshape(-1, 2)
    base = spots.reshape(-1, 2)[used] * block
    for part in base.split(max(1, AT_ONCE // len(sides.start) // 8 // len(inside))):
        nodes = (part[:, None] + inside).reshape(-1, 2)
        away, _ = sides.near(corner.to(device) + nodes * cell)
        held[nodes[:, 0], nodes[:, 1]] = away
        if step is not None:
            step()
    lines = []
    for level in levels:
        found = [outline.simplified(ring, cell * 0.08) for ring in outline.trace(held.T, level, corner.tolist(), cell)]
        lines.append([ring for ring in found if len(ring) > 2 and abs(outline.area(ring)) > (2 * cell) ** 2])
    return lines


def _ridges(rings, sides: _Sides, bend: float, detail: int = 700):
    """The middle lines of a solid piece, where its nearest sides are two at once.

    Args:
        rings: Its outer ring and its holes.
        sides: The same as pieces.
        bend: Degrees two sides must differ in direction to meet in a ridge.
        detail: Places laid along the longest side to find them.

    Returns:
        ``(M, 3)`` lines, each ``(x, y, distance)``.
    """
    span = float((torch.cat(rings).amax(0) - torch.cat(rings).amin(0)).max())
    apart = span / detail
    laid = []
    for ring in rings:
        way = ring.roll(-1, 0) - ring
        many = (way.norm(dim=-1) / apart).ceil().long().clamp_min(1)
        index = torch.repeat_interleave(torch.arange(len(ring)), many)
        first = torch.repeat_interleave(many.cumsum(0) - many, many)
        share = (torch.arange(len(index)) - first).double() / many[index]
        laid.append(ring[index] + way[index] * share[:, None])
    spots, numbered = _numbered(laid)
    faces = planar.fill(spots, numbered)
    a, b, c = (spots[faces[:, index]] for index in range(3))
    ab, ac = b - a, c - a
    twice = 2 * (ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])
    one, two = ab.square().sum(-1), ac.square().sum(-1)
    middle = a + torch.stack((ac[:, 1] * one - ab[:, 1] * two, ab[:, 0] * two - ac[:, 0] * one), -1) / twice[:, None]
    round_ = (middle - a).norm(dim=-1)
    far, _ = sides.near(middle.to(sides.start.device))
    far = far.cpu()
    # Middles a circle fits round. Where a corner is sharp the last few do not.
    good = (far > apart * 0.05) & ((far - round_).abs() < apart * 0.6)
    edges = torch.cat((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])).sort(-1).values
    owner = torch.arange(len(faces)).repeat(3)
    names = edges[:, 0] * len(spots) + edges[:, 1]
    order = names.argsort()
    names, owner, edges = names[order], owner[order], edges[order]
    pair = torch.nonzero(names[1:] == names[:-1]).squeeze(1)
    left, right = owner[pair], owner[pair + 1]
    chord = (spots[edges[pair, 0]] - spots[edges[pair, 1]]).norm(dim=-1)
    strong = chord > (round_[left] + round_[right]) * math.sin(math.radians(bend) / 2)
    strong &= good[left] & good[right] & (chord > apart * 1.5)
    if not bool(strong.any()):
        # Everything meets at one place, as in a circle.
        best = int(torch.where(good, far, -1.0).argmax())
        return [torch.cat((middle[best], far[best][None]))[None]] if bool(good.any()) else []
    line = torch.cat((middle, far[:, None]), -1)
    made = []
    for chain, closed in outline.strung(list(zip(left[strong].tolist(), right[strong].tolist()))):
        held = line[[*chain, chain[0]] if closed else chain]
        made.append(outline.simplified(held, apart * 0.1, closed=False))
    return made


def _banded(lines, spots, levels, numbered_levels, apart: float):
    """Ridges cut where they pass each level, their places joined to the lines already there.

    Args:
        lines: What :func:`_ridges` found.
        spots: ``(N, 2)`` places already laid.
        levels: Distances from the outline, the first 0.
        numbered_levels: The numbers of the places at each level.
        apart: How near a ridge must pass a place to be joined to it.

    Returns:
        ``(places, distances, pieces)`` to add, places numbered on from ``spots``.
    """
    held = [(spots[index], index) for index in (torch.tensor(each, dtype=torch.long) for each in numbered_levels)]

    def beside(place, level):
        found, index = held[level]
        if not len(index):
            return None
        away = (found - place).norm(dim=-1)
        best = int(away.argmin())
        return int(index[best]) if float(away[best]) < apart else None

    places, distances, pieces, known = [], [], [], {}

    def put(place):
        x, y, far = place.tolist()
        level = min(range(len(levels)), key=lambda each: abs(levels[each] - far))
        room = min(abs(levels[each] - levels[level]) for each in range(len(levels)) if each != level)
        if abs(levels[level] - far) < min(room * 0.12, apart * 0.5):
            return beside(place[:2], level)
        if far > levels[-1]:
            return None
        key = (round(x / apart * 8), round(y / apart * 8))
        if key not in known:
            known[key] = len(spots) + len(places)
            places.append((x, y))
            distances.append(far)
        return known[key]

    for line in lines:
        chain = []
        for index, place in enumerate(line):
            if index:
                before = line[index - 1]
                low, high = sorted((float(before[2]), float(place[2])))
                passed = [each for each in range(len(levels)) if low < levels[each] < high]
                if float(before[2]) > float(place[2]):
                    passed.reverse()
                for each in passed:
                    share = (levels[each] - float(before[2])) / (float(place[2]) - float(before[2]))
                    chain.append(beside((before + (place - before) * share)[:2], each))
            chain.append(put(place))
        for end, step in ((0, 1), (-1, -1)):
            # A ridge running into a corner of the outline ends in it.
            near = beside(line[end][:2], 0) if float(line[end][2]) < apart else None
            if near is not None:
                chain.insert(0, near) if step > 0 else chain.append(near)
        pieces += [(a, b) for a, b in zip(chain, chain[1:]) if a is not None and b is not None and a != b]
    made = torch.tensor(places, dtype=torch.float64).reshape(-1, 2)
    return made, torch.tensor(distances, dtype=torch.float64), pieces


def _deepest(sides: _Sides, places) -> float:
    """How far the most inward place of an outline is from its sides."""
    low, high = places.amin(0).to(sides.start.device), places.amax(0).to(sides.start.device)
    side = torch.linspace(-0.5, 0.5, 160, device=low.device, dtype=torch.float64)
    around = torch.stack(torch.meshgrid(side, side, indexing="ij"), -1).reshape(-1, 2) * (high - low)
    spots = (low + high) / 2 + around
    far, _ = sides.near(spots)
    for _ in range(6):
        around = around / 12
        spots = (spots[far.argsort(descending=True)[:12]][:, None] + around[torch.randperm(len(around), device=low.device)[:2000]]).reshape(-1, 2)
        far, _ = sides.near(spots)
    return float(far.amax())


def _face(rings, width: float, height: float, shape: str, steps: int, detail: int, crease: float, device, step):
    """The front of a solid: ``(places, faces, normals, bevelled, outline)`` with z from 0 at the outline up to ``height``."""
    if width <= 0 or height <= 0:
        spots, numbered = _numbered(rings)
        faces = planar.fill(spots, numbered)
        up = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64).expand(len(faces), 3, 3)
        return torch.cat((spots, spots.new_zeros(len(spots), 1)), -1), faces, up, torch.zeros(len(faces), dtype=torch.bool), numbered
    sides = _Sides(rings, device)
    if shape == "chisel":
        # The edge climbs all the way to the middle lines.
        levels, lines = [], []
        width = _deepest(sides, torch.cat(rings))
    else:
        levels = [inwards * width for inwards, _, _ in _profile(shape, steps)[1:]]
        lines = inset(rings, sides, levels, detail, step)
    spots, numbered = _numbered([*rings, *(ring for level in lines for ring in level)])
    away = torch.zeros(len(spots), dtype=torch.float64)
    at, turn = [[each for ring in numbered[:len(rings)] for each in ring]], len(rings)
    for level, found in zip(levels, lines):
        at.append([each for ring in numbered[turn:turn + len(found)] for each in ring])
        away[at[-1]] = level
        turn += len(found)
    span = float((torch.cat(rings).amax(0) - torch.cat(rings).amin(0)).max())
    ridge, far, soft = _banded(_ridges(rings, sides, crease), spots, [0.0, *(levels or [width * 2])], [*at, *([[]] if not levels else [])], span / 250)
    away, spots = torch.cat((away, far)), torch.cat((spots, ridge))
    pieces = [(ring[index - 1], ring[index]) for ring in numbered[len(rings):] for index in range(len(ring))]
    faces = planar.fill(spots, numbered[:len(rings)], pieces, soft)
    share = (away / width).clamp(0, 1)
    if shape in ("flat", "chisel"):
        up, slope = share.clone(), torch.full_like(share, math.atan2(height, width))
    else:
        # The true curve at every place, not a line between its steps.
        turned = torch.arccos(1 - share) if shape == "round" else torch.arcsin(share)
        up = turned.sin() if shape == "round" else 1 - turned.cos()
        across, rise = (turned.sin(), turned.cos()) if shape == "round" else (turned.cos(), turned.sin())
        slope = torch.atan2(rise * height, across * width)
    level = (away >= width * (1 - 1e-9))[faces].all(-1)
    places = torch.cat((spots, (up * height)[:, None]), -1)
    normals = torch.zeros(len(faces), 3, 3, dtype=torch.float64)
    normals[..., 2] = 1
    if bool((~level).any()):
        # The way inwards at each corner, from a very steep roof, then tipped as the edge shape is there.
        roof = torch.cat((spots, away[:, None] * 64), -1)
        flat = creased(roof, faces[~level], crease)[..., :2]
        size = flat.norm(dim=-1, keepdim=True)
        flat = torch.where(size > 1e-6, flat / size.clamp_min(1e-12), torch.zeros_like(flat))
        tip = slope[faces[~level]][..., None]
        made = torch.cat((flat * tip.sin(), tip.cos()), -1)
        normals[~level] = torch.nn.functional.normalize(made, dim=-1)
    return places, faces, normals, ~level, numbered[:len(rings)]


def _numbered(rings):
    """Rings as one list of places and the numbers of each."""
    numbered, count = [], 0
    for ring in rings:
        numbered.append(list(range(count, count + len(ring))))
        count += len(ring)
    return torch.cat(rings), numbered


def raised(rings: list[torch.Tensor], depth: float, bevel: float = 0.0, bevel_height: float = 0.0, shape: str = "round",
           steps: int = 6, both: bool = False, detail: int = 1024, crease: float = 40.0, device=None, step=None) -> Built:
    """One solid piece standing between two copies of its outline.

    Args:
        rings: Its outer ring and its holes.
        depth: How thick it is.
        bevel: How far in from the outline its edge is shaped.
        bevel_height: How far down its edge is shaped, ``0`` for the same as ``bevel``.
        shape: One of :data:`BEVELS`.
        steps: Pieces a curved edge is made of.
        both: Shape the back edge as well.
        detail: Cells along the longest side edges are worked out on.
        crease: Folds below this many degrees are smooth round the sides.
        device: Where distances are worked out.
        step: Called between portions of work.

    Returns:
        The solid, texture coordinates in the outline's own units, and its kinds :data:`FACE` to :data:`SIDES`.
    """
    device = device or torch.device("cpu")
    rings = [ring.double().cpu() for ring in rings]
    height = min(float(bevel_height) or float(bevel), depth / (2 if both else 1)) if bevel > 0 else 0.0
    front, faces, normals, bevelled, numbered = _face(rings, float(bevel), height, shape, steps, detail, crease, device, step)
    base = depth / 2 - height
    places = front + front.new_tensor((0.0, 0.0, base))
    pieces = [Built(places, faces, normals, places[faces][..., :2], torch.where(bevelled, BEVEL, FACE))]
    mirror = front.new_tensor((1.0, 1.0, -1.0))
    if both and height > 0:
        back, under, foot = front, bevelled, -base
        turned = faces.flip(-1)
        away = normals.flip(1) * mirror
    else:
        if height > 0:
            back, turned, away, under, _ = _face(rings, 0.0, 0.0, shape, steps, detail, crease, device, step)
            turned, away = turned.flip(-1), away.flip(1) * mirror
        else:
            back, turned, away, under = front, faces.flip(-1), normals.flip(1) * mirror, bevelled
        foot = -depth / 2
    places = back * mirror + back.new_tensor((0.0, 0.0, foot))
    pieces.append(Built(places, turned, away, places[turned][..., :2], torch.where(under, BEVEL, BACK)))
    if base - foot > 1e-9 * depth:
        spots = torch.cat(rings)
        for ring in numbered:
            pieces.append(_wall(spots[ring], foot, base, crease))
    return joined(pieces)


def _wall(ring, foot: float, top: float, crease: float) -> Built:
    """The side standing on one ring."""
    count = len(ring)
    way = ring.roll(-1, 0) - ring
    long = way.norm(dim=-1)
    out = torch.stack((way[:, 1], -way[:, 0]), -1) / long[:, None].clamp_min(1e-300)
    before = out.roll(1, 0)
    smooth = (out * before).sum(-1) > math.cos(math.radians(crease))
    mean = torch.nn.functional.normalize(out + before, dim=-1)
    start = torch.where(smooth[:, None], mean, out)
    end = torch.where(smooth.roll(-1)[:, None], mean.roll(-1, 0), out)
    low, high = (torch.cat((ring, ring.new_full((count, 1), level)), -1) for level in (foot, top))
    here = torch.arange(count)
    there = (here + 1) % count
    faces = torch.cat((torch.stack((here, there, there + count), -1), torch.stack((here, there + count, here + count), -1)))
    normals = torch.cat((torch.stack((start, end, end), 1), torch.stack((start, end, start), 1)))
    normals = torch.cat((normals, normals.new_zeros(*normals.shape[:2], 1)), -1)
    along = torch.cat((long.new_zeros(1), long.cumsum(0)))
    left, right = along[:-1], along[1:]
    below, above = torch.full_like(left, foot), torch.full_like(left, top)
    uvs = torch.cat((torch.stack((torch.stack((left, below), -1), torch.stack((right, below), -1), torch.stack((right, above), -1)), 1),
                     torch.stack((torch.stack((left, below), -1), torch.stack((right, above), -1), torch.stack((left, above), -1)), 1)))
    return Built(torch.cat((low, high)), faces, normals, uvs, torch.full((len(faces),), SIDES))
