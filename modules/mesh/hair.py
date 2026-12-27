"""Strands grown from a surface: combed, hanging, curled and clumped, and the triangles they are drawn with."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .bvh import TriangleBVH

__all__ = ["SHAPES", "Style", "drawn", "grown", "lines_of"]

#: What a strand is drawn as.
SHAPES = ("strands", "ribbons")

#: Strands compared with every clump at once.
AT_ONCE = 40_000_000


@dataclass
class Style:
    """How strands lie. Lengths are in metres.

    Attributes:
        pieces: Straight pieces a strand is made of.
        lay: How far a strand is combed over at its root: 0 stands straight out, 1 lies flat.
        comb: ``(3,)`` the way it is combed.
        stiffness: How long it keeps the way it grew, 0 to 1.
        droop: How strongly it falls, 0 for not at all.
        curl: Width of its curls.
        coils: Curls along its length.
        clump: How far tips draw together, 0 to 1.
        clumps: How many clumps there are.
        frizz: How far single strands stray.
        clear: How far strands keep from a surface.
        guides: Lines strands follow, each ``(m, 3)`` places from root to tip.
        hold: How closely they are followed, 0 to 1.
    """

    pieces: int = 10
    lay: float = 0.3
    comb: tuple = (0.0, -1.0, 0.0)
    stiffness: float = 0.5
    droop: float = 0.5
    curl: float = 0.0
    coils: float = 3.0
    clump: float = 0.3
    clumps: int = 400
    frizz: float = 0.002
    clear: float = 0.002
    guides: tuple = ()
    hold: float = 0.9


def _unit(values):
    return torch.nn.functional.normalize(values, dim=-1)


def _nearest(places, others):
    """Which of ``others`` each place is nearest to."""
    found = [torch.cdist(part, others).argmin(-1) for part in places.split(max(1, AT_ONCE // len(others)))]
    return torch.cat(found)


def lines_of(text: str) -> tuple:
    """Lines written as ``x, y, z; x, y, z; ...``, one to a row.

    Raises:
        ValueError: A row is not at least two places of three numbers.
    """
    lines = []
    for number, row in enumerate(str(text or "").splitlines(), 1):
        if not row.strip():
            continue
        try:
            places = [[float(each) for each in spot.split(",")] for spot in row.split(";") if spot.strip()]
        except ValueError:
            places = []
        if len(places) < 2 or any(len(spot) != 3 or not all(math.isfinite(each) for each in spot) for spot in places):
            raise ValueError(f"line {number} of the guides is not a line in space. Write places from root to tip as `x, y, z`, "
                             "in metres, with `;` between them, such as `0, 1.7, 0.1; 0.05, 1.6, 0.15; 0.1, 1.4, 0.15`")
        lines.append(torch.tensor(places, dtype=torch.float32))
        if len(lines) > 512:
            raise ValueError("there are more than 512 guides. Leave some out")
    return tuple(lines)


def _followed(roots, lengths, style: Style):
    """Where each strand would be at every piece if it kept its place beside its guides, ``(n, pieces + 1, 3)``."""
    share = torch.linspace(0, 1, style.pieces + 1, device=roots.device, dtype=roots.dtype)
    drawn_, long = [], []
    for line in style.guides:
        line = line.to(roots)
        # Rounded through its places.
        ahead = torch.cat((line[1:2] - line[:1], (line[2:] - line[:-2]) / 2, line[-1:] - line[-2:-1]))
        at = torch.linspace(0, len(line) - 1, 24 * (len(line) - 1) + 1, device=roots.device, dtype=roots.dtype)
        low = at.floor().long().clamp_max(len(line) - 2)
        t = (at - low)[:, None]
        fine = ((2 * t ** 3 - 3 * t ** 2 + 1) * line[low] + (t ** 3 - 2 * t ** 2 + t) * ahead[low]
                + (3 * t ** 2 - 2 * t ** 3) * line[low + 1] + (t ** 3 - t ** 2) * ahead[low + 1])
        gone = torch.cat((fine.new_zeros(1), (fine[1:] - fine[:-1]).norm(dim=-1).cumsum(0)))
        drawn_.append((fine, gone))
        long.append(gone[-1])
    far = torch.stack([(roots - fine[0]).norm(dim=-1) for fine, _ in drawn_], -1)
    near = far.topk(min(3, len(drawn_)), dim=-1, largest=False)
    weight = 1 / (near.values ** 3 + 1e-9)
    weight = weight / weight.sum(-1, keepdim=True)
    path = roots.new_zeros(len(roots), style.pieces + 1, 3)
    for number, (fine, gone) in enumerate(drawn_):
        mine = (weight * (near.indices == number)).sum(-1)
        on = mine > 1e-4
        if not bool(on.any()):
            continue
        reach = share[None] * lengths[on][:, None]
        high = torch.searchsorted(gone.contiguous(), reach.contiguous()).clamp(1, len(gone) - 1)
        part = ((reach - gone[high - 1]) / (gone[high] - gone[high - 1]).clamp_min(1e-9))[..., None]
        # A strand longer than its guide goes on the way the guide ends.
        path[on] += mine[on][:, None, None] * (fine[high - 1] + (fine[high] - fine[high - 1]) * part - fine[0])
    return roots[:, None] + path


def grown(roots, out, lengths, style: Style, seed: int, over=None, step=None):
    """The places strands pass through.

    Args:
        roots: ``(n, 3)`` where they grow.
        out: ``(n, 3)`` the way out of the surface there.
        lengths: ``(n,)`` how long each is.
        style: How they lie.
        seed: Which strands stray, and how.
        over: ``(vertices, faces)`` of what they rest on, or ``None``.
        step: Called between pieces.

    Returns:
        ``(n, pieces + 1, 3)`` places, the root first, and ``(n,)`` the clump each belongs to.
    """
    device, count, pieces = roots.device, len(roots), max(1, int(style.pieces))
    draw = torch.Generator().manual_seed(int(seed) % (2 ** 63))

    def rand(*size):
        return torch.rand(*size, generator=draw).to(device, roots.dtype)

    comb = _unit(roots.new_tensor(style.comb))
    flat = comb - out * (out * comb).sum(-1, keepdim=True)
    # Combed straight into the surface there is no way to lie, and a strand goes round by its own.
    lost = flat.norm(dim=-1, keepdim=True) < 0.05
    flat = _unit(torch.where(lost, torch.linalg.cross(out, _unit(rand(count, 3) - 0.5)), flat))
    lean = style.lay * math.pi / 2 * 0.96
    way = _unit(out * math.cos(lean) + flat * math.sin(lean) + (rand(count, 3) - 0.5) * 0.12)
    tree = None if over is None else TriangleBVH(over[0], over[1], device=device)
    normals = None if over is None else _unit(torch.linalg.cross(over[0][over[1][:, 1]] - over[0][over[1][:, 0]],
                                                                 over[0][over[1][:, 2]] - over[0][over[1][:, 0]]))
    piece = (lengths / pieces)[:, None]
    path = _followed(roots, lengths, style) if len(style.guides) else None
    down = roots.new_tensor((0.0, -1.0, 0.0))
    places, first = [roots], way
    for index in range(1, pieces + 1):
        share = index / pieces
        # It starts the way it grew, and gives in to its weight the farther it is from the root.
        fall = style.droop * share ** (0.4 + 1.6 * style.stiffness)
        way = _unit(way + down * fall * (3.2 / pieces) * 2 + (flat * style.lay * 0.35 + first * style.stiffness * 0.25) * (2 / pieces))
        if path is not None:
            aim = path[:, index] - path[:, index - 1] + (path[:, index - 1] - places[-1]) * 0.35
            way = _unit(way + (_unit(aim) - way) * style.hold)
        spot = places[-1] + way * piece
        if tree is not None:
            far, face, _, near = tree.closest_point(spot.float())
            near, side = near.to(spot), normals[face.clamp_min(0)].to(spot)
            height = ((spot - near) * side).sum(-1, keepdim=True)
            keep = style.clear * min(1.0, share * 3)
            low = (height < keep) & (far[:, None].to(spot) < piece * 3 + style.clear)
            spot = torch.where(low, near + side * keep, spot)
            # What it cannot go through it slides along.
            moved = spot - places[-1]
            way = torch.where(low, _unit(moved), way)
            spot = torch.where(low, places[-1] + way * piece, spot)
        places.append(spot)
        if step is not None:
            step()
    places = torch.stack(places, 1)
    share = torch.linspace(0, 1, pieces + 1, device=device, dtype=roots.dtype)[None, :, None]
    many = max(1, min(int(style.clumps), count))
    lead = torch.randperm(count, generator=draw)[:many].to(device)
    owner = _nearest(roots, roots[lead])
    def across(places):
        """Two ways square to each strand, all along it."""
        along = _unit(torch.cat((places[:, 1:2] - places[:, :1], places[:, 1:] - places[:, :-1]), 1))
        side = _unit(torch.linalg.cross(along, out[:, None].expand_as(along) + 1e-4))
        return side, torch.linalg.cross(along, side)

    if style.curl > 0:
        # A clump curls as one, which is what makes a ringlet.
        side, other = across(places[lead][owner])
        turn, spin = rand(many)[owner][:, None, None] * math.tau, torch.where(rand(many)[owner] < 0.5, -1.0, 1.0)[:, None, None]
        angle = turn + spin * share * style.coils * math.tau
        places = places + (side * (angle.cos() - turn.cos()) + other * (angle.sin() - turn.sin())) * style.curl * share.sqrt() * 0.5
    if style.clump > 0:
        centre = places[lead][owner]
        # Tips gather round their clump's own strand, roots stay where they are.
        together = centre + (places[:, :1] - centre[:, :1]) * (1 - 0.92 * style.clump * share ** 0.8)
        places = places + (together - places) * (style.clump * share ** 0.6)
    if style.frizz > 0:
        side, other = across(places)
        stray = torch.cumsum(torch.randn(count, pieces + 1, 2, generator=draw).to(device, roots.dtype), 1) / math.sqrt(pieces)
        stray = (stray - stray[:, :1]) * share
        places = places + (side * stray[..., :1] + other * stray[..., 1:]) * style.frizz
    return places, owner


def drawn(places, out, thickness: float, taper: float, shape: str):
    """The triangles strands are drawn with.

    Args:
        places: ``(n, pieces + 1, 3)`` places.
        out: ``(n, 3)`` the way out of the surface at their roots.
        thickness: How thick a strand is at its root.
        taper: How much of that is gone at its tip, 0 to 1.
        shape: One of :data:`SHAPES`.

    Returns:
        ``(vertices, faces, normals, uvs, strand)``: ``strand`` is the strand each vertex belongs to.
    """
    count, rows = places.shape[:2]
    device = places.device
    sides = 3 if shape == "strands" else 2
    along = _unit(torch.cat((places[:, 1:2] - places[:, :1], places[:, 1:] - places[:, :-1]), 1))
    side = _unit(torch.linalg.cross(along, out[:, None].expand_as(along) + 1e-4))
    other = torch.linalg.cross(along, side)
    share = torch.linspace(0, 1, rows, device=device, dtype=places.dtype)
    radius = (thickness / 2 * (1 - taper * share ** 1.5)).clamp_min(thickness * 0.02)[None, :, None, None]
    if shape == "strands":
        angle = torch.arange(3, device=device, dtype=places.dtype) * (math.tau / 3) + math.pi / 2
        ring = side[:, :, None] * angle.cos()[None, None, :, None] + other[:, :, None] * angle.sin()[None, None, :, None]
        normals = ring
    else:
        ring = side[:, :, None] * places.new_tensor((-1.0, 1.0))[None, None, :, None]
        normals = _unit(ring * 0.5 - other[:, :, None])
    vertices = places[:, :, None] + ring * radius
    first = torch.arange(count, device=device)[:, None, None] * (rows * sides) + torch.arange(rows - 1, device=device)[None, :, None] * sides
    wide = sides if shape == "strands" else 1
    here = torch.arange(wide, device=device)
    after = (here + 1) % sides
    a, b, c, d = first + here, first + after, first + sides + after, first + sides + here
    faces = torch.stack((torch.stack((a, b, c), -1), torch.stack((a, c, d), -1)), -2).reshape(-1, 3)
    if shape == "strands":
        tip = torch.arange(count, device=device)[:, None] * (rows * sides) + (rows - 1) * sides
        faces = torch.cat((faces, tip + torch.tensor((0, 1, 2), device=device)))
    across = torch.linspace(0, 1, sides, device=device, dtype=places.dtype)
    uvs = torch.stack((across[None, None].expand(count, rows, -1), (1 - share)[None, :, None].expand(count, -1, sides)), -1)
    strand = torch.arange(count, device=device).repeat_interleave(rows * sides)
    return vertices.reshape(-1, 3), faces, normals.reshape(-1, 3), uvs.reshape(-1, 2), strand
