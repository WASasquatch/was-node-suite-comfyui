"""The surface of a solid field as triangles.

Places are ``(..., 3)`` in canvas heights: x right, y up and z towards the viewer from the middle of the canvas.
"""

from __future__ import annotations

import torch

from .core import COLOR, VALUE, Field, Place, Run

__all__ = ["Mesher", "look", "parted", "surface"]

#: Cells along one side of a block, and places worked out at once.
BLOCK, AT_ONCE = 8, 2_097_152

#: Cells along the longest side of the first look for where the solid is.
FIRST = 48

#: Places one surface may ask for, over which it is refused.
MOST = 700_000_000


class Mesher:
    """Reads fields at places in space.

    Attributes:
        run: The run the fields belong to.
        step: Called after each portion of work with the places done.
    """

    def __init__(self, run: Run, step=None):
        self.run, self.step = run, step

    def read(self, field: Field, spots, kind: str = VALUE):
        """A field at ``(count, 3)`` places, as ``(count, channels)``."""
        parts = []
        for part in spots.split(AT_ONCE):
            xy = torch.stack((part[:, 0] + self.run.aspect / 2, 0.5 - part[:, 1]), -1)
            parts.append(field.at(Place(self.run, xy, 1 / self.run.height, z=-part[:, 2]), kind).expand(len(part), -1))
            if self.step is not None:
                self.step(len(part))
        return torch.cat(parts)

    def away(self, field: Field, spots):
        """The distance to a solid at places, as ``(count,)``."""
        return self.read(field, spots)[:, 0]

    def slope(self, field: Field, spots, reach: float):
        """The way a solid's distance grows at places, as ``(count, 3)``."""
        sides = torch.eye(3, device=spots.device) * reach
        ends = torch.stack([spots + side for side in (*sides, *-sides)]).reshape(-1, 3)
        near = self.away(field, ends).reshape(6, -1)
        return torch.stack([near[axis] - near[axis + 3] for axis in range(3)], -1) / (2 * reach)


def _cells(shape, device):
    """Every place of a grid as ``(count, 3)`` whole numbers."""
    return torch.cartesian_prod(*(torch.arange(size, device=device) for size in shape))


def _blocks(mesher: Mesher, field: Field, low, size: float, shape, steep: float):
    """The blocks of cells the surface may run through, as ``(count, 3)`` whole numbers."""
    corner = _cells(shape, low.device)
    away = mesher.away(field, low + (corner + 0.5) * size)
    return corner[away.abs() <= steep * size * 0.8661 * 1.15]


def _steepness(mesher: Mesher, field: Field, low, high) -> float:
    """How many times faster than a true distance a solid's values change near its surface, at least 1."""
    made = torch.Generator().manual_seed(7)
    spots = low + torch.rand(60_000, 3, generator=made).to(low.device) * (high - low)
    near = mesher.away(field, spots).abs()
    spots = spots[near.argsort()[:12_000]]
    slope = mesher.slope(field, spots, float((high - low).max()) / 2000).norm(dim=-1)
    return min(6.0, max(1.0, float(torch.quantile(slope, 0.98))))


def _sheets():
    """Which sheet of the surface each edge of a cell belongs to, for every way its corners may lie.

    Returns:
        ``(edges, sheets, counts)``: the two corners of each of the 12 edges, ``(256, 12)`` sheet numbers with ``-1``
        where the surface does not cross, and ``(256,)`` sheets. Corner ``(x, y, z)`` is number ``4x + 2y + z``, and
        the edge along an axis is number ``4 axis + along the next + 2 x along the one after``.
    """
    step = (4, 2, 1)
    edges, faces = [], []
    for axis in range(3):
        one, two = (axis + 1) % 3, (axis + 2) % 3
        edges += [(a * step[one] + b * step[two], a * step[one] + b * step[two] + step[axis]) for b in (0, 1) for a in (0, 1)]
    for axis in range(3):
        one, two = (axis + 1) % 3, (axis + 2) % 3
        for side in (0, step[axis]):
            faces.append([side + a * step[one] + b * step[two] for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))])
    known = {frozenset(edge): index for index, edge in enumerate(edges)}
    sheets, counts = [], []
    for code in range(256):
        inside = [code >> corner & 1 for corner in range(8)]
        crossed = [index for index, (a, b) in enumerate(edges) if inside[a] != inside[b]]
        group = {index: index for index in crossed}

        def root(index):
            while group[index] != index:
                index = group[index]
            return index

        for face in faces:
            ring = [known[frozenset((face[turn], face[(turn + 1) % 4]))] for turn in range(4)]
            cut_ = [turn for turn in range(4) if ring[turn] in group]
            if len(cut_) == 2:
                group[root(ring[cut_[0]])] = root(ring[cut_[1]])
            elif len(cut_) == 4:
                # Two corners inside, facing each other: each is cut off on its own, the same from both sides of the face.
                for turn in range(4):
                    if inside[face[turn]]:
                        group[root(ring[turn])] = root(ring[(turn - 1) % 4])
        order = {each: number for number, each in enumerate(dict.fromkeys(root(index) for index in crossed))}
        sheets.append([order[root(index)] if index in group else -1 for index in range(12)])
        counts.append(len(order))
    return edges, sheets, counts


def surface(mesher: Mesher, field: Field, reach: float, detail: int):
    """The surface of a solid as triangles.

    Args:
        mesher: What reads the field.
        field: The solid, below 0 inside.
        reach: Canvas heights from the middle searched each way.
        detail: Cells along the longest side of the solid.

    Returns:
        ``(vertices, faces, normals)``, seen from outside.

    Raises:
        ValueError: No surface is found, or it asks for more than can be worked out.
    """
    device = mesher.run.device
    low, high = (torch.full((3,), sign * float(reach), device=device) for sign in (-1, 1))
    steep = _steepness(mesher, field, low, high)
    # Where the solid is, looked for twice, so all the detail is spent on it.
    for _ in range(2):
        size = float((high - low).max()) / FIRST
        shape = ((high - low) / size).ceil().long().clamp_min(1).tolist()
        found = _blocks(mesher, field, low, size, shape, steep)
        if not len(found):
            raise ValueError(f"no surface lies within {reach:g} canvas heights of the middle. Raise `reach`, or check that "
                             "the solid is below 0 inside and above 0 outside")
        first, last = low + found.amin(0) * size, low + (found.amax(0) + 1) * size
        low, high = torch.maximum(low, first - size * 0.5), torch.minimum(high, last + size * 0.5)
    cell = float((high - low).max()) / int(detail)
    shape = ((high - low) / (cell * BLOCK)).ceil().long().clamp_min(1).tolist()
    # Blocks four times as large first, as most of the space is empty.
    wide = [-(-each // 4) for each in shape]
    found = _blocks(mesher, field, low, cell * BLOCK * 4, wide, steep)
    inside = _cells((4, 4, 4), device)
    found = (found[:, None] * 4 + inside).reshape(-1, 3)
    found = found[(found < torch.tensor(shape, device=device)).all(-1)]
    away = mesher.away(field, low + (found + 0.5) * (cell * BLOCK))
    found = found[away.abs() <= steep * cell * BLOCK * 0.8661 * 1.15]
    asked = len(found) * (BLOCK + 1) ** 3
    if asked > MOST:
        raise ValueError(f"a detail of {detail} asks for {asked / 1e6:,.0f} million places of this solid, over the "
                         f"{MOST / 1e6:,.0f} million it may take. Lower `detail`")
    many = torch.tensor([each * BLOCK + 1 for each in shape], device=device)

    def numbered(cells):
        return cells[..., 0] + many[0] * (cells[..., 1] + many[1] * cells[..., 2])

    corners = _cells((BLOCK + 1,) * 3, device)
    around = _cells((2, 2, 2), device)
    edges, sheets, counts = _sheets()
    sheets, counts = torch.tensor(sheets, device=device), torch.tensor(counts, device=device)
    bits = torch.tensor([1 << corner for corner in range(8)], device=device)
    names, codes, places, quads, ways = [], [], [], [], []
    for part in found.split(max(1, AT_ONCE * 4 // len(corners))):
        base = part[:, None] * BLOCK + corners
        held = mesher.away(field, low + base.reshape(-1, 3) * cell).reshape(len(part), *(BLOCK + 1,) * 3)
        solid = held < 0
        eight = torch.stack([held[:, x:BLOCK + x, y:BLOCK + y, z:BLOCK + z] for x, y, z in around.tolist()], -1)
        full = ((eight < 0) * bits).sum(-1)
        block, i, j, k = ((full > 0) & (full < 255)).nonzero(as_tuple=True)
        eight, code = eight[block, i, j, k], full[block, i, j, k]
        # One vertex for each sheet that passes through a cell, at the middle of where it crosses the cell's edges.
        mean, share = eight.new_zeros((len(eight), 4, 3)), eight.new_zeros((len(eight), 4, 1))
        for number, (start, end) in enumerate(edges):
            sheet = sheets[code, number]
            on = (sheet >= 0).nonzero(as_tuple=True)[0]
            along = (eight[on, start] / (eight[on, start] - eight[on, end] + 1e-20)).clamp(0, 1)[:, None]
            mean[on, sheet[on]] += around[start] + (around[end] - around[start]) * along
            share[on, sheet[on]] += 1
        cells = part[block] * BLOCK + torch.stack((i, j, k), -1)
        names.append(numbered(cells))
        codes.append(code)
        places.append(low + (cells[:, None] + mean / share.clamp_min(1)) * cell)
        for axis in range(3):
            here = solid[:, :BLOCK, :BLOCK, :BLOCK]
            ahead = solid.narrow(axis + 1, 1, BLOCK)[:, :BLOCK, :BLOCK, :BLOCK]
            block, *at = (here != ahead).nonzero(as_tuple=True)
            corner = part[block] * BLOCK + torch.stack(at, -1)
            one, two = torch.eye(3, dtype=torch.long, device=device)[[(axis + 1) % 3, (axis + 2) % 3]]
            # The four cells round an edge, and which of its own edges each sees it as.
            quad, way = [], []
            for back, up in ((1, 1), (0, 1), (0, 0), (1, 0)):
                beside = corner - back * one - up * two
                quad.append(torch.where((beside >= 0).all(-1), numbered(beside), -1))
                way.append(torch.full_like(quad[-1], 4 * axis + back + 2 * up))
            quad, way = torch.stack(quad, -1), torch.stack(way, -1)
            turned = here[block, at[0], at[1], at[2]][:, None]
            quads.append(torch.where(turned, quad, quad.flip(-1)))
            ways.append(torch.where(turned, way, way.flip(-1)))
    names, codes, places, quads, ways = (torch.cat(each) for each in (names, codes, places, quads, ways))
    if not len(quads):
        raise ValueError("the solid has no surface at this detail. Raise `detail`")
    order = names.argsort()
    names, codes, places = names[order], codes[order], places[order]
    index = torch.searchsorted(names, quads.contiguous()).clamp_max(len(names) - 1)
    whole = (names[index] == quads).all(-1)
    index, ways = index[whole], ways[whole]
    first = counts[codes].cumsum(0) - counts[codes]
    quads = first[index] + sheets[codes[index], ways]
    places = places[torch.arange(4, device=device) < counts[codes][:, None]]
    # Drawn onto the surface itself, along its slope.
    for _ in range(3):
        away, slope = mesher.away(field, places), mesher.slope(field, places, cell * 0.25)
        step = slope * (away / (slope * slope).sum(-1).clamp_min(1e-4))[:, None]
        places = places - step * (cell * 0.5 / step.norm(dim=-1, keepdim=True).clamp_min(cell * 0.5))
    normals = torch.nn.functional.normalize(mesher.slope(field, places, cell * 0.35), dim=-1)
    # Each square is cut along its shorter way across.
    corner = places[quads]
    short = (corner[:, 0] - corner[:, 2]).norm(dim=-1) <= (corner[:, 1] - corner[:, 3]).norm(dim=-1)
    faces = torch.where(short[:, None], quads[:, [0, 1, 2, 0, 2, 3]], quads[:, [1, 2, 3, 1, 3, 0]]).reshape(-1, 3)
    used, faces = faces.unique(return_inverse=True)
    return places[used], faces, normals[used]


def look(mesher: Mesher, places, color: Field, roughness: Field, metal: Field):
    """What a surface is made of, as ``(colours, roughness, metal)`` at each place."""
    return (mesher.read(color, places, COLOR).clamp(0, 1), mesher.read(roughness, places)[:, 0].clamp(0, 1),
            mesher.read(metal, places)[:, 0].clamp(0, 1))


def parted(places, faces, normals, colors, roughness, metal, most: int, height: float, name: str) -> list:
    """A surface as the parts of a model, one for each shine.

    Args:
        places: ``(vertices, 3)`` places.
        faces: ``(triangles, 3)`` vertices.
        normals: ``(vertices, 3)`` directions.
        colors: ``(vertices, 4)`` linear colours.
        roughness: ``(vertices,)`` roughness.
        metal: ``(vertices,)`` metal.
        most: Most parts made.
        height: Metres tall it becomes, ``0`` for one metre a canvas height.
        name: What the parts are called.

    Returns:
        The parts, the largest first.
    """
    from ..mesh.paint import shines
    from ..model3d.scene import Material, Part

    if height > 0:
        places = places * (float(height) / float((places[:, 1].amax() - places[:, 1].amin()).clamp_min(1e-9)))
    shine = torch.stack((roughness, metal), -1)[faces].mean(1)
    middles, nearest = shines(shine, most)
    parts = []
    for index in torch.bincount(nearest, minlength=len(middles)).argsort(descending=True).tolist():
        used, held = faces[nearest == index].unique(return_inverse=True)
        if not len(held):
            continue
        rough, bare = middles[index].tolist()
        material = Material(name=f"{name} {len(parts) + 1}", metallic=round(bare, 4), roughness=round(rough, 4))
        parts.append(Part(name=f"{name} {len(parts) + 1}", vertices=places[used].float().cpu(), faces=held.cpu(),
                          material=material, normals=normals[used].float().cpu(), colors=colors[used].float().cpu()))
    return parts
