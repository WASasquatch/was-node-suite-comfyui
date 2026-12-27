"""Closed models broken into pieces that fit each other."""

from __future__ import annotations

import hashlib
import math

import torch

from . import build, clean, device, topology
from .boolean import Solid, combine, solid_of, united
from .bvh import TriangleBVH
from .displace import refined
from .solids import _carried, _gathered

__all__ = ["KEY", "broken", "cells", "sites"]

#: What a part's extras keep the name of the piece it belongs to under.
KEY = "was_piece"

#: Waves the roughness of a break is made of.
WAVES = 120


def _inside(places, vertices, faces):
    """``(N,)`` bool, places inside closed triangles, told by three rays each."""
    tree, votes = TriangleBVH(vertices, faces, device=places.device), 0
    corner = vertices[faces]
    out = torch.linalg.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    for way in ((0.31, 0.87, 0.38), (-0.72, 0.21, 0.66), (0.45, -0.6, -0.66)):
        ray = torch.nn.functional.normalize(places.new_tensor(way), dim=0).expand_as(places)
        _, face, _ = tree.ray_cast(places, ray)
        votes = votes + ((face >= 0) & ((out[face.clamp_min(0)] * ray).sum(-1) > 0)).long()
    return votes >= 2


def sites(vertices: torch.Tensor, faces: torch.Tensor, pieces: int, pattern: str, hit: torch.Tensor, grain: torch.Tensor, seed: int) -> torch.Tensor:
    """The middles of the pieces something breaks into.

    Args:
        vertices: ``(V, 3)`` corners of closed triangles.
        faces: ``(F, 3)`` the triangles.
        pieces: How many middles.
        pattern: ``even``, ``from the hit``, ``glass`` or ``splinters``.
        hit: ``(3,)`` where it was struck.
        grain: ``(3,)`` the way splinters run.
        seed: Which break of the many there are.

    Returns:
        ``(pieces, 3)`` float64.
    """
    draw = torch.Generator().manual_seed(int(seed) % (2 ** 63))
    low, high = vertices.amin(0), vertices.amax(0)
    span = (high - low).clamp_min(1e-9)
    if pattern == "glass":
        # Rings round the hit, each a little wider than the last, on the two longer sides.
        thin = int(span.argmin())
        flat = [axis for axis in range(3) if axis != thin]
        reach = float((torch.maximum(high - hit, hit - low))[flat].norm())
        spokes = max(5, round(math.sqrt(pieces * 1.6)))
        rings = max(1, math.ceil(pieces / spokes))
        turn = (torch.arange(spokes * rings) % spokes + torch.rand(spokes * rings, generator=draw) * 0.55) / spokes * math.tau
        ring = torch.arange(spokes * rings) // spokes
        far = reach * ((ring + 0.6 + torch.rand(spokes * rings, generator=draw) * 0.5) / (rings + 0.6)) ** 1.8
        made = ((low + high) / 2).double().cpu().expand(spokes * rings, 3).clone()
        made[:, thin] = hit.double().cpu()[thin]
        made[:, flat[0]] = hit.double().cpu()[flat[0]] + (far * turn.cos()).double()
        made[:, flat[1]] = hit.double().cpu()[flat[1]] + (far * turn.sin()).double()
        fits = ((made >= low.double().cpu() - 0.02 * span.double().cpu()) & (made <= high.double().cpu() + 0.02 * span.double().cpu())).all(-1)
        made = made[fits] if int(fits.sum()) >= 2 else made
        return made.to(vertices.device)
    many = max(4096, pieces * 200)
    # Half the candidates lie in the solid and half on its skin, which is all there is of a thin vessel.
    loose = low + span * torch.rand(many, 3, generator=draw).to(vertices)
    loose = loose[_inside(loose, vertices, faces)]
    size = topology.face_areas(vertices.double(), faces)
    face = torch.multinomial((size / size.sum()).cpu(), many, True, generator=draw).to(faces.device)
    root = torch.rand(many, 2, generator=draw).to(vertices)
    first = root[:, :1].sqrt()
    corner = vertices[faces[face]]
    skin = corner[:, 0] * (1 - first) + corner[:, 1] * first * (1 - root[:, 1:]) + corner[:, 2] * first * root[:, 1:]
    crowd = torch.cat((loose, skin[:max(len(loose), many // 8)]))
    crowd = crowd[torch.randperm(len(crowd), generator=draw).to(crowd.device)].double()
    way = torch.nn.functional.normalize(grain.to(crowd), dim=0)
    if pattern == "splinters":
        crowd = crowd - (crowd * way).sum(-1, keepdim=True) * way * 0.88
    if pattern == "from the hit":
        near = (crowd - hit.to(crowd)).norm(dim=-1)
        chance = (1 / (0.06 + near / float(span.max())) ** 2.2).cpu()
        made = crowd[torch.multinomial(chance / chance.sum(), min(pieces, len(crowd)), generator=draw).to(crowd.device)]
        return made
    # Each middle goes to the middle of the crowd nearest to it, which makes the pieces alike in size.
    made = crowd[:pieces].clone()
    for _ in range(3):
        near = torch.cat([torch.cdist(some, made).argmin(-1) for some in crowd.split(20000)])
        total = torch.zeros_like(made).index_add_(0, near, crowd)
        held = torch.bincount(near, minlength=len(made))[:, None]
        made = torch.where(held > 0, total / held.clamp_min(1), made)
    if pattern == "splinters":
        # Back to full length along the grain, each at a place of its own.
        along = (vertices.double() * way).sum(-1)
        made = made - (made * way).sum(-1, keepdim=True) * way
        made = made + (along.min() + (along.max() - along.min()) * torch.rand(len(made), 1, generator=draw, dtype=torch.float64).to(made)) * way
    return made


def _waves(size: float, amount: float, seed: int, where):
    """A smooth unevenness of space: answers how far places are moved."""
    draw = torch.Generator().manual_seed((int(seed) + 77003) % (2 ** 63))
    octave = torch.randint(0, 4, (WAVES,), generator=draw)
    way = torch.nn.functional.normalize(torch.randn(WAVES, 3, generator=draw, dtype=torch.float64), dim=-1)
    often = way * (math.tau / size * 0.9 * 2.0 ** octave * (0.7 + 0.6 * torch.rand(WAVES, generator=draw)))[:, None].double()
    much = torch.randn(WAVES, 3, generator=draw, dtype=torch.float64) * (0.62 ** octave.double())[:, None]
    much = much * amount / math.sqrt(float((0.62 ** (2 * octave.double())).sum()) / 2)
    phase = torch.rand(WAVES, generator=draw, dtype=torch.float64) * math.tau
    often, much, phase = (each.to(where) for each in (often, much, phase))
    return lambda places: torch.cat([torch.sin(some @ often.T + phase) @ much for some in places.split(65536)])


def cells(middles: torch.Tensor, low: torch.Tensor, high: torch.Tensor, rough: float, size: float, seed: int, stretch=None, step=None) -> list[build.Built]:
    """The space round every middle, up to half way to the next, its walls uneven.

    Args:
        middles: ``(P, 3)`` float64.
        low: ``(3,)`` lowest corner of what is broken.
        high: ``(3,)`` its highest.
        rough: How uneven walls are, as a share of ``size``.
        size: About how wide a piece is.
        seed: Which unevenness.
        stretch: ``(3, 3)`` applied to places before distances are compared, or ``None``.
        step: Called between rounds.

    Returns:
        One closed solid for each middle. Neighbours share their wall exactly.
    """
    from scipy.spatial import Voronoi

    where, count = middles.device, len(middles)
    turn = torch.eye(3, dtype=torch.float64) if stretch is None else stretch.double().cpu()
    back = torch.linalg.inv(turn)
    room = 0.08 * float((high - low).max()) + size * (0.2 + 2 * rough)
    box = torch.stack(torch.meshgrid(*[torch.stack((low[axis] - room, high[axis] + room)) for axis in range(3)], indexing="ij"), -1).reshape(-1, 3).double().cpu() @ turn.T
    first, last = box.amin(0), box.amax(0)
    own = middles.double().cpu() @ turn.T
    own = own + torch.rand(own.shape, generator=torch.Generator().manual_seed(5), dtype=torch.float64) * float((last - first).max()) * 1e-7
    # Mirrored in the sides of a box, every cell ends at it.
    crowd = [own]
    for axis in range(3):
        for side in (first, last):
            other = own.clone()
            other[:, axis] = 2 * side[axis] - other[:, axis]
            crowd.append(other)
    found = Voronoi(torch.cat(crowd).numpy())
    corners = torch.from_numpy(found.vertices)
    walls, sides = [], []
    for (one, two), ring in zip(found.ridge_points.tolist(), found.ridge_vertices):
        if min(one, two) < count and -1 not in ring and len(ring) > 2:
            walls.append(ring)
            sides.append((one, two))
    # Walls as fans, all in one web, so neighbours are split alike.
    faces, owner = [], []
    crowded = torch.cat(crowd)
    for index, (ring, (one, two)) in enumerate(zip(walls, sides)):
        spots = corners[ring]
        out = crowded[two] - crowded[one]
        lie = torch.linalg.cross(spots - spots.mean(0), torch.roll(spots, -1, 0) - spots.mean(0)).sum(0)
        ring = ring if float(lie @ out) > 0 else ring[::-1]
        for step_ in range(1, len(ring) - 1):
            faces.append((ring[0], ring[step_], ring[step_ + 1]))
            owner.append(index)
    used, index = torch.unique(torch.tensor(faces), return_inverse=True)
    places, faces, owner = corners[used] @ back.T, index.reshape(-1, 3), torch.tensor(owner)
    places, faces, owner = places.to(where), faces.to(where), owner.to(where)
    # Middles in a row may leave corners a hair apart.
    names, spots = clean.position_ids((places / size * 1e7).round())
    places = torch.zeros_like(spots, dtype=torch.float64).index_copy_(0, names, places)
    faces = names[faces]
    whole = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    faces, owner = faces[whole], owner[whole]
    sides = torch.tensor(sides, device=where)
    if rough > 0:
        before = faces
        faces, mix = refined(places, faces, size / 11, 12_000_000, step)
        # A split triangle lies in the one it came from, told by the corners its middle is a share of.
        owner = _came_from(faces, mix.rows, mix.shares, before, owner, len(places))
        places = mix.of(places)
        places = places + _waves(size, rough * size, seed, where)(places)
    ways = build.creased(places, faces, 35.0)
    out = torch.nn.functional.normalize(torch.linalg.cross(places[faces[:, 1]] - places[faces[:, 0]], places[faces[:, 2]] - places[faces[:, 0]]), dim=-1)
    wide = torch.zeros((len(sides), 3), dtype=torch.float64, device=where).index_add_(0, owner, out)
    axis = wide.abs().argmax(-1)[owner]
    lay = torch.tensor(((2, 1), (0, 2), (0, 1)), device=where)[axis]
    uvs = torch.gather(places[faces], 2, lay[:, None].expand(-1, 3, -1)) / max(float((high - low).max()), 1e-9)
    made = []
    for number in range(count):
        ahead, behind = (sides[owner, 0] == number), (sides[owner, 1] == number)
        rows = torch.cat((torch.nonzero(ahead).squeeze(1), torch.nonzero(behind).squeeze(1)))
        turned = torch.cat((torch.zeros(int(ahead.sum()), dtype=torch.bool, device=where), torch.ones(int(behind.sum()), dtype=torch.bool, device=where)))
        own_faces = torch.where(turned[:, None], faces[rows].flip(-1), faces[rows])
        own_ways = torch.where(turned[:, None, None], -ways[rows].flip(1), ways[rows])
        own_uvs = torch.where(turned[:, None, None], uvs[rows].flip(1), uvs[rows])
        kept, index = torch.unique(own_faces, return_inverse=True)
        made.append(build.Built(places[kept], index.reshape(-1, 3), own_ways, own_uvs, torch.zeros(len(rows), dtype=torch.int64, device=where)))
        if step is not None and number % 16 == 0:
            step()
    return made


def _came_from(faces, rows, shares, before, owner, count: int):
    """Which wall each split triangle lies on."""
    # Every old corner a triangle's own corners are shares of belongs to its wall.
    held = torch.where(shares[faces] > 0, rows[faces], -1).reshape(len(faces), -1)
    held = held.sort(-1, descending=True).values
    held = torch.cat((held[:, :1], torch.where(held[:, 1:] == held[:, :-1], -1, held[:, 1:])), -1).sort(-1, descending=True).values
    old = before.sort(-1, descending=True).values
    keys = (old[:, 0] * count + old[:, 1]) * count + old[:, 2]
    order = keys.argsort()
    mine = (held[:, 0] * count + held[:, 1]) * count + held[:, 2]
    return owner[order[torch.searchsorted(keys[order], mine).clamp_max(len(keys) - 1)]]


def broken(parts: list, chosen: list[int], spaces: list[build.Built], inner, joints: int = 0, smallest: float = 1e-3, step=None):
    """Parts cut along the walls of the spaces they lie in.

    Args:
        parts: Every part of the model.
        chosen: The parts that break, taken as one solid.
        spaces: The spaces.
        inner: The material of what the break lays open.
        joints: Joints in the skeleton.
        smallest: Pieces under this share of the middling one are left out as crumbs.
        step: Called between pieces.

    Returns:
        ``(pieces, crumbs, volume)``: a list of parts for each piece, how many were left out, and the volume of all together.

    Raises:
        ValueError: A part is open.
    """
    where = device.compute_device()
    where = where if where.type == "cuda" else torch.device("cpu")
    begins, so_far = {}, 0
    for index in chosen:
        begins[index] = so_far
        so_far += len(parts[index].faces)
    whole = united(_gathered(parts, chosen, where, 0))
    made = []
    for space in spaces:
        if step is not None:
            step()
        cell, gaps = solid_of(space.places.to(where), space.faces.to(where), so_far + torch.arange(len(space.faces), device=where))
        if gaps:
            raise RuntimeError("a wall between two pieces has a hole")
        answer = combine(whole, cell, "overlap")
        if not len(answer.faces):
            continue
        wall = build.part(space, "", inner)
        for shell, size in _loose(answer):
            made.append((size, answer, shell, wall))
    if not made:
        return [], 0, 0.0
    total = sum(size for size, *_ in made)
    middling = total / len(made)
    kept = [each for each in made if each[0] >= smallest * middling]
    pieces, mark = [], hashlib.sha256(kept[0][1].places.cpu().numpy().tobytes()).hexdigest()[:10]
    for number, (size, answer, shell, wall) in enumerate(kept):
        if step is not None:
            step()
        held = []
        for index in chosen:
            mask = shell & (answer.source >= begins[index]) & (answer.source < begins[index] + len(parts[index].faces))
            part = _carried(parts[index], answer, mask, begins[index], joints)
            if part is not None:
                part.name = f"{parts[index].name or 'part'} {number + 1:03d}"
                held.append(part)
        inside = _carried(wall, answer, shell & (answer.source >= so_far), so_far, joints)
        if inside is not None:
            inside.name = f"{parts[chosen[0]].name or 'part'} {number + 1:03d} inside"
            held.append(inside)
        for part in held:
            part.extras = {**part.extras, KEY: f"{mark} {number + 1}"}
        pieces.append(held)
    return pieces, len(made) - len(kept), total


def _loose(solid: Solid):
    """The separate bodies of a solid as ``(their triangles, volume)``, hollows kept with what they are in."""
    faces, count = solid.faces, len(solid.places)
    group = topology.union_find(count, torch.cat((faces[:, 0], faces[:, 1])), torch.cat((faces[:, 1], faces[:, 2])))
    names, shell = torch.unique(group[faces[:, 0]], return_inverse=True)
    corner = solid.places[faces]
    size = (corner[:, 0] * torch.linalg.cross(corner[:, 1], corner[:, 2])).sum(-1) / 6
    volume = torch.zeros(len(names), dtype=torch.float64, device=faces.device).index_add_(0, shell, size)
    if len(names) == 1:
        return [(torch.ones(len(faces), dtype=torch.bool, device=faces.device), float(volume[0]))]
    low = torch.full((len(names), 3), torch.inf, dtype=torch.float64, device=faces.device)
    low.scatter_reduce_(0, shell[:, None].expand(-1, 3), corner.amin(1), "amin")
    high = torch.full((len(names), 3), -torch.inf, dtype=torch.float64, device=faces.device)
    high.scatter_reduce_(0, shell[:, None].expand(-1, 3), corner.amax(1), "amax")
    solids = [index for index in range(len(names)) if float(volume[index]) > 0]
    into = {index: index for index in solids}
    for index in range(len(names)):
        if index in into:
            continue
        round_ = [other for other in solids if bool((low[other] <= low[index]).all() and (high[other] >= high[index]).all())]
        if round_:
            into[index] = min(round_, key=lambda other: float((high[other] - low[other]).prod()))
    held = torch.tensor([into.get(index, -1) for index in range(len(names))], device=faces.device)[shell]
    return [(held == index, float(volume[[other for other, home in into.items() if home == index]].sum())) for index in solids]
