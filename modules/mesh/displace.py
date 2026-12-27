"""Relief pressed into a surface, with as many triangles as it needs."""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from . import arrays, clean, device, topology

__all__ = ["MAPPINGS", "displaced", "laid", "reader", "refined"]

#: Ways a flat picture is laid over a surface.
MAPPINGS = ("texture coordinates", "front", "around", "box", "solid")

#: How much longer edges may stay where the relief is flat.
COARSE = 5.0

#: Rows of skin spread out at once.
ROWS = 65536


class _Mix:
    """Corners as shares of a few corners of the mesh they came from, three unless told otherwise."""

    def __init__(self, rows, shares):
        self.rows, self.shares = rows, shares

    @classmethod
    def whole(cls, count: int, where, wide: int = 3):
        rows = torch.arange(count, device=where)[:, None].expand(-1, wide).clone()
        shares = torch.zeros((count, wide), device=where, dtype=torch.float64)
        shares[:, 0] = 1
        return cls(rows, shares)

    def halfway(self, a, b):
        """The corners half way between two others, on a triangle or a flat pair of them they share."""
        rows = torch.cat((self.rows[a], self.rows[b]), -1)
        shares = torch.cat((self.shares[a], self.shares[b]), -1) / 2
        # Shares of the same corner are added up, and those that count kept.
        wide = self.rows.shape[1]
        rows, order = rows.sort(-1)
        shares = shares.gather(-1, order)
        for index in range(2 * wide - 1, 0, -1):
            same = rows[:, index] == rows[:, index - 1]
            shares[:, index - 1] += torch.where(same, shares[:, index], 0)
            shares[:, index] = torch.where(same, 0, shares[:, index])
        shares, order = shares.topk(wide, -1)
        self.rows, self.shares = torch.cat((self.rows, rows.gather(-1, order))), torch.cat((self.shares, shares))

    def of(self, values):
        """What the corners carry, from what the old ones do."""
        shares = self.shares.to(values.dtype)
        return sum(values[self.rows[:, index]] * shares[:, index:index + 1] for index in range(shares.shape[1]))


def refined(vertices, faces, length: float, most: int, step=None, bends=None, still=None, plain=None):
    """A mesh with its longest edges halved until they are near ``length``.

    Args:
        vertices: ``(V, 3)`` places. Corners at one place split alike, so no gap opens.
        faces: ``(F, 3)`` corners.
        length: About how long edges end up. None stays longer than a third more.
        most: Most triangles allowed.
        step: Called between rounds.
        bends: Answers which of the edges between two lists of corners need splitting, given the corners as shares of the
            old ones. Edges already :data:`COARSE` times ``length`` are split only where it says so. ``None`` splits all.
        still: ``(V,)`` bool, corners whose edges between them are never split, or ``None``.
        plain: ``(V,)`` bool, corners carrying nothing a flat pair of triangles could show, so a long thin pair between them
            is cut straight across. ``None`` cuts every triangle by itself.

    Returns:
        ``(faces, mix)``: the triangles, and each corner as shares of the old ones, three or with ``plain`` four.

    Raises:
        ValueError: It would take more than ``most`` triangles.
    """
    mix = _Mix.whole(len(vertices), vertices.device, 3 if plain is None else 4)
    places = vertices.double()
    names = clean.position_ids(places)[0]
    for _ in range(48):
        corners = places[faces]
        long = torch.stack([(corners[:, index] - corners[:, (index + 1) % 3]).square().sum(-1) for index in range(3)], -1)
        split = long > length * length * 16 / 9
        if bends is not None:
            fine = split & (long <= (COARSE * length) ** 2 * 16 / 9)
            if bool(fine.any()):
                first, second = faces[fine], faces[:, [1, 2, 0]][fine]
                pairs, index = torch.unique(torch.minimum(first, second) * len(places) + torch.maximum(first, second), return_inverse=True)
                split[fine] = bends(mix, pairs // len(places), pairs % len(places))[index]
                # A triangle with one side to split is split along its longest ones.
                split = split.any(-1, keepdim=True) & (long > length * length * 16 / 9)
        if still is not None:
            split &= ~(still[faces] & still[faces[:, [1, 2, 0]]])
        if not bool(split.any()):
            break
        # Only the longest sides, and their other triangle's side with them, so thin triangles do not get thinner.
        split &= long > long.amax(-1, keepdim=True) * 0.6
        one, two = names[faces], names[faces[:, [1, 2, 0]]]
        _, shared = torch.unique(torch.minimum(one, two) * (int(names.max()) + 1) + torch.maximum(one, two), return_inverse=True)
        wanted = torch.zeros(int(shared.max()) + 1, dtype=torch.bool, device=faces.device)
        wanted[shared[split]] = True
        split = wanted[shared]
        if still is not None:
            split &= ~(still[faces] & still[faces[:, [1, 2, 0]]])
        across = None
        if plain is not None:
            across = _across(faces, places, long, split, shared, mix, plain)
            split[across[0], across[2]] = split[across[1], across[3]] = False
        count = len(faces) + int(split.sum())
        if count > most:
            raise ValueError(f"this much detail would take more than {most:,} triangles. Lower `detail`, or raise `max_faces`")
        first, second = faces, faces[:, [1, 2, 0]]
        low, high = torch.minimum(first, second)[split], torch.maximum(first, second)[split]
        total = len(places)
        pairs, index = torch.unique(low * total + high, return_inverse=True)
        low, high = pairs // total, pairs % total
        mix.halfway(low, high)
        fresh = (places[low] + places[high]) / 2
        places = torch.cat((places, fresh))
        if still is not None:
            still = torch.cat((still, still.new_zeros(len(fresh))))
        names = torch.cat((names, int(names.max()) + 1 + clean.position_ids(fresh)[0]))
        middle = torch.full(split.shape, -1, dtype=torch.int64, device=faces.device)
        middle[split] = total + index
        if plain is not None:
            plain = torch.cat((plain, plain[low] & plain[high]))
            left = torch.ones(len(faces), dtype=torch.bool, device=faces.device)
            left[across[0]] = left[across[1]] = False
            faces = torch.cat((_halved(faces[left], middle[left], places), _rungs(faces, middle, across)))
        else:
            faces = _halved(faces, middle, places)
        if step is not None:
            step()
    return faces, mix


def _across(faces, places, long, split, shared, mix, plain):
    """Flat pairs of thin triangles meeting along their longest sides, whose two other long sides are both to be split.

    Returns:
        ``(one, two, side, other, turned)``: the triangles of each pair, the side of each they meet along, and whether the
        long side of ``one`` runs up to its first shared corner rather than away from its second.
    """
    rows = torch.arange(len(faces), device=faces.device)
    side = long.argmax(-1)
    after, before = (side + 1) % 3, (side + 2) % 3
    thin = split[rows, side] & ((split.sum(-1) == 2)) & (torch.bincount(shared.reshape(-1))[shared[rows, side]] == 2) & plain[faces].all(-1)
    a, b = faces[rows, side], faces[rows, after]
    key = torch.where(thin, torch.minimum(a, b) * len(places) + torch.maximum(a, b), -1 - rows)
    key, order = key.sort()
    same = torch.nonzero(key[1:] == key[:-1]).squeeze(1)
    one, two = order[same], order[same + 1]
    up = split[one, before[one]]
    a, b, p, q = a[one], b[one], faces[one, before[one]], faces[two, before[two]]
    # The two run along the side they share in opposite ways, and their long sides lie opposite each other.
    good = (faces[two, side[two]] == b) & (split[two, before[two]] == up)
    here, along, out, to = places[a], places[b] - places[a], places[p] - places[a], places[q] - places[a]
    normal = torch.linalg.cross(along, out)
    size = normal.norm(dim=-1).clamp_min(1e-300)
    reach = along.norm(dim=-1).clamp_min(1e-300)
    away = ((to * normal).sum(-1) / size).abs()
    good &= away <= torch.maximum(size / reach * 1e-4, reach * 1e-6)
    good &= (torch.linalg.cross(to, along) * normal).sum(-1) > 0
    held = torch.where(mix.shares[torch.stack((a, b, p, q), -1)] > 0, mix.rows[torch.stack((a, b, p, q), -1)], -1).flatten(1).sort(-1).values
    different = (held >= 0) & torch.cat((torch.ones_like(held[:, :1], dtype=torch.bool), held[:, 1:] != held[:, :-1]), -1)
    good &= different.sum(-1) <= mix.rows.shape[1]
    one, two = one[good], two[good]
    return one, two, side[one], side[two], up[good]


def _rungs(faces, middle, across):
    """The four triangles of each pair of :func:`_across`, cut straight across between the middles of its long sides."""
    one, two, side, other, up = across
    a, b, p = (faces[one, (side + step) % 3] for step in range(3))
    q = faces[two, (other + 2) % 3]
    # The long sides run from the second shared corner, or up to the first.
    m = torch.where(up, middle[one, (side + 2) % 3], middle[one, (side + 1) % 3])
    n = torch.where(up, middle[two, (other + 2) % 3], middle[two, (other + 1) % 3])
    first = torch.where(up[:, None], torch.stack((b, p, m), -1), torch.stack((m, p, a), -1))
    last = torch.where(up[:, None], torch.stack((a, q, n), -1), torch.stack((n, q, b), -1))
    return torch.cat((torch.stack((a, n, m), -1), torch.stack((n, b, m), -1), first, last))


def _halved(faces, middle, places):
    """Triangles cut where their sides have been halved. ``middle`` is the new corner on each side, or -1."""
    many = (middle >= 0).sum(-1)
    made = [faces[many == 0]]
    for count in (1, 2):
        rows = many == count
        # Turned until the one side unlike the others comes first.
        odd = (middle[rows] >= 0) if count == 1 else (middle[rows] < 0)
        turn = (odd.long().argmax(-1)[:, None] + torch.arange(3, device=faces.device)) % 3
        corner, half = faces[rows].gather(1, turn), middle[rows].gather(1, turn)
        a, b, c = corner.unbind(-1)
        if count == 1:
            m = half[:, 0]
            made += [torch.stack((a, m, c), -1), torch.stack((m, b, c), -1)]
        else:
            m, n = half[:, 1], half[:, 2]
            made.append(torch.stack((m, c, n), -1))
            short = ((places[a] - places[m]).square().sum(-1) < (places[b] - places[n]).square().sum(-1))[:, None]
            made.append(torch.where(short, torch.stack((a, b, m), -1), torch.stack((a, b, n), -1)))
            made.append(torch.where(short, torch.stack((a, m, n), -1), torch.stack((b, m, n), -1)))
    rows = many == 3
    a, b, c = faces[rows].unbind(-1)
    m, n, o = middle[rows].unbind(-1)
    made += [torch.stack(each, -1) for each in ((a, m, o), (m, b, n), (o, n, c), (m, n, o))]
    return torch.cat(made)


def reader(value, pixel: float, kind: str | None = None):
    """What reads a height, a picture or a mask for :func:`laid`.

    Args:
        value: A field, an ``IMAGE``, a ``MASK``, a written colour or a number.
        pixel: The size of the smallest thing asked about, in heights of the picture.
        kind: What is read, a value where ``None``.

    Returns:
        ``(read, aspect, tiled)``: ``tiled`` where it is a picture, which starts again past its edges.
    """
    from ..model3d.made import working_run
    from ..procedural.core import VALUE, Place, mask_frames
    from ..procedural.fields import color_of

    picture = isinstance(value, torch.Tensor)
    aspect = 1.0
    if picture:
        rows, columns = value.shape[1:3] if value.ndim == 4 and value.shape[-1] in (1, 3, 4) else mask_frames(value).shape[1:]
        aspect = columns / rows
        value = value[:1]
    run = working_run(aspect)
    aspect = run.aspect
    field = color_of(value)
    kind = kind or VALUE

    def read(spots):
        made = []
        for part in spots.to(run.device, torch.float32).split(2_000_000):
            place = Place(run, part[:, :2], pixel, z=part[:, 2])
            made.append(field.at(place, kind).expand(len(part), -1))
            run.halt()
        return torch.cat(made).to(spots.device)

    return read, aspect, picture


def laid(read, mapping: str, places, normals, uvs, low, high, repeat: float, aspect: float, wrap: bool):
    """A flat picture read all over a surface.

    Args:
        read: Answers ``(count, channels)`` for ``(count, 3)`` places: across, down from the top and away from the viewer,
            in heights of the picture.
        mapping: One of :data:`MAPPINGS`.
        places: ``(count, 3)`` places on the surface.
        normals: ``(count, 3)`` directions there.
        uvs: ``(count, 2)`` texture coordinates, or ``None``.
        low: ``(3,)`` lowest corner of the box round the model.
        high: ``(3,)`` highest corner.
        repeat: Times the picture goes across the model.
        aspect: The picture's width over its height.
        wrap: Start the picture again past its edges.

    Returns:
        ``(count, channels)``.
    """
    span = float((high - low).max())
    at = (places - (low + high) / 2) / max(span, 1e-12) * repeat

    def flat(across, up, deep=None):
        x, y = across + aspect / 2, 0.5 - up
        if wrap:
            x, y = torch.remainder(x, aspect), torch.remainder(y, 1.0)
        return read(torch.stack((x, y, torch.zeros_like(x) if deep is None else deep), -1))

    if mapping == "texture coordinates":
        if uvs is None:
            raise ValueError("the model has no texture coordinates. Choose another mapping, or run Mesh UV Unwrap first")
        u, v = uvs[:, 0] * repeat, uvs[:, 1] * repeat
        if wrap:
            u, v = torch.remainder(u, 1.0), torch.remainder(v, 1.0)
        return read(torch.stack((u * aspect, v, torch.zeros_like(u)), -1))
    if mapping == "front":
        return flat(at[:, 0], at[:, 1])
    if mapping == "around":
        turn = torch.atan2(at[:, 0], at[:, 2]) / math.tau
        # As tall as it is wide where the model is widest, a whole number of times round.
        round_ = max(1, round(repeat))
        radius = (at[:, [0, 2]].norm(dim=-1)).amax().clamp_min(1e-9) / repeat
        x, y = turn * round_ * aspect, at[:, 1] / repeat / (math.tau * float(radius)) * round_ * aspect
        return read(torch.stack((torch.remainder(x + aspect / 2, aspect), torch.remainder(0.5 - y, 1.0) if wrap else 0.5 - y, torch.zeros_like(x)), -1))
    if mapping == "box":
        weight = normals.abs() ** 6
        weight = weight / weight.sum(-1, keepdim=True).clamp_min(1e-12)
        side = torch.where(normals < 0, -1.0, 1.0)
        return (weight[:, :1] * flat(-at[:, 2] * side[:, 0], at[:, 1]) + weight[:, 1:2] * flat(at[:, 0], -at[:, 2] * side[:, 1])
                + weight[:, 2:] * flat(at[:, 0] * side[:, 2], at[:, 1]))
    return flat(at[:, 0], at[:, 1], -at[:, 2])


def _rounded(mix: _Mix, vertices, normals, names, count: int):
    """New corners moved off their flat triangles onto the curve the old corners' directions describe."""
    spots = mix.of(vertices)
    lift = torch.zeros_like(spots)
    for index in range(mix.rows.shape[1]):
        rows, share = mix.rows[:, index], mix.shares[:, index:index + 1]
        # Half of what each old corner's own flat sheet says follows an arc.
        lift -= 0.5 * share * ((spots - vertices[rows]) * normals[rows]).sum(-1, keepdim=True) * normals[rows]
    # Where two triangles disagree, as at the rim of a lid, the larger lift is kept for both.
    size = lift.square().sum(-1)
    most = torch.zeros(count, dtype=size.dtype, device=size.device).scatter_reduce_(0, names, size, "amax")
    first = torch.full((count,), len(names), dtype=torch.int64, device=size.device)
    own = torch.nonzero(size >= most[names]).squeeze(1)
    first.scatter_reduce_(0, names[own], own, "amin")
    return spots + lift[first[names]]


def displaced(parts: list, joints: int, height, length: float, most: int, crease: float, step=None, even: bool = False,
              beside=()):
    """Parts with their surface moved along its own directions, staying together where they meet.

    Args:
        parts: The parts.
        joints: Joints in the skeleton.
        height: Answers ``(count,)`` metres to move for ``(count, 3)`` places, directions and ``(count, 2)`` texture
            coordinates or ``None``.
        length: About how long edges end up before they are moved.
        most: Most triangles allowed.
        crease: Folds below this many degrees are smooth.
        step: Called between portions of work.
        even: Split the whole surface as finely, not only where the relief bends.
        beside: Parts left alone. Where the others meet them nothing moves, so no gap opens.

    Returns:
        ``(parts, low, high)``: the new parts, and the least and most any corner moved.
    """
    where = device.compute_device()
    if where.type != "cuda":
        where = torch.device("cpu")
    surfaces = []
    for part in parts:
        surface = clean.surface_of(part).to(where)
        if "normals" not in surface.attributes:
            surface, _ = clean.recompute_normals(surface, crease)
        surfaces.append(surface)
    begins, so_far = [], 0
    for surface in surfaces:
        begins.append(so_far)
        so_far += surface.vertex_count
    flat = torch.cat([surface.vertices for surface in surfaces])
    vertices, normals = flat.double(), torch.cat([surface.attributes["normals"] for surface in surfaces]).double()
    uvs = torch.cat([surface.attributes["uvs"] for surface in surfaces]) if all("uvs" in surface.attributes for surface in surfaces) else None

    def bends(mix, one, two):
        """Whether the relief leaves the straight line between two corners."""
        made = []
        for a, b in zip(one.split(ROWS * 16), two.split(ROWS * 16)):
            ends = [_Mix(mix.rows[each], mix.shares[each]) for each in (a, b)]
            held = [[each.of(value).float() for each in ends] for value in (vertices, normals, *(() if uvs is None else (uvs.double(),)))]

            def at(share, held=held):
                places, ways, *spread = (low + (high - low) * share for low, high in held)
                return height(places, torch.nn.functional.normalize(ways, dim=-1), spread[0] if spread else None)

            low, high = at(0.0), at(1.0)
            made.append(torch.stack([(at(share) - low - (high - low) * share).abs() for share in (0.25, 0.5, 0.75)]).amax(0))
            if step is not None:
                step()
        return torch.cat(made) > length * 0.15

    still = None
    if beside:
        others = torch.cat([part.vertices for part in beside]).to(where).float()
        found, _ = clean.position_ids(torch.cat((others, flat)))
        still = torch.zeros(len(flat) + len(others), dtype=torch.bool, device=where)
        still[found[:len(others)]] = True
        still = still[found[len(others):]]
    plain = torch.cat([torch.full((surface.vertex_count,), part.colors is None and part.joints is None and not part.morphs
                                  and not part.material.textures(), device=where) for part, surface in zip(parts, surfaces)])
    faces, mix = refined(flat, torch.cat([surface.faces + begin for surface, begin in zip(surfaces, begins)]), length, most, step,
                         None if even else bends, still, plain)
    names, spots = clean.position_ids(mix.of(vertices).float())
    count = len(spots)
    places = _rounded(mix, vertices, normals, names, count)
    held = None
    if still is not None and bool(still.any()):
        held = torch.zeros(count, dtype=torch.bool, device=where)
        held[names[:len(flat)][still]] = True
        places = torch.where(held[names][:, None], mix.of(vertices), places)
    base = torch.zeros((count, 3), dtype=torch.float64, device=where)
    base[names] = places
    welded = names[faces]
    around = topology.vertex_normals(base, welded)
    away = height(places.float(), around[names].float(), None if uvs is None else mix.of(uvs))
    # Corners at one place move as one, by the mean of what each was told.
    total = torch.zeros(count, dtype=torch.float64, device=where).index_add_(0, names, away.double())
    away = total / torch.bincount(names, minlength=count).clamp_min(1)
    if held is not None:
        away = torch.where(held, 0.0, away)
    after = base + around * away[:, None]
    # What the relief does to the directions is added to those the model had, so a coarse model still looks round.
    change = _corner_normals(after, welded, crease) - _corner_normals(base, welded, crease)
    smooth = torch.nn.functional.normalize(mix.of(normals), dim=-1).float()
    normals = torch.nn.functional.normalize(smooth[faces] + change, dim=-1)
    owner = torch.searchsorted(torch.tensor(begins, device=where), mix.rows[faces[:, 0], 0], right=True) - 1
    made = []
    for number, (part, surface, begin) in enumerate(zip(parts, surfaces, begins)):
        chosen = owner == number
        corner, own = faces[chosen].reshape(-1), normals[chosen].reshape(-1, 3)
        keys = (own * 512).round().long() + 512
        found, index = torch.unique(((corner * 1025 + keys[:, 0]) * 1025 + keys[:, 1]) * 1025 + keys[:, 2], return_inverse=True)
        first = torch.full((len(found),), len(corner), dtype=torch.int64, device=where)
        first.scatter_reduce_(0, index, torch.arange(len(corner), device=where), "amin")
        rows = corner[first]
        shares = _Mix((mix.rows[rows] - begin).clamp_min(0), mix.shares[rows])
        attributes = {name: shares.of(value) for name, value in surface.attributes.items()
                      if name not in ("joints", "weights", "tangents", "normals") and not name.startswith(clean.MORPH_NORMAL)}
        attributes["normals"] = own[first]
        new = arrays.to_part(part, arrays.TriMesh(after[names[rows]].float(), index.reshape(-1, 3), attributes))
        if part.joints is not None and part.weights is not None:
            new = replace(new, **_skinned(part, shares.rows.cpu(), shares.shares.float().cpu(), max(joints, int(part.joints.max()) + 1)))
        made.append(new)
        if step is not None:
            step()
    return made, float(away.min()), float(away.max())


def _corner_normals(places, faces, crease: float):
    """``(F, 3, 3)`` directions, smooth over folds below ``crease``."""
    surface = clean.Surface(places, faces, topo=torch.arange(len(places), device=places.device), positions=places)
    turned, _ = clean.recompute_normals(surface, crease)
    return turned.attributes["normals"][turned.faces]


def _skinned(part, rows, shares, joints: int) -> dict:
    """Skin weights mixed from the corners each new one lies between."""
    bones, weights = [], []
    for old, share in zip(rows.split(ROWS), shares.split(ROWS)):
        dense = sum(arrays.dense_skin(part.joints[old[:, index]], part.weights[old[:, index]], joints) * share[:, index:index + 1]
                    for index in range(old.shape[1]))
        bone, weight = arrays.sparse_skin(dense)
        bones.append(bone)
        weights.append(weight)
    return {"joints": torch.cat(bones), "weights": torch.cat(weights)}
