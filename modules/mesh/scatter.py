"""Places spread over a surface or set out in order, and the frames copies stand in there."""

from __future__ import annotations

import math

import torch

from .boolean import _Boxes, _touching

__all__ = ["frames", "path_places", "spread", "turns", "upright"]

#: Places tried at most while looking for room.
TRIED = 4_000_000


def turns(x: float = 0.0, y: float = 0.0, z: float = 0.0):
    """A turn about each axis in degrees, x first, as ``(3, 3)``."""
    made = torch.eye(3, dtype=torch.float64)
    for axis, angle in enumerate((x, y, z)):
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        one, two = (axis + 1) % 3, (axis + 2) % 3
        step = torch.eye(3, dtype=torch.float64)
        step[one, one], step[one, two], step[two, one], step[two, two] = c, -s, s, c
        made = step @ made
    return made


def upright(out: torch.Tensor):
    """``(n, 3, 3)`` turns taking y to each of ``(n, 3)`` directions the short way round."""
    x, y, z = out.unbind(-1)
    # About the axis square to both, with no angle worked out.
    share = 1 / (1 + y).clamp_min(1e-9)
    made = torch.stack((1 - x * x * share, x, -x * z * share, -x, y, -z, -x * z * share, z, 1 - z * z * share), -1).reshape(-1, 3, 3)
    flipped = y < -1 + 1e-6
    if bool(flipped.any()):
        made[flipped] = torch.diag(made.new_tensor((1.0, -1.0, -1.0)))
    return made


def frames(places, out, spin, size, lean=None, lift=None):
    """Where copies stand.

    Args:
        places: ``(n, 3)`` places.
        out: ``(n, 3)`` directions their y axis points in.
        spin: ``(n,)`` degrees each is turned about it.
        size: ``(n,)`` how large each is.
        lean: ``(n, 2)`` degrees each leans over, about its x and z axes, or ``None``.
        lift: How far each stands off its place.

    Returns:
        ``(n, 4, 4)`` float32.
    """
    places, out = places.double(), torch.nn.functional.normalize(out.double(), dim=-1)
    angle = torch.deg2rad(spin.double())
    c, s, zero, one = angle.cos(), angle.sin(), torch.zeros_like(angle), torch.ones_like(angle)
    turn = torch.stack((c, zero, s, zero, one, zero, -s, zero, c), -1).reshape(-1, 3, 3)
    if lean is not None:
        tilt = torch.deg2rad(lean.double())
        way = torch.stack((-tilt[:, 1].sin(), tilt.cos().prod(-1), tilt[:, 0].sin()), -1)
        turn = torch.matmul(upright(torch.nn.functional.normalize(way, dim=-1)), turn)
    made = torch.zeros(len(places), 4, 4, dtype=torch.float64, device=places.device)
    made[:, :3, :3] = torch.matmul(upright(out), turn) * size.double()[:, None, None]
    made[:, :3, 3] = places + (out * lift if lift else 0)
    made[:, 3, 3] = 1
    return made.float()


def spread(corners, normals, count: int, apart: float, seed: int, keep=None, step=None):
    """Places spread evenly at random over triangles.

    Args:
        corners: ``(F, 3, 3)`` triangles.
        normals: ``(F, 3, 3)`` directions at their corners.
        count: Places wanted.
        apart: The least distance between two, 0 for none.
        seed: Which spread of the many there are.
        keep: Answers ``(n,)`` chances of keeping places, from the triangle, corner weights, places and directions.
        step: Called between rounds.

    Returns:
        ``(places, directions, triangle, corner weights)``, as many as there was room for.
    """
    device = corners.device
    made = torch.Generator().manual_seed(int(seed) % (2 ** 63))
    size = torch.linalg.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]).norm(dim=-1).double()
    share = size.cumsum(0)
    if not float(share[-1]) > 0:
        none = corners.new_zeros((0, 3))
        return none, none, torch.zeros(0, dtype=torch.int64, device=device), none
    kept, rest, tried = [], [], 0
    found = 0
    while found < count and tried < TRIED:
        batch = max(1024, min(1_000_000, (count - found) * (6 if apart > 0 else 2)))
        tried += batch
        draw = torch.rand(batch, 4, generator=made, dtype=torch.float64).to(device)
        face = torch.searchsorted(share, draw[:, 0] * share[-1]).clamp_max(len(share) - 1)
        root = draw[:, 1].sqrt()
        weight = torch.stack((1 - root, root * (1 - draw[:, 2]), root * draw[:, 2]), -1).to(corners.dtype)
        spots = (corners[face] * weight[..., None]).sum(1)
        out = torch.nn.functional.normalize((normals[face] * weight[..., None]).sum(1), dim=-1)
        if keep is not None:
            stays = draw[:, 3] < keep(face, weight, spots, out)
            spots, out, face, weight = spots[stays], out[stays], face[stays], weight[stays]
        if apart > 0:
            before = torch.cat(kept) if kept else spots[:0]
            stays = _roomy(spots, before, apart)
            spots, out, face, weight = spots[stays], out[stays], face[stays], weight[stays]
        kept.append(spots)
        rest.append((out, face, weight))
        # A round that found nowhere left to stand is the last.
        fresh, found = len(spots), found + len(spots)
        if step is not None:
            step()
        if apart > 0 and fresh < max(1, batch // 5000):
            break
    return (torch.cat(kept)[:count], *(torch.cat(each)[:count] for each in zip(*rest)))


def _roomy(spots, before, apart: float):
    """Which places stay when no two may be nearer than ``apart``, those before them always staying."""
    everything = torch.cat((before, spots))
    half = apart / 2
    boxes = _Boxes(everything - half, everything + half)
    one, two = _touching(boxes, boxes)
    near = (one != two) & ((everything[one] - everything[two]).square().sum(-1) < apart * apart)
    one, two = one[near], two[near]
    count, first = len(everything), len(before)
    # Each round the earliest of its neighbours stays and they go. The order they were drawn in is random.
    state = torch.zeros(count, dtype=torch.int8, device=spots.device)
    state[:first] = 1
    gone = torch.zeros(count, dtype=torch.bool, device=spots.device)
    gone[one[two < first]] = True
    state[gone & (state == 0)] = -1
    while bool((state == 0).any()):
        open_ = (state[one] == 0) & (state[two] == 0)
        one, two = one[open_], two[open_]
        least = torch.full((count,), count, dtype=torch.int64, device=spots.device)
        least.scatter_reduce_(0, one, two, "amin")
        stays = (state == 0) & (torch.arange(count, device=spots.device) < least)
        state[stays] = 1
        gone = torch.zeros(count, dtype=torch.bool, device=spots.device)
        gone[one[stays[two]]] = True
        state[gone & (state == 0)] = -1
    return state[first:] == 1


def path_places(line, closed: bool, count: int):
    """Places set out evenly along a line, and the way it runs there.

    Args:
        line: ``(M, 3)`` places.
        closed: The last place joins the first.
        count: How many.

    Returns:
        ``(places, ways)``, each ``(count, 3)``.
    """
    from .turned import lengths

    along = lengths(line, closed)
    held = torch.cat((line, line[:1])) if closed else line
    at = torch.arange(count, dtype=torch.float64) / (count if closed else max(1, count - 1)) * float(along[-1])
    index = torch.searchsorted(along.contiguous(), at.contiguous(), right=True).clamp(1, len(along) - 1)
    way = held[index] - held[index - 1]
    share = ((at - along[index - 1]) / (along[index] - along[index - 1]).clamp_min(1e-12))[:, None]
    return held[index - 1] + way * share, torch.nn.functional.normalize(way, dim=-1)
