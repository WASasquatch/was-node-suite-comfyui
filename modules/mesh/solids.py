"""Joining, cutting and overlapping the parts of a model, with everything they carry."""

from __future__ import annotations

from dataclasses import replace

import torch

from . import arrays, boolean, device, transfer

__all__ = ["combine_parts"]


def _gathered(parts, names: list[int], where, begin: int):
    """Parts as one solid, its triangles numbered on from ``begin``."""
    places, faces, so_far = [], [], 0
    for index in names:
        places.append(parts[index].vertices.double())
        faces.append(parts[index].faces.long() + so_far)
        so_far += len(parts[index].vertices)
    faces = torch.cat(faces)
    solid, gaps = boolean.solid_of(torch.cat(places), faces, begin + torch.arange(len(faces)))
    if gaps:
        said = ", ".join(repr(parts[index].name or f"part {index}") for index in names[:4])
        raise ValueError(
            f"{said} {'is' if len(names) == 1 else 'are'} not closed: {gaps:,} edges have nothing on their other side, so there is "
            "no inside to work with. Close the holes with Mesh Clean, or leave the open parts out with the parts input")
    return solid.moved(where)


def _weights(places, corners):
    """How much of each corner of a triangle each place is, ``(count, 3)``."""
    a, b, c = corners.unbind(1)
    one, two, at = b - a, c - a, places - a
    aa, ab, bb = (one * one).sum(-1), (one * two).sum(-1), (two * two).sum(-1)
    pa, pb = (at * one).sum(-1), (at * two).sum(-1)
    size = aa * bb - ab * ab
    fine = size > 1e-24 * aa * bb
    size = torch.where(fine, size, 1.0)
    v, w = (bb * pa - ab * pb) / size, (aa * pb - ab * pa) / size
    made = torch.stack((1 - v - w, v, w), -1)
    # A triangle with no area has only its nearest corner to give.
    nearest = torch.nn.functional.one_hot((corners - places[:, None]).square().sum(-1).argmin(-1), 3).to(made.dtype)
    made = torch.where(fine[:, None], made.clamp(0, 1), nearest)
    return made / made.sum(-1, keepdim=True)


def _carried(part, solid: boolean.Solid, chosen, begin: int, joints: int, skin_of=None):
    """A part's own triangles as an operation left them.

    Args:
        part: The part before.
        solid: The answer.
        chosen: ``(F,)`` bool, the triangles that came from the part.
        begin: The number of the part's first triangle.
        joints: Joints in the skeleton.
        skin_of: Skinned meshes to take skin weights from where the part has none.
    """
    where = solid.places.device
    faces, flipped = solid.faces[chosen], solid.flipped[chosen]
    if not len(faces):
        return None
    source = solid.source[chosen] - begin
    mesh = arrays.from_part(part, joints)
    corner, owner = faces.reshape(-1), source.repeat_interleave(3)
    old = mesh.faces.to(where)
    vertices = mesh.vertices.to(where).double()
    triangles = vertices[old[owner]]
    places = solid.places[corner]
    weights = _weights(places, triangles)
    # A corner the part already had keeps its own numbers.
    size = float((vertices.amax(0) - vertices.amin(0)).max())
    kept = (triangles - places[:, None]).square().sum(-1)
    near = kept.min(-1)
    same = near.values < (1e-6 * size) ** 2
    known = old[owner, near.indices]
    # Two corners of the answer never become one, however near the same old corner they lie.
    keys = (known * (len(solid.places) + 1) + corner) * 2 + flipped.repeat_interleave(3)
    samples = transfer.Samples(owner, torch.where(same[:, None], torch.nn.functional.one_hot(near.indices, 3).to(weights.dtype), weights),
                               near.values, places)
    held = transfer.interpolate(mesh, samples)
    for name in ("normals", "tangents"):
        if name in held:
            held[name] = torch.where(flipped.repeat_interleave(3)[:, None], -held[name], held[name])
    # New corners are shared where everything they carry agrees.
    mixed = corner.clone()
    seed = torch.Generator().manual_seed(11)
    for value in held.values():
        rounded = (value.double() * 8192).round().long()
        factor = torch.randint(1, 2 ** 40, (rounded.shape[1],), generator=seed).to(where) * 2 + 1
        mixed = mixed * 1099511628211 + (rounded * factor).sum(-1)
    mixed = torch.where(same, keys, -1 - (mixed & (2 ** 62 - 1)))
    found, index = torch.unique(mixed, return_inverse=True)
    first = torch.full((len(found),), len(corner), dtype=torch.int64, device=where)
    first.scatter_reduce_(0, index, torch.arange(len(corner), device=where), "amin")
    held = {name: value[first] for name, value in held.items()}
    spots = places[first].float()
    if joints and "skin" not in held and skin_of:
        held["skin"] = _skinned(skin_of, spots)
    made = arrays.TriMesh(spots, index.reshape(-1, 3), held)
    return replace(arrays.to_part(part, made), extras=dict(part.extras))


def _skinned(meshes, places):
    """The skin weights of the nearest place on any of several meshes."""
    best, held = None, None
    for mesh in meshes:
        found, samples = transfer.transfer(mesh, places, ["skin"])
        value = found["skin"].to(places.device)
        far = samples.distance.to(places.device)
        if best is None:
            best, held = far, value
        else:
            nearer = far < best
            best, held = torch.where(nearer, far, best), torch.where(nearer[:, None], value, held)
    return held


def combine_parts(parts: list, first: list[int], second: list[int], operation: str, joints: int = 0, cut_as: int | None = None) -> dict:
    """Work two groups of parts into one closed surface, changed in place.

    Args:
        parts: Every part of the model.
        first: The parts worked on.
        second: The parts joined to them, cut out of them or overlapped with them. Empty joins the first with themselves.
        operation: One of `boolean.OPERATIONS`.
        joints: Joints in the skeleton.
        cut_as: The part whose material the second group's surface takes, or ``None`` to keep its own.

    Returns:
        ``open`` edges and ``corners`` of the answer. A part with nothing left becomes ``None`` in ``parts``.

    Raises:
        ValueError: A group is open, or nothing is left.
    """
    where = device.compute_device()
    if where.type != "cuda":
        # Only these work at the full size of the numbers.
        where = torch.device("cpu")
    order = [*first, *second]
    begins, so_far = {}, 0
    for index in order:
        begins[index] = so_far
        so_far += len(parts[index].faces)
    skins = [arrays.from_part(parts[index], joints) for index in first if joints and parts[index].joints is not None]
    one = _gathered(parts, first, where, 0)
    two = _gathered(parts, second, where, begins[second[0]]) if second else None
    one = boolean.united(one)
    if two is not None:
        one = boolean.combine(one, boolean.united(two), operation)
    if not len(one.faces):
        raise ValueError("nothing is left. " + ("The two models do not touch" if operation == "overlap" else "The second model covers all of the first"))
    for index in order:
        begin = begins[index]
        chosen = (one.source >= begin) & (one.source < begin + len(parts[index].faces))
        made = _carried(parts[index], one, chosen, begin, joints, skins)
        if made is not None and cut_as is not None and index in second:
            made.material = parts[cut_as].material if parts[cut_as] is not None else made.material
        parts[index] = made
    return {"open": boolean.openings(one.faces, len(one.places)), "corners": len(one.places)}
