"""A quick picture of a model from one side."""

from __future__ import annotations

import torch

from . import device
from .bvh import TriangleBVH

__all__ = ["SIDES", "from_inside", "glance", "ray"]

#: The sides a model is looked at from: the way to the viewer, right and up in the picture.
SIDES = {
    "front": ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "back": ((0.0, 0.0, -1.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "left": ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "right": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "top": ((0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
    "bottom": ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
}


class _Seen:
    """Every part of a model as one surface."""

    def __init__(self, model):
        numbers = [number for number, part in enumerate(model.parts) if part.triangle_count]
        parts = [model.parts[number] for number in numbers]
        self.where = device.compute_device()
        offsets, so_far = [], 0
        for part in parts:
            offsets.append(so_far)
            so_far += part.vertex_count
        self.vertices = torch.cat([part.vertices for part in parts]).to(self.where).float()
        self.faces = torch.cat([part.faces.long() + start for part, start in zip(parts, offsets)]).to(self.where)
        self.part = torch.cat([torch.full((part.triangle_count,), number) for number, part in zip(numbers, parts)]).to(self.where)
        self.colors = torch.stack([torch.tensor(part.material.base_color[:3]) for part in model.parts]).to(self.where).float()
        self.tree = TriangleBVH(self.vertices, self.faces, device=self.where)
        self.low, self.high = self.vertices.amin(0), self.vertices.amax(0)


def _view(seen: _Seen, side: str):
    way, right, up = (torch.tensor(each, device=seen.where) for each in SIDES[side])
    middle, half = (seen.low + seen.high) / 2, (seen.high - seen.low) / 2
    return way, right, up, middle, float((half * right.abs()).sum()), float((half * up.abs()).sum()), float((half * way.abs()).sum())


def ray(model, side: str, across: float, up: float):
    """What lies under a place in the picture from one side.

    Args:
        model: The model.
        side: One of :data:`SIDES`.
        across: 0 at the left edge of the model, 1 at the right.
        up: 0 at the bottom edge, 1 at the top.

    Returns:
        ``(place, direction, part, triangle, weights)``, or ``None`` where nothing does.
    """
    seen = _Seen(model)
    way, right, over, middle, wide, tall, deep = _view(seen, side)
    start = middle + way * (deep * 2 + 1e-3) + right * (across * 2 - 1) * wide + over * (up * 2 - 1) * tall
    return _hit(seen, start[None], -way[None])


def _hit(seen: _Seen, start, way):
    far, face, weight = seen.tree.ray_cast(start, way)
    if int(face[0]) < 0:
        return None
    corner = seen.vertices[seen.faces[face[0]]]
    out = torch.nn.functional.normalize(torch.linalg.cross(corner[1] - corner[0], corner[2] - corner[0]), dim=0)
    if float((out * way[0]).sum()) > 0:
        out = -out
    return (start[0] + way[0] * far[0]).cpu(), out.cpu(), int(seen.part[face[0]]), int(face[0]), weight[0].cpu()


def from_inside(model, start, way):
    """Where a line from inside a model comes out of it, as :func:`ray` answers, its direction pointing out."""
    seen = _Seen(model)
    start, way = start.to(seen.where).float(), way.to(seen.where).float()
    found = _hit(seen, start[None], way[None])
    if found is None:
        return None
    place, out, *rest = found
    return (place, -out if float((out.to(seen.where) * way).sum()) < 0 else out, *rest)


def glance(model, side: str = "front", size: int = 512, marks=()):
    """A shaded picture of a model.

    Args:
        model: The model.
        side: One of :data:`SIDES`.
        size: Pixels along its longer side.
        marks: ``(3,)`` places drawn as dots.

    Returns:
        ``(1, height, width, 3)`` codes. It ends where the model does.
    """
    seen = _Seen(model)
    way, right, over, middle, wide, tall, deep = _view(seen, side)
    scale = max(wide, tall, 1e-9) * 2 / size
    columns, rows = (max(16, round(2 * each / scale)) for each in (wide, tall))
    y, x = torch.meshgrid((torch.arange(rows, device=seen.where) + 0.5) / rows, (torch.arange(columns, device=seen.where) + 0.5) / columns, indexing="ij")
    start = middle + way * (deep * 2 + 1e-3) + ((x[..., None] * 2 - 1) * wide) * right + ((1 - y[..., None] * 2) * tall) * over
    start = start.reshape(-1, 3)
    _, face, _ = seen.tree.ray_cast(start, (-way).expand_as(start))
    hit = face >= 0
    corner = seen.vertices[seen.faces[face.clamp_min(0)]]
    out = torch.nn.functional.normalize(torch.linalg.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), dim=-1)
    out = torch.where(((out * way).sum(-1) < 0)[:, None], -out, out)
    light = torch.nn.functional.normalize(way + 0.6 * over - 0.5 * right, dim=0)
    shade = 0.25 + 0.75 * (out * light).sum(-1).clamp_min(0)
    color = seen.colors[seen.part[face.clamp_min(0)]].clamp(0.05, 1) * shade[:, None]
    picture = torch.where(hit[:, None], color.clamp(0, 1) ** (1 / 2.2), torch.full_like(color, 0.13)).reshape(rows, columns, 3)
    for mark in marks:
        away = mark.to(seen.where).float() - middle
        column, row = ((float((away * right).sum()) / wide + 1) / 2 * columns, (1 - float((away * over).sum()) / tall) / 2 * rows)
        far = ((torch.arange(columns, device=seen.where) + 0.5 - column)[None] ** 2 + (torch.arange(rows, device=seen.where) + 0.5 - row)[:, None] ** 2).sqrt()
        reach = max(5.0, size / 70)
        picture[(far < reach) & (far > reach * 0.62)] = picture.new_tensor((0.05, 0.05, 0.05))
        picture[far <= reach * 0.62] = picture.new_tensor((1.0, 0.35, 0.1))
    return picture[None].cpu()
