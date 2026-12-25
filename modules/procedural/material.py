"""Surfaces described by maps, and the light that falls on them."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .core import COLOR, VALUE, VECTOR, Field, constant, encode
from .fields import join_color, relief
from .space import _studio

__all__ = ["FORMATS", "facing_of", "maps_of", "relit"]

#: Which way green points in a normal map: up, or down.
FORMATS = ("OpenGL", "DirectX")


def facing_of(field: Field, how: str = "OpenGL") -> Field:
    """The way a surface points, read from a normal map's colours. A direction is taken as it is.

    Args:
        field: The normal map, or a direction right, down and towards the viewer.
        how: One of :data:`FORMATS`.
    """
    if field.kind != COLOR:
        return field
    flip = how == "OpenGL"

    def body(place):
        code = encode(field.at(place, COLOR)[..., :3].clamp_min(0)) * 2 - 1
        return F.normalize(code * code.new_tensor((1.0, -1.0 if flip else 1.0, 1.0)) + code.new_tensor((0.0, 0.0, 1e-6)), dim=-1)

    return Field(VECTOR, body, (field,), op=("facing_read", {"field": field, "flip": flip}))


def relit(color: Field, normal: Field | None, rough: Field, metal: Field, free: Field | None, lamp: tuple, light: Field,
          power: Field, shade: float = 0.8, falloff: float = 0.0, mirror: float = 0.5) -> Field:
    """A flat look lit by a lamp held over it.

    Args:
        color: Its own colour.
        normal: The way it points: right, down and towards the viewer, or ``None`` for flat.
        rough: 0 like a mirror to 1 like chalk.
        metal: 0 for plastic, stone or skin and 1 for bare metal.
        free: 1 in the open to 0 shut in, or ``None``.
        lamp: Where the lamp is: across and down the canvas from 0 to 1, and canvas heights above it.
        light: The lamp's colour.
        power: The lamp's brightness.
        shade: Share of the light that comes from the lamp rather than from all around.
        falloff: How quickly the lamp dies away across the canvas, 0 for never.
        mirror: How much of a studio stands reflected in it.
    """
    def body(place):
        x, y, up = (each.at(place, VALUE)[..., 0] for each in lamp)
        look, (across, down) = color.at(place, COLOR), place.xy.unbind(-1)
        base = look[..., :3] / look[..., 3:].clamp_min(1e-6)
        way_ = torch.stack(torch.broadcast_tensors(x * place.run.aspect - across, y - down, -up.clamp_min(0.01)), -1)
        ray = F.normalize(torch.stack(((across - place.run.aspect / 2) * 0.35, (down - 0.5) * 0.35, torch.ones_like(down)), -1), dim=-1)
        if normal is None:
            facing = torch.zeros_like(ray) + ray.new_tensor((0.0, 0.0, -1.0))
        else:
            facing = F.normalize(normal.at(place, VECTOR) * ray.new_tensor((1.0, 1.0, -1.0)) + ray.new_tensor((0.0, 0.0, -1e-6)), dim=-1)
        roughness = rough.at(place, VALUE).clamp(0.04, 1)
        bare = metal.at(place, VALUE).clamp(0, 1)
        open_ = 1.0 if free is None else free.at(place, VALUE)
        bright = light.at(place, COLOR)[..., :3] * power.at(place, VALUE) / (1 + 8 * falloff * (way_[..., :2] ** 2).sum(-1, keepdim=True))
        near = F.normalize(way_, dim=-1)
        towards = -(facing * ray).sum(-1, keepdim=True).clamp(-1, -1e-3)
        fall = (facing * near).sum(-1, keepdim=True).clamp(0, 1)
        first = 0.04 + (base - 0.04) * bare
        half = F.normalize(near - ray, dim=-1)
        high, edge = (facing * half).sum(-1, keepdim=True).clamp(0, 1), (1 + (half * ray).sum(-1, keepdim=True).clamp(-1, 0)) ** 5
        sharp, hidden = roughness ** 4, roughness ** 2 / 2
        spread = sharp / ((high * high * (sharp - 1) + 1) ** 2).clamp_min(1e-7)
        spark = spread * 0.25 / ((fall * (1 - hidden) + hidden) * (towards * (1 - hidden) + hidden)) * fall * (first + (1 - first) * edge)
        rim = first + ((1 - roughness).maximum(first) - first) * (1 - towards) ** 5
        around = _studio(ray + facing * 2 * towards)[..., None] * rim * open_ * mirror
        lit = base * (1 - bare) * (1 - shade + shade * fall * bright) * open_ + (spark * bright).clamp(0, 40) + around
        return torch.cat((lit, torch.ones_like(lit[..., :1])), -1) * look[..., 3:]

    return Field(COLOR, body, (color, normal, rough, metal, free, *lamp, light, power), op=("relit", {
        "color": color, "normal": normal, "rough": rough, "metal": metal, "free": free, "lamp": lamp, "light": light,
        "power": power, "shade": float(shade), "falloff": float(falloff), "mirror": float(mirror)}))


def maps_of(height: Field, depth: Field, reach: float, rough: Field, metal: Field, how: str = "OpenGL") -> dict[str, Field]:
    """The maps a renderer asks for, from a height.

    Args:
        height: The height, 0 to 1.
        depth: Canvas heights a height of 1 stands out.
        reach: Canvas heights around each place that shade it.
        rough: 0 like a mirror to 1 like chalk.
        metal: 0 for plastic, stone or skin and 1 for bare metal.
        how: One of :data:`FORMATS`.

    Returns:
        ``facing`` (a direction), ``normal`` (its colours), ``occlusion``, ``curvature``, and ``packed`` with occlusion in
        red, roughness in green and metal in blue.
    """
    made = relief(height, depth, reach)
    facing = made["normal"]
    sign = -1.0 if how == "OpenGL" else 1.0

    def body(place):
        code = facing.at(place, VECTOR) * place.xy.new_tensor((0.5, 0.5 * sign, 0.5)) + 0.5
        return code

    codes = Field(VECTOR, body, (facing,), op=("codes", {"field": facing, "sign": sign}))

    def painted(place):
        from .core import decode

        code = codes.at(place, VECTOR)
        return torch.cat((decode(code), torch.ones_like(code[..., :1])), -1)

    normal = Field(COLOR, painted, (codes,), op=("painted", {"field": codes}))
    return {"facing": facing, "normal": normal, "occlusion": made["occlusion"], "curvature": made["curvature"],
            "packed": join_color(made["occlusion"], rough, metal, constant(1.0))}
