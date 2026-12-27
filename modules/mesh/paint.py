"""Colour, shine and metal laid over a model, all over it or where it is hollow, worn or facing up."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable

import torch

from . import clean, device, raster, topology
from .bake import linear_to_srgb, srgb_to_linear

__all__ = ["PLACES", "Coat", "on_corners", "on_textures", "shines"]

#: Where a coat may lie.
PLACES = ("everywhere", "hollows", "edges", "upwards", "downwards")

#: Rounds of evening out used to find hollows, at most.
ROUNDS = 800

#: Texels worked out at once.
AT_ONCE = 4_000_000

#: Key a painted part keeps the name it was painted under in.
PAINTED = "was_painted"


@dataclass
class Coat:
    """One layer of paint.

    Attributes:
        where: One of :data:`PLACES`.
        size: How wide the hollows and edges looked for are, in metres.
        cover: The share of the surface it lies on.
        soft: How gradually it ends, as a share of the surface.
        amount: How much of what was there it hides.
        mask: Answers ``(count,)`` shares for places, directions and texture coordinates, or ``None``.
        color: Answers ``(count, 3)`` linear colours for the same, or ``None`` to leave the colour.
        roughness: Answers ``(count,)`` for the same, or ``None``.
        metal: Answers ``(count,)`` for the same, or ``None``.
    """

    where: str = "everywhere"
    size: float = 0.02
    cover: float = 1.0
    soft: float = 0.1
    amount: float = 1.0
    mask: Callable | None = None
    color: Callable | None = None
    roughness: Callable | None = None
    metal: Callable | None = None


class _Surface:
    """The chosen parts as one, corners standing together shared."""

    def __init__(self, parts, where):
        self.begins, so_far = [], 0
        for part in parts:
            self.begins.append(so_far)
            so_far += part.vertex_count
        vertices = torch.cat([part.vertices for part in parts]).to(where)
        faces = torch.cat([part.faces.long() + begin for part, begin in zip(parts, self.begins)]).to(where)
        self.names, self.spots = clean.position_ids(vertices)
        self.faces = self.names[faces]
        self.normals = topology.vertex_normals(self.spots.double(), self.faces).float()
        size = topology.face_areas(self.spots.double(), self.faces)
        self.size = torch.zeros(len(self.spots), dtype=torch.float64, device=where)
        self.size.index_add_(0, self.faces.reshape(-1), size.repeat_interleave(3) / 3)

    def hollow(self, size: float, step=None):
        """How far each place lies below those around it, against ``size``. Below 0 where it stands out."""
        pairs = torch.cat((self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]])).sort(-1).values
        pairs = torch.unique(pairs, dim=0) if len(pairs) < 2_000_000 else _pairs(pairs, len(self.spots))
        one, two = pairs.unbind(-1)
        apart = float((self.spots[one] - self.spots[two]).norm(dim=-1).mean())
        rounds = max(1, min(ROUNDS, round(2 * (size / max(apart, 1e-12)) ** 2)))
        many = torch.bincount(pairs.reshape(-1), minlength=len(self.spots)).clamp_min(1).float()[:, None]
        held = self.spots
        for number in range(rounds):
            total = torch.zeros_like(held).index_add_(0, one, held[two]).index_add_(0, two, held[one])
            held = (held + total / many) / 2
            if step is not None and number % 50 == 0:
                step()
        return ((held - self.spots) * self.normals).sum(-1) / size

    def order(self, coat: Coat, step=None):
        """``(places,)`` the share of the surface that comes before each place, first where the coat lies thickest."""
        if coat.where in ("hollows", "edges"):
            value = self.hollow(coat.size, step) * (1 if coat.where == "hollows" else -1)
        else:
            value = self.normals[:, 1] * (1 if coat.where == "upwards" else -1)
        value = (value * 100000).round()
        names, index = torch.unique(-value, return_inverse=True)
        size = torch.zeros(len(names), dtype=torch.float64, device=value.device).index_add_(0, index, self.size)
        return ((size.cumsum(0) - size) / size.sum().clamp_min(1e-300)).float()[index]


def _pairs(pairs, count: int):
    names = torch.unique(pairs[:, 0] * count + pairs[:, 1])
    return torch.stack((torch.div(names, count, rounding_mode="floor"), names % count), -1)


def _cover(coat: Coat, order):
    """How thick a coat lies at places that come at ``order``."""
    if order is None:
        return 1.0
    if coat.cover <= 0 or coat.cover >= 1:
        return float(coat.cover >= 1)
    # Never softer than leaves room for, so the share covered is the one asked for.
    soft = max(1e-4, min(coat.soft, 2 * coat.cover, 2 * (1 - coat.cover)))
    share = ((coat.cover + soft / 2 - order) / soft).clamp(0, 1)
    return share * share * (3 - 2 * share)


def _mixed(coat: Coat, order, places, normals, uvs, color, roughness, metal):
    """What places look like under a coat, from what they were."""
    share = _cover(coat, order)
    if coat.mask is not None:
        share = share * coat.mask(places, normals, uvs).clamp(0, 1)
    share = share * coat.amount
    if not isinstance(share, torch.Tensor):
        share = places.new_full((len(places),), share)
    if coat.color is not None:
        color = color.clone()
        color[:, :3] += (coat.color(places, normals, uvs).clamp(0, 1) - color[:, :3]) * share[:, None]
    if coat.roughness is not None:
        roughness = roughness + (coat.roughness(places, normals, uvs).clamp(0, 1) - roughness) * share
    if coat.metal is not None:
        metal = metal + (coat.metal(places, normals, uvs).clamp(0, 1) - metal) * share
    return color, roughness, metal, share


def shines(shine: torch.Tensor, most: int):
    """A few pairs of numbers that stand for many.

    Args:
        shine: ``(count, 2)`` numbers.
        most: Most pairs answered.

    Returns:
        ``(middles, nearest)``: the pairs, and which of them each row is nearest to.
    """
    middles = shine.new_empty((0, 2))
    away = (shine - shine.mean(0)).square().sum(-1)
    for _ in range(max(1, int(most))):
        if len(middles) and float(away.amax()) < 0.0025:
            break
        middles = torch.cat((middles, shine[away.argmax()][None]))
        away = torch.cdist(shine, middles).square().amin(-1)
    for _ in range(12):
        nearest = torch.cdist(shine, middles).argmin(-1)
        count = torch.bincount(nearest, minlength=len(middles)).clamp_min(1)
        middles = torch.zeros_like(middles).index_add_(0, nearest, shine) / count[:, None]
    return middles, torch.cdist(shine, middles).argmin(-1)


def _plain(part) -> None:
    """Refuse a part drawn with a picture."""
    if part.material.base_color_texture is not None or part.material.metallic_roughness_texture is not None:
        raise ValueError(f"part '{part.name}' is drawn with a picture, which paint on its corners cannot change. Set `onto` to `texture`")


def on_corners(parts: list, coat: Coat, most: int = 6, step=None) -> tuple[list[tuple], float]:
    """Paint parts on the corners of their triangles, split by shine.

    Args:
        parts: The parts.
        coat: The paint.
        most: Most materials each painted part is split into.
        step: Called between portions of work.

    Returns:
        ``(pieces, covered)``: each new part with the numbers of the parts it was made from, and the share of the surface
        under the coat.

    Raises:
        ValueError: A part is drawn with a picture.
    """
    from ..model3d.merge import merge_parts, subset_part

    where = device.compute_device()
    for part in parts:
        _plain(part)
    surface = _Surface(parts, where)
    order = surface.order(coat, step) if coat.where != "everywhere" else None
    under, whole = 0.0, 0.0
    # Pieces an earlier coat split apart are painted together again.
    groups: dict = {}
    for number, part in enumerate(parts):
        groups.setdefault((part.extras.get(PAINTED) or f"\0{number}", part.joints is None), []).append(number)
    made = []
    for (name, _), members in groups.items():
        held, looks = [], []
        for number in members:
            part, begin = parts[number], surface.begins[number]
            rows = surface.names[begin:begin + part.vertex_count]
            color = torch.tensor(part.material.base_color, dtype=torch.float32, device=where).expand(part.vertex_count, 4)
            color = color * part.colors.to(where).float() if part.colors is not None else color.clone()
            rough, metal = (color.new_full((part.vertex_count,), float(value)) for value in (part.material.roughness, part.material.metallic))
            places, normals = surface.spots[rows], surface.normals[rows]
            uvs = part.uvs.to(where) if part.uvs is not None else None
            color, rough, metal, share = _mixed(coat, None if order is None else order[rows], places, normals, uvs, color, rough, metal)
            size = surface.size[rows].float()
            under, whole = under + float((share * size).sum()), whole + float(size.sum())
            fresh = subset_part(part, torch.arange(part.triangle_count))
            fresh.colors = color.cpu()
            held.append(fresh)
            looks.append(torch.stack((rough, metal), -1).cpu())
            if step is not None:
                step()
        # Sharing one material lets the pieces be joined.
        for fresh in held:
            fresh.material = copy.copy(held[0].material)
        together = merge_parts(held) if len(held) > 1 else held[0]
        shine = torch.cat(looks).to(where)[together.faces.to(where)].mean(1)
        middles, nearest = shines(shine, most)
        name = name if not name.startswith("\0") else parts[members[0]].name
        ranked = torch.bincount(nearest, minlength=len(middles)).argsort(descending=True).tolist()
        found = 0
        for index in ranked:
            chosen = torch.nonzero(nearest == index).squeeze(1).cpu()
            if not len(chosen):
                continue
            rough, metal = middles[index].tolist()
            piece = subset_part(together, chosen, name if len(middles) == 1 else f"{name} {found + 1}")
            piece.material = copy.copy(together.material)
            piece.material.name = piece.name
            piece.material.base_color = (1.0, 1.0, 1.0, float(together.material.base_color[3]))
            piece.material.roughness, piece.material.metallic = round(rough, 4), round(metal, 4)
            piece.extras[PAINTED] = name
            found += 1
            made.append((piece, members))
    return made, under / max(whole, 1e-12)


def on_textures(parts: list, coat: Coat, size: int, step=None) -> tuple[list, float]:
    """Paint parts on pictures laid over their texture coordinates.

    Args:
        parts: The parts.
        coat: The paint.
        size: Texels along each side of the pictures.
        step: Called between portions of work.

    Returns:
        ``(parts, covered)``: the new parts, and the share of the surface under the coat.

    Raises:
        ValueError: A part has no texture coordinates, or several places share the same ones.
    """
    from ..model3d.scene import Texture

    where = device.compute_device()
    surface = _Surface(parts, where)
    order = surface.order(coat, step) if coat.where != "everywhere" else None
    made, under, whole = [], 0.0, 0.0
    for part, begin in zip(parts, surface.begins):
        said = f"part '{part.name}'"
        if part.uvs is None:
            raise ValueError(f"{said} has no texture coordinates to paint a picture by. Run Mesh UV Unwrap first, or paint on `corners`")
        uvs, faces = part.uvs.to(where).float(), part.faces.long().to(where)
        if float(uvs.amin()) < -1e-3 or float(uvs.amax()) > 1 + 1e-3:
            raise ValueError(f"the texture of {said} repeats over it, so paint in one place would show in others. Run Mesh UV Unwrap "
                             "first, or paint on `corners`")
        names = surface.names[begin:begin + part.vertex_count]
        cover = raster.rasterize(uvs[faces] * size, size, size)
        inner = cover.select(cover.barycentric.amin(-1) > 0.05)
        count = torch.bincount(inner.pixel, minlength=size * size)
        if float((count > 1).sum()) > 0.02 * max(1.0, float((count > 0).sum())):
            raise ValueError(f"different places of {said} share the same texture coordinates, so paint in one would show in the others. "
                             "Run Mesh UV Unwrap first, or paint on `corners`")
        filled = torch.zeros(size * size, dtype=torch.bool, device=where)
        filled[cover.pixel] = True
        first = torch.full((size * size,), len(cover.pixel), dtype=torch.int64, device=where)
        first.scatter_reduce_(0, cover.pixel, torch.arange(len(cover.pixel), device=where), "amin")
        texel = torch.nonzero(filled).squeeze(1)
        cover = cover.select(first[texel])
        material = part.material
        images = torch.zeros((size * size, 6), device=where)
        for part_ in torch.arange(len(texel), device=where).split(AT_ONCE):
            corner, weight = faces[cover.face[part_]], cover.barycentric[part_][..., None]

            def of(values, corner=corner, weight=weight):
                return (values[corner] * weight).sum(1)

            places = of(surface.spots[names])
            normals = torch.nn.functional.normalize(of(surface.normals[names]), dim=-1)
            spots = of(uvs)
            color = torch.tensor(material.base_color, dtype=torch.float32, device=where).expand(len(part_), 4)
            if material.base_color_texture is not None:
                texture = material.base_color_texture
                old = raster.sample_texture(texture.image, spots, texture.wrap_s, texture.wrap_t)
                alpha = old[:, 3:4] if old.shape[1] > 3 else torch.ones_like(old[:, :1])
                color = color * torch.cat((srgb_to_linear(old[:, :3]), alpha), -1)
            if part.colors is not None:
                color = color * of(part.colors.to(where).float())
            rough, metal = (color.new_full((len(part_),), float(value)) for value in (material.roughness, material.metallic))
            if material.metallic_roughness_texture is not None:
                texture = material.metallic_roughness_texture
                old = raster.sample_texture(texture.image, spots, texture.wrap_s, texture.wrap_t)
                rough, metal = rough * old[:, 1], metal * old[:, 2]
            rank = None if order is None else of(order[names][:, None])[:, 0]
            color, rough, metal, share = _mixed(coat, rank, places, normals, spots, color, rough, metal)
            images[texel[part_]] = torch.cat((linear_to_srgb(color[:, :3].clamp(0, 1)), color[:, 3:], rough[:, None], metal[:, None]), -1)
            under, whole = under + float(share.sum()), whole + len(share)
            if step is not None:
                step()
        nearest = raster.nearest_filled(filled.reshape(size, size), max(4, size // 128))
        images = raster.fill_gaps(images.reshape(size, size, 6), nearest, images[texel].mean(0)).cpu()
        clear = float(images[..., 3].min()) < 0.999
        new = copy.copy(part)
        new.colors = None
        new.material = copy.copy(material)
        new.material.base_color, new.material.roughness, new.material.metallic = (1.0, 1.0, 1.0, 1.0), 1.0, 1.0
        new.material.base_color_texture = Texture(images[..., :4 if clear else 3].contiguous(), name=f"{part.name}_base_color")
        shine = torch.stack((torch.ones_like(images[..., 4]), images[..., 4], images[..., 5]), -1).contiguous()
        new.material.metallic_roughness_texture = Texture(shine, name=f"{part.name}_metallic_roughness")
        made.append(new)
    return made, under / max(whole, 1e-12)
