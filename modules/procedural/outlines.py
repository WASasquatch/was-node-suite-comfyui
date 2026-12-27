"""Shapes and masks read as outlines and lines for building models.

Places are ``(x, y)`` pairs in canvas heights from the middle of the canvas, y up.
"""

from __future__ import annotations

import torch

from ..mesh import outline
from .core import VALUE, Place, Run, Shapes, mask_frames

__all__ = ["curves", "pieces"]

#: Rows of the first look for where a shape is.
FIRST = 320


def _values(shape, detail: int, reach: float, soften: float, run: Run):
    """What the outline is traced on: ``(values, level, corner, step, how closely it may be followed)``."""
    if isinstance(shape, torch.Tensor):
        mask = mask_frames(shape)[0].to(run.device, torch.float32)
        rows, columns = mask.shape
        # A small mask is drawn larger first, so its edge is followed between its pixels.
        grow = max(1, min(8, round(detail / max(rows, columns))))
        if grow > 1:
            mask = torch.nn.functional.interpolate(mask[None, None], scale_factor=grow, mode="bicubic", align_corners=False)[0, 0]
        if soften > 0:
            mask = _softened(mask, soften * grow)
        step = 1 / (rows * grow)
        corner = ((0.5 - columns * grow / 2) * step, (0.5 - rows * grow / 2) * step)
        return mask.flip(0), 0.5, corner, step, 0.3
    held = shape.now(run)
    field = getattr(shape, "gap", None)
    exact = field is not None
    field = field if exact else held.inside
    if field is None:
        return None

    def drawn(low, step, columns, rows):
        x = low[0] + step * torch.arange(columns, device=run.device)
        y = low[1] + step * torch.arange(rows, device=run.device)
        made = []
        for part in y.split(max(1, 4_000_000 // columns)):
            up, across = torch.meshgrid(part, x, indexing="ij")
            place = Place(run, torch.stack((across + run.aspect / 2, 0.5 - up), -1), step)
            values = field.at(place, VALUE)[..., 0].expand(len(part), columns)
            made.append(-values if exact else values)
        return torch.cat(made)

    # Where the shape is, then all the detail on that.
    wide = 2 * reach / FIRST
    rough = drawn((-reach, -reach), wide, FIRST + 1, FIRST + 1) > (-wide if exact else 0.02)
    if not bool(rough.any()):
        return None
    y, x = torch.nonzero(rough, as_tuple=True)
    low = [max(-reach, -reach + (int(each.min()) - 2) * wide) for each in (x, y)]
    high = [min(reach, -reach + (int(each.max()) + 2) * wide) for each in (x, y)]
    step = max(b - a for a, b in zip(low, high)) / detail
    columns, rows = (max(2, round((b - a) / step) + 1) for a, b in zip(low, high))
    values = drawn(low, step, columns, rows)
    if soften > 0:
        values = _softened(values, soften)
    return values, 0.0 if exact else 0.5, tuple(low), step, 0.1 if exact else 0.3


def _softened(values, amount: float):
    reach = max(1, round(amount * 3))
    along = torch.arange(-reach, reach + 1, device=values.device, dtype=values.dtype)
    weights = torch.exp(-0.5 * (along / amount) ** 2)
    weights = weights / weights.sum()
    held = torch.nn.functional.pad(values[None, None], (reach,) * 4, mode="replicate")
    return torch.nn.functional.conv2d(torch.nn.functional.conv2d(held, weights[None, None, None]), weights[None, None, :, None])[0, 0]


def pieces(shape, detail: int, reach: float, soften: float, run: Run) -> list:
    """The solid pieces of a shape, each an outer ring and the holes in it.

    Args:
        shape: Shapes, or a mask in any layout.
        detail: Steps along its longest side it is followed at.
        reach: Canvas heights from the middle searched each way.
        soften: Steps an edge is softened over first.
        run: The run the shape belongs to.

    Raises:
        ValueError: There is no shape, or only open lines.
    """
    found = _values(shape, detail, reach, soften, run)
    if found is None:
        if isinstance(shape, Shapes) and shape.now(run).inside is None:
            raise ValueError("these shapes are open lines, with nothing inside them. Use a closed path, a shape or text here, "
                             "or give the lines to Mesh Sweep")
        raise ValueError("no shape was found. Check that it lies within the reach and is not empty")
    values, level, corner, step, share = found
    rim = float(values.amin()) - 1 if level == 0 else 0.0
    rings = outline.trace(outline.widened(values, rim), level, (corner[0] - step, corner[1] - step), step)
    rings = [outline.simplified(ring, step * share) for ring in rings if abs(outline.area(ring)) > (2.5 * step) ** 2]
    rings = [ring for ring in rings if len(ring) > 2]
    if not rings:
        raise ValueError("no shape was found. Check that the mask or shape is not empty")
    return outline.grouped(rings)


def curves(shape, detail: int, reach: float, run: Run) -> list:
    """The lines of a shape, as ``(places, closed)`` each. Whatever is filled answers the rings round it."""
    if isinstance(shape, Shapes) and shape.now(run).inside is None:
        lines = shape.now(run).lines.detach().cpu().double()
        lines = torch.stack((lines[..., 0] - run.aspect / 2, 0.5 - lines[..., 1]), -1)
        made = outline.chains(lines)
        if not made:
            raise ValueError("the shapes hold no lines")
        return [(outline.simplified(line, 0.1 / detail, closed), closed) for line, closed in made]
    return [(ring, True) for outer, holes in pieces(shape, detail, reach, 0.0, run) for ring in (outer, *holes)]
