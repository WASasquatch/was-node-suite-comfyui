"""Unit quaternions ``xyzw``, turning places and each other."""

from __future__ import annotations

import math

import torch

__all__ = ["NONE", "between", "blended", "euler", "matrix_of", "product", "quaternion_of", "turned", "undone"]

#: No turn at all.
NONE = (0.0, 0.0, 0.0, 1.0)


def product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a`` after ``b``, ``(..., 4)`` each."""
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz), -1)


def undone(a: torch.Tensor) -> torch.Tensor:
    """The turn back."""
    return a * a.new_tensor((-1.0, -1.0, -1.0, 1.0))


def turned(a: torch.Tensor, places: torch.Tensor) -> torch.Tensor:
    """Places ``(..., 3)`` turned."""
    axis, places = torch.broadcast_tensors(a[..., :3], places)
    side = 2 * torch.linalg.cross(axis, places)
    return places + a[..., 3:] * side + torch.linalg.cross(axis, side)


def matrix_of(a: torch.Tensor) -> torch.Tensor:
    """``(..., 3, 3)`` of ``(..., 4)``."""
    return torch.stack([turned(a, axis.expand(*a.shape[:-1], 3)) for axis in torch.eye(3, dtype=a.dtype, device=a.device)], -1)


def quaternion_of(matrix: torch.Tensor) -> torch.Tensor:
    """``(..., 4)`` of ``(..., 3, 3)`` turns."""
    m = matrix
    spread = torch.stack((1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2], 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2],
                          1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2], 1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]), -1).clamp_min(0)
    xy, xz, yz = m[..., 1, 0] + m[..., 0, 1], m[..., 0, 2] + m[..., 2, 0], m[..., 2, 1] + m[..., 1, 2]
    wx, wy, wz = m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]
    # Read from the largest of the four, where nothing is divided by a small number.
    rows = torch.stack((torch.stack((spread[..., 0], xy, xz, wx), -1), torch.stack((xy, spread[..., 1], yz, wy), -1),
                        torch.stack((xz, yz, spread[..., 2], wz), -1), torch.stack((wx, wy, wz, spread[..., 3]), -1)), -2)
    best = spread.argmax(-1)[..., None, None].expand(*spread.shape[:-1], 1, 4)
    return torch.nn.functional.normalize(rows.gather(-2, best)[..., 0, :], dim=-1)


def between(one: torch.Tensor, two: torch.Tensor) -> torch.Tensor:
    """The shortest turn from one direction to another, ``(..., 3)`` each."""
    one, two = torch.broadcast_tensors(one, two)
    one, two = (torch.nn.functional.normalize(each, dim=-1) for each in (one, two))
    real = 1 + (one * two).sum(-1, keepdim=True)
    # Facing away, any way round will do.
    lead = torch.where(one[..., :1].abs() < 0.9, one.new_tensor((1.0, 0.0, 0.0)), one.new_tensor((0.0, 1.0, 0.0)))
    back = real < 1e-7
    side = torch.where(back, torch.linalg.cross(one, lead), torch.linalg.cross(one, two))
    return torch.nn.functional.normalize(torch.cat((side, torch.where(back, 0.0, real)), -1), dim=-1)


def blended(a: torch.Tensor, b: torch.Tensor, share) -> torch.Tensor:
    """From ``a`` to ``b`` the short way round."""
    share = torch.as_tensor(share, dtype=a.dtype, device=a.device)
    b = torch.where((a * b).sum(-1, keepdim=True) < 0, -b, b)
    angle = (a * b).sum(-1, keepdim=True).clamp(-1, 1).arccos()
    near = angle < 1e-4
    size = torch.where(near, 1.0, angle.sin())
    first = torch.where(near, 1 - share, ((1 - share) * angle).sin() / size)
    second = torch.where(near, share, (share * angle).sin() / size)
    return torch.nn.functional.normalize(a * first + b * second, dim=-1)


def euler(degrees) -> torch.Tensor:
    """A turn from degrees about x, then y, then z, as ``(4,)``."""
    made = torch.tensor(NONE, dtype=torch.float64)
    for axis, angle in enumerate(degrees):
        half = math.radians(float(angle)) / 2
        step = torch.zeros(4, dtype=torch.float64)
        step[axis], step[3] = math.sin(half), math.cos(half)
        made = product(step, made)
    return made
