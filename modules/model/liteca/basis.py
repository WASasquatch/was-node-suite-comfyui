"""LiteCa's low-rank gate basis: a temporal SVD of centred AdaLN gate trajectories, pooled over
gate groups through one time-by-time Gram matrix.

A gate group is a float tensor ``[steps, modules, channels]``.
"""

from __future__ import annotations

import torch

__all__ = ["gate_basis", "project"]


@torch.no_grad()
def gate_basis(groups, rank: int):
    """Factor gate trajectories into per-step coordinates and per-module weights.

    Args:
        groups: Gate groups sharing their step axis, each centred on its own time average.
        rank: Directions kept.

    Returns:
        ``(coordinates, weights, means)``: float32 ``[steps, rank]`` coordinates, one float32
        ``[rank, modules, channels]`` weight tensor per group, and each group's time average.
        Directions past the trajectories' own rank are zero.
    """
    groups = [group.float() for group in groups]
    means = [group.mean(0) for group in groups]
    steps = groups[0].shape[0]
    if rank <= 0:
        return (groups[0].new_zeros((steps, 0)),
                [group.new_zeros((0, *group.shape[1:])) for group in groups], means)
    centered = [(group - mean).flatten(1).double() for group, mean in zip(groups, means)]
    gram = sum(part @ part.T for part in centered)
    values, vectors = torch.linalg.eigh(gram)
    live = min(rank, len(values))
    chosen = values[-live:].flip(0).clamp_min(0)
    temporal = vectors[:, -live:].flip(1)
    # A direction with no energy keeps zero weights and zero coordinates.
    alive = chosen > torch.finfo(torch.float64).eps * steps * float(chosen.max())
    singular = torch.where(alive, chosen.sqrt(), torch.zeros_like(chosen))
    denominator = torch.where(alive, singular, torch.full_like(singular, float("inf")))
    weights = [
        ((temporal.T @ part) / denominator[:, None]).reshape(live, *group.shape[1:]).float()
        for part, group in zip(centered, groups)
    ]
    coordinates = (temporal * singular).float()
    if live < rank:
        coordinates = torch.nn.functional.pad(coordinates, (0, rank - live))
        weights = [torch.cat((weight, weight.new_zeros((rank - live, *weight.shape[1:]))))
                   for weight in weights]
    return coordinates, weights, means


@torch.no_grad()
def project(gates, weights, means) -> torch.Tensor:
    """Coordinates of gates outside the factored steps.

    Args:
        gates: One ``[modules, channels]`` gate tensor per group.
        weights: The groups' weights from :func:`gate_basis`.
        means: The groups' time averages from :func:`gate_basis`.

    Returns:
        Float64 ``[rank]`` coordinates.
    """
    rank = weights[0].shape[0]
    total = torch.zeros(rank, dtype=torch.float64, device=weights[0].device)
    for gate, weight, mean in zip(gates, weights, means):
        total += weight.flatten(1).double() @ (gate.float() - mean).flatten().double()
    return total
