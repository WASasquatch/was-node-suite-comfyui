"""LiteCa's Test-Time Correction: the readout tangent of a normalised hidden state, the
box-constrained ridge fit of the correction weights, its nested prefix fits, and rank selection.
"""

from __future__ import annotations

from math import isfinite

import torch

__all__ = ["RANK_POLICIES", "fit_prefixes", "select_rank", "solve", "system", "tangent"]

#: Rank policies: a fixed rank, an automatic rank that only lowers, an automatic rank free to rise.
RANK_POLICIES = ("fixed", "auto lowering", "auto free")

MAX_ITERATIONS = 10000
TOLERANCE = 1e-10


def tangent(kind: str, eps: float, full: torch.Tensor, direction: torch.Tensor):
    """The change a normalisation layer's output takes for a change of its input.

    Args:
        kind: ``layer`` for a layer norm, ``rms`` for an RMS norm, both over the last axis.
        eps: The norm's epsilon.
        full: The hidden state the norm is linearised at.
        direction: The change of the hidden state.

    Returns:
        ``(unit, size)``: the tangent normalised the way the same norm would normalise it, and the
        factor that restores its length, so ``norm(unit) * size`` is the tangent before any affine.
    """
    centered = full - full.mean(-1, keepdim=True) if kind == "layer" else full
    spread = torch.sqrt(centered.square().mean(-1, keepdim=True) + eps)
    normal = centered / spread
    change = direction - direction.mean(-1, keepdim=True) if kind == "layer" else direction
    change = (change - normal * (normal * direction).mean(-1, keepdim=True)) / spread
    size = torch.sqrt(change.square().mean(-1, keepdim=True) + eps)
    return change, size


def system(columns, target):
    """The normal equations of a least-squares fit of ``target`` by ``columns``.

    Args:
        columns: Readout tangents of the correction directions, each flat.
        target: Readout tangent of the gap the directions close, flat.

    Returns:
        ``(gram, rhs)`` as float64 CPU tensors.
    """
    count = len(columns)
    gram = torch.zeros(count, count, dtype=torch.float64)
    rhs = torch.zeros(count, dtype=torch.float64)
    wide = [column.double() for column in columns]
    goal = target.double()
    for i in range(count):
        rhs[i] = float(torch.sum(wide[i] * goal))
        for j in range(i, count):
            gram[i, j] = gram[j, i] = float(torch.sum(wide[i] * wide[j]))
    return gram, rhs


def _kkt(matrix, rhs, point, low, high) -> float:
    gradient = matrix @ point - rhs
    violation = torch.where(point <= low, gradient.clamp_max(0), gradient)
    violation = torch.where(point >= high, gradient.clamp_min(0), violation)
    return float(violation.abs().max()) / max(float(rhs.abs().max()), 1e-30)


def solve(gram, rhs, bounds, ridge: float):
    """Minimise the ridge least-squares objective inside a box.

    Args:
        gram: Symmetric positive semidefinite ``[n, n]`` matrix.
        rhs: ``[n]`` right-hand side.
        bounds: ``(low, high)`` every weight stays inside.
        ridge: Ridge weight, scaled by the mean of the Gram diagonal.

    Returns:
        ``(weights, converged)``: the weights as floats, and whether the optimality conditions hold.
    """
    low, high = float(bounds[0]), float(bounds[1])
    gram = gram.detach().to(device="cpu", dtype=torch.float64)
    rhs = rhs.detach().to(device="cpu", dtype=torch.float64)
    count = rhs.numel()
    if count == 0:
        return (), True
    gram = (gram + gram.T) * 0.5
    shift = ridge * float(gram.trace()) / count + 1e-30
    matrix = gram + shift * torch.eye(count, dtype=torch.float64)
    try:
        point = torch.linalg.solve(matrix, rhs)
    except RuntimeError:
        point = torch.linalg.lstsq(matrix, rhs[:, None]).solution[:, 0]
    point = point.clamp(low, high)
    if not bool(torch.isfinite(point).all()):
        point = torch.zeros_like(rhs).clamp(low, high)
    residual = _kkt(matrix, rhs, point, low, high)
    iterations = 0
    while residual > TOLERANCE and iterations < MAX_ITERATIONS:
        for i in range(count):
            diagonal = float(matrix[i, i])
            partial = float(rhs[i] - matrix[i] @ point + matrix[i, i] * point[i])
            if diagonal > 0:
                point[i] = min(high, max(low, partial / diagonal))
            else:
                point[i] = high if partial > 0 else low if partial < 0 else min(high, max(low, 0.0))
        iterations += 1
        residual = _kkt(matrix, rhs, point, low, high)
    return tuple(float(value) for value in point), residual <= TOLERANCE


def fit_prefixes(gram, rhs, bounds, ridge: float):
    """Fit the weights of every leading set of directions.

    Args:
        gram: ``[n, n]`` Gram matrix of the directions' readout tangents.
        rhs: ``[n]`` right-hand side.
        bounds: ``(low, high)`` every weight stays inside.
        ridge: Ridge weight.

    Returns:
        ``n + 1`` tuples, the ``k``-th holding the weights of the first ``k`` directions.

    Raises:
        RuntimeError: A fit did not reach its optimality conditions.
    """
    fits = [()]
    for size in range(1, rhs.numel() + 1):
        values, converged = solve(gram[:size, :size], rhs[:size], bounds, ridge)
        if not converged or any(not isfinite(value) for value in values):
            raise RuntimeError(
                f"LiteCa: the correction fit of {size} direction(s) did not converge. "
                "Raise ridge, or set correction to fixed."
            )
        fits.append(values)
    return tuple(fits)


def select_rank(errors, previous: int, policy: str, tolerance: float) -> int:
    """The number of directions an automatic rank keeps.

    Args:
        errors: Readout error of each prefix fit, the fit with no direction first.
        previous: Directions in use so far.
        policy: One of :data:`RANK_POLICIES`.
        tolerance: How far a prefix's normalised error may sit above the best one.

    Returns:
        The directions to use from here on.
    """
    if policy == "fixed" or not errors:
        return previous
    base = errors[0]
    scores = [error / base if base > 0 else 1.0 for error in errors]
    threshold = min(scores) + tolerance
    free = next(k for k, score in enumerate(scores) if score <= threshold)
    return min(previous, free) if policy == "auto lowering" else free
