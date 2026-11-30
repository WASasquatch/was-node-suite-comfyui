"""Closed-form affine maps between paired hidden-state rows, and how well a map holds.

A map is ridge regression on standardized features, spread partly restored:
``y = ((x - mean_x) * inv_std_x) @ weight.T * scale + mean_y``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

__all__ = ["ALPHAS", "Fit", "Moments", "measure", "solve", "special_bias"]

#: Ridge strengths tried, relative to the mean eigenvalue of the standardized covariance.
ALPHAS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0, 30.0)


class Moments:
    """Running float64 sums of paired rows: count, both sums and both cross products."""

    def __init__(self) -> None:
        self.n = 0
        self.device = None

    def add(self, x, y, weights=None) -> None:
        """Add rows ``x`` ``[n, D]`` paired with ``y`` ``[n, C]``, each counted ``weights`` ``[n]`` times."""
        if x.shape[0] == 0:
            return
        if self.n == 0:
            self.device = x.device
            x = x.to(dtype=torch.float64)
            y = y.to(device=x.device, dtype=torch.float64)
            self.shift_x = x.mean(0)
            self.shift_y = y.mean(0)
            width_x, width_y = x.shape[1], y.shape[1]
            zeros = lambda *shape: torch.zeros(*shape, dtype=torch.float64, device=x.device)
            self.sum_x, self.sum_y = zeros(width_x), zeros(width_y)
            self.xx, self.xy, self.yy = zeros(width_x, width_x), zeros(width_x, width_y), zeros(width_y)
        x = x.to(device=self.device, dtype=torch.float64) - self.shift_x
        y = y.to(device=self.device, dtype=torch.float64) - self.shift_y
        if weights is None:
            self.sum_x += x.sum(0)
            self.sum_y += y.sum(0)
            self.xx.addmm_(x.T, x)
            self.xy.addmm_(x.T, y)
            self.yy += (y * y).sum(0)
            self.n += int(x.shape[0])
            return
        counted = weights.to(device=self.device, dtype=torch.float64)[:, None]
        scaled = x * counted
        self.sum_x += scaled.sum(0)
        self.sum_y += (y * counted).sum(0)
        self.xx.addmm_(scaled.T, x)
        self.xy.addmm_(scaled.T, y)
        self.yy += (y * y * counted).sum(0)
        self.n += float(counted.sum())

    def to(self, device) -> "Moments":
        """The accumulators moved to ``device``."""
        if self.n:
            for name in ("shift_x", "shift_y", "sum_x", "sum_y", "xx", "xy", "yy"):
                setattr(self, name, getattr(self, name).to(device))
            self.device = torch.device(device)
        return self


class Fit:
    """One fitted map, its tensors on the CPU in float32.

    Attributes:
        weight: ``[C, D]`` on standardized inputs, before ``scale``.
        mean_x: ``[D]``. inv_std_x: ``[D]``, zero for a constant feature. mean_y: ``[C]``.
        scale: The factor restoring the target's spread. alpha: The ridge strength chosen.
        rows: Training rows. validation_error: Unexplained share of validation variance.
    """

    def __init__(self, weight, mean_x, inv_std_x, mean_y, scale, alpha, rows, validation_error) -> None:
        self.weight = weight
        self.mean_x = mean_x
        self.inv_std_x = inv_std_x
        self.mean_y = mean_y
        self.scale = float(scale)
        self.alpha = float(alpha)
        self.rows = int(rows)
        self.validation_error = float(validation_error)

    def apply(self, x, weight=None):
        """Rows ``[n, D]`` mapped to ``[n, C]`` float32, on the device of ``x``; a narrower map reads the last columns."""
        device = x.device
        weight = (self.weight if weight is None else weight).to(device=device, dtype=torch.float32)
        x = x[:, -self.mean_x.shape[0]:]
        standard = (x.float() - self.mean_x.to(device)) * self.inv_std_x.to(device)
        return torch.addmm(self.mean_y.to(device), standard, weight.T * self.scale)


def solve(moments: Moments, val_x, val_y, device, alphas=ALPHAS) -> Fit:
    """Ridge on standardized features, its strength chosen on held-out rows, spread restored.

    Args:
        moments: Training sums.
        val_x: Held-out source rows ``[m, D]``, or ``None``.
        val_y: Held-out target rows ``[m, C]``.
        device: Where the eigendecomposition runs, in float64.

    Returns:
        The fitted map.
    """
    m = moments.to(device)
    n = float(m.n)
    mean_x = m.sum_x / n
    mean_y = m.sum_y / n
    cxx = m.xx / n - torch.outer(mean_x, mean_x)
    cxy = m.xy / n - torch.outer(mean_x, mean_y)
    var_y = float((m.yy / n - mean_y * mean_y).clamp_min(0).sum())
    variance = cxx.diagonal().clone()
    live = variance > 1e-12 * float(variance.max().clamp_min(1e-30))
    inv = torch.where(live, variance.clamp_min(1e-30).rsqrt(), torch.zeros_like(variance))
    standard = cxx * inv[:, None] * inv[None, :]
    del cxx
    standard.diagonal()[~live] = 1.0
    cross = cxy * inv[:, None]
    del cxy
    evals, evecs = torch.linalg.eigh(standard)
    evals = evals.clamp_min(0)
    proj = evecs.T @ cross
    centre_x = m.shift_x + mean_x
    centre_y = m.shift_y + mean_y

    alpha, error = 1e-3, float("nan")
    if val_x is not None and val_x.shape[0] > 0:
        rotated = ((val_x.to(device, torch.float64) - centre_x) * inv) @ evecs
        target = val_y.to(device, torch.float64) - centre_y
        base = float((target * target).sum()) or 1.0
        best = None
        for candidate in alphas:
            predicted = (rotated / (evals + candidate)) @ proj
            loss = float(((predicted - target) ** 2).sum()) / base
            if best is None or loss < best[1]:
                best = (candidate, loss)
        alpha, error = best
        del rotated, target
    weight = evecs @ (proj / (evals + alpha)[:, None])
    spread = float((weight * (standard @ weight)).sum())
    scale = math.sqrt(var_y / spread) if spread > 0 else 1.0
    if error == error:
        # The spread is restored in proportion to the share of variance the map explains.
        scale = 1.0 + (scale - 1.0) * max(0.0, 1.0 - error)
    return Fit(
        weight.T.float().cpu().contiguous(), centre_x.float().cpu(), inv.float().cpu(),
        centre_y.float().cpu(), scale, alpha, round(m.n), error,
    )


def special_bias(fit: Fit, count: int, sum_x, sum_y):
    """The mean residual of one special token's rows, added after the map."""
    mean_x = (sum_x / count).float().unsqueeze(0)
    mean_y = (sum_y / count).float()
    return mean_y - fit.apply(mean_x)[0].cpu()


def measure(fit: Fit, x, y, lengths, weight=None) -> dict:
    """How well a map holds on held-out rows.

    Args:
        fit: The map.
        x: Source rows ``[n, D]``. y: Target rows ``[n, C]``.
        lengths: Rows per prompt, in order, for the shuffled control.
        weight: The weight as it is stored, when it differs from ``fit.weight``.

    Returns:
        ``cosine`` per row, ``centered`` cosine about the target mean, ``r2``, the ``norm`` ratio
        of mapped to real rows, and ``shuffled``: the centered cosine when each prompt's mapped
        rows are compared with the next prompt's real ones.
    """
    predicted = fit.apply(x, weight)
    y = y.to(predicted.device, torch.float32)
    centre = fit.mean_y.to(predicted.device)
    out = {
        "cosine": float(F.cosine_similarity(predicted, y, dim=1).mean()),
        "centered": float(F.cosine_similarity(predicted - centre, y - centre, dim=1).mean()),
        "r2": 1.0 - float(((predicted - y) ** 2).sum()) / max(float(((y - centre) ** 2).sum()), 1e-30),
        "norm": float(predicted.norm(dim=1).mean()) / max(float(y.norm(dim=1).mean()), 1e-30),
        "rows": int(x.shape[0]),
    }
    starts, at = [], 0
    for length in lengths:
        starts.append(at)
        at += int(length)
    pairs = []
    for index in range(len(lengths) - 1):
        span = min(int(lengths[index]), int(lengths[index + 1]))
        if span > 0:
            a, b = starts[index], starts[index + 1]
            pairs.append(F.cosine_similarity(predicted[a:a + span] - centre, y[b:b + span] - centre, dim=1))
    out["shuffled"] = float(torch.cat(pairs).mean()) if pairs else float("nan")
    return out
