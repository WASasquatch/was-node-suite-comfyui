"""Host schedules LiteCa can run under: each watches one tensor of every step and decides whether
the step samples in full. CG-Taylor and DiCache read a block's output; RCS, TeaCache and SeaCache
read the first block's input.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

__all__ = ["DEFAULTS", "NAMES", "Step", "create"]

#: The host schedules, beside the fixed warm-up and interval.
NAMES = ("cg-taylor", "dicache", "rcs", "teacache", "seacache")

#: Each schedule's own threshold, used where none is given.
DEFAULTS = {"cg-taylor": 0.03, "dicache": 0.4, "rcs": 0.1, "teacache": 0.6, "seacache": 0.4}


@dataclass
class Step:
    """What a schedule sees of one sampling step.

    Attributes:
        step: Index of the step, counting from 0.
        total: Steps in the run.
        sigma: Noise level of the step.
        feature: The tensor the schedule watches.
        grid: ``(rows, columns)`` or ``(frames, rows, columns)`` of the token grid, or None for a
            sequence that is not one picture or one clip.
    """

    step: int
    total: int
    sigma: float
    feature: torch.Tensor
    grid: tuple | None = None


def _relative(change: torch.Tensor, scale: torch.Tensor) -> float:
    return float(change.abs().mean() / scale.abs().mean().clamp_min(1e-12))


class CGTaylor:
    """Refresh once a first-order forecast of the first block's output misses by the threshold."""

    kind, index = "output", 0

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.latest = None
        self.derivative = None
        self.last = 0

    def full(self, step: Step) -> bool:
        if step.step < 5:
            return True
        current = step.feature
        predicted = 0 if self.latest is None else self.latest
        if self.derivative is not None:
            predicted = predicted + self.derivative * (step.step - self.last)
        if _relative(predicted - current, current) >= self.threshold:
            if self.latest is not None:
                self.derivative = (current - self.latest) / (step.step - self.last)
            self.latest, self.last = current.clone(), step.step
            return True
        return step.step == step.total - 1


class DiCache:
    """Refresh once the first block's output has drifted by the threshold, step over step."""

    kind, index = "output", 0
    retention = 0.2

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.previous = None
        self.gathered = 0.0

    def full(self, step: Step) -> bool:
        forced = step.step <= int(self.retention * step.total) or step.step == step.total - 1
        if not forced:
            self.gathered += _relative(step.feature - self.previous, self.previous)
        self.previous = step.feature.clone()
        if not forced and self.gathered < self.threshold:
            return False
        self.gathered = 0.0
        return True


class RCS:
    """Refresh once a first-order forecast of the first block's input has missed by the threshold in sum."""

    kind, index = "input", 0

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.anchor = None
        self.derivative = None
        self.at = None
        self.gathered = 0.0

    def full(self, step: Step) -> bool:
        current = step.feature.float()
        if self.derivative is not None:
            predicted = self.anchor + self.derivative * (step.step - self.at)
            self.gathered += _relative(current - predicted, current)
            if self.gathered <= self.threshold:
                return False
        if self.anchor is not None:
            self.derivative = (current - self.anchor) / (step.step - self.at)
        self.anchor, self.at, self.gathered = current.clone(), step.step, 0.0
        return True


class TeaCache:
    """Refresh once a fitted polynomial of the modulated input's drift sums to the threshold."""

    kind, index = "input", 0

    def __init__(self, threshold: float, coefficients):
        self.threshold = threshold
        self.coefficients = tuple(coefficients)
        self.previous = None
        self.gathered = 0.0

    def full(self, step: Step) -> bool:
        current = step.feature
        boundary = self.previous is None or step.step == step.total - 1
        if not boundary:
            change = float((current - self.previous).abs().mean() / self.previous.abs().mean())
            estimate = 0.0
            for coefficient in self.coefficients:
                estimate = estimate * change + coefficient
            self.gathered += estimate
        self.previous = current.clone()
        if not boundary and self.gathered < self.threshold:
            return False
        self.gathered = 0.0
        return True


def _spectral(feature: torch.Tensor, grid, sigma: float) -> torch.Tensor:
    """A noise-aware low-pass of each frame of a token grid, the filter SeaCache compares steps through."""
    if len(grid) == 2:
        grid = (1, *grid)
    values = feature.reshape(feature.shape[0] * grid[0], grid[1], grid[2], feature.shape[-1]).float()
    sigma = max(1e-6, min(1 - 1e-6, sigma))
    signal = 1 - sigma
    responses = []
    for axis in (-2, -3):
        frequency = torch.fft.fftfreq(values.shape[axis], device=values.device, dtype=values.dtype)
        power = 1 / (frequency.abs().square() + 1e-16)
        response = (signal * power) / (signal ** 2 * power + sigma ** 2 + 1e-16)
        shape = [1] * values.ndim
        shape[axis] = -1
        responses.append(response.reshape(shape))
    kernel = responses[0] * responses[1]
    kernel = kernel / kernel.mean()
    spectrum = torch.fft.fftn(values, dim=(-2, -3))
    return torch.fft.ifftn(spectrum * kernel, dim=(-2, -3)).real.reshape_as(feature).to(feature.dtype)


class SeaCache:
    """Refresh once the spectrally filtered input has drifted by the threshold, step over step."""

    kind, index = "input", 0

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.previous = None
        self.distance = 0.0

    def full(self, step: Step) -> bool:
        if step.grid is None or math.prod(step.grid) != step.feature.shape[1]:
            raise ValueError(
                "LiteCa: the seacache schedule filters a token grid, and this sequence is not one: it "
                "holds reference, text or sound tokens beside the picture. Choose another schedule."
            )
        feature = step.feature
        last = step.step == step.total - 1
        if self.previous is not None and not last:
            feature = _spectral(feature, step.grid, step.sigma)
            self.distance += float((feature - self.previous).abs().mean() / (self.previous.abs().mean() + 1e-16))
        full = self.previous is None or last or self.distance >= self.threshold
        if full:
            self.distance = 0.0
        self.previous = feature.clone()
        return full


def create(name: str, threshold: float, coefficients=None):
    """A fresh host schedule for one sampling run.

    Args:
        name: One of :data:`NAMES`.
        threshold: The schedule's threshold; 0 takes its own default.
        coefficients: The model's TeaCache polynomial, highest power first.

    Returns:
        The schedule, with ``kind``, ``index`` and ``full(step)``.

    Raises:
        ValueError: ``name`` is no schedule, or ``teacache`` is asked of a model with no polynomial.
    """
    if name not in NAMES:
        raise ValueError(f"schedule `{name}` is not one of fixed, {', '.join(NAMES)}.")
    limit = float(threshold) if threshold and threshold > 0 else DEFAULTS[name]
    if name == "cg-taylor":
        return CGTaylor(limit)
    if name == "dicache":
        return DiCache(limit)
    if name == "rcs":
        return RCS(limit)
    if name == "seacache":
        return SeaCache(limit)
    if coefficients is None:
        raise ValueError(
            "The teacache schedule needs the polynomial its authors fitted for each model, and LiteCa "
            "has FLUX.1's only. Choose cg-taylor, dicache or rcs for this model."
        )
    return TeaCache(limit, coefficients)
