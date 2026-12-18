"""Fresh noise a sampler adds between model calls: the part of a move no earlier latent or
prediction explains, as a share of the noise level the move arrives at.
"""

from __future__ import annotations

from ... import log

import torch

logger = log.get_logger("modules.model.liteca")

#: Fresh noise, as a share of the noise level, above which a move counts as noisy.
NOISE_LEVEL = 0.02

#: Earlier calls whose latents and predictions may explain a move: enough for fourth-order
#: multistep samplers such as ipndm.
HISTORY = 4

#: Clean moves in a row after which a run is taken as deterministic and measuring stops.
CLEAN_MOVES = 3

#: Elements summed at a time when measuring a move.
CHUNK = 1 << 20

#: Relative ridge on the fit that explains a move, against latents that are almost parallel.
RIDGE = 1e-9


def weights(mask, like: torch.Tensor):
    """The denoise mask as per-element weights over a latent, or None where every element counts."""
    if mask is None or not torch.is_tensor(mask):
        return None
    try:
        return torch.broadcast_to(mask.to(like.device, torch.float32), like.shape)
    except RuntimeError:
        return None


def fresh_noise(target: torch.Tensor, basis: list, sigma: float, weights=None) -> float:
    """The share of ``target`` no combination of ``basis`` explains, as a fraction of ``sigma``.

    Args:
        target: The latent the sampler moved to.
        basis: Earlier latents and predictions a deterministic sampler steps from.
        sigma: The noise level the move arrived at.
        weights: Per-element weights, such as a denoise mask, or None.

    Returns:
        The root mean square of the unexplained part, over ``sigma``.
    """
    count = len(basis)
    flat = [v.reshape(-1) for v in basis]
    goal = target.reshape(-1)
    scale = weights.reshape(-1) if weights is not None else None
    gram = torch.zeros((count, count), dtype=torch.float64, device=target.device)
    rhs = torch.zeros(count, dtype=torch.float64, device=target.device)
    total = goal.numel() if scale is None else 0.0
    for low in range(0, goal.numel(), CHUNK):
        high = min(goal.numel(), low + CHUNK)
        rows = torch.stack([v[low:high] for v in flat]).double()
        part = goal[low:high].double()
        if scale is not None:
            weight = scale[low:high].double()
            total += float(weight.sum())
            root = weight.sqrt()
            part = part * root
            rows = rows * root
        gram += rows @ rows.T
        rhs += rows @ part
    if total <= 0:
        return 0.0
    ridge = RIDGE * max(float(gram.diagonal().sum()), 1e-30) / count
    coefficients = torch.linalg.solve(gram + ridge * torch.eye(count, dtype=torch.float64, device=target.device), rhs)
    residual = 0.0
    for low in range(0, goal.numel(), CHUNK):
        high = min(goal.numel(), low + CHUNK)
        part = goal[low:high].double() - coefficients @ torch.stack([v[low:high] for v in flat]).double()
        if scale is not None:
            part = part * scale[low:high].double().sqrt()
        residual += float(part.square().sum())
    return (residual / total) ** 0.5 / max(sigma, 1e-12)


class Monitor:
    """The model calls of one sampling run and the fresh noise between them.

    Attributes:
        mask: The denoise mask of the current call, or None.
        measured: Moves measured.
        noisy: Moves that carried fresh noise.
        peak: The largest fresh noise measured, as a share of its noise level.
        done: True once a noisy move, or :data:`CLEAN_MOVES` clean ones in a row, settled the run.
    """

    def __init__(self):
        self.calls: list[tuple] = []
        self.mask = None
        self.measured = 0
        self.noisy = 0
        self.clean = 0
        self.peak = 0.0
        self.done = False

    def settle(self) -> None:
        """Stop measuring and let go of the stored latents."""
        self.done = True
        self.calls.clear()

    def measure(self, x: torch.Tensor, sigma: float) -> bool:
        """Measure the move into a call.

        Args:
            x: The latent the sampler hands the model.
            sigma: The latent's noise level.

        Returns:
            True where the move carried fresh noise, or the schedule went back up. A noisy move,
            or the last of :data:`CLEAN_MOVES` clean ones, settles the run.
        """
        if self.done:
            return False
        noisy = self._measure(x, sigma)
        if noisy:
            self.settle()
        elif self.clean >= CLEAN_MOVES:
            self.settle()
        return noisy

    def _measure(self, x: torch.Tensor, sigma: float) -> bool:
        last = self.calls[-1] if self.calls else None
        if last is None or tuple(last[0].shape) != tuple(x.shape) or last[0].device != x.device:
            self.calls.clear()
            return False
        if sigma > last[2] * (1.0 + 1e-6):
            self.measured += 1
            self.noisy += 1
            return True
        if not 0.0 < sigma < last[2] * (1.0 - 1e-6):
            return False
        basis = [tensor for call in self.calls for tensor in call[:2]]
        level = fresh_noise(x.float(), basis, sigma, weights(self.mask, x))
        self.measured += 1
        self.peak = max(self.peak, level)
        logger.debug("LiteCa: fresh noise %.4f of sigma %.4f", level, sigma)
        if level > NOISE_LEVEL:
            self.noisy += 1
            return True
        self.clean += 1
        return False

    def record(self, x: torch.Tensor, denoised, sigma: float) -> None:
        """File a finished call's latent and prediction."""
        if self.done:
            return
        if not torch.is_tensor(denoised) or tuple(denoised.shape) != tuple(x.shape) or sigma <= 0:
            self.calls.clear()
            return
        self.calls.append((x.detach().float().clone(), denoised.detach().float().clone(), float(sigma)))
        del self.calls[:-HISTORY]


class _Stand:
    """A stand-in denoiser for a probe: a fixed nonlinear prediction, each call filed."""

    def __init__(self, inner_model, pattern: torch.Tensor):
        self.inner_model = inner_model
        self.pattern = pattern
        self.calls: list[tuple] = []

    def __call__(self, x, sigma, **_options):
        denoised = 0.5 * torch.tanh(x) + self.pattern
        self.calls.append((x.detach().float().clone(), denoised.clone(), float(torch.as_tensor(sigma).flatten()[0])))
        return denoised


def stochastic(sampler_function, options: dict, inner_model, sigmas, seed: int):
    """Whether a sampler adds fresh noise, from three steps on a small stand-in latent.

    Args:
        sampler_function: The sampler's step function.
        options: The sampler's own options.
        inner_model: The guider the sampler's model wraps, for samplers that read the model's
            noise schedule.
        sigmas: The run's noise levels.
        seed: The run's seed.

    Returns:
        True or False, or None where the sampler cannot run on the stand-in.
    """
    levels = torch.as_tensor(sigmas).detach().float().cpu()[:4]
    if levels.numel() < 3:
        return None
    generator = torch.Generator().manual_seed(1234)
    pattern = torch.randn((1, 4, 8, 8), generator=generator) * 0.3
    x = torch.randn((1, 4, 8, 8), generator=generator) * float(levels[0])
    stand = _Stand(inner_model, pattern)
    try:
        sampler_function(stand, x, levels, extra_args={"seed": int(seed)}, callback=None, disable=True, **options)
    except Exception as error:
        logger.debug("LiteCa: the sampler did not run on the probe (%s)", error)
        return None
    monitor = Monitor()
    noisy = False
    for latent, denoised, sigma in stand.calls:
        noisy = monitor.measure(latent, sigma) or noisy
        monitor.record(latent, denoised, sigma)
        if monitor.done:
            break
    if monitor.measured == 0:
        return None
    return noisy
