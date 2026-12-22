"""Denoised forecasting: sampling steps that skip the model and reuse the last denoised latent it gave,
while the predicted drift stays under a tolerance.

Latents are what ``apply_model`` takes and returns; each pass and window keeps one, in float32.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch

from .. import log
from .adaptive_detail import EXTRA_PASS

logger = log.get_logger("modules.model.denoised_forecast")

__all__ = ["DEVICES", "KEY", "SCALE", "Settings", "apply"]

#: Key the holder and the wrappers are filed under.
KEY = "was_denoised_forecast"

#: Where the last computed latents are kept between steps.
DEVICES = ("system memory", "gpu")

#: Drift the tolerance is counted in: a tolerance of 1 is a thousandth of the denoised latent's level.
SCALE = 1e-3

#: How a step map draws a step run in full, one forecast, and one not run yet.
FULL_MARK, FORECAST_MARK, PENDING_MARK = "■", "□", "·"


@dataclass
class Settings:
    """When a step is forecast.

    Attributes:
        tolerance: Drift a run of forecast steps may add to the trajectory, in thousandths of the
            denoised latent's level.
        max_skip: Most steps forecast in a row.
        start_percent: Sampling percent before which every step runs the model.
        end_percent: Sampling percent from which every step runs the model.
        history_device: One of :data:`DEVICES`.
    """

    tolerance: float = 1.0
    max_skip: int = 3
    start_percent: float = 0.0
    end_percent: float = 1.0
    history_device: str = DEVICES[0]


def _rms(tensor: torch.Tensor) -> float:
    return float(tensor.float().pow(2).mean().sqrt())


def _split(value: torch.Tensor, streams) -> list[torch.Tensor]:
    """A batch of latents as one flat tensor per stream (video and audio on a packed latent)."""
    flat = value.reshape(value.shape[0], -1) if value.dim() > 1 else value.reshape(1, -1)
    if streams and sum(streams) == flat.shape[1]:
        return list(torch.split(flat, list(streams), dim=1))
    return [flat]


class _Track:
    """The last denoised latent one pass returned on a step that ran the model, and its drift."""

    def __init__(self):
        self.value: torch.Tensor | None = None
        self.step = -1
        self.evaluation = -1
        self.drift: float | None = None

    def add(self, step: int, value: torch.Tensor, evaluation: int, streams) -> float | None:
        """Keep a computed latent; measure the drift per step since the last one, worst stream.

        Returns:
            The drift the reuse left over the steps between, relative to the latent's level, or None.
        """
        measured = None
        if self.value is not None and step > self.step:
            gap = step - self.step
            worst = 0.0
            for new, old in zip(_split(value, streams), _split(self.value, streams)):
                level = _rms(new)
                if level > 0:
                    worst = max(worst, _rms(new - old) / level)
            measured = worst
            self.drift = worst / math.sqrt(gap)
        self.value, self.step, self.evaluation = value, step, evaluation
        return measured


class _Holder:
    """One sampler run's tracks, decisions and counts."""

    def __init__(self, settings: Settings, node_id=None):
        self.settings = settings
        self.node_id = node_id
        self.reset()

    def clone(self) -> "_Holder":
        return _Holder(self.settings, self.node_id)

    def reset(self) -> None:
        self.sigmas: list[float] = []
        self.start_sigma = math.inf
        self.end_sigma = -math.inf
        self.tracks: dict[tuple, _Track] = {}
        self.passes: dict[tuple, int] = {}
        self.decided: dict[float, bool] = {}
        self.evaluation = -1
        self.last_sigma = None
        self.last_full = -1
        self.last_full_step = -1
        self.run = 0
        self.spent = 0.0
        self.marks: dict[int, str] = {}
        self.full_calls = 0
        self.forecast_calls = 0
        self.staleness: list[float] = []
        self.out_dtype = torch.float32
        self.started = 0.0
        self.ready = False

    def prepare(self, sigmas, model_sampling=None) -> None:
        """Start a sampler run over ``sigmas``."""
        self.reset()
        self.sigmas = [float(s) for s in sigmas]
        settings = self.settings
        if model_sampling is not None and hasattr(model_sampling, "percent_to_sigma"):
            if settings.start_percent > 0:
                self.start_sigma = float(model_sampling.percent_to_sigma(settings.start_percent)) * (1 + 1e-5)
            if settings.end_percent < 1:
                self.end_sigma = float(model_sampling.percent_to_sigma(settings.end_percent)) * (1 + 1e-5)
        self.started = time.perf_counter()
        self.ready = len(self.sigmas) > 1

    def step_of(self, sigma: float) -> int:
        """The index of the schedule step a noise level falls in."""
        values = self.sigmas
        for index in range(len(values) - 1):
            if sigma > values[index + 1] + 1e-9:
                return index
        return max(0, len(values) - 2)

    def share(self, sigma: float, step: int) -> float:
        """The part of the remaining noise a step from ``sigma`` takes away."""
        following = self.sigmas[step + 1] if step + 1 < len(self.sigmas) else 0.0
        return 1.0 - following / sigma if sigma > 0 else 1.0

    def pass_key(self, key: tuple) -> tuple:
        """A conditioning and window, numbered by how often it ran in this evaluation."""
        count = self.passes.get(key, 0)
        self.passes[key] = count + 1
        return key + (count,)

    def begin(self, sigma: float) -> None:
        """Note the evaluation a call belongs to."""
        if self.last_sigma is None or abs(sigma - self.last_sigma) > 1e-9:
            self.evaluation += 1
            self.last_sigma = sigma

    def decide(self, sigma: float) -> bool:
        """Whether this evaluation runs the model, decided once for every pass and window in it."""
        key = round(sigma, 9)
        if key in self.decided:
            return self.decided[key]
        settings = self.settings
        step = self.step_of(sigma)
        last = step >= len(self.sigmas) - 2
        full = (last or sigma > self.start_sigma or sigma <= self.end_sigma or self.run >= settings.max_skip
                or not self.tracks)
        added = 0.0
        if not full:
            drifts = [track.drift for track in self.tracks.values() if track.evaluation == self.last_full]
            if not drifts or any(drift is None for drift in drifts):
                full = True
            else:
                stale = max(1, step - self.last_full_step)
                added = self.share(sigma, step) * max(drifts) * math.sqrt(stale)
                full = self.spent + added > settings.tolerance * SCALE
        self.decided[key] = full
        if full:
            self.run = 0
            self.spent = 0.0
            self.last_full = self.evaluation
            self.last_full_step = step
        else:
            self.run += 1
            self.spent += added
        if self.marks.get(step) != FULL_MARK:
            self.marks[step] = FULL_MARK if full else FORECAST_MARK
        return full

    def fresh(self, key: tuple) -> bool:
        track = self.tracks.get(key)
        return track is not None and track.evaluation == self.last_full and track.value is not None

    def observe(self, keys, sigma: float, out: torch.Tensor, streams) -> None:
        """File a full evaluation's denoised latents."""
        home = torch.device("cpu") if self.settings.history_device == DEVICES[0] else out.device
        step = self.step_of(sigma)
        self.out_dtype = out.dtype
        for key, part in zip(keys, out.chunk(len(keys))):
            value = part.detach().to(home, torch.float32, copy=True)
            track = self.tracks.setdefault(key, _Track())
            measured = track.add(step, value, self.evaluation, streams)
            if measured is not None and step - (track.step if track.step != step else step) >= 0:
                self.staleness.append(measured)

    def forecast(self, keys, like: torch.Tensor) -> torch.Tensor:
        """The denoised latents a forecast evaluation hands the sampler."""
        return torch.cat([self.tracks[key].value for key in keys]).to(device=like.device, dtype=self.out_dtype)

    def report(self) -> dict:
        """What the run did, as the node's report."""
        total = max(0, len(self.sigmas) - 1)
        pattern = "".join(self.marks.get(step, PENDING_MARK) for step in range(total))
        full = pattern.count(FULL_MARK)
        return {
            "total": total,
            "full": full,
            "forecast": pattern.count(FORECAST_MARK),
            "ratio": total / max(1, full) if total else 1.0,
            "pattern": pattern,
            "seconds": time.perf_counter() - self.started if self.started else 0.0,
        }


def _streams_of(kwargs) -> list[int] | None:
    """Values per sample of each stream of a packed latent, or None for a single stream."""
    shapes = kwargs.get("latent_shapes")
    if not shapes or len(shapes) < 2:
        return None
    try:
        return [int(math.prod(shape[1:])) for shape in shapes]
    except TypeError:
        return None


def _apply_model_wrapper(executor, x, t, c_concat=None, c_crossattn=None, control=None, transformer_options=None,
                         **kwargs):
    options = transformer_options if isinstance(transformer_options, dict) else {}
    holder = options.get(KEY)

    def run():
        return executor(x, t, c_concat, c_crossattn, control, transformer_options, **kwargs)

    if holder is None or not holder.ready or options.get(EXTRA_PASS) or not torch.is_tensor(x) or x.is_nested:
        return run()
    sigma = float(t.flatten()[0])
    window = options.get("context_window")
    where = None if window is None else tuple(getattr(window, "index_list", ()) or ())
    uuids = options.get("uuids") or [None]
    keys = [holder.pass_key((str(uuid), where)) for uuid in uuids]
    holder.begin(sigma)
    full = holder.decide(sigma)
    if full or not all(holder.fresh(key) for key in keys):
        out = run()
        holder.full_calls += 1
        if full and torch.is_tensor(out) and not out.is_nested:
            holder.observe(keys, sigma, out, _streams_of(kwargs))
        return out
    holder.forecast_calls += 1
    return holder.forecast(keys, x)


def _predict_noise_wrapper(executor, *args, **kwargs):
    holder = executor.class_obj.model_options.get("transformer_options", {}).get(KEY)
    if holder is not None:
        holder.passes = {}
    return executor(*args, **kwargs)


def _sampler_wrapper(executor, guider, sigmas, *args, **kwargs):
    holder = guider.model_options.get("transformer_options", {}).get(KEY)
    if holder is not None:
        try:
            model_sampling = guider.model_patcher.get_model_object("model_sampling")
        except Exception:
            model_sampling = None
        holder.prepare(sigmas, model_sampling)
    try:
        return executor(guider, sigmas, *args, **kwargs)
    finally:
        if holder is not None:
            _publish(holder)
            holder.ready = False


def _sample_wrapper(executor, *args, **kwargs):
    import comfy.patcher_extension

    model_options = executor.class_obj.model_options
    options = model_options.setdefault("transformer_options", {})
    holder = options[KEY] = options[KEY].clone()
    comfy.patcher_extension.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, KEY,
                                                 _sampler_wrapper, model_options, is_model_options=True)
    try:
        return executor(*args, **kwargs)
    finally:
        holder.reset()


def _publish(holder: _Holder) -> None:
    """Log a sampler run and file it as the node's report."""
    report = holder.report()
    if not report["total"] or not (holder.full_calls or holder.forecast_calls):
        return
    logger.info("Denoised Forecast: %d of %d steps ran the model, %d forecast, %.2fx fewer passes, %.1fs",
                report["full"], report["total"], report["forecast"], report["ratio"], report["seconds"])
    if holder.node_id is None:
        return
    try:
        from ..interface import run_result

        facts = {
            "steps": report["pattern"] or "-",
            "history": holder.settings.history_device,
            "sampled in": f"{report['seconds']:.1f} s",
        }
        run_result.publish(
            summary=(f"{report['full']} of {report['total']} steps ran the model, "
                     f"{report['ratio']:.2f}x fewer passes"),
            counts={"full steps": report["full"], "forecast steps": report["forecast"]},
            facts=facts,
            node_id=holder.node_id,
        )
    except Exception as error:
        logger.debug("the Denoised Forecast report was not published (%s)", error)


def apply(model, settings: Settings, node_id=None):
    """A copy of a model whose sampling forecasts some steps instead of running the model.

    Args:
        model: The ``ModelPatcher`` to patch.
        settings: When steps are forecast.
        node_id: The node to file each run's report under, or None.

    Returns:
        The patched copy.
    """
    import comfy.patcher_extension

    patched = model.clone()
    patched.model_options.setdefault("transformer_options", {})[KEY] = _Holder(settings, node_id)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, KEY, _sample_wrapper)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREDICT_NOISE, KEY, _predict_noise_wrapper)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, KEY, _apply_model_wrapper)
    return patched
