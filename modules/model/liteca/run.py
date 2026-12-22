"""LiteCa feature caching on a ComfyUI model (arXiv 2612.06318): skipped sampling steps rebuilt
from a residual cache and low-rank gate-weighted feature caches of the full steps.

Hidden states are ``[batch, tokens, channels]``; a step is a schedule position.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
import queue
import threading
import time
from dataclasses import dataclass, field

import torch

from ... import log
from ..adaptive_detail import EXTRA_PASS, SCHEDULE_SIGMA
from . import basis as gate_math
from . import correction, forecast, hosts, noise, schedule
from .bindings import find, supported

logger = log.get_logger("modules.model.liteca")

__all__ = ["DEVICES", "HYBRID_BOUND", "HYBRID_RIDGE", "KEY", "MODES", "NOISY_ORDER", "NOISY_START", "PRECISIONS",
           "SCHEDULES", "SCOPES", "Settings", "X0_TREND", "apply", "plan", "validate"]

#: Earliest share of the run a speed or a host schedule caches once the sampler adds fresh noise.
NOISY_START = 0.45

#: Highest derivative a forecast uses once the sampler adds fresh noise.
NOISY_ORDER = 1

#: How cached steps are built: the paper's residual forecast, or the hybrid that carries the last full
#: step's block output and forecasts the denoised latent.
MODES = ("liteca", "hybrid")

#: Widest correction weight the hybrid fits, either way.
HYBRID_BOUND = 1.5

#: Least ridge weight the hybrid fits with.
HYBRID_RIDGE = 0.25

#: Share of the denoised latent's forecast trend the hybrid adds to a cached step.
X0_TREND = 0.25

#: How a step map draws a step run in full, one taken from the cache, and one not run yet.
FULL_MARK, CACHED_MARK, PENDING_MARK = "■", "□", "·"

#: Key the holder, the wrappers, the injection and the block patches are filed under.
KEY = "was_liteca"

#: Where a cache is kept: in the model's own dtype, or in float32.
PRECISIONS = ("model", "float32", "int8")

#: Rank and basis scopes: one for the whole sequence, or one per stream.
SCOPES = ("global", "per_stream")
BASIS_SCOPES = ("shared", "per_stream")
CORRECTIONS = ("ttc", "fixed")

#: What decides the full steps: the warm-up and interval, or a host schedule.
SCHEDULES = ("fixed", *hosts.NAMES)

#: Tokens a forecast is summed over at a time.
ROWS = 16384

#: Where the cached steps are kept: on the model's device, or in system memory.
DEVICES = ("system memory", "gpu", "pinned memory")

#: Where a full step adds up its feature caches: on the GPU when the model and they fit the card, on
#: the GPU, or in RAM beside it.
CAPTURES = ("auto", "gpu", "system memory")

#: Pinned buffers a RAM capture streams block outputs through.
STAGING_BUFFERS = 3

#: VRAM kept free beside a full step's caches for the blocks' own temporaries, in bytes.
ROOM_MARGIN = 512 * 2 ** 20

#: Largest share of the card's usable memory a full step's caches take on the card under ``auto``.
CAPTURE_SHARE = 0.15

#: Tokens the capture check reads.
CHECK_ROWS = 64

#: Share of the block output the read module outputs may miss before the run is refused.
CHECK_LIMIT = 0.1

#: The socket event that tells a LiteCa panel its run has moved on a step.
LIVE_EVENT = "was.liteca.live"

#: Where the node belongs on a model chain, as a message tells it.
PLACE = ("Place LiteCa Feature Cache after every node that patches the model's blocks, such as Block "
         "Sparse Attention, H3 Sparse Attention or a LoRA loader")


@dataclass
class Settings:
    """How a run is scheduled, cached and corrected.

    Attributes:
        speed: One of :data:`schedule.SPEEDS`, planning the full steps from the run's step count
            with the model's published rank and order, or ``custom``.
        start_percent: Share of the run a speed samples in full first.
        end_percent: Share of the run after which every step samples in full.
        gate_rank: Gate-weighted feature caches kept beside the residual cache; 0 is residual
            caching.
        warmup_steps: Leading steps that all sample in full.
        refresh_interval: Steps from one full step to the next after the warm-up.
        max_order: Highest derivative the forecaster uses; one more full step is kept.
        forecast: One of :data:`forecast.METHODS`.
        correction: ``ttc`` fits the caches' weights at full steps; ``fixed`` keeps them at 1.
        rank_policy: One of :data:`correction.RANK_POLICIES`.
        rank_tolerance: How far above the best prefix an automatic rank may sit.
        rank_scope: One of :data:`SCOPES`.
        basis_scope: ``shared`` or ``per_stream``, the gates one basis is factored from.
        stream_ranks: Rank of each named stream under ``per_stream``.
        anchor_steps: Full steps as a list such as ``0, 1, 4, 8``; empty uses the warm-up and
            interval.
        ridge: Ridge weight of the correction fit.
        bound_low: Lowest correction weight.
        bound_high: Highest correction weight.
        fit_min_gap: Fewest steps since the last full step for a correction fit.
        ema_alpha: Weight of each newer full step in the ``ema`` forecaster.
        cache_precision: One of :data:`PRECISIONS`.
        cache_device: One of :data:`DEVICES`.
        capture_device: One of :data:`CAPTURES`.
        schedule: One of :data:`SCHEDULES`.
        threshold: A host schedule's threshold; 0 takes the schedule's own.
        mode: One of :data:`MODES`.
        colour_carry: Whether cached steps keep the last full step's low frequencies of the denoised video.
    """

    speed: str = "custom"
    start_percent: float = schedule.WARMUP_SHARE
    end_percent: float = 0.9
    gate_rank: int = 1
    warmup_steps: int = 3
    refresh_interval: int = 6
    max_order: int = 2
    forecast: str = "taylor"
    correction: str = "ttc"
    rank_policy: str = "fixed"
    rank_tolerance: float = 0.02
    rank_scope: str = "global"
    basis_scope: str = "shared"
    stream_ranks: dict = field(default_factory=dict)
    anchor_steps: str = ""
    ridge: float = 0.1
    bound_low: float = -5.0
    bound_high: float = 5.0
    fit_min_gap: int = 1
    ema_alpha: float = 0.5
    cache_precision: str = "model"
    cache_device: str = "system memory"
    schedule: str = "fixed"
    threshold: float = 0.0
    capture_device: str = "auto"
    mode: str = "liteca"
    colour_carry: bool = True


def validate(settings: Settings) -> None:
    """Refuse settings LiteCa cannot run.

    Args:
        settings: The settings.

    Raises:
        ValueError: A setting contradicts another, naming both.
    """
    if settings.speed not in (*schedule.SPEEDS, "custom"):
        raise ValueError(f"speed `{settings.speed}` is not one of {', '.join(schedule.SPEEDS)} or custom.")
    if settings.forecast not in forecast.METHODS:
        raise ValueError(f"forecast `{settings.forecast}` is not one of {', '.join(forecast.METHODS)}.")
    if settings.schedule not in SCHEDULES:
        raise ValueError(f"schedule `{settings.schedule}` is not one of {', '.join(SCHEDULES)}.")
    if settings.rank_policy not in correction.RANK_POLICIES:
        raise ValueError(f"rank_policy `{settings.rank_policy}` is not one of {', '.join(correction.RANK_POLICIES)}.")
    if settings.rank_policy != "fixed" and settings.correction != "ttc":
        raise ValueError("An automatic rank_policy reads the correction fit: set correction to ttc, or rank_policy to fixed.")
    if not settings.bound_low <= 0.0 <= 1.0 <= settings.bound_high:
        raise ValueError(
            f"The correction bounds {settings.bound_low} to {settings.bound_high} must hold both 0 and 1: "
            "0 drops a cache and 1 keeps it as it is."
        )
    if settings.rank_scope == "global" and (settings.stream_ranks or settings.basis_scope != "shared"):
        raise ValueError("stream_ranks and a per_stream basis_scope need rank_scope set to per_stream.")
    if not 0.0 <= settings.start_percent < settings.end_percent <= 1.0:
        raise ValueError(f"start_percent {settings.start_percent} must be below end_percent {settings.end_percent}, "
                         "both from 0 to 1.")
    if settings.mode not in MODES:
        raise ValueError(f"mode `{settings.mode}` is not one of {', '.join(MODES)}.")
    if settings.capture_device not in CAPTURES:
        raise ValueError(f"capture_device `{settings.capture_device}` is not one of {', '.join(CAPTURES)}.")
    if settings.capture_device == "system memory" and settings.cache_device == "gpu":
        raise ValueError("capture_device system memory keeps the caches in RAM: set cache_device to system memory "
                         "or pinned memory.")
    if settings.anchor_steps.strip():
        schedule.parse_steps(settings.anchor_steps, 1 << 30)


def plan(anchors, total: int, keep: int, fit_min_gap: int):
    """The full steps of a fixed schedule whose caches and whose fits a cached step ever reads.

    Args:
        anchors: The full step indices.
        total: Steps in the run.
        keep: Full steps the forecaster holds.
        fit_min_gap: Fewest steps since the last full step for a correction fit.

    Returns:
        ``(capture, fits)``: the steps whose caches are read, and the steps whose fit is in use
        at some cached step.
    """
    ordered = sorted(anchors)
    capture, fits = set(), set()
    fitted = None
    for index, step in enumerate(ordered):
        if index and step - ordered[index - 1] >= fit_min_gap:
            fitted = index
        after = ordered[index + 1] if index + 1 < len(ordered) else total
        if after - step <= 1:
            continue
        capture.update(range(max(0, index - keep + 1), index + 1))
        if fitted is not None:
            fits.add(fitted)
            capture.update(range(max(0, fitted - keep), fitted + 1))
    return {ordered[index] for index in capture}, {ordered[index] for index in fits}


def _outside_graph():
    """A context whose allocations ComfyUI's allocation graph leaves alone."""
    try:
        import comfy.model_prefetch

        return comfy.model_prefetch.pause_malloc_graph()
    except (ImportError, AttributeError):
        return contextlib.nullcontext()


@dataclass
class _Stream:
    """One independently corrected part of a sequence."""

    name: str
    spans: list
    rank: int
    alpha: torch.Tensor
    coefficients: list
    fits: tuple | None = None
    active: int = 0

    def alpha_at(self, position: float) -> torch.Tensor:
        """Gate coordinates at a schedule position, between two steps where it falls there."""
        last = self.alpha.shape[0] - 1
        low = min(max(int(math.floor(position + 1e-9)), 0), last)
        part = position - low
        if part <= 1e-9 or low >= last:
            return self.alpha[low]
        return torch.lerp(self.alpha[low], self.alpha[low + 1], part)


class _Packed:
    """A tensor kept as int8 with a float32 scale per row; ``to`` and ``index_select`` read float32."""

    def __init__(self, values: torch.Tensor, scales: torch.Tensor):
        self.values = values
        self.scales = scales

    @classmethod
    def pack(cls, tensor: torch.Tensor, device) -> "_Packed":
        """Pack a tensor a block of rows at a time, onto ``device``."""
        rows = tensor.reshape(-1, tensor.shape[-1])
        values = torch.empty(rows.shape, dtype=torch.int8, device=device)
        scales = torch.empty((rows.shape[0], 1), dtype=torch.float32, device=device)
        for low in range(0, rows.shape[0], ROWS):
            part = rows[low:low + ROWS].float()
            # A multiply rather than a divide gives the same scale on the CPU and the GPU.
            scale = part.abs().amax(1, keepdim=True).mul_(1.0 / 127.0).clamp_min_(1e-30)
            values[low:low + ROWS] = part.div_(scale).round_().clamp_(-127, 127).to(torch.int8).to(device)
            scales[low:low + ROWS] = scale.to(device)
        return cls(values.view(tensor.shape), scales.view(*tensor.shape[:-1], 1))

    @property
    def shape(self):
        return self.values.shape

    @property
    def device(self):
        return self.values.device

    @property
    def nbytes(self) -> int:
        return self.values.numel() + self.scales.numel() * 4

    def __getitem__(self, key) -> "_Packed":
        return _Packed(self.values[key], self.scales[key])

    def to(self, device) -> torch.Tensor:
        return self.values.to(device, non_blocking=True).float().mul_(self.scales.to(device, non_blocking=True))

    def index_select(self, dim: int, index: torch.Tensor) -> torch.Tensor:
        return self.values.index_select(dim, index).float().mul_(self.scales.index_select(dim, index))

    def cpu(self) -> "_Packed":
        return _Packed(self.values.cpu(), self.scales.cpu())


class _RamCapture:
    """A full step's feature caches added up in RAM by a worker thread, fed through pinned staging buffers."""

    def __init__(self, banks: torch.Tensor):
        import comfy.model_management

        self.banks = banks
        rank, batch, _tokens, channels = banks.shape
        self.pool = queue.Queue()
        self.pinned = []
        for _ in range(STAGING_BUFFERS):
            buffer = torch.empty((batch, ROWS, channels), dtype=banks.dtype)
            if comfy.model_management.pin_memory(buffer):
                self.pinned.append(buffer)
            self.pool.put(buffer)
        self.work = queue.Queue()
        self.error = None
        self.thread = threading.Thread(target=self._run, name="liteca-capture", daemon=True)
        self.thread.start()

    def add(self, part: torch.Tensor, low: int, scale: torch.Tensor) -> None:
        """Queue ``part`` (on the GPU), times ``scale`` per rank, into tokens ``low`` onward."""
        if self.error is not None:
            raise self.error
        scale = scale.to("cpu", self.banks.dtype)
        for offset in range(0, part.shape[1], ROWS):
            rows = min(ROWS, part.shape[1] - offset)
            buffer = self.pool.get()
            buffer[:, :rows].copy_(part[:, offset:offset + rows], non_blocking=True)
            ready = torch.cuda.Event() if part.is_cuda else None
            if ready is not None:
                ready.record()
            share = scale[:, :, offset:offset + rows] if scale.shape[2] > 1 else scale
            self.work.put((buffer, rows, low + offset, share, ready))

    def _run(self) -> None:
        with torch.inference_mode():
            self._drain()

    def _drain(self) -> None:
        while True:
            item = self.work.get()
            if item is None:
                return
            buffer, rows, low, share, ready = item
            try:
                if self.error is None:
                    if ready is not None:
                        ready.synchronize()
                    self.banks[:, :, low:low + rows].addcmul_(buffer[:, :rows].unsqueeze(0), share)
            except Exception as error:
                self.error = error
            finally:
                self.pool.put(buffer)

    def close(self) -> torch.Tensor:
        """Wait for every queued block, return the pinned buffers and hand back the caches."""
        if self.thread is not None:
            self.work.put(None)
            self.thread.join()
            self.thread = None
            import comfy.model_management

            for buffer in self.pinned:
                comfy.model_management.unpin_memory(buffer)
            self.pinned = []
        if self.error is not None:
            raise RuntimeError(f"LiteCa: adding a block's features up in RAM failed: {self.error}") from self.error
        return self.banks


def _nbytes(tensor) -> int:
    return tensor.nbytes if isinstance(tensor, _Packed) else tensor.numel() * tensor.element_size()


@dataclass
class _Node:
    """The caches of one full step."""

    position: float
    residual: torch.Tensor
    banks: torch.Tensor | None
    alphas: dict
    pins: list = field(default_factory=list)

    def size(self) -> int:
        return sum(_nbytes(t) for t in (self.residual, self.banks) if t is not None)

    def pin(self) -> None:
        """Register the caches' RAM as pinned through ComfyUI, within its pinned-memory budget."""
        import comfy.model_management

        parts = []
        for held in (self.residual, self.banks):
            if isinstance(held, _Packed):
                parts += [held.values, held.scales]
            elif held is not None:
                parts.append(held)
        for part in parts:
            if part.device.type == "cpu" and comfy.model_management.pin_memory(part):
                self.pins.append(part)

    def release(self) -> None:
        """Return the caches' pinned RAM to ComfyUI's budget."""
        if not self.pins:
            return
        import comfy.model_management

        for part in self.pins:
            comfy.model_management.unpin_memory(part)
        self.pins.clear()

    def store(self, host: bool, packed: bool) -> None:
        """Move the caches to system memory, pack them to int8, or both."""
        if packed and not isinstance(self.residual, _Packed):
            device = torch.device("cpu") if host else self.residual.device
            self.residual = _Packed.pack(self.residual, device)
            if self.banks is not None:
                self.banks = _Packed.pack(self.banks, device)
        elif host:
            self.residual = self.residual.cpu()
            if self.banks is not None:
                self.banks = self.banks.cpu()

    def to_host(self) -> None:
        """Move the caches to system memory."""
        self.store(True, False)


@dataclass
class _Unit:
    """One batch of conditionings: its gate layout, its streams and its cached steps."""

    layout: object = None
    streams: list = field(default_factory=list)
    weights: list = field(default_factory=list)
    cpu_weights: dict = field(default_factory=dict)
    first: torch.Tensor | None = None
    first_step: int = -1
    rank: int = 0
    batch: int = 0
    nodes: list = field(default_factory=list)
    evaluation: int = -1
    latents: list = field(default_factory=list)
    sound: tuple | None = None
    picture: tuple | None = None

    def clear(self) -> None:
        """Forget the layout and every cached step."""
        self.layout = None
        self.cpu_weights = {}
        for node in self.nodes:
            node.release()
        self.nodes.clear()
        self.latents.clear()


@dataclass
class _Latent:
    """A full step's latent and denoised prediction, as the hybrid forecasts and reprojects from them."""

    position: float
    step: int
    x: torch.Tensor
    denoised: torch.Tensor
    sigma: float


@dataclass
class _Proposal:
    """A full step's caches and fit statistics, held until every conditioning of the step ran."""

    branch: tuple
    unit: _Unit
    node: _Node
    systems: dict = field(default_factory=dict)
    errors: dict = field(default_factory=dict)


@dataclass
class _Call:
    """What one model call does, read by the block patches and the feature hooks."""

    mode: str
    branch: tuple
    unit: _Unit
    position: float
    step: int
    context: dict
    capture: bool = True
    fit: bool = True
    control: bool = False
    order: list = field(default_factory=list)
    block: int | None = None
    prefix: int = 0
    cursors: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)
    residual: torch.Tensor | None = None
    banks: torch.Tensor | None = None
    ram: object = None
    start: torch.Tensor | None = None
    check: torch.Tensor | None = None
    check_class: torch.Tensor | None = None
    check_sum: torch.Tensor | None = None
    used: bool = False
    retry: bool = False


class _Slot:
    """The call the feature hooks of one patched model write into."""

    def __init__(self):
        self.call = None
        self.holder = None


class _Holder:
    """A run's schedule, caches and record, cloned for each sampling run."""

    def __init__(self, settings: Settings, binding, slot: _Slot, taps, node_id=None):
        self.settings = settings
        self.binding = binding
        self.slot = slot
        self.taps = taps
        self.keys = list(binding.keys)
        self.block_taps: dict[int, list[int]] = {}
        for index, tap in enumerate(taps):
            self.block_taps.setdefault(tap.block, []).append(index)
        self.node_id = node_id
        self.reset()

    def clone(self) -> "_Holder":
        return _Holder(copy.copy(self.settings), self.binding, self.slot, self.taps, self.node_id)

    def release(self) -> None:
        """Return every pinned buffer the run holds."""
        for unit in getattr(self, "units", {}).values():
            unit.clear()
        for capture in getattr(self, "ram_captures", []):
            capture.close()

    def reset(self) -> None:
        self.release()
        self.ram_captures: list = []
        self.auto_capture: bool | None = None
        self.pass_evaluation = -1
        self.pass_counts: dict = {}
        self.sigmas: list[float] = []
        self.total = 0
        self.anchors: set[int] = set()
        self.capture_steps: set[int] | None = None
        self.fit_steps: set[int] | None = None
        self.policy = None
        self.decisions: dict = {}
        self.model_sampling = None
        self.units: dict = {}
        self.bases: dict = {}
        self.pending: list[_Proposal] = []
        self.evaluation = 0
        self.scoped = False
        self.off: str | None = None
        self.verified = False
        self.call: _Call | None = None
        self.full_steps: list[int] = []
        self.skip_steps: list[int] = []
        self.full_calls = 0
        self.skip_calls = 0
        self.live_step = -1
        self.plain_calls = 0
        self.check: float | None = None
        self.host = self.settings.cache_device != "gpu"
        self.patcher = None
        self.peak = 0
        self.started = 0.0
        self.monitor = noise.Monitor()
        self.fresh = False
        self.adapted = False
        self.moved_start: float | None = None
        self.segmented = 0
        self.noise_fixes: list[float] = []
        self.seen: tuple | None = None
        self.reprojected = 0
        self.trended = 0

    @property
    def hybrid(self) -> bool:
        """True under the hybrid mode."""
        return self.settings.mode == "hybrid"

    @property
    def order(self) -> int:
        """The highest derivative in use: at most :data:`NOISY_ORDER` once the run adapted to fresh noise."""
        if self.hybrid:
            return self.settings.max_order
        return min(self.settings.max_order, NOISY_ORDER) if self.adapted else self.settings.max_order

    def keep(self) -> int:
        """Full steps whose hidden-state caches the forecaster in use holds."""
        if self.hybrid:
            return 1
        return 1 if self.settings.forecast == "reuse" else self.order + 1

    def noisy(self, step: int) -> None:
        """Note that the sampler adds fresh noise, and adapt the rest of the run from ``step`` if set to."""
        self.fresh = True
        if self.adapted:
            return
        self.adapted = True
        settings = self.settings
        if self.hybrid:
            logger.info("LiteCa: the sampler adds fresh noise each step; hybrid cached steps follow the "
                        "deterministic path from the last full step, plan kept")
            return
        if self.policy is None and settings.speed in schedule.SPEEDS and not settings.anchor_steps.strip():
            start = max(settings.start_percent, NOISY_START)
            if start > settings.start_percent:
                anchors = schedule.planned(self.total, settings.speed, settings.max_order, start,
                                           settings.end_percent)[0]
                self.anchors = {s for s in self.anchors if s < step} | {s for s in anchors if s >= step}
                self.moved_start = start
                if len(self.anchors) >= self.total:
                    self.stop(f"the sampler adds fresh noise each step, so caching starts at {start:.0%} of the "
                              f"run, which leaves no step of {self.total} to cache")
        elif self.policy is not None:
            self.moved_start = NOISY_START
        if self.policy is None and settings.rank_policy == "fixed":
            self.capture_steps, self.fit_steps = plan(self.anchors, self.total, self.keep(), settings.fit_min_gap)
        plan_text = ("".join(FULL_MARK if s in self.anchors else CACHED_MARK for s in range(self.total))
                     if self.policy is None else settings.schedule)
        logger.info("LiteCa: the sampler adds fresh noise each step; %s, forecast order %d: %s",
                    f"caching from {self.moved_start:.0%} of the run" if self.moved_start else "plan kept",
                    self.order, plan_text)

    def prepare(self, sigmas, model_sampling=None) -> None:
        self.reset()
        settings = self.settings
        self.sigmas = [float(s) for s in sigmas]
        self.total = max(0, len(self.sigmas) - 1)
        self.model_sampling = model_sampling
        if settings.schedule != "fixed":
            self.policy = hosts.create(settings.schedule, settings.threshold, self.binding.teacache)
        else:
            text = settings.anchor_steps.strip()
            if text and self.total:
                self.anchors = schedule.parse_steps(text, self.total)
            elif settings.speed in schedule.SPEEDS:
                self.anchors, warmup, interval = schedule.planned(self.total, settings.speed, settings.max_order,
                                                                  settings.start_percent, settings.end_percent)
                self.settings = settings = dataclasses.replace(settings, warmup_steps=warmup,
                                                               refresh_interval=interval)
            else:
                self.anchors = (schedule.fixed(self.total, settings.warmup_steps, settings.refresh_interval)
                                | schedule.cooldown(self.total, settings.end_percent))
            if self.total:
                logger.info("LiteCa on %s, %s: %s for %d steps (■ full, □ cached)", self.binding.name,
                            "anchor_steps" if text else settings.speed,
                            "".join(FULL_MARK if step in self.anchors else CACHED_MARK for step in range(self.total)),
                            self.total)
            if self.total and len(self.anchors) >= self.total:
                self.stop(f"anchor_steps lists all {self.total} steps" if text else
                          f"warm-up {settings.warmup_steps} and every {settings.refresh_interval} steps leave "
                          f"no step of {self.total} to cache; set settings to custom with a shorter warm-up, "
                          f"or list anchor_steps")
            if settings.rank_policy == "fixed":
                self.capture_steps, self.fit_steps = plan(self.anchors, self.total, self.keep(), settings.fit_min_gap)
        self.started = time.perf_counter()

    def position(self, sigma: float) -> float:
        """The fractional step index of a noise level on this run's schedule."""
        values = self.sigmas
        for index in range(len(values) - 1):
            high, low = values[index], values[index + 1]
            if min(high, low) <= sigma <= max(high, low):
                span = high - low
                return index + ((high - sigma) / span if span else 0.0)
        return 0.0 if sigma >= values[0] else float(self.total)

    def stop(self, cause: str) -> None:
        """Sample every remaining step in full, and say why."""
        if self.off is None:
            logger.warning("LiteCa: %s. Every step of this run samples in full.", cause)
        self.off = cause
        self.pending = []
        self.release()
        self.units = {}
        self.bases = {}

    def ran(self, step: int, full: bool, plain: bool = False) -> None:
        if step > self.live_step:
            self.live_step = step
            _publish(self, live=True)
        if full:
            self.full_calls += 1
            self.plain_calls += int(plain)
            if step not in self.full_steps:
                self.full_steps.append(step)
        else:
            self.skip_calls += 1
            if step not in self.skip_steps:
                self.skip_steps.append(step)

    # ------------------------------------------------------------------ setup

    def _basis(self, layout, args, call: _Call, dtype, device) -> dict:
        """The gate basis of a layout: weights per tap, coordinates per stream."""
        key = (tuple(layout.classes), str(device), str(dtype))
        found = self.bases.get(key)
        if found is not None:
            return found
        settings = self.settings
        tables = self.binding.gates(layout, self.sigmas, args, call.context)
        modules = tables[0].shape[1]
        if modules != len(self.taps):
            raise RuntimeError("LiteCa: the gate table and the model's gated modules disagree in number.")
        grid = [table[:-1] for table in tables]
        last = [table[-1] for table in tables]
        steps = len(self.sigmas)
        if settings.rank_scope == "global":
            stream_of = ["all"] * len(layout.classes)
            order = ["all"]
            ranks = {"all": int(settings.gate_rank)}
        else:
            stream_of = [key[0] for key in layout.classes]
            order = [name for name, _ in layout.streams]
            ranks = {name: int(settings.stream_ranks.get(name, settings.gate_rank)) for name in order}
        top = max(ranks.values(), default=0)
        weights = [table.new_zeros((top, *table.shape[1:])) for table in tables]
        alpha = {name: torch.zeros((steps, ranks[name]), dtype=torch.float64) for name in order}
        if top and (settings.rank_scope == "global" or settings.basis_scope == "shared"):
            coordinates, parts, means = gate_math.gate_basis(grid, top)
            extra = gate_math.project(last, parts, means)
            table = torch.cat((coordinates.double(), extra[None])).cpu()
            for index, part in enumerate(parts):
                rank = ranks[stream_of[index]]
                weights[index][:rank] = part[:rank]
            for name in order:
                alpha[name] = table[:, :ranks[name]].contiguous()
        elif top:
            for name in order:
                members = [index for index, owner in enumerate(stream_of) if owner == name]
                rank = ranks[name]
                if not members or not rank:
                    continue
                coordinates, parts, means = gate_math.gate_basis([grid[i] for i in members], rank)
                extra = gate_math.project([last[i] for i in members], parts, means)
                alpha[name] = torch.cat((coordinates.double(), extra[None])).cpu()
                for index, part in zip(members, parts):
                    weights[index][:rank] = part
        per_tap = [torch.stack([weight[:, tap] for weight in weights], dim=1).to(dtype) for tap in range(modules)]
        row = min(call.step, steps - 1)
        found = {"weights": per_tap, "alpha": alpha, "ranks": ranks, "order": order, "top": top,
                 "first": torch.stack([table[row] for table in tables]), "step": row}
        self.bases[key] = found
        return found

    def _setup(self, unit: _Unit, args, call: _Call, region: torch.Tensor) -> None:
        layout = self.binding.layout(args, call.context)
        dtype = torch.float32 if self.settings.cache_precision == "float32" else region.dtype
        with _outside_graph():
            basis = self._basis(layout, args, call, dtype, region.device)
        spans = dict(layout.streams)
        unit.layout = layout
        unit.weights = basis["weights"]
        unit.cpu_weights = {}
        unit.first = basis["first"]
        unit.first_step = basis["step"]
        unit.rank = basis["top"]
        unit.batch = region.shape[0]
        unit.nodes.clear()
        unit.streams = []
        for name in basis["order"]:
            rank = basis["ranks"][name]
            whole = [(0, layout.tokens)]
            unit.streams.append(_Stream(name, whole if name == "all" else spans.get(name, whole),
                                        rank, basis["alpha"][name], [1.0] * rank, None, rank))

    # ----------------------------------------------------------------- a full step

    @staticmethod
    def _open(call: _Call, region: torch.Tensor, dtype, host: bool, ram: bool = False) -> None:
        """Allocate a full step's feature caches on the model's device or in RAM, and its residual."""
        call.residual = region.to(torch.device("cpu") if host else region.device, dtype).neg()
        if call.unit.rank:
            call.banks = torch.zeros((call.unit.rank, *region.shape), dtype=dtype,
                                     device=torch.device("cpu") if ram else region.device)

    def _close_ram(self, call: _Call) -> None:
        """Finish a RAM capture: wait for its queued blocks and hand its caches back to the step."""
        if call.ram is None:
            return
        capture, call.ram = call.ram, None
        if capture in self.ram_captures:
            self.ram_captures.remove(capture)
        call.banks = capture.close()

    def pass_branch(self, branch: tuple, options: dict) -> tuple:
        """A branch keyed by its context window and by how often it ran in this evaluation."""
        window = options.get("context_window")
        base = branch + (None if window is None else tuple(getattr(window, "index_list", ()) or ()),)
        if self.pass_evaluation != self.evaluation:
            self.pass_evaluation = self.evaluation
            self.pass_counts = {}
        count = self.pass_counts.get(base, 0)
        self.pass_counts[base] = count + 1
        return base + (count,)

    def captures_in_ram(self, call: _Call, region: torch.Tensor, dtype) -> bool:
        """Whether full steps add up their caches in RAM: as chosen, or when the model and caches overfill the card."""
        choice = self.settings.capture_device
        if choice != "auto":
            return choice == "system memory"
        if self.settings.cache_device == "gpu" or region.device.type == "cpu":
            return False
        if self.auto_capture is None:
            needed = (call.unit.rank + int(not self.host)) * region.numel() * torch.empty((), dtype=dtype).element_size()
            budget = None
            try:
                import comfy.model_management as management

                budget = management.get_total_memory(region.device) - management.extra_reserved_memory()
            except Exception as error:
                logger.debug("LiteCa: the card's size could not be read (%s)", error)
            self.auto_capture = budget is not None and needed > CAPTURE_SHARE * budget
            if self.auto_capture:
                logger.info(
                    "LiteCa: full steps add up their caches in system memory, as %.2f GiB of caches is more "
                    "than %d%% of this card's %.1f GiB. The result is the same.",
                    needed / 2 ** 30, round(CAPTURE_SHARE * 100), budget / 2 ** 30)
        return self.auto_capture

    def make_room(self, needed: int, device) -> None:
        """Free VRAM for ``needed`` bytes and a margin: idle models first, then the sampled model's streamed weights."""
        if device is None or getattr(device, "type", "cpu") == "cpu":
            return
        try:
            import comfy.model_management as management

            want = needed + ROOM_MARGIN
            if management.get_free_memory(device) >= want:
                return
            patcher = self.patcher
            sampled = [loaded for loaded in management.current_loaded_models
                       if patcher is not None and (loaded.model is patcher or patcher.is_clone(loaded.model))]
            management.free_memory(want, device, keep_loaded=sampled)
            short = want - management.get_free_memory(device)
            if short > 0 and patcher is not None and patcher.is_dynamic():
                patcher.partially_unload(patcher.offload_device, short)
            logger.debug("LiteCa: %.2f GiB free for %.2f GiB of caches",
                         management.get_free_memory(device) / 2 ** 30, needed / 2 ** 30)
        except Exception as error:
            logger.debug("LiteCa: ComfyUI freed no VRAM for the caches (%s)", error)

    def _to_host(self, needed: int) -> None:
        """Move every cached step to system memory, and keep later ones there."""
        import comfy.model_management

        self.host = True
        for unit in self.units.values():
            for node in unit.nodes:
                node.to_host()
        comfy.model_management.soft_empty_cache()
        logger.info(
            "LiteCa: the GPU had no room for %.2f GiB of caches for a full step, so the cached steps "
            "are kept in system memory from here on. The result is the same.", needed / 2 ** 30)

    def _no_room(self, needed: int) -> str:
        return (
            f"LiteCa: the GPU has no room for the {needed / 2 ** 30:.2f} GiB of caches one full step "
            f"builds at this size (rank {self.settings.gate_rank}, {self.binding.name}). Lower gate_rank, "
            "which needs one hidden-state copy less per rank, or lower the frame size or length."
        )

    def begin(self, call: _Call, args) -> None:
        """Open a full step's caches at the first block."""
        region = self.binding.region(args, call.prefix)
        unit = call.unit
        if unit.layout is not None and (region.shape[1] != unit.layout.tokens or region.shape[0] != unit.batch):
            unit.clear()
        if unit.layout is None:
            self._setup(unit, args, call, region)
        dtype = torch.float32 if self.settings.cache_precision == "float32" else region.dtype
        ram = self.captures_in_ram(call, region, dtype)
        copies = 0 if ram else unit.rank + int(not self.host)
        needed = copies * region.numel() * torch.empty((), dtype=dtype).element_size()
        if needed:
            self.make_room(needed, region.device)
        with _outside_graph():
            try:
                self._open(call, region, dtype, self.host, ram)
            except torch.OutOfMemoryError:
                call.residual = call.banks = None
                if not self.host:
                    self._to_host(needed)
                self.make_room(needed, region.device)
                try:
                    self._open(call, region, dtype, self.host, ram)
                except torch.OutOfMemoryError:
                    call.residual = call.banks = None
                    raise RuntimeError(self._no_room(needed)) from None
            if ram and call.banks is not None:
                call.ram = _RamCapture(call.banks)
                self.ram_captures.append(call.ram)
            on_grid = abs(call.position - call.step) < 1e-9 and call.step == unit.first_step
            if self.check is None and on_grid and unit.rank:
                tokens = unit.layout.tokens
                rows = torch.linspace(0, tokens - 1, min(tokens, CHECK_ROWS)).long()
                classes = torch.zeros(len(rows), dtype=torch.long)
                for start, stop, owner in unit.layout.ranges:
                    inside = (rows >= start) & (rows < stop)
                    if not bool(inside.any()):
                        continue
                    if isinstance(owner, list):
                        classes[inside] = int(owner[0])
                    elif torch.is_tensor(owner):
                        classes[inside] = owner.cpu()[rows[inside] - start]
                    else:
                        classes[inside] = int(owner)
                call.check = rows.to(region.device)
                call.check_class = classes.to(region.device)
                call.check_sum = torch.zeros((1, len(rows), region.shape[-1]), dtype=torch.float32, device=region.device)

    def capture(self, call: _Call, tap: int, feature: torch.Tensor) -> None:
        """Add one gated module output into the step's feature caches."""
        unit = call.unit
        start = call.cursors.get(tap, 0)
        stop = start + feature.shape[1]
        call.cursors[tap] = stop
        if call.banks is not None and self.taps[tap].gated:
            weight = unit.weights[tap]
            if call.ram is not None:
                weight = unit.cpu_weights.setdefault(tap, weight.cpu())
            for a, b, owner in unit.layout.ranges:
                low, high = max(a, start), min(b, stop)
                if low >= high:
                    continue
                part = feature[:, low - start:high - start]
                if part.dtype != call.banks.dtype:
                    part = part.to(call.banks.dtype)
                if isinstance(owner, list):
                    scale = weight[:, owner][:, :, None, :]
                elif torch.is_tensor(owner):
                    scale = weight[:, owner[low - a:high - a].to(weight.device)].unsqueeze(1)
                else:
                    scale = weight[:, owner][:, None, None, :]
                if call.ram is not None:
                    call.ram.add(part, low, scale)
                else:
                    call.banks[:, :, low:high].addcmul_(part.unsqueeze(0), scale)
        if call.check is not None:
            inside = (call.check >= start) & (call.check < stop)
            if bool(inside.any()):
                gate = unit.first[call.check_class[inside], tap]
                call.check_sum[:, inside] += feature[:1, call.check[inside] - start].float() * gate

    def captured(self, call: _Call, block: int) -> None:
        """Confirm every gated module of a block was read over the whole sequence."""
        tokens = call.unit.layout.tokens
        for tap in self.block_taps.get(block, ()):
            if call.cursors.get(tap, 0) != tokens:
                raise RuntimeError(
                    f"LiteCa: block {block} of {self.binding.name} produced {call.cursors.get(tap, 0)} of "
                    f"{tokens} tokens through the module LiteCa reads. Another patch replaces that "
                    "module's forward; place LiteCa after it, or remove it."
                )

    def finish(self, call: _Call, args, out) -> None:
        """Close a full step: fit statistics from the cached steps, then the step's own caches."""
        if call.residual is None:
            return
        self._close_ram(call)
        settings = self.settings
        unit = call.unit
        region = self.binding.region(out, call.prefix)
        position = call.position
        alphas = {stream.name: stream.alpha_at(position) for stream in unit.streams}
        proposal = _Proposal(call.branch, unit, _Node(position, call.residual, call.banks, alphas))
        lag = position - unit.nodes[-1].position if unit.nodes else 0.0
        fitting = call.fit and settings.correction == "ttc" and unit.nodes and lag >= settings.fit_min_gap - 1e-9
        if fitting and self.hybrid:
            self._fit_hybrid(proposal, unit, args, call, region, alphas, lag)
        elif fitting:
            past = forecast.weights(settings.forecast, [node.position for node in unit.nodes], position,
                                    self.order, settings.warmup_steps, settings.ema_alpha)
            for stream in unit.streams:
                if not stream.rank:
                    continue
                readout = self.binding.readout(stream.name, unit.layout, args, call.context)
                if readout is None:
                    continue
                base = readout.take(call.residual).neg_()
                full = readout.take(region)
                directions = [torch.zeros_like(base) for _ in range(stream.rank)]
                for weight, node in zip(past, unit.nodes):
                    if not weight:
                        continue
                    base.add_(readout.take(node.residual), alpha=weight)
                    for k in range(stream.rank):
                        scale = weight * float(alphas[stream.name][k] - node.alphas[stream.name][k])
                        if scale:
                            directions[k].add_(readout.take(node.banks[k]), alpha=scale)
                target = readout.jvp(full, full - base)
                columns = [readout.jvp(full, direction) for direction in directions]
                proposal.systems[stream.name] = correction.system(columns, target)
                if settings.rank_policy != "fixed" and stream.fits is not None and lag >= 2 - 1e-9:
                    goal = readout.evaluate(full)
                    errors = []
                    for prefix in stream.fits:
                        hidden = base.clone()
                        for value, direction in zip(prefix, directions):
                            hidden.add_(direction, alpha=value)
                        errors.append(float((readout.evaluate(hidden) - goal).square().sum()))
                    proposal.errors[stream.name] = errors
        call.residual.add_(region.to(call.residual.device))
        if call.check is not None:
            actual = call.residual[:1].index_select(1, call.check.to(call.residual.device)).float()
            actual = actual.to(call.check_sum.device)
            size = float(actual.norm())
            self.check = float((call.check_sum - actual).norm()) / size if size > 0 else 0.0
            if self.check > CHECK_LIMIT:
                raise RuntimeError(
                    f"LiteCa: the module outputs it read from {self.binding.name} add up to "
                    f"{self.check * 100:.0f}% away from the model's own block output, so another patch "
                    "changes those modules after LiteCa reads them. Place LiteCa Feature Cache last on "
                    "the model, after every LoRA and patch node."
                )
        if self.hybrid:
            # The hybrid keeps the block output itself in place of its residual.
            call.residual.copy_(region.to(call.residual.device))
        self.pending.append(proposal)
        packed = settings.cache_precision == "int8"
        if self.host or packed:
            # The step's caches leave the GPU as soon as the step ends.
            proposal.node.store(self.host, packed)
            call.residual = call.banks = None

    def _fit_hybrid(self, proposal: _Proposal, unit: _Unit, args, call: _Call, region: torch.Tensor,
                    alphas: dict, lag: float) -> None:
        """Fit statistics of the hybrid's correction: probes of the last full step through the real output layer.

        Args:
            proposal: The full step's proposal the statistics are filed on.
            unit: The conditioning batch.
            args: The last block's arguments.
            call: The full step's call.
            region: The full step's own block output.
            alphas: Gate coordinates of each stream at the full step.
            lag: Steps since the last full step.
        """
        settings = self.settings
        anchor = unit.nodes[-1]
        for stream in unit.streams:
            if not stream.rank:
                continue
            readout = self.binding.readout(stream.name, unit.layout, args, call.context)
            if readout is None:
                continue
            held = readout.take(anchor.residual)
            goal = readout.evaluate(readout.take(region))
            base = readout.evaluate(held)
            reach = 0.1 * max(float(held.square().mean().sqrt()), 1.0)
            directions, columns = [], []
            for k in range(stream.rank):
                change = float(alphas[stream.name][k] - anchor.alphas[stream.name][k])
                direction = readout.take(anchor.banks[k]).mul_(change)
                size = float(direction.square().mean().sqrt())
                directions.append(direction)
                if size <= 1e-12:
                    columns.append(torch.zeros_like(base))
                    continue
                probe = min(max(reach / size, 1e-3), 1e2)
                columns.append((readout.evaluate(held + probe * direction) - base) / probe)
            proposal.systems[stream.name] = correction.system(columns, goal - base)
            if settings.rank_policy != "fixed" and stream.fits is not None and lag >= 2 - 1e-9:
                errors = []
                for prefix in stream.fits:
                    hidden = held.clone()
                    for value, direction in zip(prefix, directions):
                        hidden.add_(direction, alpha=value)
                    errors.append(float((readout.evaluate(hidden) - goal).square().sum()))
                proposal.errors[stream.name] = errors

    def flush(self) -> None:
        """Fit the correction weights over every conditioning of a step, then file its caches."""
        if not self.pending:
            return
        pending, self.pending = self.pending, []
        settings = self.settings
        names = list(dict.fromkeys(name for proposal in pending for name in proposal.systems))
        for name in names:
            fitted = [proposal for proposal in pending if name in proposal.systems]
            streams = [stream for proposal in pending for stream in proposal.unit.streams if stream.name == name]
            gram = sum(proposal.systems[name][0] for proposal in fitted)
            rhs = sum(proposal.systems[name][1] for proposal in fitted)
            lead = streams[0]
            active = lead.active
            scored = [proposal.errors[name] for proposal in fitted if name in proposal.errors]
            if scored and len(scored) == len(fitted):
                active = correction.select_rank([sum(column) for column in zip(*scored)], active,
                                                settings.rank_policy, settings.rank_tolerance)
            fits = correction.fit_prefixes(gram, rhs, (settings.bound_low, settings.bound_high), settings.ridge)
            for stream in streams:
                stream.fits = fits
                stream.active = active
                stream.coefficients = list(fits[active]) + [0.0] * (stream.rank - active)
        keep = self.keep()
        for proposal in pending:
            nodes = proposal.unit.nodes
            if nodes and abs(nodes[-1].position - proposal.node.position) < 1e-9:
                if nodes[-1] is not proposal.node:
                    nodes[-1].release()
                nodes[-1] = proposal.node
            else:
                nodes.append(proposal.node)
            for dropped in nodes[:-keep]:
                dropped.release()
            del nodes[:-keep]
            if self.host or settings.cache_precision == "int8":
                proposal.node.store(self.host, settings.cache_precision == "int8")
            if settings.cache_device == "pinned memory":
                proposal.node.pin()
        self.peak = max(self.peak, sum(node.size() for unit in self.units.values() for node in unit.nodes))

    # ------------------------------------------------------------- host schedules

    def decide(self, call: _Call, args, feature: torch.Tensor) -> None:
        """Ask the host schedule whether this step samples in full, once per step."""
        key = round(call.position, 6)
        full = self.decisions.get(key)
        if full is None:
            halves = call.branch[1]
            if halves and 0 in halves and feature.shape[0] % len(halves) == 0 and len(halves) > 1:
                size = feature.shape[0] // len(halves)
                row = halves.index(0)
                feature = feature[row * size:(row + 1) * size]
            sigma = self.sigmas[min(call.step, len(self.sigmas) - 1)]
            step = hosts.Step(call.step, self.total, sigma, feature, self.binding.grid(args, call.context))
            full = bool(self.policy.full(step)) or call.step == 0
            self.decisions[key] = full
        if self.moved_start is not None and call.position < self.moved_start * self.total - 1e-9:
            full = True
        unit = call.unit
        if not unit.nodes or not self.verified or call.position <= unit.nodes[-1].position + 1e-9:
            full = True
        if full:
            call.mode = "full"
            return
        if call.residual is not None:
            # Blocks already ran this step: the forecast starts from the stack's own input.
            self._close_ram(call)
            call.start = call.residual.neg_()
            call.residual = call.banks = call.check = call.check_sum = None
        call.mode = "skip"

    # --------------------------------------------------------------- a skipped step

    def predict(self, call: _Call, args) -> bool:
        """Write the forecast block output over the hidden state of a skipped step.

        Returns:
            False where the sequence no longer has the shape the caches were taken at.
        """
        settings = self.settings
        unit = call.unit
        hidden = self.binding.region(args, call.prefix)
        if tuple(hidden.shape) != tuple(unit.nodes[-1].residual.shape):
            return False
        if self.hybrid:
            self._predict_hybrid(unit, hidden, call.position)
            return True
        source = hidden if call.start is None else call.start
        past = forecast.weights(settings.forecast, [node.position for node in unit.nodes], call.position,
                                self.order, settings.warmup_steps, settings.ema_alpha)
        with _outside_graph():
            for stream in unit.streams:
                alpha = stream.alpha_at(call.position)
                scales = [
                    [value * weight * float(alpha[k] - node.alphas[stream.name][k])
                     for k, value in enumerate(stream.coefficients)]
                    for weight, node in zip(past, unit.nodes)
                ]
                for start, stop in stream.spans:
                    for low in range(start, stop, ROWS):
                        high = min(stop, low + ROWS)
                        total = source[:, low:high].to(hidden.device).float()
                        if total.dtype == source.dtype and source is not hidden and source.device == hidden.device:
                            total = total.clone()
                        for weight, node, row in zip(past, unit.nodes, scales):
                            if weight:
                                total.add_(node.residual[:, low:high].to(total.device), alpha=weight)
                            for k, scale in enumerate(row):
                                if scale:
                                    total.add_(node.banks[k][:, low:high].to(total.device), alpha=scale)
                        hidden[:, low:high] = total.to(hidden.dtype)
        return True

    def _predict_hybrid(self, unit: _Unit, hidden: torch.Tensor, position: float) -> None:
        """Write the last full step's block output, moved along its gate-weighted caches, over a skipped step."""
        node = unit.nodes[-1]
        with _outside_graph():
            for stream in unit.streams:
                alpha = stream.alpha_at(position)
                scales = [value * float(alpha[k] - node.alphas[stream.name][k])
                          for k, value in enumerate(stream.coefficients)]
                for start, stop in stream.spans:
                    for low in range(start, stop, ROWS):
                        high = min(stop, low + ROWS)
                        total = node.residual[:, low:high].to(hidden.device).to(torch.float32, copy=True)
                        for k, scale in enumerate(scales):
                            if scale:
                                total.add_(node.banks[k][:, low:high].to(total.device), alpha=scale)
                        hidden[:, low:high] = total.to(hidden.dtype)

    # --------------------------------------------------------- the denoised latent

    def record_latent(self, unit: _Unit, position: float, step: int, x: torch.Tensor, denoised: torch.Tensor,
                      sigma: float) -> None:
        """File a full step's latent and denoised prediction, one per step, for the hybrid's trend and reprojection."""
        latents = unit.latents
        while latents and latents[-1].position > position + 1e-9:
            latents.pop()
        if latents and latents[-1].step == step:
            return
        latents.append(_Latent(position, step, x.detach().clone(), denoised.detach().float().clone(), sigma))
        del latents[:-(self.order + 1)]

    def refine(self, unit: _Unit, position: float, x: torch.Tensor, denoised: torch.Tensor,
               sigma: float) -> torch.Tensor:
        """A cached step's denoised prediction, reprojected onto the deterministic path and moved along its trend.

        Args:
            unit: The conditioning batch.
            position: The step's schedule position.
            x: The latent the sampler handed the model.
            denoised: The prediction the cached step read out.
            sigma: The noise level the prediction was read at.

        Returns:
            The prediction handed back to the sampler.
        """
        latents = [entry for entry in unit.latents if entry.position < position - 1e-9]
        if not latents:
            return denoised
        result = denoised.float()
        last = latents[-1]
        if self.fresh and last.sigma > 0 and tuple(last.x.shape) == tuple(x.shape):
            # The prediction for the deterministic latent: the read-out one moved by its difference from x.
            shadow = last.denoised + (sigma / last.sigma) * (last.x.float() - last.denoised)
            result = result + (shadow.to(result.device) - x.float())
            self.reprojected += 1
        trend = self._trend(latents, position, sigma)
        if trend is not None:
            result = result + trend.to(result.device)
            self.trended += 1
        return result.to(denoised.dtype)

    def _trend(self, latents: list, position: float, sigma: float):
        """The forecast move of the denoised latent from the last full step, damped by lag and noise level, or None."""
        settings = self.settings
        recent = latents[-(self.order + 1):]
        if self.order < 1 or len(recent) < 2 or settings.forecast == "reuse":
            return None
        steps = [entry.position for entry in recent]
        lag = position - steps[-1]
        spacing = steps[-1] - steps[-2]
        if lag <= 0 or spacing <= 0:
            return None
        reach = lag / (1.0 + lag / spacing) * min(max(1.0 - sigma, 0.0), 1.0)
        if reach <= 0:
            return None
        weights = forecast.weights(settings.forecast, steps, steps[-1] + reach, self.order, 1, settings.ema_alpha)
        move = None
        for weight, entry in zip(weights, recent):
            if weight:
                part = entry.denoised * weight
                move = part if move is None else move + part
        if move is None:
            return None
        return (move - recent[-1].denoised) * X0_TREND

    # ------------------------------------------------------------------- report

    def report(self) -> dict:
        full = set(self.full_steps)
        skipped = set(self.skip_steps) - full
        if self.off is not None:
            # Steps after a stop sample in full outside the cache's own count.
            full = set(range(self.total)) - skipped
        pattern = "".join(FULL_MARK if s in full else (CACHED_MARK if s in skipped else PENDING_MARK)
                          for s in range(self.total))
        streams = {}
        for unit in self.units.values():
            for stream in unit.streams:
                streams.setdefault(stream.name, stream)
        calls = self.full_calls + self.skip_calls
        ratio = calls / max(1, self.full_calls) if calls else 1.0
        if self.off is not None:
            ratio = self.total / max(1, len(full))
        return {
            "total": self.total,
            "full": len(full),
            "skipped": len(skipped),
            "ratio": ratio,
            "pattern": pattern,
            "seconds": time.perf_counter() - self.started if self.started else 0.0,
            "streams": streams,
            "peak": self.peak,
            "host": self.host,
            "check": self.check,
            "plain": self.plain_calls,
            "captured": self.full_calls - self.plain_calls,
            "off": self.off,
            "fresh": self.fresh,
            "adapted": self.adapted,
            "moved_start": self.moved_start,
            "measured": self.monitor.measured if self.monitor is not None else 0,
            "noisy": self.monitor.noisy if self.monitor is not None else 0,
            "segmented": self.segmented,
            "noise_fixes": list(self.noise_fixes),
            "reprojected": self.reprojected,
            "trended": self.trended,
        }


def _options_of(args, kwargs):
    """The ``transformer_options`` a diffusion model call was handed."""
    options = kwargs.get("transformer_options")
    if isinstance(options, dict):
        return options
    for value in reversed(args):
        if isinstance(value, dict) and (KEY in value or "sigmas" in value):
            return value
    return None


def _first_tensor(value):
    if torch.is_tensor(value):
        return value
    if isinstance(value, (list, tuple)) and value and torch.is_tensor(value[0]):
        return value[0]
    return None


def _branch(options, x) -> tuple:
    """The key one batch of conditionings keeps its caches under."""
    uuids = tuple(str(u) for u in options.get("uuids", ()) or ())
    halves = tuple(options.get("cond_or_uncond", ()) or ())
    return uuids, halves, tuple(x.shape)


def _holder_of(model_options):
    if not isinstance(model_options, dict):
        return None
    return (model_options.get("transformer_options") or {}).get(KEY)


def _run(holder: _Holder, call: _Call, executor, args, kwargs, hooks: bool):
    """Run the model with a call in place for the block patches, and the hooks where it captures."""
    holder.call = call
    if hooks:
        holder.slot.call = call
        holder.slot.holder = holder
    options = call.context["options"]
    prefetch = options.get("prefetch_dynamic_vbars")
    if hooks and call.unit.layout is None:
        # The call that reads every block's gate weights loads blocks without prefetch.
        options["prefetch_dynamic_vbars"] = False
    try:
        return executor(*args, **kwargs)
    finally:
        options["prefetch_dynamic_vbars"] = prefetch
        holder.call = None
        holder.slot.call = None
        holder.slot.holder = None


def _sound_sigma(holder, sigma: float, context) -> float | None:
    """The sound stream's own noise level at a video noise level, on a model that samples both."""
    binding = holder.binding
    if not getattr(binding, "sound", False) or not hasattr(binding, "_shifts"):
        return None
    import comfy.ldm.minimax.model as core

    shift_video, shift_audio = binding._shifts(context)
    return float(core.time_shift_sigma(torch.tensor(float(sigma)), shift_video, shift_audio))


def _keep_sound(holder, unit, args, out, sigma: float, context) -> None:
    """Keep a full step's sound input and output for the cached steps after it."""
    level = _sound_sigma(holder, sigma, context)
    if level is None or not isinstance(out, (list, tuple)) or len(out) < 2 or not args             or not isinstance(args[0], (list, tuple)) or len(args[0]) < 2:
        return
    with _outside_graph():
        unit.sound = (args[0][1].detach().clone(), out[1].detach().clone(), level)
        if holder.settings.colour_carry:
            unit.picture = (args[0][0].detach().clone(), out[0].detach().clone(), float(sigma))


def _sound_from_reuse(holder, unit, args, out, sigma: float, context):
    """A cached step's output with its sound taken from the last full step's denoised sound."""
    level = _sound_sigma(holder, sigma, context)
    if level is None or unit.sound is None or level <= 0 or not isinstance(out, (list, tuple)) or len(out) < 2:
        return out
    held_x, held_out, held_level = unit.sound
    current = args[0][1]
    if tuple(held_x.shape) != tuple(current.shape):
        return out
    denoised = held_x.float() - held_level * held_out.float()
    sound = ((current.float() - denoised) / level).to(out[1].dtype)
    return [_picture_carried(holder, unit, args, out, sigma), sound, *out[2:]]


#: Width in latent pixels of the box blur that splits a denoised frame into broad colour and fine detail.
COLOUR_BAND = 9


def _low(value: torch.Tensor) -> torch.Tensor:
    """The broad colour and tone of a video latent ``[batch, channels, time, height, width]``."""
    import torch.nn.functional as functional

    shape = value.shape
    flat = value.reshape(shape[0], -1, shape[-2], shape[-1])
    blurred = functional.avg_pool2d(flat, COLOUR_BAND, stride=1, padding=COLOUR_BAND // 2, count_include_pad=False)
    return blurred.reshape(shape)


def _picture_carried(holder, unit, args, out, sigma: float):
    """A cached step's video output whose denoised picture keeps the last full step's broad colour."""
    if not holder.settings.colour_carry or unit.picture is None or sigma <= 0:
        return out[0]
    held_x, held_out, held_sigma = unit.picture
    current = args[0][0]
    if tuple(held_x.shape) != tuple(current.shape) or tuple(out[0].shape) != tuple(current.shape):
        return out[0]
    held = held_x.float() - held_sigma * held_out.float()
    cached = current.float() - float(sigma) * out[0].float()
    denoised = _low(held) + (cached - _low(cached))
    return ((current.float() - denoised) / float(sigma)).to(out[0].dtype)


def _diffusion_wrapper(executor, *args, **kwargs):
    options = _options_of(args, kwargs)
    holder = options.get(KEY) if options else None
    x = _first_tensor(args[0]) if args else None
    sigmas = options.get("sigmas") if options else None
    if (holder is None or x is None or sigmas is None or holder.total < 2 or holder.off is not None
            or options.get(EXTRA_PASS)):
        return executor(*args, **kwargs)
    sigma = float(options[SCHEDULE_SIGMA]) if SCHEDULE_SIGMA in options else float(sigmas.flatten()[0])
    position = holder.position(sigma)
    step = min(holder.total - 1, int(math.floor(position + 1e-6)))
    branch = holder.pass_branch(_branch(options, x), options)
    if holder.pending and (abs(holder.pending[0].node.position - position) > 1e-9
                           or any(proposal.branch == branch for proposal in holder.pending)):
        holder.flush()
    unit = holder.units.get(branch)
    if unit is None:
        unit = holder.units[branch] = _Unit()
    if holder.evaluation and unit.evaluation == holder.evaluation:
        holder.stop("the sampler ran the model twice on one conditioning and window within one step without "
                    "going through ComfyUI's noise prediction, so the two calls cannot be told apart")
        return executor(*args, **kwargs)
    unit.evaluation = holder.evaluation
    if unit.nodes and position < unit.nodes[-1].position - 1e-9:
        unit.nodes.clear()
    context = {"args": args, "kwargs": kwargs, "options": options, "timestep": args[1],
               "model_sampling": holder.model_sampling}
    control = holder.binding.control(context)

    def confirm(call) -> None:
        if holder.verified:
            return
        holder.verified = call.order == holder.keys
        if not holder.verified:
            holder.stop(f"only {len(call.order)} of the model's {len(holder.keys)} blocks ran through "
                        f"LiteCa's hooks, so a later patch replaces blocks. {PLACE}")

    def again(cause: str):
        """Sample this step in full after a forecast that could not be written."""
        if call.retry:
            unit.clear()
        else:
            holder.stop(cause)
        holder.ran(step, True, plain=True)
        holder.seen = (unit, "full", position, step)
        return executor(*args, **kwargs)

    if holder.policy is not None:
        call = _Call("probe", branch, unit, position, step, context, control=control)
        out = _run(holder, call, executor, args, kwargs, hooks=True)
        if call.mode == "skip":
            if call.used:
                holder.ran(step, False)
                holder.seen = (unit, "skip", position, step)
                return _sound_from_reuse(holder, unit, args, out, sigma, context)
            return again(f"a step reached the model without passing LiteCa's last block hook. {PLACE}")
        confirm(call)
        if call.mode == "probe" and holder.off is None:
            holder.stop("the model never reached the block the host schedule watches")
        holder.ran(step, True)
        holder.seen = (unit, "full", position, step)
        _keep_sound(holder, unit, args, out, sigma, context)
        return out

    full = (step in holder.anchors or not unit.nodes or not holder.verified
            or position <= unit.nodes[-1].position + 1e-9)
    if full:
        scheduled = step in holder.anchors
        capture = holder.capture_steps is None or not scheduled or step in holder.capture_steps
        fit = holder.fit_steps is None or not scheduled or step in holder.fit_steps
        call = _Call("full", branch, unit, position, step, context, capture=capture, fit=fit, control=control)
        out = _run(holder, call, executor, args, kwargs, hooks=capture)
        confirm(call)
        holder.ran(step, True, plain=not capture)
        holder.seen = (unit, "full", position, step)
        _keep_sound(holder, unit, args, out, sigma, context)
        return out

    call = _Call("skip", branch, unit, position, step, context, control=control)
    prefetch = options.get("prefetch_dynamic_vbars")
    options["prefetch_dynamic_vbars"] = False
    out = _run(holder, call, executor, args, kwargs, hooks=False)
    if call.used:
        holder.ran(step, False)
        holder.seen = (unit, "skip", position, step)
        return _sound_from_reuse(holder, unit, args, out, sigma, context)
    options["prefetch_dynamic_vbars"] = prefetch
    return again(f"a step reached the model without passing LiteCa's last block hook. {PLACE}")


def _block_patch(binding, taps, index: int, key, last: bool, previous):
    """A ``patches_replace["dit"]`` patch for one block: runs and reads it, skips it, or forecasts."""
    handed = [tap_index for tap_index, tap in enumerate(taps) if tap.block == index and tap.module is None]

    def plain(args, extra):
        return previous(args, extra) if previous is not None else extra["original_block"](args)

    def read(args, extra, holder, call):
        if not handed:
            return plain(args, extra)
        original = extra["original_block"]
        tap_index = handed[0]
        select = taps[tap_index].select

        def leaf(inner):
            inner = dict(inner)
            attention = inner.get("attention") or binding.attention(index)

            def observed(hidden, **keywords):
                result = attention(hidden, **keywords)
                if call.mode != "skip":
                    holder.capture(call, tap_index, select(result) if select is not None else result.unsqueeze(0))
                return result

            inner["attention"] = observed
            return original(inner)

        if previous is None:
            return leaf(args)
        forwarded = dict(extra)
        forwarded["original_block"] = leaf
        return previous(args, forwarded)

    def forecast_into(holder, call, values):
        if holder.predict(call, values):
            call.used = True
        else:
            call.retry = True

    def patch(args, extra):
        options = args.get("transformer_options") or {}
        holder = options.get(KEY)
        call = holder.call if holder is not None else None
        if call is None:
            return plain(args, extra)
        call.prefix = binding.prefix(args)
        watched = call.mode == "probe" and index == holder.policy.index
        if watched and holder.policy.kind == "input":
            region = binding.region(args, call.prefix)
            holder.decide(call, args, binding.signal(holder.settings.schedule, args, call.context, region))
            watched = False
        if call.mode != "skip":
            call.order.append(key)
            if not call.capture:
                return plain(args, extra)
            if index == 0:
                holder.begin(call, args)
            if call.residual is None or (call.banks is None and call.check is None):
                out = plain(args, extra)
            else:
                call.block = index
                try:
                    out = read(args, extra, holder, call)
                finally:
                    call.block = None
                holder.captured(call, index)
            if watched:
                holder.decide(call, args, binding.region(out, call.prefix))
                if call.mode == "skip":
                    if last:
                        forecast_into(holder, call, out)
                    return out
            if last and call.mode == "full":
                holder.finish(call, args, out)
            return out
        if index == 0 and call.control and call.start is None:
            region = binding.region(args, call.prefix)
            holder.make_room(region.numel() * region.element_size(), region.device)
            call.start = region.clone()
        if last:
            forecast_into(holder, call, args)
        return {name: args[name] for name in ("img", "txt") if name in args}

    return patch


def _hook(slot: _Slot, tap_index: int, tap):
    """A forward hook that hands a gated module's output to the running full step."""

    def hook(_module, _inputs, output):
        call = slot.call
        if call is None or call.block != tap.block or call.mode == "skip":
            return None
        feature = tap.select(output)
        if tap.packed:
            start = call.raw.get(tap_index, 0)
            stop = start + feature.shape[1]
            call.raw[tap_index] = stop
            low, high = max(start, call.prefix), min(stop, call.prefix + call.unit.layout.tokens)
            if low >= high:
                return None
            feature = feature[:, low - start:high - start]
        slot.holder.capture(call, tap_index, feature)
        return None

    return hook


def _apply_wrapper(executor, *args, **kwargs):
    """The hybrid's view of a model call: full steps file their denoised latent, cached steps are refined."""
    options = args[5] if len(args) > 5 else kwargs.get("transformer_options")
    holder = options.get(KEY) if isinstance(options, dict) else None
    if holder is None or not holder.hybrid or holder.off is not None or holder.total < 2:
        return executor(*args, **kwargs)
    x = args[0] if args else kwargs.get("x")
    timestep = args[1] if len(args) > 1 else kwargs.get("t")
    holder.seen = None
    out = executor(*args, **kwargs)
    seen, holder.seen = holder.seen, None
    if (seen is None or holder.off is not None or not torch.is_tensor(x) or not torch.is_tensor(out)
            or not torch.is_tensor(timestep) or tuple(out.shape) != tuple(x.shape)):
        return out
    unit, mode, position, step = seen
    sigma = float(timestep.flatten()[0])
    if mode == "full":
        holder.record_latent(unit, position, step, x, out, sigma)
        return out
    return holder.refine(unit, position, x, out, sigma)


def _predict_wrapper(executor, *args, **kwargs):
    model_options = args[2] if len(args) > 2 else kwargs.get("model_options")
    holder = _holder_of(model_options)
    if holder is None:
        return executor(*args, **kwargs)
    holder.scoped = True
    holder.evaluation += 1
    monitor = holder.monitor
    x = args[0] if args else kwargs.get("x")
    timestep = args[1] if len(args) > 1 else kwargs.get("timestep")
    options = (model_options or {}).get("transformer_options") or {}
    if (monitor.done or holder.off is not None or holder.total < 2 or options.get(EXTRA_PASS)
            or not torch.is_tensor(x) or not torch.is_tensor(timestep)):
        return executor(*args, **kwargs)
    # The latent's own noise level, where Adaptive Detail tells the model a lower one.
    sigma = float(options[SCHEDULE_SIGMA]) if SCHEDULE_SIGMA in options else float(timestep.flatten()[0])
    if monitor.measure(x, sigma):
        holder.noisy(min(holder.total - 1, int(math.floor(holder.position(sigma) + 1e-6))))
    out = executor(*args, **kwargs)
    monitor.record(x, out, sigma)
    return out


def _cond_wrapper(executor, *args, **kwargs):
    holder = _holder_of(args[-1] if args else kwargs.get("model_options"))
    if holder is None:
        return executor(*args, **kwargs)
    if not holder.scoped:
        holder.evaluation += 1
    out = executor(*args, **kwargs)
    if holder.off is None:
        holder.flush()
    return out


def _sample_wrapper(executor, *args, **kwargs):
    import comfy.model_patcher

    guider = executor.class_obj
    original = guider.model_options
    guider.model_options = comfy.model_patcher.create_model_options_clone(original)
    options = guider.model_options.setdefault("transformer_options", {})
    holder = options[KEY].clone()
    options[KEY] = holder
    try:
        model_sampling = guider.model_patcher.get_model_object("model_sampling")
    except Exception:
        model_sampling = None
    if holder.hybrid:
        import comfy.model_sampling

        if not isinstance(model_sampling, comfy.model_sampling.CONST):
            guider.model_options = original
            raise ValueError(
                f"LiteCa's hybrid mode reads cached steps as flow-matching predictions, and this "
                f"{holder.binding.name} samples as {type(model_sampling).__name__}. Set mode to liteca."
            )
    holder.prepare(args[3], model_sampling)
    holder.patcher = guider.model_patcher
    # The denoise mask in effect at each call: the frozen part an inpaint or a context window
    # renoises is left out when the sampler's fresh noise is measured.
    previous = guider.model_options.get("denoise_mask_function")

    def record_mask(sigma, denoise_mask, extra_options=None):
        if previous is not None:
            denoise_mask = previous(sigma, denoise_mask, extra_options=extra_options)
        holder.monitor.mask = denoise_mask
        return denoise_mask

    guider.model_options["denoise_mask_function"] = record_mask
    _publish(holder, live=True)
    try:
        return executor(*args, **kwargs)
    finally:
        try:
            _publish(holder)
        finally:
            holder.reset()
            guider.model_options = original


def _nudge(node_id) -> None:
    """Tell the tab that queued the run that a node's report changed."""
    try:
        from server import PromptServer

        from ...interface.channel import executing_client_id, node_key

        PromptServer.instance.send_sync(LIVE_EVENT, {"node_id": node_key(node_id)}, executing_client_id() or None)
    except Exception as error:
        logger.debug("the LiteCa panel was not told of the step (%s)", error)


def _where(settings: Settings, report: dict) -> str:
    """Where the cached steps are kept, and where a full step adds them up when that is RAM too."""
    held = "on the GPU" if not report["host"] else (
        "in pinned memory" if settings.cache_device == "pinned memory" else "in system memory")
    return held + (", added up in RAM" if settings.capture_device == "system memory" else "")


def _segments(holder: _Holder) -> list[tuple[int, int, bool]]:
    """The run's steps as ``(first, stop, cached)`` stretches of one kind under its fixed plan."""
    stretches: list[tuple[int, int, bool]] = []
    for step in range(holder.total):
        cached = step not in holder.anchors
        if stretches and stretches[-1][2] == cached:
            stretches[-1] = (stretches[-1][0], step + 1, cached)
        else:
            stretches.append((step, step + 1, cached))
    return stretches


def _continued(model_sampling, sigma, x, latent_image, noise, mask):
    """The noise that starts a sampler at ``sigma`` on the latent ``x``, or None.

    Args:
        model_sampling: The model's noise schedule.
        sigma: The noise level the sampler starts at.
        x: The latent in the sampler's own scale.
        latent_image: The run's latent image.
        noise: The run's noise, kept where the denoise mask freezes the latent.
        mask: The denoise mask, or None.

    Returns:
        The noise to hand the sampler, or None where the schedule cannot start from a latent.
    """
    image = latent_image if torch.is_tensor(latent_image) else torch.zeros_like(x)
    offset = model_sampling.noise_scaling(sigma, torch.zeros_like(x), image, False)
    scale = model_sampling.noise_scaling(sigma, torch.ones_like(x), image, False) - offset
    if not bool(torch.isfinite(scale).all()) or float(scale.abs().min()) < 1e-6:
        return None
    start = (x - offset) / scale
    if torch.is_tensor(mask):
        start = start * mask + noise * (1.0 - mask)
    return start


def _unscaled(model_sampling, sigma, latent):
    """The sampler's own latent behind what a sampler returned at ``sigma``, or None."""
    offset = model_sampling.inverse_noise_scaling(sigma, torch.zeros_like(latent))
    scale = model_sampling.inverse_noise_scaling(sigma, torch.ones_like(latent)) - offset
    if not bool(torch.isfinite(scale).all()) or float(scale.abs().min()) < 1e-6:
        return None
    return (latent - offset) / scale


#: Positions of the sampler call's arguments after the guider and the noise levels.
_SAMPLE_ARGS = ("extra_args", "callback", "noise", "latent_image", "denoise_mask", "disable_pbar")


def _local_mean(tensor: torch.Tensor) -> torch.Tensor:
    """Each latent's 3x3 neighbourhood mean over the last two axes, edges repeated."""
    shape = tensor.shape
    if tensor.dim() < 3:
        return tensor
    flat = tensor.reshape(-1, 1, shape[-2], shape[-1])
    padded = torch.nn.functional.pad(flat, (1, 1, 1, 1), mode="replicate")
    return torch.nn.functional.avg_pool2d(padded, 3, stride=1).reshape(shape)


class _Cleaned:
    """A guider whose cached predictions lose the noise a renoising sampler added after the last full step.

    Attributes:
        guider: The guider it stands in for.
        anchor: ``(latent, denoised, sigma)`` of the last full step.
        fixes: The noise level of each cached prediction the fresh noise was taken out of.
    """

    def __init__(self, guider, anchor, fixes: list):
        self.guider = guider
        self.anchor = anchor
        self.fixes = fixes
        self.fresh = None
        self.fresh_sigma = None

    def __getattr__(self, name):
        return getattr(self.guider, name)

    def __call__(self, x, sigma, *args, **kwargs):
        denoised = self.guider(x, sigma, *args, **kwargs)
        latent, clean, at = self.anchor
        level = float(sigma.reshape(-1)[0]) if torch.is_tensor(sigma) else float(sigma)
        if at <= 0 or level <= 0 or latent.shape != x.shape:
            return denoised
        if self.fresh is None:
            # Where a deterministic step from the last full step lands; of the rest, the part that is white
            # from one latent to the next is the noise added since, the smooth part the picture moving on.
            expected = clean + (level / at) * (latent - clean)
            gap = (x - expected).float()
            self.fresh = gap - _local_mean(gap)
            self.fresh_sigma = level
        # The fresh noise is taken out whole, shrunk with the noise level as the Euler steps go.
        self.fixes.append(level)
        return (denoised.float() - self.fresh * (level / self.fresh_sigma)).to(denoised.dtype)


def _sampler_wrapper(executor, *args, **kwargs):
    import comfy.samplers

    named = dict(zip(("guider", "sigmas", *_SAMPLE_ARGS), args))
    named.update(kwargs)
    extra_args = named.get("extra_args") or {}
    holder = _holder_of(extra_args.get("model_options"))
    sampler = executor.class_obj
    if holder is not None and holder.hybrid:
        # The hybrid keeps the user's sampler on every step and reprojects cached steps instead.
        if (holder.off is None and holder.total >= 2 and isinstance(sampler, comfy.samplers.KSAMPLER)
                and len(named) == 8 and noise.stochastic(sampler.sampler_function, dict(sampler.extra_options or {}),
                                                         named["guider"], named["sigmas"],
                                                         extra_args.get("seed") or 0)):
            holder.noisy(0)
        return executor(*args, **kwargs)
    if (holder is None or holder.off is not None or holder.total < 2 or holder.policy is not None
            or not isinstance(sampler, comfy.samplers.KSAMPLER) or len(named) != 8):
        return executor(*args, **kwargs)
    guider, sigmas = named["guider"], named["sigmas"]
    if not noise.stochastic(sampler.sampler_function, dict(sampler.extra_options or {}), guider, sigmas,
                            extra_args.get("seed") or 0):
        return executor(*args, **kwargs)
    holder.noisy(0)
    stretches = _segments(holder)
    model_sampling = guider.inner_model.model_sampling
    source = named["noise"]
    if (holder.off is not None or not any(cached for _, _, cached in stretches)
            or _continued(model_sampling, sigmas[stretches[-1][0]], torch.zeros_like(source),
                          named["latent_image"], source, None) is None):
        return executor(*args, **kwargs)
    euler = comfy.samplers.ksampler("euler")
    callback = named["callback"]
    seed = int(extra_args.get("seed") or 0)
    latent = None
    out = None
    anchor = {}
    for index, (first, stop, cached) in enumerate(stretches):
        part = sigmas[first:stop + 1]

        def shifted(step, denoised, current, _total, first=first, cached=cached):
            if not cached:
                anchor["step"] = (current.detach(), denoised.detach(), float(sigmas[step + first]))
            if callback is not None:
                callback(step + first, denoised, current, holder.total)

        start = source if index == 0 else _continued(model_sampling, part[0], latent, named["latent_image"],
                                                     source, named["denoise_mask"])
        call = {**named, "sigmas": part, "callback": shifted, "noise": start,
                "extra_args": {**extra_args, "seed": seed + index} if index else dict(extra_args)}
        if cached:
            # LiteCa's own cached stretch: a deterministic Euler step on each cached step, its predictions
            # cleared of the noise the sampler added after the last full step.
            guided = call["guider"]
            if "step" in anchor:
                guided = _Cleaned(guided, anchor["step"], holder.noise_fixes)
            out = euler.sample(guided, *(call[name] for name in ("sigmas", *_SAMPLE_ARGS)))
            holder.segmented += stop - first
        else:
            out = executor(call["guider"], *(call[name] for name in ("sigmas", *_SAMPLE_ARGS)))
        if index < len(stretches) - 1:
            latent = _unscaled(model_sampling, part[-1], out)
            if latent is None:
                raise RuntimeError("LiteCa: the model's noise schedule cannot resume a run part way through.")
    return out


def _plan(holder: _Holder) -> str:
    """The run's planned full steps and the passes they save, or what picks them."""
    if holder.settings.schedule != "fixed":
        return f"picked each step by {holder.settings.schedule}"
    if not holder.total or not holder.anchors:
        return "-"
    steps = "".join(FULL_MARK if step in holder.anchors else CACHED_MARK for step in range(holder.total))
    return f"{steps}, {holder.total / len(holder.anchors):.2f}x fewer transformer passes"


def _cache_fact(holder: _Holder, report: dict) -> str:
    """The cache's size, place, rank and forecaster."""
    settings = holder.settings
    order = "" if settings.forecast == "reuse" else f" order {holder.order}"
    if holder.hybrid:
        return (f"{report['peak'] / 2 ** 30:.2f} GiB {_where(settings, report)}, rank {settings.gate_rank}, "
                f"hybrid: last full step's block output, {settings.forecast}{order} on the denoised latent "
                f"({report['trended']} cached call(s) moved)")
    return (f"{report['peak'] / 2 ** 30:.2f} GiB {_where(settings, report)}, "
            f"rank {settings.gate_rank}, {settings.forecast}{order}")


def _noise_fact(holder: _Holder, report: dict) -> str:
    """What the sampler's fresh noise changed in the run, or empty where it added none."""
    if not report["fresh"]:
        return ""
    if holder.hybrid:
        return (f"the sampler adds fresh noise each step: plan kept, {report['reprojected']} cached call(s) read "
                "on the deterministic path from the last full step")
    start = report["moved_start"]
    where = f"caching from {start:.0%} of the run" if start else "plan kept"
    if holder.settings.forecast != "reuse" and holder.order < holder.settings.max_order:
        where += f", forecast order {holder.order} in place of {holder.settings.max_order}"
    if report["segmented"]:
        where += f", {report['segmented']} cached step(s) taken as deterministic Euler steps"
        if report.get("noise_fixes"):
            where += ", each cleared of the noise the sampler added since the last full step"
    return f"the sampler adds fresh noise each step: {where}"


def _publish(holder: _Holder, live: bool = False) -> None:
    """Log the run and file it as the node's report; ``live`` files the run so far."""
    report = holder.report()
    settings = holder.settings
    if holder.node_id is not None and live:
        _publish_live(holder, report, settings)
        return
    logger.info(
        "LiteCa on %s: %d of %d steps in full, %d from the cache, %.2fx fewer transformer passes, "
        "cache %.2f GiB, %.1fs",
        holder.binding.name, report["full"], report["total"], report["skipped"], report["ratio"],
        report["peak"] / 2 ** 30, report["seconds"],
    )
    if _noise_fact(holder, report):
        logger.info("LiteCa: %s", _noise_fact(holder, report))
    if holder.node_id is None:
        return
    try:
        from ...interface import run_result

        facts = {
            "steps": report["pattern"] or "-",
            "model": holder.binding.name,
            "schedule": (settings.schedule if settings.schedule != "fixed"
                         else "anchor_steps" if settings.anchor_steps.strip()
                         else f"{settings.speed}, warm-up {settings.warmup_steps}, every "
                              f"{settings.refresh_interval} steps"),
            "cache": _cache_fact(holder, report),
            "sampled in": f"{report['seconds']:.1f} s",
        }
        if report["plain"]:
            facts["read"] = f"{report['captured']} full pass(es) cached, {report['plain']} left untouched"
        for name, stream in report["streams"].items():
            if not stream.rank:
                continue
            weights = ", ".join(f"{value:.2f}" for value in stream.coefficients)
            label = "weights" if name == "all" else f"{name} weights"
            facts[label] = f"{weights} ({stream.active} of {stream.rank} in use)"
        if report["check"] is not None:
            facts["capture check"] = f"{report['check'] * 100:.2f}% off the model's own block output"
        if _noise_fact(holder, report):
            facts["fresh noise"] = _noise_fact(holder, report)
        if report["off"]:
            facts["note"] = f"every step sampled in full: {report['off']}"
        run_result.publish(
            summary=(f"{report['full']} of {report['total']} steps in full, "
                     f"{report['ratio']:.2f}x fewer transformer passes"),
            counts={"full steps": report["full"], "cached steps": report["skipped"]},
            facts=facts,
            node_id=holder.node_id,
        )
        _nudge(holder.node_id)
    except Exception as error:
        logger.debug("the LiteCa report was not published (%s)", error)


def _publish_live(holder: _Holder, report: dict, settings: Settings) -> None:
    """File the run so far as the node's report: steps taken, planned full steps, measurements."""
    try:
        from ...interface import run_result

        done = report["full"] + report["skipped"]
        facts = {
            "steps": report["pattern"][:done] or "-",
            "plan": _plan(holder),
            "model": holder.binding.name,
            "cache": _cache_fact(holder, report),
        }
        for name, stream in report["streams"].items():
            if stream.rank and stream.fits is not None:
                weights = ", ".join(f"{value:.2f}" for value in stream.coefficients)
                facts["weights" if name == "all" else f"{name} weights"] = f"{weights} ({stream.active} of {stream.rank} in use)"
        if report["check"] is not None:
            facts["capture check"] = f"{report['check'] * 100:.2f}% off the model's own block output"
        if _noise_fact(holder, report):
            facts["fresh noise"] = _noise_fact(holder, report)
        if report["off"]:
            facts["note"] = f"every step sampled in full: {report['off']}"
        run_result.publish(
            summary=(f"Sampling step {min(done + 1, report['total'])} of {report['total']}: "
                     f"{report['full']} in full and {report['skipped']} from the cache so far"),
            counts={"full steps": report["full"], "cached steps": report["skipped"]},
            facts=facts,
            node_id=holder.node_id,
        )
        _nudge(holder.node_id)
    except Exception as error:
        logger.debug("the LiteCa progress was not published (%s)", error)


def apply(model, settings: Settings, node_id=None):
    """A copy of a model whose sampling takes some steps from LiteCa's caches.

    Args:
        model: The ``ModelPatcher`` to patch.
        settings: The schedule, the caches and the correction.
        node_id: The node to file each run's report under, or None.

    Returns:
        ``(model, binding, settings)``: the patched copy, the model binding it uses, and the
        settings in effect.

    Raises:
        ValueError: The model is not one LiteCa caches, already carries a LiteCa cache, or the
            settings contradict each other.
    """
    import comfy.patcher_extension as extension

    patched = model.clone()
    options = patched.model_options.setdefault("transformer_options", {})
    if KEY in options:
        raise ValueError("This model already has a LiteCa cache. Use one LiteCa node per model.")
    diffusion = patched.get_model_object("diffusion_model")
    binding = find(diffusion)
    if binding is None:
        raise ValueError(
            f"LiteCa caches {supported()}. This model is a {type(diffusion).__name__}, which it has "
            "no gate layout for."
        )
    if settings.speed in schedule.SPEEDS:
        settings = dataclasses.replace(settings, **binding.preset, stream_ranks={}, basis_scope="shared")
    if settings.mode == "hybrid":
        settings = dataclasses.replace(settings, bound_low=max(settings.bound_low, -HYBRID_BOUND),
                                       bound_high=min(settings.bound_high, HYBRID_BOUND),
                                       ridge=max(settings.ridge, HYBRID_RIDGE))
    validate(settings)
    unknown = sorted(set(settings.stream_ranks) - set(binding.stream_names))
    if unknown:
        raise ValueError(
            f"stream_ranks names {', '.join(unknown)}, but {binding.name} has the streams "
            f"{', '.join(binding.stream_names)}."
        )
    if settings.schedule != "fixed":
        hosts.create(settings.schedule, settings.threshold, binding.teacache)
    slot = _Slot()
    taps = binding.taps()
    replaces = options.get("patches_replace", {}).get("dit", {})
    for index, key in enumerate(binding.keys):
        previous = replaces.get(key)
        patched.set_model_patch_replace(
            _block_patch(binding, taps, index, key, index == len(binding.keys) - 1, previous), "dit", key[0], key[1])
    options = patched.model_options.setdefault("transformer_options", {})
    options[KEY] = _Holder(settings, binding, slot, taps, node_id)

    handles: list = []

    def inject(_patcher) -> None:
        if handles:
            return
        for tap_index, tap in enumerate(taps):
            if tap.module is not None:
                handles.append(tap.module.register_forward_hook(_hook(slot, tap_index, tap)))

    def eject(_patcher) -> None:
        while handles:
            handles.pop().remove()

    existing = patched.get_injections(KEY) or []
    patched.set_injections(KEY, [*existing, extension.PatcherInjection(inject=inject, eject=eject)])
    patched.add_wrapper_with_key(extension.WrappersMP.OUTER_SAMPLE, KEY, _sample_wrapper)
    patched.add_wrapper_with_key(extension.WrappersMP.SAMPLER_SAMPLE, KEY, _sampler_wrapper)
    patched.add_wrapper_with_key(extension.WrappersMP.APPLY_MODEL, KEY, _apply_wrapper)
    patched.add_wrapper_with_key(extension.WrappersMP.PREDICT_NOISE, KEY, _predict_wrapper)
    patched.add_wrapper_with_key(extension.WrappersMP.CALC_COND_BATCH, KEY, _cond_wrapper)
    patched.add_wrapper_with_key(extension.WrappersMP.DIFFUSION_MODEL, KEY, _diffusion_wrapper)
    return patched, binding, settings
