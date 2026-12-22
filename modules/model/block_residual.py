"""Block residual caching: sampling steps that run a model's first and last blocks and add the middle
blocks' contribution saved on the last step that ran them all.

Hidden states are ``[tokens, channels]`` or ``[batch, tokens, channels]``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch

from .. import log
from .adaptive_detail import EXTRA_PASS, SCHEDULE_SIGMA

logger = log.get_logger("modules.model.block_residual")

__all__ = ["DEVICES", "HOOKED", "KEY", "Settings", "apply", "supported"]

#: Key the holder, the wrappers and the block patches are filed under.
KEY = "was_block_residual"

#: Where a saved residual waits between steps.
DEVICES = ("system memory", "gpu")

#: Diffusion model classes whose blocks pass one hidden stream through ``patches_replace["dit"]``,
#: with the attribute holding the blocks and their hook name.
HOOKED = {"MiniMaxH3Model": ("blocks", "double_block")}

#: Most hidden rows the change of the first blocks' output is measured over.
PROBE_ROWS = 1024

#: Hidden rows a residual is moved and added in at a time.
CHUNK_ROWS = 8192

#: How a step map draws a step that ran every block, one that reused the middle, and one not run yet.
FULL_MARK, CACHED_MARK, PENDING_MARK = "■", "□", "·"


@dataclass
class Settings:
    """When the middle blocks are reused.

    Attributes:
        threshold: Change of the first blocks' output, added up over the steps since the middle
            blocks last ran and relative to its size, under which a step reuses them.
        head_blocks: Blocks run on every step before the reused middle.
        tail_blocks: Blocks run on every step after the reused middle.
        max_skip: Most steps in a row that reuse the middle.
        start_percent: Sampling percent before which every step runs every block.
        end_percent: Sampling percent from which every step runs every block.
        residual_device: One of :data:`DEVICES`.
    """

    threshold: float = 0.12
    head_blocks: int = 1
    tail_blocks: int = 2
    max_skip: int = 3
    start_percent: float = 0.15
    end_percent: float = 0.9
    residual_device: str = DEVICES[0]


def supported(diffusion) -> tuple[str, int] | None:
    """The hook name and block count of a diffusion model this cache can patch, or None."""
    for name, (attribute, hook) in HOOKED.items():
        if any(cls.__name__ == name for cls in type(diffusion).__mro__):
            blocks = getattr(diffusion, attribute, None)
            return (hook, len(blocks)) if blocks is not None else None
    return None


def _outside_graph():
    """A context in which tensors outlive the forward: core's allocation recording is paused."""
    try:
        import comfy.model_prefetch

        return comfy.model_prefetch.pause_malloc_graph()
    except Exception:
        import contextlib

        return contextlib.nullcontext()


def _rows_of(hidden: torch.Tensor) -> torch.Tensor:
    """A hidden state as ``[rows, channels]``."""
    return hidden.reshape(-1, hidden.shape[-1])


def _probe(hidden: torch.Tensor) -> torch.Tensor:
    """An even sample of a hidden state's rows, float32, in system memory."""
    rows = _rows_of(hidden)
    stride = max(1, rows.shape[0] // PROBE_ROWS)
    return rows[::stride].to("cpu", torch.float32, copy=True)


@dataclass
class _Entry:
    """What one pass keeps between steps."""

    residual: torch.Tensor | None = None
    pinned: bool = False
    probe: torch.Tensor | None = None
    spent: float = 0.0
    run: int = 0


@dataclass
class _Call:
    """One model call as the block patches see it."""

    key: tuple
    step: int
    forced: bool
    mode: str = "pending"
    probe_in: torch.Tensor | None = None
    head: torch.Tensor | None = None
    changes: list = field(default_factory=list)


class _Holder:
    """One sampler run's saved residuals, decisions and counts."""

    def __init__(self, settings: Settings, blocks: int, node_id=None):
        self.settings = settings
        self.blocks = blocks
        self.node_id = node_id
        self.head_end = max(1, min(settings.head_blocks, blocks - 1))
        self.tail_start = max(self.head_end, blocks - max(0, settings.tail_blocks))
        self.entries: dict[tuple, _Entry] = {}
        self.reset()

    def clone(self) -> "_Holder":
        return _Holder(self.settings, self.blocks, self.node_id)

    def reset(self) -> None:
        self.release()
        self.entries = {}
        self.sigmas: list[float] = []
        self.start_sigma = math.inf
        self.end_sigma = -math.inf
        self.passes: dict[tuple, int] = {}
        self.marks: dict[int, str] = {}
        self.full_calls = 0
        self.cached_calls = 0
        self.changes: list[float] = []
        self.started = 0.0
        self.ready = False
        self.call: _Call | None = None

    def release(self) -> None:
        """Hand back every pinned residual."""
        import comfy.model_management

        for entry in getattr(self, "entries", {}).values():
            if entry.pinned and entry.residual is not None:
                comfy.model_management.unpin_memory(entry.residual)
            entry.pinned = False
            entry.residual = None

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

    def pass_key(self, key: tuple) -> tuple:
        """A conditioning and window, numbered by how often it ran in this evaluation."""
        count = self.passes.get(key, 0)
        self.passes[key] = count + 1
        return key + (count,)

    def forced(self, sigma: float, step: int) -> bool:
        """Whether a step runs every block whatever its change."""
        return step >= len(self.sigmas) - 2 or sigma > self.start_sigma or sigma <= self.end_sigma

    def after_head(self, call: _Call, head: torch.Tensor) -> None:
        """Decide from the first blocks' output whether this call reuses the middle blocks."""
        entry = self.entries.setdefault(call.key, _Entry())
        with _outside_graph():
            current = _probe(head) - call.probe_in
        call.probe_in = None
        change = None
        if entry.probe is not None and entry.probe.shape == current.shape:
            scale = float(entry.probe.abs().mean())
            change = float((current - entry.probe).abs().mean()) / scale if scale > 0 else math.inf
        usable = (entry.residual is not None and tuple(entry.residual.shape) == tuple(head.shape)
                  and change is not None and entry.run < self.settings.max_skip and not call.forced)
        if usable and entry.spent + change < self.settings.threshold:
            call.mode = "cached"
            entry.spent += change
            entry.run += 1
        else:
            call.mode = "full"
            entry.spent = 0.0
            entry.run = 0
            home = "cpu" if self.settings.residual_device == DEVICES[0] else head.device
            with _outside_graph():
                call.head = head.detach().to(home, copy=True)
        if change is not None and math.isfinite(change):
            call.changes.append(change)
        entry.probe = current

    def hold(self, call: _Call, middle: torch.Tensor) -> None:
        """Keep what the middle blocks added on a call that ran them."""
        import comfy.model_management

        entry = self.entries.setdefault(call.key, _Entry())
        system = self.settings.residual_device == DEVICES[0]
        with _outside_graph():
            if entry.residual is None or tuple(entry.residual.shape) != tuple(middle.shape) \
                    or entry.residual.dtype != middle.dtype:
                if entry.pinned:
                    comfy.model_management.unpin_memory(entry.residual)
                entry.pinned = False
                entry.residual = torch.empty(middle.shape, dtype=middle.dtype,
                                             device="cpu" if system else middle.device)
                if system:
                    entry.pinned = bool(comfy.model_management.pin_memory(entry.residual, evict_active=False))
            target, before, after = _rows_of(entry.residual), _rows_of(call.head), _rows_of(middle)
            for start in range(0, after.shape[0], CHUNK_ROWS):
                stop = min(after.shape[0], start + CHUNK_ROWS)
                part = after[start:stop].to(torch.float32, copy=True)
                part.sub_(before[start:stop].to(after.device, non_blocking=True).float())
                target[start:stop].copy_(part.to(target.dtype), non_blocking=False)
                del part
            call.head = None

    def restore(self, call: _Call, hidden: torch.Tensor) -> torch.Tensor:
        """Add the saved middle blocks' contribution to a call's hidden state."""
        residual = _rows_of(self.entries[call.key].residual)
        rows = _rows_of(hidden)
        for start in range(0, rows.shape[0], CHUNK_ROWS):
            stop = min(rows.shape[0], start + CHUNK_ROWS)
            rows[start:stop].add_(residual[start:stop].to(hidden.device, non_blocking=True))
        return hidden

    def finish(self, call: _Call) -> None:
        """Count a finished call and mark its step."""
        if call.mode == "cached":
            self.cached_calls += 1
        else:
            self.full_calls += 1
        self.changes.extend(call.changes)
        if self.marks.get(call.step) != FULL_MARK:
            self.marks[call.step] = CACHED_MARK if call.mode == "cached" else FULL_MARK

    def report(self) -> dict:
        """What the run did, as the node's report."""
        total = max(0, len(self.sigmas) - 1)
        pattern = "".join(self.marks.get(step, PENDING_MARK) for step in range(total))
        held = sum(entry.residual.nbytes for entry in self.entries.values() if entry.residual is not None)
        return {
            "total": total,
            "full": pattern.count(FULL_MARK),
            "cached": pattern.count(CACHED_MARK),
            "pattern": pattern,
            "calls": (self.full_calls, self.cached_calls),
            "held": held,
            "seconds": time.perf_counter() - self.started if self.started else 0.0,
            "change": (sum(self.changes) / len(self.changes)) if self.changes else None,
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


def _diffusion_wrapper(executor, *args, **kwargs):
    options = _options_of(args, kwargs)
    holder = options.get(KEY) if options else None
    sigmas = options.get("sigmas") if options else None
    if holder is None or not holder.ready or sigmas is None or options.get(EXTRA_PASS):
        return executor(*args, **kwargs)
    sigma = float(options[SCHEDULE_SIGMA]) if SCHEDULE_SIGMA in options else float(sigmas.flatten()[0])
    step = holder.step_of(sigma)
    window = options.get("context_window")
    where = None if window is None else tuple(getattr(window, "index_list", ()) or ())
    uuids = tuple(str(uuid) for uuid in (options.get("uuids") or [None]))
    call = _Call(holder.pass_key((uuids, where)), step, holder.forced(sigma, step))
    holder.call = call
    try:
        return executor(*args, **kwargs)
    finally:
        holder.call = None
        if call.mode in ("full", "cached"):
            holder.finish(call)


def _block_patch(index: int, previous):
    """A ``patches_replace["dit"]`` patch for one block: runs it, skips it, or restores the middle."""

    def run(args, extra):
        return previous(args, extra) if previous is not None else extra["original_block"](args)

    def patch(args, extra):
        options = args.get("transformer_options") or {}
        holder = options.get(KEY)
        call = holder.call if holder is not None else None
        if call is None:
            return run(args, extra)
        hidden = args["img"]
        if index == 0:
            with _outside_graph():
                call.probe_in = _probe(hidden)
        if index < holder.head_end:
            out = run(args, extra)
            if index == holder.head_end - 1:
                holder.after_head(call, out["img"])
            return out
        if index < holder.tail_start:
            if call.mode == "cached":
                if index == holder.blocks - 1:
                    return {"img": holder.restore(call, hidden)}
                return {"img": hidden}
            out = run(args, extra)
            if index == holder.blocks - 1 and call.mode == "full":
                holder.hold(call, out["img"])
            return out
        if index == holder.tail_start and call.mode == "cached":
            args = {**args, "img": holder.restore(call, hidden)}
        elif index == holder.tail_start and call.mode == "full":
            holder.hold(call, hidden)
        return run(args, extra)

    return patch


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
            holder.release()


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
    if not report["total"] or not any(report["calls"]):
        return
    blocks = holder.head_end + (holder.blocks - holder.tail_start)
    logger.info("Block Residual Cache: %d of %d steps ran every block, %d ran %d of %d, residuals %.2f GiB in %s, %.1fs",
                report["full"], report["total"], report["cached"], blocks, holder.blocks,
                report["held"] / 2 ** 30, holder.settings.residual_device, report["seconds"])
    if holder.node_id is None:
        return
    try:
        from ..interface import run_result

        facts = {
            "steps": report["pattern"] or "-",
            "blocks on a reused step": f"{blocks} of {holder.blocks}",
            "residuals": f"{report['held'] / 2 ** 30:.2f} GiB in {holder.settings.residual_device}",
            "sampled in": f"{report['seconds']:.1f} s",
        }
        if report["change"] is not None:
            facts["change per step"] = f"{report['change']:.3f} mean"
        run_result.publish(
            summary=f"{report['full']} of {report['total']} steps ran every block, {report['cached']} reused the middle",
            counts={"full steps": report["full"], "reused steps": report["cached"]},
            facts=facts,
            node_id=holder.node_id,
        )
    except Exception as error:
        logger.debug("the Block Residual Cache report was not published (%s)", error)


def apply(model, settings: Settings, node_id=None):
    """A copy of a model whose sampling reuses its middle blocks on some steps.

    Args:
        model: The ``ModelPatcher`` to patch.
        settings: When the middle blocks are reused.
        node_id: The node to file each run's report under, or None.

    Returns:
        The patched copy.

    Raises:
        ValueError: The model's blocks cannot be patched one at a time.
    """
    import comfy.patcher_extension

    patched = model.clone()
    found = supported(patched.get_model_object("diffusion_model"))
    if found is None:
        raise ValueError(
            "Block Residual Cache patches MiniMax H3 models, and this model is another kind. Use a step "
            "cache that works at the model's output for it instead.")
    hook, count = found
    replaces = patched.model_options.get("transformer_options", {}).get("patches_replace", {}).get("dit", {})
    for index in range(count):
        patched.set_model_patch_replace(_block_patch(index, replaces.get((hook, index))), "dit", hook, index)
    patched.model_options.setdefault("transformer_options", {})[KEY] = _Holder(settings, count, node_id)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, KEY, _sample_wrapper)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.PREDICT_NOISE, KEY, _predict_noise_wrapper)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KEY, _diffusion_wrapper)
    return patched
