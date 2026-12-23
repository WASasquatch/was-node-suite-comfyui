"""Damped block recurrence inside MiniMax H3's DiT: its text refiner, and the text rows of ranges of its joint blocks.

Each loop runs ``x <- (1 - 1/K) x + (1/K) g(x)`` K times. Text rows lead the packed sequence.
"""

from __future__ import annotations

import contextlib
import math

import torch

from .. import log
from ..sampling.h3_sparse_attention import blocks_of
from .h3_te_recur import parse_ranges

__all__ = ["loop", "parse_ranges"]

logger = log.get_logger("h3_dit_recur")


class _RefinerLoop:
    """A ``forward`` for H3's token refiner that runs its blocks K times as damped steps."""

    def __init__(self, refiner, loops: int):
        self.refiner = refiner
        self.loops = int(loops)

    def __call__(self, x, transformer_options={}):
        state = x.float()
        for _ in range(self.loops):
            out = state.to(x.dtype)
            for block in self.refiner.blocks:
                out = block(out, transformer_options=transformer_options)
            state = state + (out.float() - state) / self.loops
        return self.refiner.final_norm(state.to(x.dtype))


def _outside_allocation_graph():
    """ComfyUI's pause of its allocation graph, or a no-op where it has none."""
    try:
        import comfy.model_prefetch
        return comfy.model_prefetch.pause_malloc_graph()
    except (ImportError, AttributeError):
        return contextlib.nullcontext()


def _active(options: dict, share: float) -> bool:
    """Whether the current step lies in the first ``share`` of the schedule."""
    if share >= 1.0:
        return True
    sigmas, schedule = options.get("sigmas"), options.get("sample_sigmas")
    if sigmas is None or schedule is None or len(schedule) < 2:
        return True
    current = float(sigmas.max())
    index = int(torch.argmin((schedule.float().cpu() - current).abs()))
    return index < math.ceil(share * (len(schedule) - 1))


class _Shared:
    """State one looped range carries between its first and last block within a forward."""

    def __init__(self, blocks: list, first: int, last: int, loops: int, share: float):
        self.blocks = blocks
        self.first = first
        self.last = last
        self.loops = int(loops)
        self.share = float(share)
        self.start = None
        self.steps = 0


class _RangeBlock:
    """A ``patches_replace["dit"]`` patch on one block of a looped range."""

    def __init__(self, shared: _Shared, index: int, previous=None):
        self.shared = shared
        self.index = index
        self.previous = previous

    def _run(self, args, extra_args):
        if self.previous is None:
            return extra_args["original_block"](args)
        return self.previous(args, extra_args)

    def __call__(self, args, extra_args):
        shared = self.shared
        if self.index == shared.first:
            shared.start = None
            if _active(args.get("transformer_options") or {}, shared.share):
                with _outside_allocation_graph():
                    shared.start = args["img"].clone()
        result = self._run(args, extra_args)
        if self.index != shared.last or shared.start is None:
            return result
        start, shared.start = shared.start, None
        with _outside_allocation_graph():
            self._loop(args, start, result["img"])
            del start
        shared.steps += 1
        return result

    def _loop(self, args, start, once):
        """Replace the text rows of ``once``, the range's output, with the looped state, in place."""
        shared = self.shared
        rows = int(args["layout"].signature[0])
        options = args.get("transformer_options") or {}
        state = start[:rows].float()
        state = state + (once[:rows].float() - state) / shared.loops
        for _ in range(2, shared.loops + 1):
            h = start.clone()
            h[:rows] = state.to(h.dtype)
            for block in shared.blocks[shared.first:shared.last + 1]:
                h = block(h, args["t_emb"], args["mod_segments"], args["rope_freqs"], transformer_options=options)
            state = state + (h[:rows].float() - state) / shared.loops
            del h
        once[:rows].copy_(state)
        del state

    def to(self, device_or_dtype):
        """Pass a device or dtype move on to the replacement this one wraps."""
        if hasattr(self.previous, "to"):
            self.previous = self.previous.to(device_or_dtype)
        return self

    def models(self) -> list:
        """Whatever the wrapped replacement loads."""
        return self.previous.models() if hasattr(self.previous, "models") else []

    def cleanup(self):
        """Pass the end of sampling on to the wrapped replacement."""
        if hasattr(self.previous, "cleanup"):
            self.previous.cleanup()


def loop(model, refiner_loops: int = 1, ranges: list | None = None, loops: int = 1, share: float = 1.0):
    """A clone of a MiniMax H3 model with its text refiner and the text rows of block ranges looped.

    Args:
        model: A MiniMax H3 model patcher.
        refiner_loops: Damped passes over the token refiner; 1 leaves it as it is.
        ranges: Inclusive ``(first, last)`` block ranges whose text rows are looped.
        loops: Damped passes over each range; 1 leaves the ranges as they are.
        share: Share of the steps, from the first, the ranges loop on; 1 = every step.

    Returns:
        The patched clone.

    Raises:
        ValueError: The model is not MiniMax H3.
    """
    blocks = blocks_of(model)
    patched = model.clone()
    if int(refiner_loops) > 1:
        refiner = patched.get_model_object("diffusion_model.token_refiner")
        patched.add_object_patch("diffusion_model.token_refiner.forward", _RefinerLoop(refiner, refiner_loops))
    if int(loops) > 1:
        for first, last in ranges or []:
            shared = _Shared(blocks, first, last, loops, share)
            for index in range(first, last + 1) if first == last else (first, last):
                options = patched.model_options.get("transformer_options", {})
                previous = options.get("patches_replace", {}).get("dit", {}).get(("double_block", index))
                patched.set_model_patch_replace(_RangeBlock(shared, index, previous), "dit", "double_block", index)
    logger.info("H3 DiT Recur: refiner %d passes; text rows of %s, %d passes, first %g of the steps",
                int(refiner_loops), ", ".join(f"{a}-{b}" for a, b in ranges or []) or "none", int(loops), share)
    return patched
