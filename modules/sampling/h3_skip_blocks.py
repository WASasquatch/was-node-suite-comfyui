"""MiniMax H3 transformer blocks skipped below a point in the noise schedule.

A skipped block hands its input on unchanged. Block numbers count from 0.
"""

from __future__ import annotations

from .. import log
from .h3_sparse_attention import blocks_of

__all__ = ["parse_blocks", "skip"]

logger = log.get_logger("h3_skip_blocks")


def parse_blocks(text: str, count: int) -> list[int]:
    """Block numbers from a list such as ``2-18, 22``.

    Args:
        text: Numbers and ranges, separated by commas or spaces.
        count: Blocks the model has.

    Returns:
        The numbers, sorted, without repeats.

    Raises:
        ValueError: An entry is not a number or a range, or lies outside the model.
    """
    found = set()
    for part in str(text or "").replace(",", " ").split():
        low, dash, high = part.partition("-")
        try:
            first = int(low)
            last = int(high) if dash else first
        except ValueError:
            raise ValueError(f"`{part}` is not a block number or a range such as 2-18.") from None
        if first > last:
            first, last = last, first
        if first < 0 or last >= count:
            raise ValueError(f"`{part}` lies outside the model's blocks, 0 to {count - 1}.")
        found.update(range(first, last + 1))
    return sorted(found)


class _Skip:
    """A block replacement that passes the block's input on below a sigma."""

    def __init__(self, below: float, previous=None):
        self.below = float(below)
        self.previous = previous

    def __call__(self, args, extra_args):
        options = args.get("transformer_options") or {}
        sigmas = options.get("sigmas")
        if sigmas is not None and float(sigmas.max()) <= self.below + 1e-6:
            return {"img": args["img"]}
        if self.previous is None:
            return extra_args["original_block"](args)
        return self.previous(args, extra_args)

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


def skip(model, blocks: list[int], below: float):
    """A clone of a MiniMax H3 model that skips ``blocks`` at sigma ``below`` and lower.

    Args:
        model: A MiniMax H3 model patcher.
        blocks: Block numbers, as :func:`parse_blocks` returns them.
        below: Highest sigma the blocks are skipped at.

    Returns:
        The patched clone.

    Raises:
        ValueError: The model is not MiniMax H3.
    """
    blocks_of(model)
    patched = model.clone()
    for layer in blocks:
        options = patched.model_options.get("transformer_options", {})
        previous = options.get("patches_replace", {}).get("dit", {}).get(("double_block", layer))
        patched.set_model_patch_replace(_Skip(below, previous), "dit", "double_block", layer)
    return patched
