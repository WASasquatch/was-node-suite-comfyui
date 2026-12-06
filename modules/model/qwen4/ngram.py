"""Qwen4's hashed n-gram table: row indices from token ids, and rows read in place from the file.

The table stays in its memory-mapped shards; only the rows a prompt hashes to are read and sent to
the compute device.
"""

from __future__ import annotations

import math

import torch

__all__ = ["NGramHasher", "HostTable"]

_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB
_PRIME = 10007


def _splitmix64(value: int) -> int:
    value = (value + _GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _M1) & _MASK64
    value = ((value ^ (value >> 27)) * _M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % d for d in range(3, math.isqrt(value) + 1, 2))


def _primes_from(start: int, count: int) -> list[int]:
    found, value = [], start
    while len(found) < count:
        value += 1
        if _is_prime(value):
            found.append(value)
    return found


class NGramHasher:
    """Table rows of each token's bigram and trigram heads, as the model was trained to read them.

    Attributes:
        heads: Rows read per token.
        eos: The token id that starts a new segment.
    """

    def __init__(self, vocab_size: int, ngram_size: int, heads_per_ngram: int, vocab_base: int, seed: int,
                 eos: int, ple_index: int = 0) -> None:
        self.ngram_size = int(ngram_size)
        self.heads_per_ngram = int(heads_per_ngram)
        self.heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.eos = int(eos)
        sizes = _primes_from(int(vocab_base) - 1, ple_index * self.heads + self.heads)[ple_index * self.heads:]
        offsets = [0]
        for size in sizes[:-1]:
            offsets.append(offsets[-1] + size)
        self.sizes = torch.tensor(sizes, dtype=torch.long)
        self.offsets = torch.tensor(offsets, dtype=torch.long)
        self.rows = offsets[-1] + sizes[-1]
        half = max(1, (((1 << 63) - 1) // max(int(vocab_size), 1)) // 2)
        base = seed + _PRIME * ple_index
        self.multipliers = torch.tensor(
            [2 * (_splitmix64((base + _GAMMA * (i + 1)) & _MASK64) % half) + 1 for i in range(self.ngram_size)],
            dtype=torch.long)

    def _shifted(self, history: torch.Tensor, shift: int) -> torch.Tensor:
        if shift == 0:
            return history
        length = history.shape[1]
        positions = torch.arange(length, device=history.device)
        eos_at = torch.where(history == self.eos, positions, -1)
        before = torch.cat([eos_at.new_full((history.shape[0], 1), -1), torch.cummax(eos_at, dim=1).values[:, :-1]], dim=1)
        in_segment = positions.unsqueeze(0) - (before + 1)
        source = positions - shift
        moved = history.gather(1, source.clamp_min(0).unsqueeze(0).expand(history.shape[0], -1))
        valid = (in_segment >= shift) & (source.unsqueeze(0) >= 0)
        return torch.where(valid, moved, history.new_full((), self.eos))

    def __call__(self, token_ids: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        """Global table rows ``[B, T, heads]`` for ``token_ids`` ``[B, T]``.

        Args:
            token_ids: The tokens, on any device.
            context: The ``ngram_size - 1`` tokens before them, or ``None`` at a sequence start.
        """
        ids = token_ids.long()
        if context is None:
            context = ids.new_full((ids.shape[0], self.ngram_size - 1), self.eos)
        history = torch.cat([context.to(ids), ids], dim=1)
        mult = self.multipliers.to(ids.device)
        shifted = [self._shifted(history, s) * mult[s] for s in range(self.ngram_size)]
        blocks, mixed = [], shifted[0]
        for n in range(1, self.ngram_size):
            mixed = torch.bitwise_xor(mixed, shifted[n])
            first = (n - 1) * self.heads_per_ngram
            sizes = self.sizes[first:first + self.heads_per_ngram].to(ids.device)
            offsets = self.offsets[first:first + self.heads_per_ngram].to(ids.device)
            blocks.append(torch.remainder(mixed.unsqueeze(-1), sizes) + offsets)
        return torch.cat(blocks, dim=-1)[:, -ids.shape[1]:]


class HostTable:
    """The n-gram table as equal shards of int8 rows with a scale per row, read where they lie.

    Attributes:
        width: Values per row.
        rows_per_shard: Rows in each shard.
    """

    def __init__(self, shards: list[tuple[torch.Tensor, torch.Tensor | None]]) -> None:
        if not shards:
            raise ValueError("the n-gram table has no shards")
        self.shards = shards
        self.rows_per_shard = int(shards[0][0].shape[0])
        self.width = int(shards[0][0].shape[1])

    def rows(self, index: torch.Tensor, device, dtype) -> torch.Tensor:
        """Rows ``[..., width]`` for global row numbers ``index``, as ``dtype`` on ``device``."""
        flat = index.reshape(-1).cpu()
        out = torch.empty((flat.numel(), self.width), dtype=torch.float32)
        shard_of = torch.div(flat, self.rows_per_shard, rounding_mode="floor")
        local = flat - shard_of * self.rows_per_shard
        for shard in torch.unique(shard_of).tolist():
            pick = (shard_of == shard).nonzero(as_tuple=True)[0]
            weight, scale = self.shards[int(shard)]
            rows = weight[local[pick]].float()
            if scale is not None:
                rows = rows * scale.reshape(scale.shape[0], -1)[local[pick]].float()
            out[pick] = rows
        return out.view(*index.shape, self.width).to(device=device, dtype=dtype, non_blocking=True)
