"""Damped block recurrence in MiniMax H3's text encoder, on a copy of the CLIP: a range of blocks
runs several times before the rest, with an optional contrastive steer.

Blocks are counted from 0, as the encoder runs them.
"""

from __future__ import annotations

import hashlib
import re

import torch

from .. import log

logger = log.get_logger("modules.model.h3_te_recur")

__all__ = ["BLENDS", "NAMED_SCHEDULES", "PRESETS", "SCHEDULES", "Steer", "apply", "blend", "find_blocks", "parse_ranges",
           "preset_text", "schedule_passes"]


def find_blocks(clip) -> tuple[str, int]:
    """Where a CLIP's language-model blocks are, as a patch path and a count.

    Raises:
        ValueError: The CLIP holds no language-model blocks.
    """
    model = getattr(getattr(clip, "patcher", None), "model", None)
    if model is None:
        raise ValueError("this CLIP has no model to patch.")
    for name, module in model.named_modules():
        if name.endswith("layers") and isinstance(module, torch.nn.ModuleList) and len(module) > 1:
            parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
            if hasattr(parent, "embed_tokens"):
                return name, len(module)
    raise ValueError(
        "H3 TE Recur runs MiniMax H3's text encoder, and this CLIP holds no language-model blocks. Load the "
        "`minimax` text encoder with Load CLIP.")


def parse_ranges(text: str, count: int) -> list[tuple[int, int]]:
    """Block ranges from text like ``20-31`` or ``8-12, 24-30``, inclusive and in order.

    Raises:
        ValueError: A range is malformed, outside the encoder or overlaps another.
    """
    ranges = []
    for part in (piece.strip() for piece in str(text).split(",")):
        if not part:
            continue
        found = re.fullmatch(r"(-?\d+)\s*(?:-\s*(-?\d+))?", part)
        if not found:
            raise ValueError(f"blocks `{part}` is not a block or a range such as `20-31`.")
        start = int(found.group(1))
        end = int(found.group(2)) if found.group(2) is not None else start
        start, end = (start + count if start < 0 else start), (end + count if end < 0 else end)
        if not 0 <= start <= end < count:
            raise ValueError(f"blocks `{part}` lies outside this encoder's blocks 0 to {count - 1}.")
        ranges.append((start, end))
    if not ranges:
        raise ValueError("blocks names no block; give a range such as `20-31`.")
    ranges.sort()
    for (_, first_end), (second_start, _) in zip(ranges, ranges[1:]):
        if second_start <= first_end:
            raise ValueError("blocks ranges overlap; give each block once.")
    return ranges


class _WindowInput:
    """The forward of a range's first block: keeps the range's input, then runs the block."""

    def __init__(self, block, held: dict):
        self.block = block
        self.held = held
        self.cache_key = "window-input"

    def __call__(self, x=None, past_key_value=None, **keywords):
        if past_key_value is None:
            self.held["x"] = x.clone()
        return type(self.block).forward(self.block, x=x, past_key_value=past_key_value, **keywords)


class _LoopedForward:
    """A range's last-block forward running ``x <- (1 - 1/K) x + (1/K) g(x)`` K times (Chen et al. 2026).

    Attributes:
        back: Share of the way back to the single pass, 0 when ``mode`` is ``off``.
    """

    def __init__(self, blocks: list, loops: int, held: dict, mode: str = "off", back: float = 0.0, steer=None,
                 end: int = -1):
        self.blocks = blocks
        self.end = end
        self.loops = int(loops)
        self.held = held
        self.mode = mode
        self.back = float(back) if mode != "off" else 0.0
        self.steer = steer
        self.cache_key = f"euler{self.loops}:back{self.back:g}:{mode}:blocks{len(blocks)}" + (
            f":{steer.key}" if steer is not None else "")

    def _push(self, state, step):
        if self.steer is None or step not in self.steer.passes:
            return state
        delta = self.steer.shared["delta"].get(self.end)
        if delta is None:
            return state
        if delta.shape[0] != state.shape[-2]:
            raise ValueError(f"H3 TE Recur steer: measured {delta.shape[0]} tokens but encoding {state.shape[-2]}.")
        return state + delta.to(state.device) * (self.steer.amount / len(self.steer.passes))

    def _run(self, block, x, keywords):
        if block is self.blocks[0] or block is self.blocks[-1]:
            return type(block).forward(block, x=x, **keywords)
        return block(x=x, **keywords)

    def __call__(self, x=None, past_key_value=None, **keywords):
        if len(self.blocks) == 1 and past_key_value is None:
            self.held["x"] = x.clone()
        once, cache = type(self.blocks[-1]).forward(self.blocks[-1], x=x, past_key_value=past_key_value, **keywords)
        start = self.held.pop("x", None)
        if self.steer is not None and self.steer.shared["probe"]:
            self.steer.shared["seen"][self.end] = once.detach().float().cpu()
            return once, cache
        if past_key_value is not None or start is None:
            return once, cache
        keywords = {**keywords, "past_key_value": None}
        step = 1.0 / self.loops
        state = start.float()
        state = self._push(state + (once.float() - state) * step, 1)
        for index in range(2, self.loops + 1):
            out = state.to(once.dtype)
            for block in self.blocks:
                out, _ = self._run(block, out, keywords)
            state = self._push(state + (out.float() - state) * step, index)
        if self.back == 0.0:
            return state.to(once.dtype), cache
        return blend(once, state, self.back, self.mode).to(once.dtype), cache


BLENDS = ("off", "lerp", "slerp", "slerp, pull back drifted tokens")


def blend(once: torch.Tensor, looped: torch.Tensor, back: float, mode: str) -> torch.Tensor:
    """The looped result moved back toward the single pass, token by token.

    Args:
        once: The range's single-pass output, ``(..., tokens, width)``.
        looped: The looped output, same shape.
        back: Share of the way back to the single pass, 0 to 1.
        mode: One of :data:`BLENDS`. ``slerp`` turns each token's direction and blends its length;
            the last mode moves back only the tokens that drifted further than the median, by ``back``
            times their excess.

    Returns:
        The blend, in float32.
    """
    a, b = once.float(), looped.float()
    if mode == "off" or back == 0.0:
        return b
    if mode == "lerp":
        return torch.lerp(b, a, float(back))
    norm_a, norm_b = a.norm(dim=-1, keepdim=True), b.norm(dim=-1, keepdim=True)
    unit_a, unit_b = a / norm_a.clamp_min(1e-12), b / norm_b.clamp_min(1e-12)
    angle = torch.arccos((unit_a * unit_b).sum(-1, keepdim=True).clamp(-1.0, 1.0))
    share = torch.full_like(angle, 1.0 - float(back))
    if mode == BLENDS[3]:
        median = angle.flatten().median()
        excess = 1.0 - (median / angle.clamp_min(1e-12)).clamp(max=1.0)
        share = 1.0 - float(back) * excess
    sine = torch.sin(angle)
    small = sine < 1e-6
    safe = torch.where(small, torch.ones_like(sine), sine)
    weight_a = torch.where(small, 1.0 - share, torch.sin((1.0 - share) * angle) / safe)
    weight_b = torch.where(small, share, torch.sin(share * angle) / safe)
    direction = weight_a * unit_a + weight_b * unit_b
    return direction * torch.lerp(norm_a, norm_b, share)


REFERENCE_BLOCKS = 50

PRESETS = {
    "27-30 (corrects details, keeps framing)": (27, 30),
    "24-27 (subtle)": (24, 27),
    "16-33 (stronger)": (16, 33),
}


def preset_text(name: str, count: int) -> str:
    """A preset's range for an encoder of ``count`` blocks, scaled from a 50-block one.

    Args:
        name: A key of :data:`PRESETS`.
        count: The encoder's block count.

    Returns:
        The range as text, such as ``16-33``.

    Raises:
        ValueError: The name is not a preset.
    """
    if name not in PRESETS:
        raise ValueError(f"H3 TE Recur has no block preset `{name}`. Pick one of: {', '.join(PRESETS)}, or manual")
    start, end = PRESETS[name]
    if count == REFERENCE_BLOCKS:
        return f"{start}-{end}"
    low = min(count - 1, round(start * count / REFERENCE_BLOCKS))
    high = max(low, min(count - 1, round((end + 1) * count / REFERENCE_BLOCKS) - 1))
    return f"{low}-{high}"


NAMED_SCHEDULES = ("every pass", "first pass", "last pass", "last 2 passes", "all but the last pass")
SCHEDULES = NAMED_SCHEDULES + ("manual",)


def schedule_passes(schedule: str, loops: int, manual: str = "") -> frozenset:
    """The passes, counted from 1, that a steer schedule pushes on.

    Raises:
        ValueError: The schedule leaves no pass, or ``manual`` names one outside ``1`` to ``loops``.
    """
    loops = max(1, int(loops))
    if schedule == "manual":
        picked = set()
        for part in (piece.strip() for piece in str(manual).split(",")):
            if part:
                low, _, high = part.partition("-")
                if not low.strip().isdigit() or (high and not high.strip().isdigit()):
                    raise ValueError(f"steer passes `{part}` is not a pass or a range such as `2-3`.")
                picked.update(range(int(low), int(high or low) + 1))
    else:
        picked = {
            "every pass": set(range(1, loops + 1)),
            "first pass": {1},
            "last pass": {loops},
            "last 2 passes": {loops - 1, loops} - {0},
            "all but the last pass": set(range(1, loops)),
        }.get(schedule)
        if picked is None:
            raise ValueError(f"H3 TE Recur has no steer schedule `{schedule}`. Pick one of: {', '.join(SCHEDULES)}")
    if not picked or min(picked) < 1 or max(picked) > loops:
        raise ValueError(f"steer `{schedule}` names no pass between 1 and {loops}; raise loops or pick other passes.")
    return frozenset(picked)


class Steer:
    """A push toward one text and away from another, measured in the prompt's own context.

    Attributes:
        amount: The total push, shared evenly by the passes; 1 = the full difference between the two contexts.
        passes: The passes, counted from 1.
        key: A fingerprint for the prompt cache.
        shared: Per-encode state: ``probe``, the block outputs ``seen`` and the per-token pushes ``delta``.
    """

    def __init__(self, amount: float, passes: frozenset, key: str):
        self.amount = float(amount)
        self.passes = passes
        self.key = key
        self.shared = {"probe": False, "seen": {}, "delta": {}}


def _items(clip, text: str) -> list:
    """The token items of ``text`` as written, picture blocks left out."""
    tokens = clip.tokenize(text)
    stream = next(iter(tokens.values())) if isinstance(tokens, dict) else tokens
    batch = stream[0] if stream and isinstance(stream[0], list) else stream
    return [item for item in batch if isinstance(item, (tuple, list)) and isinstance(item[0], int)]


def _insert_forms(clip, text: str) -> tuple:
    """``text`` as a style phrase after a shot marker and as a paragraph before a prompt; empty for no text."""
    text = str(text).strip()
    if not text:
        return [], []
    return _items(clip, f" {text.rstrip('.')}."), _items(clip, f"{text}\n\n")


def _find_after(batch: list, needle: list, start: int) -> int:
    """The index just past the first ``needle`` in ``batch`` from ``start``, or -1."""
    ids = [item[0] if isinstance(item[0], int) else None for item in batch]
    size = len(needle)
    for index in range(start, len(ids) - size + 1):
        if ids[index:index + size] == needle:
            return index + size
    return -1


def _prompt_start(batch: list) -> int:
    """Where the prompt text starts in a token batch: after the last picture or video block."""
    last = -1
    for index, item in enumerate(batch):
        if not isinstance(item[0], int):
            last = index
    if last < 0:
        return 0
    start = last + 1
    while start < len(batch) and isinstance(batch[start][0], int) and batch[start][0] in _BLOCK_ENDS:
        start += 1
    return start


_BLOCK_ENDS = {151653}


class _ContextSteer:
    """An ``encode_token_weights`` that measures each steer in the prompt's context before encoding it.

    Args:
        model: The CLIP's encoder, whose original ``encode_token_weights`` is called.
        steers: One ``Steer`` per looped range, keyed by the range's last block.
        toward: Token items of ``toward`` as inserted after a shot marker, and before a prompt.
        away: Token items of ``away`` in the same two forms.
        marker: Token ids of the shot marker the words are inserted after.
    """

    # A token's push is its state with toward inserted minus its state with away, at the range's last block.

    def __init__(self, model, steers: dict, toward: tuple, away: tuple, marker: list):
        self.model = model
        self.steers = steers
        self.toward = toward
        self.away = away
        self.marker = marker
        self.cache_key = "context-steer"

    def _probe(self, pairs: dict, name: str, insert: list, at: int) -> dict:
        batch = pairs[name][0]
        varied = {**pairs, name: [batch[:at] + list(insert) + batch[at:]] + pairs[name][1:]}
        for steer in self.steers.values():
            steer.shared["seen"] = {}
            steer.shared["probe"] = True
        try:
            type(self.model).encode_token_weights(self.model, varied)
        finally:
            for steer in self.steers.values():
                steer.shared["probe"] = False
        return {end: steer.shared["seen"].get(end) for end, steer in self.steers.items()}

    def __call__(self, token_weight_pairs):
        pairs = token_weight_pairs if isinstance(token_weight_pairs, dict) else {"": token_weight_pairs}
        name = next(iter(pairs))
        batch = pairs[name][0]
        start = _prompt_start(batch)
        at = _find_after(batch, self.marker, start) if self.marker else -1
        form = 0 if at >= 0 else 1
        at = at if at >= 0 else start
        toward, away = self.toward[form], self.away[form]
        up = self._probe(pairs, name, toward, at)
        down = self._probe(pairs, name, away, at)
        after = len(batch) - at
        for end, steer in self.steers.items():
            state_up, state_down = up[end], down[end]
            if state_up is None or state_down is None:
                raise ValueError("H3 TE Recur steer: the texts did not reach the looped blocks while encoding.")
            rows = state_down.shape[-2] - len(away)
            delta = torch.zeros(rows, state_up.shape[-1], dtype=torch.float32)
            # Tokens after the insert are the tail of every sequence; the first token is left as it is.
            count = min(after, rows - 1)
            if count > 0:
                delta[rows - count:] = state_up[0, -count:] - state_down[0, -count:]
            steer.shared["delta"][end] = delta
            logger.info("H3 TE Recur steer at block %d: inserted %s, %d tokens pushed, median push %.1f "
                        "against token length %.1f", end, "after the shot marker" if form == 0 else "before the prompt",
                        count, float(delta[rows - count:].norm(dim=-1).median()) if count else 0.0,
                        float(state_down[0, -count:].norm(dim=-1).median()) if count else 0.0)
        try:
            return type(self.model).encode_token_weights(self.model, token_weight_pairs)
        finally:
            for steer in self.steers.values():
                steer.shared["delta"] = {}


def apply(clip, ranges_text: str, loops: int, preset: str | None = None,
          mode: str = "off", back: float = 0.0, steer: dict | None = None):
    """A copy of a CLIP whose chosen block ranges run ``loops`` damped steps.

    Args:
        clip: The CLIP to copy.
        ranges_text: The blocks, as ``20-31`` or ``8-12, 24-30``; ignored when ``preset`` is given.
        loops: Steps per range; 1 leaves the encoder as it is unless a steer is set.
        preset: A key of :data:`PRESETS`, scaled to the encoder's block count.
        mode: One of :data:`BLENDS`; ``off`` keeps the looped result as it is.
        back: Share of the way back to the single pass, 0 to 1; 1 with ``lerp`` or ``slerp`` = off.
        steer: ``schedule``, ``toward``, ``away``, ``amount`` and, for ``manual``, ``passes``; None for none.

    Returns:
        ``(clip, path, count, ranges)``.

    Raises:
        ValueError: The CLIP has no language-model blocks, the ranges do not fit them or the steer is malformed.
    """
    if mode not in BLENDS:
        raise ValueError(f"H3 TE Recur has no blend `{mode}`. Pick one of: {', '.join(BLENDS)}")
    path, count = find_blocks(clip)
    ranges = parse_ranges(preset_text(preset, count) if preset else ranges_text, count)
    patched = clip.clone()
    steering = steer is not None and float(steer.get("amount", 0.0)) != 0.0
    undone = mode in BLENDS[1:3] and float(back) >= 1.0
    if (int(loops) < 2 and not steering) or undone:
        return patched, path, count, ranges
    passes = schedule_passes(steer["schedule"], loops, steer.get("passes", "")) if steering else None
    layers = patched.patcher.model.get_submodule(path)
    steers = {}
    if steering:
        toward, away = _insert_forms(clip, steer.get("toward", "")), _insert_forms(clip, steer.get("away", ""))
        marker = [item[0] for item in _items(clip, "[Shot 1]")][1:]
        if not toward[0] and not away[0]:
            raise ValueError("a steer needs words in `toward`, `away` or both, such as `black and white film noir`.")
        digest = hashlib.sha1(f"{steer.get('toward', '')}\x00{steer.get('away', '')}".encode("utf-8")).hexdigest()[:12]
        key = f"context-steer{float(steer['amount']):g}:{sorted(passes)}:{digest}"
    for start, end in ranges:
        blocks = [layers[index] for index in range(start, end + 1)]
        held = {}
        push = Steer(float(steer["amount"]), passes, key) if steering else None
        if push is not None:
            steers[end] = push
        if end > start:
            patched.patcher.add_object_patch(f"{path}.{start}.forward", _WindowInput(blocks[0], held))
        patched.patcher.add_object_patch(
            f"{path}.{end}.forward", _LoopedForward(blocks, loops, held, mode, back, push, end))
    if steers:
        patched.patcher.add_object_patch(
            "encode_token_weights", _ContextSteer(patched.patcher.model, steers, toward, away, marker))
    return patched, path, count, ranges
