"""Prompt Relay (Chen, Huang and Liu, 2026) for MiniMax H3, with a struck envelope mode.

Penalties in logits: ``relu(|f - m| - w)^2 / (2 sigma^2)``, or ``-strength * ln(level)``. Heads are
``[B, H, S, D]``; frames are pixel frames.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .. import log
from ..media import beat_keys

__all__ = ["BeatPrompts", "CONTEXT_KEY", "CURVES", "MODES", "OUTSIDE", "RelaySpec", "PromptRelayAttention", "apply",
           "beat_block", "has_beats", "intervals_from", "latent_bounds", "own_attention", "prompt_spans",
           "scene_relay", "window_mask"]

logger = log.get_logger("sampling.h3_prompt_relay")

#: Pixel frames each latent frame of an H3 video covers, cycling every five latent frames.
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

#: Frames per second of a MiniMax H3 clip.
CLIP_FPS = 24

#: How the penalty falls off outside a prompt's window: the two published, then a struck envelope.
MODES = ("gaussian", "hard", "envelope")

#: Shapes of an envelope's rise and fall.
CURVES = beat_keys.CURVES

#: Envelope level below which a prompt counts as silent.
SILENT = 1e-3

#: What video queries outside the mask see of the local prompts.
OUTSIDE = ("global only", "every prompt")

#: Penalty standing for a hidden prompt, in logits.
HIDDEN = 1e9

#: Penalty outside the mask under ``global only``, in logits.
MASKED_OUT = 30.0

#: A scene prompt's beat prompts: ``<beats mode="envelope" hold="0.25">`` then one prompt per line, then ``</beats>``.
BEATS_BLOCK = re.compile(r"<beats\b([^<>\n]*)>(.*?)</beats>", re.S | re.I)
BEATS_SETTING = re.compile(r'([a-z_]+)\s*=\s*"([^"]*)"', re.I)

#: Transformer options key the attention override and its call state ride under.
OVERRIDE_KEY = "optimized_attention_override"
CONTEXT_KEY = "was_h3_prompt_relay"

#: Bytes one head chunk of a relay call may take.
CHUNK_BYTES = 512 * 1024 * 1024


@dataclass
class RelaySpec:
    """One Prompt Relay schedule.

    Attributes:
        prompt: The joined prompt the conditioning must be encoded from, global prompt first.
        token_count: Tokens the joined prompt makes.
        spans: Each local prompt's token span ``(start, stop)`` within the joined prompt's tokens.
        intervals: Per local prompt, its ``(start, stop)`` pixel frame spans, or None to share the clip evenly.
        mode: An entry of :data:`MODES`.
        sigma: Gaussian falloff, in latent frames.
        inner_window_offset: Latent frames taken off each window's zero-penalty radius.
        strength: Multiplier on every penalty, ``1`` as published.
        mask: ``[F, H, W]`` or ``[H, W]`` over the frame, white where the relay acts, or None.
        outside: An entry of :data:`OUTSIDE`.
        sound: Whether the soundtrack's rows are relayed by time too.
        names: A short name per local prompt, for the report.
        attack: ``envelope`` seconds rising into each span's start.
        hold: ``envelope`` seconds at full after it.
        release: ``envelope`` seconds falling after the hold.
        curve: Shape of the ``envelope`` rise and fall, an entry of :data:`CURVES`.
    """

    prompt: str
    token_count: int
    spans: list[tuple[int, int]]
    intervals: list[list[tuple[int, int]]] | None
    mode: str = "gaussian"
    sigma: float = 0.932
    inner_window_offset: int = 0
    strength: float = 1.0
    mask: object = None
    outside: str = OUTSIDE[0]
    sound: bool = False
    names: list[str] = field(default_factory=list)
    attack: float = 0.0
    hold: float = 0.25
    release: float = 0.5
    curve: str = "ease out"


@dataclass
class BeatPrompts:
    """The beat prompts one scene prompt carries, and how they play.

    Attributes:
        prompts: One prompt per beat key, cycling.
        mode: An entry of :data:`MODES`.
        strength: Multiplier on every penalty.
        sigma: Gaussian falloff, in latent frames.
        attack: ``envelope`` seconds rising into each key.
        hold: ``envelope`` seconds at full after it.
        release: ``envelope`` seconds falling after the hold.
        curve: Shape of the ``envelope`` rise and fall.
    """

    prompts: list[str]
    mode: str = "gaussian"
    strength: float = 1.0
    sigma: float = 0.932
    attack: float = 0.0
    hold: float = 0.25
    release: float = 0.5
    curve: str = "ease out"


def has_beats(text: str) -> bool:
    """Whether a prompt carries a ``<beats>`` block."""
    return bool(BEATS_BLOCK.search(text or ""))


def beat_block(text: str, named: str = "the prompt") -> tuple[str, BeatPrompts | None, str]:
    """A prompt split around its ``<beats>`` block.

    Args:
        text: The prompt.
        named: Where it came from, for errors.

    Returns:
        ``(before, beats, after)``; ``beats`` is None and ``after`` empty where there is no block.

    Raises:
        ValueError: There are two blocks, or a setting is not one the block takes.
    """
    found = list(BEATS_BLOCK.finditer(text or ""))
    if not found:
        return text, None, ""
    if len(found) > 1:
        raise ValueError(f"{named} has {len(found)} <beats> blocks. Keep one, with every beat prompt inside it")
    match = found[0]
    settings = {key.lower(): value.strip() for key, value in BEATS_SETTING.findall(match.group(1))}
    beats = BeatPrompts(prompts=[line.strip() for line in match.group(2).splitlines() if line.strip()])
    for key, value in settings.items():
        if key == "mode":
            if value not in MODES:
                raise ValueError(f'{named}: <beats mode="{value}"> is not one of {", ".join(MODES)}')
            beats.mode = value
        elif key == "curve":
            if value not in CURVES:
                raise ValueError(f'{named}: <beats curve="{value}"> is not one of {", ".join(CURVES)}')
            beats.curve = value
        elif key in ("strength", "sigma", "attack", "hold", "release"):
            try:
                number = float(value)
            except ValueError as error:
                raise ValueError(f'{named}: <beats {key}="{value}"> must be a number, as {key}="0.5"') from error
            if number < 0 or (key == "sigma" and number <= 0):
                least = "above 0" if key == "sigma" else "0 or more"
                raise ValueError(f'{named}: <beats {key}="{value}"> must be {least}')
            setattr(beats, key, number)
        else:
            raise ValueError(
                f"{named}: <beats> takes mode, strength, sigma, attack, hold, release and curve, not {key}")
    return text[:match.start()], beats, text[match.end():]


def scene_relay(clip, text: str, strikes: list[int] | None, start: int, count: int,
                named: str = "the scene") -> tuple[str, RelaySpec | None, str]:
    """One scene prompt's text to encode and its beat prompt schedule.

    Args:
        clip: A MiniMax H3 CLIP.
        text: The scene prompt, its ``<beats>`` block in place.
        strikes: Window frames of the beat keys inside the scene's new frames, rising; None for even shares.
        start: Window frame of the scene's first new frame.
        count: The scene's new frames.
        named: The scene, for errors and the report.

    Returns:
        ``(text, spec, note)``: the prompt to encode, the schedule or None where no beat prompt plays, and a
        line for the scene's report.

    Raises:
        ValueError: The block is malformed, a beat prompt merges into its neighbour, or the scene text is empty.
    """
    before, beats, after = beat_block(text, named)
    plain = "\n\n".join(part.strip() for part in (before, after) if part.strip())
    if beats is None:
        return text, None, ""
    if not beats.prompts:
        return plain, None, "its <beats> block holds no prompt"
    if strikes is None:
        share = max(1, int(count))
        strikes = [int(start) + int(share * n / len(beats.prompts)) for n in range(len(beats.prompts))]
        how = "shared evenly, as no keys are wired"
    elif not strikes:
        return plain, None, "no beat key falls inside it, so its beat prompts do not play"
    else:
        how = f"on {len(strikes)} beat key(s) at window frames {', '.join(str(f) for f in strikes[:12])}"
        how += " and more" if len(strikes) > 12 else ""
    intervals = [[] for _ in beats.prompts]
    edges = list(strikes) + [None]
    for n, (a, b) in enumerate(zip(edges, edges[1:])):
        intervals[n % len(beats.prompts)].append((int(a), None if b is None else int(b)))
    if not before.strip():
        raise ValueError(f"{named} has beat prompts and no scene prompt before them. Write what every moment shares "
                         f"ahead of the <beats> block")
    prompt, tokens, spans = prompt_spans(clip, before, beats.prompts, after)
    spec = RelaySpec(
        prompt=prompt, token_count=tokens, spans=spans, intervals=intervals, mode=beats.mode, sigma=beats.sigma,
        strength=beats.strength, names=list(beats.prompts), attack=beats.attack, hold=beats.hold,
        release=beats.release, curve=beats.curve,
    )
    shape = (f"attack {beats.attack:g}s, hold {beats.hold:g}s, release {beats.release:g}s, {beats.curve}"
             if beats.mode == "envelope" else f"sigma {beats.sigma:g}")
    note = f"{len(beats.prompts)} beat prompt(s), {beats.mode}, {shape}, strength {beats.strength:g}, {how}"
    return prompt, spec, note


def _token_ids(clip, text: str) -> list[int]:
    """The token ids MiniMax H3's tokenizer makes of plain text."""
    tokens = clip.tokenize(text)
    batches = next(iter(tokens.values())) if isinstance(tokens, dict) else tokens
    ids = []
    for batch in batches:
        for entry in batch:
            token = entry[0]
            if not isinstance(token, int):
                raise ValueError("Prompt Relay reads plain text prompts; this one carries pictures")
            ids.append(int(token))
    return ids


def prompt_spans(clip, global_prompt: str, local_prompts: list[str],
                 footer: str = "") -> tuple[str, int, list[tuple[int, int]]]:
    """The joined prompt, its token count and each local prompt's token span.

    Args:
        clip: A MiniMax H3 CLIP.
        global_prompt: Text attended to across the whole clip, placed first.
        local_prompts: Text attended to around its own frames, in order.
        footer: Text attended to across the whole clip, placed after the local prompts.

    Returns:
        ``(prompt, token_count, spans)``.

    Raises:
        ValueError: The global prompt or a local prompt is empty, or a token crosses two prompts.
    """
    if not global_prompt.strip():
        raise ValueError("Prompt Relay needs a global prompt: the subject, place and look every moment shares")
    if not local_prompts:
        raise ValueError("Prompt Relay needs at least one local prompt, one per line")
    text = global_prompt.strip()
    full_spans = []
    previous = _token_ids(clip, text)
    for local in local_prompts:
        text = text + " " + local.strip()
        current = _token_ids(clip, text)
        if current[:len(previous)] != previous:
            raise ValueError(
                f"the local prompt {local[:40]!r} merges into the text before it when tokenized. End the line "
                f"before it with a full stop"
            )
        if len(current) <= len(previous):
            raise ValueError(f"the local prompt {local[:40]!r} has no words")
        full_spans.append((len(previous), len(current)))
        previous = current
    if footer.strip():
        text = text + "\n\n" + footer.strip()
        current = _token_ids(clip, text)
        # The blank line may join the last prompt's final token; that token stays in the prompt's span.
        if current[:len(previous) - 1] != previous[:-1]:
            raise ValueError("the footer merges into the last local prompt when tokenized. End that prompt with a full stop")
        previous = current
    return text, len(previous), full_spans


def latent_bounds(total_latent: int) -> list[int]:
    """Pixel frame each latent frame starts at, and the clip's pixel length last."""
    starts = [0]
    for k in range(int(total_latent)):
        starts.append(starts[-1] + FRAME_PER_TOKEN[k % 5])
    return starts


def window_mask(mask, first: int, count: int) -> torch.Tensor:
    """A clip-long mask cut to one window and averaged onto its latent frames.

    Args:
        mask: ``[N, H, W]`` or ``[H, W]``; plane ``n`` is clip frame ``n`` at 24 fps, the last plane holding past
            the end.
        first: The clip frame the window starts on.
        count: Frames in the window.

    Returns:
        ``[latent frames, H, W]`` float32 on the CPU, one plane per latent frame of the window.
    """
    from ..latent import h3_extend

    planes = mask.reshape(-1, mask.shape[-2], mask.shape[-1]).float().cpu()
    last = int(planes.shape[0]) - 1
    starts = latent_bounds(h3_extend.tokens_for(int(count)))
    out = []
    for a, b in zip(starts, starts[1:]):
        picked = [max(0, min(last, int(first) + j)) for j in range(a, b)]
        out.append(planes[picked].mean(dim=0))
    return torch.stack(out)


def _to_latent(frame: float, starts: list[int]) -> int:
    """The latent frame boundary nearest a pixel frame boundary."""
    best = min(range(len(starts)), key=lambda k: abs(starts[k] - frame))
    return int(best)


def intervals_from(count: int, keys=None, durations: str = "", fps: float = 24.0,
                   start_frame: int = 0, clip_fps: float = 24.0) -> list[list[tuple[int, int]]] | None:
    """Each local prompt's pixel frame spans: switched on beat keys, timed by seconds, or None for even shares.

    Args:
        count: Local prompts.
        keys: Beat keys; each key starts the next local prompt, the prompts cycling. None to use ``durations``.
        durations: Seconds per local prompt, comma separated, cycling; empty for even shares.
        fps: Frames per second of ``durations``, ``start_frame`` and the keys.
        start_frame: Frame of the beat map the clip's first frame is.
        clip_fps: Frames per second of the clip the spans are counted in.

    Returns:
        Per prompt, ``(start, stop)`` pixel frames with ``stop`` open, ``None`` standing for the clip's end; or None.

    Raises:
        ValueError: A duration is not a positive number.
    """
    scale = float(clip_fps) / max(float(keys.fps if keys is not None else fps), 1e-6)
    if keys is not None:
        frames = sorted({int(f) for f in keys.frames if int(f) > 0})
        # The prompt playing at the clip's first frame is the one the keys before it have reached.
        reached = sum(1 for f in frames if f <= int(start_frame))
        cuts = sorted({int(round((f - int(start_frame)) * scale)) for f in frames if f > int(start_frame)})
        edges = [0] + cuts + [None]
        spans = [[] for _ in range(count)]
        for n, (a, b) in enumerate(zip(edges, edges[1:])):
            spans[(n + reached) % count].append((a, b))
        return spans
    text = (durations or "").strip()
    if not text:
        return None
    try:
        seconds = [float(part) for part in text.replace(";", ",").split(",") if part.strip()]
    except ValueError as error:
        raise ValueError(f"durations {text!r} must be seconds per prompt, as 2.5, 3, 4") from error
    if not seconds or any(s <= 0 for s in seconds):
        raise ValueError(f"durations {text!r} must be positive seconds per prompt, as 2.5, 3, 4")
    spans = [[] for _ in range(count)]
    frame = 0.0
    total = max(count, len(seconds))
    for n in range(total):
        stop = frame + seconds[n % len(seconds)] * clip_fps
        spans[n % count].append((int(round(frame)), None if n == total - 1 else int(round(stop))))
        frame = stop
    return spans


def _latent_intervals(spec: RelaySpec, total_latent: int) -> list[list[tuple[int, int]]]:
    """Per local prompt, its ``[start, end)`` latent frame spans across the whole clip."""
    count = len(spec.spans)
    if spec.intervals is None:
        step = math.ceil(total_latent / count)
        return [[(step * i, min(step * (i + 1), total_latent))] if step * i < total_latent else []
                for i in range(count)]
    starts = latent_bounds(total_latent)
    pixels = starts[-1]
    out = []
    for spans in spec.intervals:
        latent = []
        for a, b in spans:
            b = pixels if b is None else min(int(b), pixels)
            a = max(0, int(a))
            if a >= pixels or b <= a:
                continue
            la, lb = _to_latent(a, starts), _to_latent(b, starts)
            if lb <= la:
                lb = min(total_latent, la + 1)
            latent.append((la, lb))
        out.append(latent)
    return out


def strikes(spec: RelaySpec, pixels: int) -> list[list[int]]:
    """Per local prompt, the pixel frames its envelope is struck on: the start of each of its spans."""
    count = len(spec.spans)
    if spec.intervals is None:
        return [[int(round(pixels * p / count))] for p in range(count)]
    return [sorted({max(0, int(a)) for a, _ in spans if int(a) < pixels}) for spans in spec.intervals]


def levels(spec: RelaySpec, total_latent: int, fps: float = CLIP_FPS) -> torch.Tensor:
    """``[total_latent, prompts]`` envelope levels, each latent frame the mean of the pixel frames it covers."""
    starts = latent_bounds(total_latent)
    pixels = starts[-1]
    out = torch.zeros((total_latent, len(spec.spans)), dtype=torch.float32)
    for p, struck in enumerate(strikes(spec, pixels)):
        level = np.asarray(beat_keys.envelope(struck, [1.0] * len(struck), pixels, fps, float(spec.attack),
                                              float(spec.hold), float(spec.release), spec.curve, rounded=False))
        for k in range(total_latent):
            out[k, p] = float(level[starts[k]:starts[k + 1]].mean()) if starts[k + 1] > starts[k] else 0.0
    return out


def envelope_costs(positions: torch.Tensor, table: torch.Tensor, spec: RelaySpec) -> torch.Tensor:
    """``[rows, prompts]`` penalties ``-strength * ln(level)`` at latent ``positions``, read between table rows.

    Args:
        positions: Latent frame position of each row, float.
        table: From :func:`levels`.
        spec: The schedule.

    Returns:
        Penalties in logits, :data:`HIDDEN` where a prompt is silent; none at all at strength ``0``.
    """
    if float(spec.strength) <= 0.0:
        return torch.zeros((positions.shape[0], table.shape[1]), dtype=torch.float32)
    pos = positions.double().clamp(0, max(0, table.shape[0] - 1))
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=table.shape[0] - 1)
    share = (pos - lo.double()).float()[:, None]
    level = table[lo] * (1.0 - share) + table[hi] * share
    cost = -float(spec.strength) * torch.log(level.clamp(min=SILENT))
    return torch.where(level < SILENT, torch.full_like(cost, HIDDEN), cost)


def costs(positions: torch.Tensor, intervals: list[list[tuple[int, int]]], spec: RelaySpec) -> torch.Tensor:
    """``[rows, prompts]`` penalties of rows at latent ``positions``: the least over each prompt's spans.

    Args:
        positions: Latent frame position of each row, float.
        intervals: From :func:`_latent_intervals`.
        spec: The schedule.

    Returns:
        Penalties in logits, :data:`HIDDEN` where a prompt has no span in this clip.
    """
    out = torch.full((positions.shape[0], len(intervals)), HIDDEN, dtype=torch.float32)
    pos = positions.float()
    for p, spans in enumerate(intervals):
        for start, end in spans:
            if spec.mode == "hard":
                cost = torch.where((pos >= start) & (pos < end), 0.0, HIDDEN)
            else:
                mid = (start + end) // 2
                window = (end - start) // 2 - int(spec.inner_window_offset)
                cost = torch.relu((pos - mid).abs() - window).square() / (2.0 * float(spec.sigma) ** 2)
            out[:, p] = torch.minimum(out[:, p], cost)
    return out if spec.mode == "hard" else out * float(spec.strength)


def _mask_rows(mask, latent_index: torch.Tensor, total_latent: int, grid_h: int, grid_w: int) -> torch.Tensor:
    """Per video row, how far it lies inside the mask, ``0`` to ``1``.

    Args:
        mask: ``[F, H, W]`` or ``[H, W]`` over the frame.
        latent_index: Each video row's latent frame in the whole clip.
        total_latent: Latent frames in the whole clip.
        grid_h: Token rows of one latent frame.
        grid_w: Token columns of one latent frame.

    Returns:
        One value per video row.
    """
    m = mask.to(torch.float32)
    if m.dim() == 2:
        m = m[None]
    m = F.interpolate(m[:, None], size=(grid_h, grid_w), mode="area")[:, 0].reshape(m.shape[0], -1)
    frames = (latent_index.float() / max(1, total_latent - 1) * (m.shape[0] - 1)).round().long()
    tokens = torch.arange(latent_index.shape[0]) % (grid_h * grid_w)
    return m[frames.clamp(0, m.shape[0] - 1), tokens]


def _lse(q, k, v, scale):
    """Attention and per-row log-sum-exp from an exact kernel."""
    from .h3_ramp import _math_lse_attention, cudnn_lse_attention, lse_attention

    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
        try:
            return cudnn_lse_attention(q, k, v, scale)
        except (RuntimeError, NotImplementedError, TypeError):
            pass
    try:
        return lse_attention(q, k, v, scale)
    except (RuntimeError, NotImplementedError, TypeError):
        return _math_lse_attention(q, k, v, scale)


def _outside_allocation_graph():
    """ComfyUI's pause of its allocation graph, or a no-op where it has none."""
    import contextlib

    try:
        import comfy.model_prefetch
        return comfy.model_prefetch.pause_malloc_graph()
    except (ImportError, AttributeError):
        return contextlib.nullcontext()


def _head_chunk(heads: int, per_head: int) -> int:
    return max(1, min(heads, CHUNK_BYTES // max(1, per_head)))


@dataclass
class _Plan:
    """Rows and penalties of one call."""

    timed: torch.Tensor
    timed_costs: torch.Tensor
    local_rows: list[torch.Tensor]
    free_keys: torch.Tensor
    text_queries: list[torch.Tensor]
    key_bias: list[torch.Tensor]
    other: torch.Tensor


class PromptRelayAttention:
    """The attention override applying one Prompt Relay schedule on the positive branch.

    Attributes:
        spec: The schedule.
        previous: The override already on the model, or None.
    """

    def __init__(self, spec: RelaySpec, previous=None):
        self.spec = spec
        self.previous = previous
        self._reported = set()

    def _report(self, key, message, *fmt):
        if key not in self._reported:
            self._reported.add(key)
            logger.warning(message, *fmt)

    def wrapper(self, executor, x, timestep, context, transformer_options, *args, **kwargs):
        """A diffusion model wrapper keeping this override in front for one call and checking the prompt."""
        found = own_attention(transformer_options)
        if found:
            raise ValueError(
                f"MiniMax H3 Prompt Relay cannot run beside {' and '.join(found)}: that node computes the attention of "
                f"the blocks it covers itself, so the relay would never act there. Take it off the model, or the relay"
            )
        payload = kwargs.get("minimax_payload") or {}
        state = {"tags": payload.get("text_token_tags") if hasattr(payload, "get") else None, "plans": {}}
        saved = transformer_options.get(OVERRIDE_KEY)
        if saved is not self:
            if saved is not None and getattr(saved, "previous", None) is not self:
                state["previous"] = saved
            transformer_options[OVERRIDE_KEY] = self
        transformer_options[CONTEXT_KEY] = state
        try:
            return executor(x, timestep, context, transformer_options, *args, **kwargs)
        finally:
            if saved is None:
                transformer_options.pop(OVERRIDE_KEY, None)
            else:
                transformer_options[OVERRIDE_KEY] = saved
            held = transformer_options.pop(CONTEXT_KEY, None)
            if held is not None:
                # The call's tables are freed outside core's allocation recording, as they were made.
                with _outside_allocation_graph():
                    held.clear()
                    del held

    def _plan(self, options: dict, seq: int, device) -> _Plan | None:
        layout = options.get("minimax_h3_layout")
        state = options.get(CONTEXT_KEY)
        if layout is None or state is None or layout.seq_len != seq:
            if layout is None and state is not None:
                self._report(("layout",), "MiniMax H3 Prompt Relay: this ComfyUI does not share H3's sequence layout "
                                          "with attention patches, so the relay cannot act. Update ComfyUI.")
            return None
        window = options.get("context_window")
        index = list(getattr(window, "index_list", None) or ())
        key = (layout.signature, layout.seq_len, tuple(index[:1] + index[-1:]) if index else None, str(device))
        if key in state["plans"]:
            return state["plans"][key]
        text_len, latent_t, lat_h, lat_w, audio_t = layout.signature
        spec = self.spec
        if text_len < spec.token_count:
            raise ValueError(
                f"MiniMax H3 Prompt Relay: the positive prompt has {text_len} tokens and the relay's joined prompt "
                f"{spec.token_count}, so it was not encoded from the relay's prompt. Wire Prompt Relay's prompt "
                f"output into the prompt of the node that encodes the positive conditioning"
            )
        tags = state.get("tags")
        if tags is not None:
            flat = tags.reshape(-1)[:text_len].tolist()
            trailing = 0
            for value in reversed(flat):
                if value == 0:
                    break
                trailing += 1
            if trailing < spec.token_count:
                raise ValueError(
                    "MiniMax H3 Prompt Relay: the positive prompt does not end with the relay's joined prompt. "
                    "Wire Prompt Relay's prompt output into the encoder's prompt, with nothing after it"
                )
        segments = layout.segments
        video = next(((a, b) for a, b, k in segments if k == "video"), None)
        audio = next(((a, b) for a, b, k in segments if k == "audio"), None)
        if video is None:
            return None
        total = latent_t
        if index:
            total_frames = int(getattr(window, "total_frames", 0) or 0)
            anchor = getattr(window, "causal_anchor_index", None)
            if anchor is not None and len(index) + 1 == latent_t:
                index = [int(anchor)] + index
            if total_frames and len(index) == latent_t:
                total = total_frames
            else:
                self._report(("window", len(index), latent_t),
                             "MiniMax H3 Prompt Relay: a context window holds %d latent frames but the call has %d, "
                             "so the schedule is laid over each window rather than the whole clip.",
                             len(index), latent_t)
                index = []
        positions = layout.position_ids[:, 0]
        vt = positions[video[0]:video[1]]
        unique, rel = torch.unique_consecutive(vt, return_inverse=True)
        frame_index = torch.tensor(index, dtype=torch.float64)[rel] if index else rel.double()
        intervals = _latent_intervals(spec, total)
        grid_h, grid_w = (lat_h + 1) // 2, (lat_w + 1) // 2
        timed_rows = [torch.arange(video[0], video[1])]
        timed_pos = [frame_index]
        if spec.sound and audio is not None:
            at = positions[audio[0]:audio[1]]
            rel_audio = torch.from_numpy(np.interp(at.numpy(), unique.numpy(), np.arange(len(unique), dtype=np.float64)))
            if index:
                idx = torch.tensor(index, dtype=torch.float64)
                lo = rel_audio.floor().long().clamp(0, len(idx) - 1)
                hi = (lo + 1).clamp(max=len(idx) - 1)
                rel_audio = idx[lo] + (idx[hi] - idx[lo]) * (rel_audio - lo.double())
            timed_rows.append(torch.arange(audio[0], audio[1]))
            timed_pos.append(rel_audio)
        timed = torch.cat(timed_rows)
        position = torch.cat(timed_pos)
        if spec.mode == "envelope":
            timed_costs = envelope_costs(position, levels(spec, total), spec)
        else:
            timed_costs = costs(position, intervals, spec)
        if spec.mask is not None:
            n_video = video[1] - video[0]
            inside = _mask_rows(spec.mask, frame_index, total, grid_h, grid_w)
            if inside.numel() != n_video:
                self._report(("mask",), "MiniMax H3 Prompt Relay: the mask could not be laid over this call's "
                                        "frames, so the relay acts on the whole frame.")
            else:
                out_cost = MASKED_OUT if spec.outside == OUTSIDE[0] else 0.0
                head = timed_costs[:n_video]
                timed_costs[:n_video] = inside[:, None] * head.clamp(max=HIDDEN) + (1.0 - inside[:, None]) * out_cost
        prompt_first = text_len - spec.token_count
        local_rows = [torch.arange(prompt_first + a, prompt_first + b) for a, b in spec.spans]
        local_mask = torch.zeros(seq, dtype=torch.bool)
        for rows in local_rows:
            local_mask[rows] = True
        timed_mask = torch.zeros(seq, dtype=torch.bool)
        timed_mask[timed] = True
        free_keys = (~local_mask).nonzero().flatten()
        key_bias = []
        for p in range(len(local_rows)):
            bias = torch.zeros(seq, dtype=torch.float32)
            bias[timed] = -timed_costs[:, p].clamp(max=1e4)
            key_bias.append(bias)
        other = (~local_mask & ~timed_mask).nonzero().flatten()
        plan = _Plan(
            timed=timed.to(device),
            timed_costs=timed_costs.to(device),
            local_rows=[rows.to(device) for rows in local_rows],
            free_keys=free_keys.to(device),
            text_queries=[rows.to(device) for rows in local_rows],
            key_bias=[bias.to(device) for bias in key_bias],
            other=other.to(device),
        )
        state["plans"][key] = plan
        return plan

    def _relay(self, q, k, v, plan: _Plan, scale, native):
        """The relayed attention for one positive batch entry, ``[1, H, S, D]``."""
        import comfy.ldm.modules.attention as comfy_attention

        b, heads, seq, dim = q.shape
        work = torch.float32
        out = torch.empty_like(q)
        per_head = b * max(seq, k.shape[2]) * dim * (v.element_size() * (len(plan.local_rows) + 4) + 8)
        chunk = _head_chunk(heads, per_head)
        for h0 in range(0, heads, chunk):
            h1 = min(heads, h0 + chunk)
            qh, kh, vh = q[:, h0:h1], k[:, h0:h1], v[:, h0:h1]
            qt = qh.index_select(2, plan.timed)
            acc, lse = _lse(qt, kh.index_select(2, plan.free_keys), vh.index_select(2, plan.free_keys), scale)
            acc, lse = acc.to(work), lse.to(work)
            for p, rows in enumerate(plan.local_rows):
                part, part_lse = _lse(qt, kh.index_select(2, rows), vh.index_select(2, rows), scale)
                part_lse = part_lse.to(work) - plan.timed_costs[:, p].clamp(max=HIDDEN)[None, None, :]
                total = torch.logaddexp(lse, part_lse)
                acc = acc * (lse - total).exp()[..., None] + part.to(work) * (part_lse - total).exp()[..., None]
                lse = total
            out[:, h0:h1].index_copy_(2, plan.timed, acc.to(q.dtype))
            for rows, bias in zip(plan.text_queries, plan.key_bias):
                mask = bias.to(q.dtype)[None, None, None, :].expand(b, h1 - h0, rows.numel(), -1).contiguous()
                part = comfy_attention.attention_pytorch(qh.index_select(2, rows), kh, vh, h1 - h0, mask=mask,
                                                         skip_reshape=True, skip_output_reshape=True)
                out[:, h0:h1].index_copy_(2, rows, part.to(q.dtype))
            if plan.other.numel():
                part = native(qh.index_select(2, plan.other), kh, vh, scale)
                out[:, h0:h1].index_copy_(2, plan.other, part.to(q.dtype))
        return out

    def _active(self, q, k, kwargs) -> _Plan | None:
        """Rows and penalties of a call the relay acts on, or None to pass it on unchanged."""
        options = kwargs.get("transformer_options") or {}
        if q.dim() != 4 or not kwargs.get("skip_reshape") or kwargs.get("mask") is not None or q.shape[2] != k.shape[2]:
            return None
        branches = list(options.get("cond_or_uncond") or [0] * q.shape[0])
        if 0 not in branches:
            return None
        # The call's tables are built outside core's allocation recording, so its replay stays the same.
        with _outside_allocation_graph():
            return self._plan(options, q.shape[2], q.device)

    def _run(self, func, q, k, v, plan: _Plan, kwargs):
        """The relayed call: positive entries relayed, any negative entry left as it was."""
        options = kwargs.get("transformer_options") or {}
        branches = list(options.get("cond_or_uncond") or [0] * q.shape[0])
        scale = kwargs.get("scale") or q.shape[-1] ** -0.5

        def native(qc, kc, vc, sc):
            return func(qc, kc, vc, qc.shape[1], skip_reshape=True, skip_output_reshape=True, scale=sc)

        per = max(1, q.shape[0] // max(1, len(branches)))
        outs = []
        for n, branch in enumerate(branches):
            sl = slice(n * per, (n + 1) * per)
            outs.append(self._relay(q[sl], k[sl], v[sl], plan, scale, native) if branch == 0
                        else native(q[sl], k[sl], v[sl], scale))
        out = torch.cat(outs, dim=0)
        if kwargs.get("skip_output_reshape"):
            return out
        return out.transpose(1, 2).reshape(out.shape[0], out.shape[2], -1)

    def _previous(self, kwargs):
        context = (kwargs.get("transformer_options") or {}).get(CONTEXT_KEY)
        if context is not None and "previous" in context:
            return context["previous"]
        return self.previous

    def __call__(self, func, *args, **kwargs):
        """Answers a call holding q, k and v as tensors."""
        plan = self._active(args[0], args[1], kwargs)
        if plan is not None:
            return self._run(func, args[0], args[1], args[2], plan, kwargs)
        previous = self._previous(kwargs)
        if previous is not None:
            return previous(func, *args, **kwargs)
        return func(*args, **kwargs)

    def container_function(self, *args, **kwargs):
        """Answers a call holding q, k and v in attention containers."""
        import comfy.ldm.modules.attention as comfy_attention

        plan = self._active(args[0].peek(), args[1].peek(), kwargs)
        if plan is None:
            previous = self._previous(kwargs)
            if previous is not None and hasattr(previous, "container_function"):
                return previous.container_function(*args, **kwargs)
            if previous is not None:
                tensors = tuple(c.take() for c in args[:3]) + tuple(args[3:])
                return previous(comfy_attention.optimized_attention, *tensors, **kwargs)
            return comfy_attention.optimized_attention(*args, **kwargs)
        q, k, v = (c.take() for c in args[:3])
        return self._run(comfy_attention.optimized_attention, q, k, v, plan, kwargs)


#: Block patches computing their own attention, by module, with their node names.
OWN_ATTENTION = {"h3_sparse_attention": "H3 Sparse Attention", "h3_stripe_attention": "H3 Stripe Attention",
                 "h3_scene_attention": "H3 Scene Attention"}


def own_attention(transformer_options) -> list[str]:
    """Names of the nodes on a model whose block patches compute attention themselves."""
    found = set()
    for patch in ((transformer_options or {}).get("patches_replace") or {}).get("dit", {}).values():
        seen = 0
        while patch is not None and seen < 64:
            name = OWN_ATTENTION.get(type(patch).__module__.rsplit(".", 1)[-1])
            if name:
                found.add(name)
            patch = getattr(patch, "previous", None)
            seen += 1
    return sorted(found)


def apply(model, spec: RelaySpec):
    """A copy of a MiniMax H3 model running Prompt Relay on its positive branch.

    Args:
        model: The ``ModelPatcher``.
        spec: The schedule.

    Returns:
        The patched clone.

    Raises:
        ValueError: The model is not MiniMax H3, or carries an attention node the relay cannot share calls with.
    """
    import comfy.patcher_extension

    try:
        from comfy.ldm.minimax.model import MiniMaxH3Model
    except ImportError as error:
        raise ValueError("MiniMax H3 Prompt Relay needs a ComfyUI with MiniMax H3 support; update ComfyUI.") from error
    if not isinstance(model.get_model_object("diffusion_model"), MiniMaxH3Model):
        raise ValueError("MiniMax H3 Prompt Relay takes a MiniMax H3 model. Connect the loader of the H3 "
                         "transformer, after any LoRA.")
    from .h3_ramp import conflicts

    options = dict(model.model_options.get("transformer_options", {}))
    found = conflicts(options) + own_attention(options)
    override = options.get(OVERRIDE_KEY)
    if override is not None and type(override).__name__ == "RampAttention":
        found.append("H3 Apply RAMP")
    if isinstance(override, PromptRelayAttention):
        found.append("another MiniMax H3 Prompt Relay")
    if found:
        raise ValueError(
            f"MiniMax H3 Prompt Relay cannot share a model with {' and '.join(sorted(set(found)))}: each computes "
            f"the attention of the same calls, so one would undo the other. Take one of them off the model."
        )
    patched = model.clone()
    options = dict(patched.model_options.get("transformer_options", {}))
    attention = PromptRelayAttention(spec, options.get(OVERRIDE_KEY))
    options[OVERRIDE_KEY] = attention
    patched.model_options["transformer_options"] = options
    patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, CONTEXT_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, CONTEXT_KEY, attention.wrapper)
    return patched
