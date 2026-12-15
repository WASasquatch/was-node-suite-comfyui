"""Reference token pruning and caching for MiniMax H3.

A token is one 2x2 latent patch. Repeated tokens leave the sequence; cached reference rows
leave it once a full step keeps their keys and values. Latents: ``[1, C, T, H, W]``.
"""

from __future__ import annotations

import copy
from typing import NamedTuple

import torch

from .. import log

__all__ = ["ANCHOR", "CACHED_KINDS", "CHANGED", "CLASS_NAMES", "COPIED", "FLAT", "KEY", "KINDS", "MOVED",
           "NEW", "Settings", "apply", "cache_bytes", "classify", "counts", "pixel_frame", "pixel_tokens",
           "preview_decoder",
           "reference_latents", "sheet", "sheet_frames"]

logger = log.get_logger("sampling.h3_reference_prune")

#: Key the settings ride under in ``transformer_options``, and the wrapper's key.
KEY = "was_h3_reference_prune"

#: Token classes, as stored in a class map.
COPIED, FLAT, MOVED, CHANGED, NEW = 0, 1, 2, 3, 4

#: Class names, indexed by class.
CLASS_NAMES = ("copied", "flat", "moved", "changed", "new")

#: Which references are pruned, in the order the widget offers them.
KINDS = ["videos and pictures", "videos", "pictures"]

#: Flat tokens kept on a grid of this spacing when none is given.
ANCHOR = 4

#: Tokens a moved patch is searched for around its position, in each direction.
SEARCH = 2

#: A token past the motion threshold by up to this factor is changed; beyond it, new.
CHANGED_SPAN = 2.0

#: Prepared layouts kept per patched model.
KEPT = 4

#: Overlay colours of every class, as RGB in 0 to 1.
COLOURS = {MOVED: (0.89, 0.36, 0.25), CHANGED: (0.27, 0.62, 0.86), NEW: (0.68, 0.36, 0.80),
           COPIED: (0.05, 0.05, 0.05), FLAT: (0.10, 0.16, 0.24)}

#: Overlay strength of kept and dropped tokens on a sheet.
KEPT_ALPHA, DROPPED_ALPHA = 0.32, 0.78

#: Least pixels one token covers on a sheet, and the least width of a sheet's frame.
CELL, SHEET_WIDTH = 14, 640

#: Pixels on each side a token's decoded patch is pooled to for the flat test.
POOL = 4

#: Least pixel contrast, in 0 to 1, a reference's flat test is scaled by.
LEAST_CONTRAST = 0.02

#: Points through a video a sheet shows, as a share of its length.
SHEET_POINTS = ((0.0, "first"), (0.25, "25%"), (0.75, "75%"))

#: Packed segment kinds whose rows the cache holds.
CACHED_KINDS = ("ref_img", "ref_audio")

#: Transformer options key the cache's state rides under for one model call.
CACHE_STATE = "was_h3_reference_cache"

#: Transformer options key ComfyUI reads an attention override from.
OVERRIDE_KEY = "optimized_attention_override"

#: System memory left free once the cached rows of a sampling run are held, in bytes.
MEMORY_RESERVE = 8 * 1024 ** 3

#: Nodes whose patches change what a cached step attends to, by the module the patch comes from.
CONFLICTS = {
    "h3_sparse_attention": "H3 Sparse Attention",
    "h3_stripe_attention": "H3 Stripe Attention",
    "h3_scene_attention": "H3 Scene Attention",
    "h3_window_chain": "MiniMax H3 Context Window Prompts",
    "spectrum": "Spectrum Forecast",
    "h3_control": "H3 Control",
    "h3_world": "H3 World",
}


class Settings(NamedTuple):
    """How reference tokens are pruned and cached.

    Attributes:
        motion: Distance under which a token repeats the last kept token at its position and
            slot of the VAE's frame group, as a share of the clip's token size. 0 keeps every
            token.
        flat: Distance under which a token's decoded pixels repeat all its neighbours', as a
            share of the reference's pixel contrast. 0 keeps every token.
        anchor: Spacing of the grid on which flat tokens are kept.
        kinds: One of :data:`KINDS`.
        cache: Whether reference rows are computed on a full step and reused on the steps after.
        refresh: Steps between full steps; 0 runs only the first step in full.
    """

    motion: float
    flat: float
    anchor: int = ANCHOR
    kinds: str = KINDS[0]
    cache: bool = False
    refresh: int = 0

    @property
    def prunes(self) -> bool:
        return self.motion > 0.0 or self.flat > 0.0

    @property
    def active(self) -> bool:
        return self.prunes or self.cache

    def covers(self, video: bool) -> bool:
        if self.kinds == KINDS[0]:
            return True
        return self.kinds == (KINDS[1] if video else KINDS[2])


def _rows(latent: torch.Tensor) -> torch.Tensor:
    """A latent's tokens as ``[T, h, w, D]`` float32."""
    from comfy.ldm.minimax.model import patchify_video

    _, _, frames, high, wide = latent.shape
    rows = patchify_video(latent[:1].to(torch.float32), (1, 2, 2))
    return rows.reshape(frames, high // 2, wide // 2, rows.shape[-1])


def _distance(a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (a - b).pow(2).mean(-1).sqrt() / scale


def _flat(frame: torch.Tensor, scale: torch.Tensor, limit: float) -> torch.Tensor:
    """Which tokens of one frame repeat every neighbour, as ``[h, w]`` bool."""
    high, wide = frame.shape[:2]
    worst = torch.zeros(high, wide, device=frame.device)
    if high > 1:
        down = _distance(frame[1:], frame[:-1], scale)
        worst[1:] = torch.maximum(worst[1:], down)
        worst[:-1] = torch.maximum(worst[:-1], down)
    if wide > 1:
        across = _distance(frame[:, 1:], frame[:, :-1], scale)
        worst[:, 1:] = torch.maximum(worst[:, 1:], across)
        worst[:, :-1] = torch.maximum(worst[:, :-1], across)
    return worst < limit


def _moved(frame: torch.Tensor, before: torch.Tensor, scale: torch.Tensor, limit: float) -> torch.Tensor:
    """Which tokens match a token nearby in the frame before, as ``[h, w]`` bool."""
    high, wide = frame.shape[:2]
    found = torch.zeros(high, wide, dtype=torch.bool, device=frame.device)
    for dy in range(-SEARCH, SEARCH + 1):
        for dx in range(-SEARCH, SEARCH + 1):
            if (dy == 0 and dx == 0) or abs(dy) >= high or abs(dx) >= wide:
                continue
            ys = slice(max(dy, 0), high + min(dy, 0))
            xs = slice(max(dx, 0), wide + min(dx, 0))
            yb = slice(max(-dy, 0), high + min(-dy, 0))
            xb = slice(max(-dx, 0), wide + min(-dx, 0))
            found[ys, xs] |= _distance(frame[ys, xs], before[yb, xb], scale) < limit
    return found


def _spans() -> tuple[int, ...]:
    """Pixel frames each latent frame of one video VAE group holds, by slot."""
    from comfy.ldm.minimax import model

    return tuple(getattr(model, "FRAME_PER_TOKEN", None) or (1,))


def _period() -> int:
    """Latent frames in one group of the video VAE, whose slots each hold a different span."""
    return len(_spans())


def classify(latent: torch.Tensor, settings: Settings, looks=None) -> tuple[torch.Tensor, torch.Tensor]:
    """Class every token of a reference latent and mark the ones kept.

    Args:
        latent: ``[1, C, T, H, W]``, a picture where ``T`` is 1.
        settings: The thresholds.
        looks: ``(tokens, contrast)`` from :func:`pixel_tokens`, judging flat areas on decoded
            pixels; None judges them on the latent.

    Returns:
        ``(classes, keep)``: ``[T, h, w]`` uint8 of :data:`CLASS_NAMES` indexes, and
        ``[T, h, w]`` bool. The first frame's corner token is always kept.
    """
    rows = _rows(latent)
    frames, high, wide, _ = rows.shape
    scale = rows.pow(2).mean().sqrt().clamp_min(1e-6)
    if looks is not None:
        looks = (looks[0].to(rows.device), torch.as_tensor(looks[1], device=rows.device))
    classes = torch.full((frames, high, wide), NEW, dtype=torch.uint8, device=rows.device)
    anchor = torch.zeros(high, wide, dtype=torch.bool, device=rows.device)
    anchor[::max(1, settings.anchor), ::max(1, settings.anchor)] = True
    period = _period()
    held: dict[int, torch.Tensor] = {}
    for index in range(frames):
        frame = rows[index]
        slot = index % period
        if slot not in held or settings.motion <= 0.0:
            held[slot] = frame
        else:
            apart = _distance(frame, held[slot], scale)
            copied = apart < settings.motion
            moved = ~copied & _moved(frame, rows[index - period], scale, settings.motion)
            changed = ~copied & ~moved & (apart < settings.motion * CHANGED_SPAN)
            classes[index][changed] = CHANGED
            classes[index][moved] = MOVED
            classes[index][copied] = COPIED
            held[slot] = torch.where(copied.unsqueeze(-1), held[slot], frame)
        if settings.flat > 0.0:
            view, spread = (frame, scale) if looks is None else (looks[0][index], looks[1])
            flat = _flat(view, spread, settings.flat) & ~anchor & (classes[index] != COPIED)
            classes[index][flat] = FLAT
    keep = classes >= MOVED
    keep[0, 0, 0] = True
    return classes, keep


def reference_latents(conditioning) -> list[tuple[bool, torch.Tensor]]:
    """The picture and video latents of a conditioning's first entry.

    Returns:
        ``(is_video, latent)`` per reference, in the order the model packs them.
    """
    found = []
    for entry in conditioning or ():
        for block in entry[1].get("minimax_refs") or ():
            latent = block.get("latent")
            if torch.is_tensor(latent) and latent.ndim == 5:
                found.append((block.get("kind") != "image", latent))
        break
    return found


def counts(classes: torch.Tensor) -> dict[str, int]:
    """Tokens of each class in a class map, by class name."""
    return {name: int((classes == index).sum()) for index, name in enumerate(CLASS_NAMES)}


def _strip(latent: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """The kept tokens of a latent as a ``[1, C, 1, 2, 2K]`` latent, in packed order."""
    from comfy.ldm.minimax.model import patchify_video, unpatchify_video

    rows = patchify_video(latent[:1].to(torch.float32), (1, 2, 2))[keep.reshape(-1).to(latent.device)]
    strip = unpatchify_video(rows, 1, 1, rows.shape[0], latent.shape[1], (1, 2, 2))
    return strip.to(latent.dtype)


def _shape_of(x) -> tuple[int, int, int, int]:
    """Latent frames, padded height, padded width and audio frames of a model call's input."""
    if torch.is_tensor(x):
        video, audio = x, 0
    else:
        video, audio = x[0], int(x[1].shape[-1])
    return int(video.shape[2]), (video.shape[3] + 1) // 2 * 2, (video.shape[4] + 1) // 2 * 2, audio


class _Holder:
    """One patched model's settings, its prepared layouts and its sampling run's caches."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.prepared: list = []
        self.said: set = set()
        self.runs: dict = {}
        self.looked = False
        self.decoder = None

    def preview(self):
        """The preview decoder the flat test reads pixels with, or None, warning once when it is absent."""
        if not self.looked:
            self.looked = True
            self.decoder = preview_decoder()
            if self.decoder is None:
                logger.warning(
                    "H3 Reference Token Prune: taeh3.safetensors is not in models/vae_approx, so flat "
                    "areas are judged on the latent, where grain or a faint gradient keeps a plain "
                    "background from counting as flat. Put taeh3.safetensors in models/vae_approx.")
        return self.decoder

    def say(self, key, level: str, text: str, *values) -> None:
        """Logs a line once per key."""
        if key not in self.said:
            self.said.add(key)
            getattr(logger, level)(text, *values)

    def find(self, signature, latents):
        for entry in self.prepared:
            if entry[0] == signature and len(entry[1]) == len(latents) and all(
                    a is b for a, b in zip(entry[1], latents)):
                return entry[2]
        return None

    def keep(self, signature, latents, value) -> None:
        self.prepared.append((signature, list(latents), value))
        del self.prepared[:-KEPT]


def _layout(payload: dict, signature: tuple):
    """The packed layout a payload samples with at ``signature``."""
    from comfy.ldm.minimax.model import PackedLayout

    layout = payload.get("layout")
    if layout is None or layout.signature != signature:
        layout = PackedLayout(*signature, keyframes=payload.get("keyframes"), refs=payload.get("refs"))
    return layout


def _drop(layout, kept: torch.Tensor, empty=()):
    """A copy of a packed layout holding only the ``kept`` rows.

    Args:
        layout: The layout.
        kept: ``[seq_len]`` bool.
        empty: Segment kinds left out once no row of them is kept.
    """
    moved_to = kept.cumsum(0) - 1
    out = copy.copy(layout)
    out.seq_len = int(kept.sum())
    out.position_ids = layout.position_ids[kept]
    rows = kept[layout.img_pos]
    out.img_pos = moved_to[layout.img_pos[rows]]
    out.img_update = layout.img_update[rows]
    rows = kept[layout.audio_pos]
    out.audio_pos = moved_to[layout.audio_pos[rows]]
    out.audio_update = layout.audio_update[rows]
    segments, at = [], 0
    for a, b, kind in layout.segments:
        size = int(kept[a:b].sum())
        if size or kind not in empty:
            segments.append((at, at + size, kind))
        at += size
    out.segments = segments
    return out


def _prune(payload: dict, signature: tuple, settings: Settings, decoder=None):
    """A payload's pruned layout and condition latents, or None where nothing is dropped.

    Args:
        payload: The call's MiniMax H3 payload.
        signature: The call's layout signature.
        settings: The thresholds.
        decoder: From :func:`preview_decoder`, for the flat test; None judges it on the latent.
    """
    layout = _layout(payload, signature)
    latents = list(payload.get("cond_video_latents") or ())
    blocks = [block for block in payload.get("refs") or () if "latent" in block]
    spans = [(a, b) for a, b, kind in layout.segments if kind == "ref_img"]
    first = len(latents) - len(blocks)
    if first < 0 or len(spans) != len(blocks):
        return None
    kept = torch.ones(layout.seq_len, dtype=torch.bool)
    dropped = 0
    for index, (block, (a, b)) in enumerate(zip(blocks, spans)):
        latent = latents[first + index]
        if not settings.covers(block.get("kind") != "image"):
            continue
        looks = None
        if decoder is not None and settings.flat > 0.0:
            looks = pixel_tokens(latent, decoder, latent.device)[:2]
        keep = classify(latent, settings, looks)[1].reshape(-1).cpu()
        if keep.numel() != b - a or bool(keep.all()):
            continue
        kept[a:b] = keep
        latents[first + index] = _strip(latent, keep)
        dropped += int((~keep).sum())
    if not dropped:
        return None
    return _drop(layout, kept), latents, dropped, layout.seq_len


def cache_bytes(model, tokens: int, itemsize: int = 2) -> int:
    """System memory the keys and values of ``tokens`` cached rows take across a model's blocks.

    Args:
        model: A MiniMax H3 diffusion model.
        tokens: Cached rows.
        itemsize: Bytes per value at the compute precision.
    """
    blocks = list(model.blocks)
    attn = blocks[0].attn
    return 2 * len(blocks) * int(tokens) * int(attn.heads) * int(attn.head_dim) * int(itemsize)


class _Run:
    """One prompt's cached reference keys and values over one sampling run.

    Attributes:
        sigmas: The run's ``sample_sigmas``.
        rows: Positions of the cached rows in the full sequence, a long tensor.
        full: The full step's layout.
        live: The layout of a cached step.
        video: The condition video latents a cached step packs.
        audio: The condition audio latents a cached step packs.
        heads: Attention heads per block.
        store: Per block, ``[heads, 2, rows, head_dim]`` keys and values in system memory, or None.
        last: The step index of the latest call.
        captured: The step index of the latest full step.
        size: Bytes the store takes once full.
    """

    def __init__(self, sigmas, rows, full, live, video, audio, blocks: int, heads: int, size: int):
        self.sigmas = sigmas
        self.rows = rows
        self.full = full
        self.live = live
        self.video = video
        self.audio = audio
        self.heads = int(heads)
        self.store: list = [None] * blocks
        self.pinned: list = []
        self.last = -1
        self.captured = -1
        self.size = size

    def release(self) -> None:
        """Unpin the store through ComfyUI and drop it."""
        import comfy.model_management

        for entry in self.pinned:
            comfy.model_management.unpin_memory(entry)
        self.pinned = []
        self.store = [None] * len(self.store)

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass

    @property
    def complete(self) -> bool:
        return all(entry is not None for entry in self.store)

    def keep(self, layer: int, first: int, stop: int, k, v) -> None:
        """Copies the cached rows of one call's keys and values, each ``(heads, tokens, head_dim)``, to system memory."""
        entry = self.store[layer]
        if entry is None:
            import comfy.model_management

            entry = torch.empty((self.heads, 2, self.rows.numel(), k.shape[-1]), dtype=k.dtype)
            # Registered in place within ComfyUI's pinned-memory budget, leaving its own pins alone.
            if comfy.model_management.pin_memory(entry, evict_active=False):
                self.pinned.append(entry)
            self.store[layer] = entry
        rows = self.rows.to(k.device)
        entry[first:stop, 0].copy_(k.index_select(1, rows))
        entry[first:stop, 1].copy_(v.index_select(1, rows))

    def stored(self, layer: int, first: int, stop: int, device, dtype):
        """The cached keys and values of heads ``first`` to ``stop``, each ``(heads, rows, head_dim)``."""
        part = self.store[layer][first:stop].to(device, non_blocking=True).to(dtype)
        return part[:, 0], part[:, 1]


class _CallState(NamedTuple):
    """What one model call's attention does with the cached rows.

    Attributes:
        run: The :class:`_Run`.
        full: True on a full step, whose keys and values are kept; False on a cached step.
        tokens: Rows of the sequence the call's blocks attend over.
        kept: ``(layer, first, stop)`` head spans already kept on this full step.
    """

    run: _Run
    full: bool
    tokens: int
    kept: set

    def keep(self, layer: int, first: int, stop: int, k, v) -> None:
        """Keeps one head span's cached rows, once per call."""
        span = (int(layer), int(first), int(stop))
        if span not in self.kept:
            self.kept.add(span)
            self.run.keep(layer, first, stop, k, v)


class _Override:
    """An attention override keeping or appending the cached rows' keys and values for one block call."""

    was_takes_query_chunks = True

    def __init__(self, state: _CallState, layer: int, attn, previous=None):
        self.state = state
        self.layer = int(layer)
        self.attn = attn
        self.previous = previous

    def __call__(self, function, q, k, v, heads, *args, **kwargs):
        options = kwargs.get("transformer_options") or {}
        if torch.is_tensor(k) and k.ndim == 4 and k.shape[2] == self.state.tokens:
            first, stop = 0, int(k.shape[1])
            if stop != int(self.attn.heads):
                from ..model import h3_low_vram

                span = options.get(h3_low_vram.HEAD_RANGE)
                if span is None or span[1] - span[0] != stop:
                    raise RuntimeError(
                        "H3 Reference Token Prune could not tell which attention heads a split call "
                        "holds. Set cache_references to false, or remove the node splitting MiniMax "
                        "H3 attention by head.")
                first, stop = int(span[0]), int(span[1])
            if self.state.full:
                self.state.keep(self.layer, first, stop, k[0], v[0])
            else:
                more_k, more_v = self.state.run.stored(self.layer, first, stop, k.device, k.dtype)
                k = torch.cat([k, more_k.unsqueeze(0)], dim=2)
                v = torch.cat([v, more_v.unsqueeze(0)], dim=2)
        from comfy.ldm.minimax import model as minimax

        kwargs.pop("_inside_attn_wrapper", None)
        passed = dict(options)
        if self.previous is None:
            passed.pop(OVERRIDE_KEY, None)
        else:
            passed[OVERRIDE_KEY] = self.previous
        kwargs["transformer_options"] = passed
        return minimax.optimized_attention(q, k, v, heads, *args,
                                           preferred_attention=getattr(self.attn, "comfy_attention", None),
                                           **kwargs)


class _CacheBlock:
    """A block replacement routing one H3 block's attention through :class:`_Override` on cached runs."""

    def __init__(self, layer: int, attn, previous=None):
        self.layer = int(layer)
        self.attn = attn
        self.previous = previous

    def __call__(self, args, extra_args):
        options = args.get("transformer_options")
        state = options.get(CACHE_STATE) if isinstance(options, dict) else None
        if state is None:
            return self._next(args, extra_args)
        had = OVERRIDE_KEY in options
        before = options.get(OVERRIDE_KEY)
        options[OVERRIDE_KEY] = _Override(state, self.layer, self.attn, before)
        try:
            return self._next(args, extra_args)
        finally:
            if had:
                options[OVERRIDE_KEY] = before
            else:
                options.pop(OVERRIDE_KEY, None)

    def _next(self, args, extra_args):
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


def _conflict(options: dict) -> str | None:
    """The node whose patch keeps reference rows from being cached, or None."""
    from . import h3_ramp, h3_skip_blocks, h3_sparse_attention

    allowed = (_CacheBlock, h3_skip_blocks._Skip, h3_ramp._RampBlock)
    for patch in (options.get("patches_replace") or {}).get("dit", {}).values():
        while patch is not None:
            if not isinstance(patch, allowed):
                module = type(patch).__module__.rsplit(".", 1)[-1]
                name = CONFLICTS.get(module, "another node that replaces MiniMax H3 blocks")
                if isinstance(patch, h3_sparse_attention._SparseBlock):
                    name = f"{name} with method {patch.state.method}"
                return name
            patch = getattr(patch, "previous", None)
    override = options.get(OVERRIDE_KEY)
    while override is not None:
        module = (getattr(override, "__module__", None) or type(override).__module__).rsplit(".", 1)[-1]
        if module in CONFLICTS:
            return CONFLICTS[module]
        override = getattr(override, "previous", None)
    return None


def _cached_payload(payload: dict, full):
    """The rows a cached step leaves out of ``full`` and the condition latents it still packs.

    Returns:
        ``(rows, live, video, audio)``, or None where the references do not line up with the layout.
    """
    kept = torch.ones(full.seq_len, dtype=torch.bool)
    for a, b, kind in full.segments:
        if kind in CACHED_KINDS:
            kept[a:b] = False
    if bool(kept.all()):
        return None
    refs = list(payload.get("refs") or ())
    video = list(payload.get("cond_video_latents") or ())
    audio = list(payload.get("cond_audio_latents") or ())
    video_refs = sum(1 for block in refs if "latent" in block)
    audio_refs = [block["audio_latent"] for block in refs if block.get("audio_latent") is not None]
    audio_rows = sum(b - a for a, b, kind in full.segments if kind == "ref_audio")
    if (video_refs > len(video) or len(audio_refs) > len(audio)
            or audio_rows != sum(2 * int(latent.shape[-1]) for latent in audio_refs)):
        return None
    video = video[:len(video) - video_refs]
    audio = audio[:len(audio) - len(audio_refs)]
    live = _drop(full, kept, CACHED_KINDS)
    return (~kept).nonzero().flatten(), live, video, audio


def _cache_step(holder: _Holder, model, payload: dict, signature: tuple, timestep, context, options: dict):
    """The payload and call state of one model call of a cached run, or ``(payload, None)``.

    Args:
        holder: The patched model's holder.
        model: The MiniMax H3 diffusion model.
        payload: The call's payload, pruned where pruning applies.
        signature: The call's layout signature.
        timestep: The call's timestep.
        context: The call's text states.
        options: The call's transformer options.
    """
    import psutil

    sigmas = options.get("sample_sigmas")
    if not torch.is_tensor(sigmas) or sigmas.numel() < 2:
        return payload, None
    conflict = _conflict(options)
    if conflict is not None:
        holder.say(("conflict", conflict), "warning",
                   "H3 Reference Token Prune: %s is on this model, so reference rows are computed on "
                   "every step. Set cache_references to false or take it off the model to silence this.", conflict)
        return payload, None
    window = options.get("context_window")
    span = None if window is None else (window.index_list[0], window.index_list[-1])
    latents = tuple(id(latent) for latent in payload.get("cond_video_latents") or ())
    key = (signature, tuple(options.get("cond_or_uncond") or ()), span, latents)
    for stale in [name for name, run in holder.runs.items() if run.sigmas is not sigmas]:
        holder.runs.pop(stale).release()
    sigma = float(timestep.flatten()[0]) / 1000.0
    index = int((sigmas.float() - sigma).abs().argmin())
    run = holder.runs.get(key)
    if run is not None and index < run.last:
        holder.runs.pop(key).release()
        run = None
    if run is None:
        full = _layout(payload, signature)
        found = _cached_payload(payload, full)
        if found is None:
            return payload, None
        rows, live, video, audio = found
        size = cache_bytes(model, rows.numel(), context.element_size())
        held = sum(other.size for other in holder.runs.values())
        free = psutil.virtual_memory().available
        if held + size > free - MEMORY_RESERVE:
            holder.say(("memory", signature), "warning",
                       "H3 Reference Token Prune: caching %d reference rows needs %.1f GB of system "
                       "memory and %.1f GB is free, with %.0f GB kept in reserve, so they are computed "
                       "on every step. Raise motion_threshold, or shorten or shrink the reference clips.",
                       rows.numel(), size / 1024 ** 3, free / 1024 ** 3, MEMORY_RESERVE / 1024 ** 3)
            return payload, None
        run = _Run(sigmas, rows, full, live, video, audio, len(model.blocks), model.blocks[0].attn.heads, size)
        holder.runs[key] = run
    run.last = index
    refresh = int(holder.settings.refresh)
    full_step = not run.complete or (refresh > 0 and index - run.captured >= refresh)
    if full_step:
        run.captured = index
        return payload, _CallState(run, True, run.full.seq_len, set())
    holder.say(("cached", signature), "info",
               "H3 Reference Token Prune: %d reference rows reused from a full step, %d to %d tokens "
               "in the sequence, %.1f GB held in system memory",
               run.rows.numel(), run.full.seq_len, run.live.seq_len, run.size / 1024 ** 3)
    payload = dict(payload)
    payload["layout"] = run.live
    payload["cond_video_latents"] = run.video
    payload["cond_audio_latents"] = run.audio
    return payload, _CallState(run, False, run.live.seq_len, set())


def _diffusion_wrapper(executor, x, timestep, context, transformer_options=None, *args, **kwargs):
    options = transformer_options if isinstance(transformer_options, dict) else {}
    holder = options.get(KEY)
    payload = kwargs.get("minimax_payload")
    state = None
    if isinstance(holder, _Holder) and isinstance(payload, dict) and payload.get("refs"):
        frames, high, wide, audio = _shape_of(x)
        signature = (int(context.shape[1]), frames, high, wide, audio)
        if holder.settings.prunes:
            latents = list(payload.get("cond_video_latents") or ())
            found = holder.find(signature, latents)
            if found is None:
                decoder = holder.preview() if holder.settings.flat > 0.0 else None
                found = _prune(payload, signature, holder.settings, decoder) or ()
                holder.keep(signature, latents, found)
                if found:
                    holder.say(signature, "info",
                               "H3 Reference Token Prune dropped %d reference tokens: %d to %d in the sequence",
                               found[2], found[3], found[3] - found[2])
            if found:
                payload = dict(payload)
                payload["layout"] = found[0]
                payload["cond_video_latents"] = found[1]
        if holder.settings.cache:
            payload, state = _cache_step(holder, executor.class_obj, payload, signature, timestep, context, options)
        kwargs["minimax_payload"] = payload
    if state is None:
        return executor(x, timestep, context, transformer_options, *args, **kwargs)
    options[CACHE_STATE] = state
    try:
        return executor(x, timestep, context, transformer_options, *args, **kwargs)
    finally:
        options.pop(CACHE_STATE, None)


def _sample_wrapper(holder: _Holder):
    """An outer sampling wrapper releasing the holder's caches when sampling ends."""

    def wrapper(executor, *args, **kwargs):
        try:
            return executor(*args, **kwargs)
        finally:
            for run in holder.runs.values():
                run.release()
            holder.runs.clear()

    return wrapper


def apply(model, settings: Settings):
    """A copy of a MiniMax H3 model that samples without the repeated reference tokens.

    Args:
        model: The ``ModelPatcher`` to patch.
        settings: The thresholds and cache setting. With both thresholds at 0 and the cache off
            the copy samples as the model does.

    Raises:
        ValueError: The model is not MiniMax H3.
    """
    import comfy.patcher_extension
    from comfy.ldm.minimax.model import MiniMaxH3Model

    patched = model.clone()
    diffusion = patched.get_model_object("diffusion_model")
    if not isinstance(diffusion, MiniMaxH3Model):
        raise ValueError(
            "H3 Reference Token Prune takes a MiniMax H3 model. The model connected is another "
            "kind; connect the output of the loader that loads the H3 transformer.")
    if not settings.active:
        return patched
    holder = _Holder(settings)
    patched.model_options.setdefault("transformer_options", {})[KEY] = holder
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KEY, _diffusion_wrapper)
    if settings.cache:
        for layer, block in enumerate(diffusion.blocks):
            options = patched.model_options.get("transformer_options", {})
            previous = options.get("patches_replace", {}).get("dit", {}).get(("double_block", layer))
            patched.set_model_patch_replace(_CacheBlock(layer, block.attn, previous), "dit", "double_block", layer)
        patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, KEY, _sample_wrapper(holder))
    return patched


def _rough(latent: torch.Tensor) -> torch.Tensor:
    """A latent drawn through its RGB factors as ``[T, H, W, 3]`` in 0 to 1."""
    import comfy.latent_formats

    form = comfy.latent_formats.MiniMaxH3Video()
    factors = torch.tensor(form.latent_rgb_factors, dtype=torch.float32)
    picture = torch.einsum("cthw,cr->thwr", latent[0].to(torch.float32).cpu(), factors)
    bias = getattr(form, "latent_rgb_factors_bias", None)
    if bias is not None:
        picture = picture + torch.tensor(bias, dtype=torch.float32)
    low, top = torch.quantile(picture.flatten()[::max(1, picture.numel() // 200000)],
                              torch.tensor([0.01, 0.99]))
    return ((picture - low) / (top - low).clamp_min(1e-6)).clamp(0.0, 1.0)


#: Loaded preview decoders, by file path.
_DECODERS: dict = {}


def preview_decoder():
    """Core's preview decoder for MiniMax H3 latents as a module in system memory, or None when its file is absent."""
    import comfy.latent_formats
    import comfy.utils
    import folder_paths
    from comfy.taesd.taehv import TAEHV

    name = comfy.latent_formats.MiniMaxH3Video.taesd_decoder_name
    found = next((f for f in folder_paths.get_filename_list("vae_approx") if f.startswith(name)), None)
    path = folder_paths.get_full_path("vae_approx", found) if found else None
    if not path:
        return None
    if path not in _DECODERS:
        weights = comfy.utils.load_torch_file(path, safe_load=True)
        decoder = TAEHV(latent_channels=int(weights["decoder.1.weight"].shape[1]), latent_format=None)
        missing = [key for key in decoder.load_state_dict(weights, strict=False).missing_keys
                   if key.startswith("decoder.")]
        if missing:
            raise RuntimeError(
                f"The MiniMax H3 preview decoder {found} lacks {len(missing)} decoder weights, so it "
                "cannot draw the reference map or find flat areas. Download taeh3.safetensors again "
                "into models/vae_approx.")
        decoder.show_progress_bar = False
        _DECODERS.clear()
        _DECODERS[path] = decoder.eval().requires_grad_(False).float()
    return _DECODERS[path]


def _decode(decoder, part: torch.Tensor, device) -> torch.Tensor:
    """A latent decoded by a preview decoder on ``device``, as ``[frames, H, W, 3]`` float32 in system memory."""
    import comfy.model_management

    device = torch.device(device)
    dtype = torch.float16 if comfy.model_management.should_use_fp16(device) else torch.float32
    decoder.to(device=device, dtype=dtype)
    try:
        with torch.no_grad():
            out = decoder.decode(part.to(device=device, dtype=dtype))
    finally:
        decoder.to(device="cpu", dtype=torch.float32)
    out = out.movedim(1, -1)
    return out.reshape(-1, *out.shape[-3:]).to("cpu", torch.float32)


def pixel_frame(index: int) -> int:
    """The video frame a latent frame ends on, counted from 0."""
    spans = _spans()
    group, slot = divmod(index, len(spans))
    return group * sum(spans) + sum(spans[:slot + 1]) - 1


def sheet_frames(frames: int) -> list[tuple[int, str]]:
    """The latent frames a sheet shows for a reference ``frames`` long, with their labels."""
    chosen = {}
    for share, label in SHEET_POINTS:
        chosen.setdefault(round(share * (frames - 1)), label)
    return sorted(chosen.items())


def _decoded(latent: torch.Tensor, indexes, decoder, device=None):
    """Latent frames as ``(index, [H, W, 3])`` pictures in 0 to 1, decoded one frame group at a time."""
    import comfy.model_management

    device = device if device is not None else comfy.model_management.get_torch_device()
    period = _period()
    for group in sorted({i // period for i in indexes}):
        start = group * period
        part = latent[:1, :, start:start + period]
        # The decoder trims the end of what it is given, so the group is padded with its last latent.
        part = torch.cat([part, part[:, :, -1:].expand(-1, -1, period, -1, -1)], dim=2)
        decoded = _decode(decoder, part, device)
        for index in indexes:
            if index // period == group:
                at = min(decoded.shape[0] - 1, pixel_frame(index % period))
                yield index, decoded[at].clamp(0.0, 1.0)


def _pictures(latent: torch.Tensor, indexes: list[int], decoder) -> dict[int, torch.Tensor]:
    """Latent frames as ``[H, W, 3]`` pictures in 0 to 1, decoded by group, else drawn rough."""
    if decoder is None:
        rough = _rough(latent)
        return {i: rough[i] for i in indexes}
    return dict(_decoded(latent, indexes, decoder))


def pixel_tokens(latent: torch.Tensor, decoder, device=None, shown=()):
    """Every token of a reference latent as its decoded patch, pooled to :data:`POOL` pixels a side.

    Args:
        latent: ``[1, C, T, H, W]``.
        decoder: From :func:`preview_decoder`.
        device: Where the decoder runs; None runs it on ComfyUI's device.
        shown: Latent frames whose decoded pictures are returned too.

    Returns:
        ``(tokens, contrast, pictures)``: ``[T, h, w, 3 * POOL * POOL]`` float32, the pooled
        pixels' standard deviation over the whole reference, and ``{index: [H, W, 3]}`` for
        ``shown``.
    """
    _, _, frames, high, wide = latent.shape
    high, wide = high // 2, wide // 2
    tokens = torch.empty(frames, high, wide, 3 * POOL * POOL)
    shown = set(shown)
    pictures = {}
    for index, picture in _decoded(latent, range(frames), decoder, device):
        pooled = torch.nn.functional.interpolate(
            picture.permute(2, 0, 1)[None], size=(high * POOL, wide * POOL), mode="area")[0]
        tokens[index] = pooled.reshape(3, high, POOL, wide, POOL).permute(1, 3, 0, 2, 4).reshape(high, wide, -1)
        if index in shown:
            pictures[index] = picture
    return tokens, tokens.std().clamp_min(LEAST_CONTRAST), pictures


def sheet(latent: torch.Tensor, classes: torch.Tensor, keep: torch.Tensor, title: str,
          decoder=None, pictures=None) -> torch.Tensor:
    """A reference's token map drawn over its first frame and the frames 25% and 75% in.

    Args:
        latent: ``[1, C, T, H, W]``.
        classes: ``[T, h, w]`` from :func:`classify`.
        keep: ``[T, h, w]`` from :func:`classify`.
        title: Text opening the sheet's heading.
        decoder: From :func:`preview_decoder`; None draws the latent through its RGB factors.
        pictures: ``{index: [H, W, 3]}`` already decoded for the frames of :func:`sheet_frames`.

    Returns:
        ``[H, W, 3]`` in 0 to 1: each chosen frame with its tokens tinted by class, dropped ones
        darkened, over a legend.
    """
    import numpy as np
    from PIL import Image, ImageDraw

    frames, high, wide = classes.shape
    chosen = sheet_frames(frames)
    if pictures is None or any(i not in pictures for i, _ in chosen):
        pictures = _pictures(latent, [i for i, _ in chosen], decoder)
    cell = max(CELL, -(-SHEET_WIDTH // wide))
    tile_w, tile_h, caption = wide * cell, high * cell, 18
    stacked = wide >= high and len(chosen) > 1
    across = 1 if stacked else len(chosen)
    down = len(chosen) if stacked else 1
    keys = [(kind, f"{CLASS_NAMES[kind]}, {note}") for kind, note in
            ((MOVED, "kept"), (CHANGED, "kept"), (NEW, "kept"), (COPIED, "dropped"), (FLAT, "dropped"))]
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    placed, at, row = [], 8, 0
    for kind, text in keys:
        width = 26 + int(measure.textlength(text))
        if at > 8 and at + width > across * tile_w:
            at, row = 8, row + 1
        placed.append((kind, text, at, row))
        at += width
    heading, legend = 20, 20 * (row + 1) + 4
    canvas = Image.new("RGB", (across * tile_w, heading + down * (tile_h + caption) + legend), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), title, fill=(235, 235, 235))
    up = lambda t: torch.nn.functional.interpolate(t[None], size=(tile_h, tile_w), mode="nearest")[0]
    for slot, (index, label) in enumerate(chosen):
        under = torch.nn.functional.interpolate(
            pictures[index].permute(2, 0, 1)[None], size=(tile_h, tile_w), mode="bilinear",
            antialias=True)[0].clamp(0.0, 1.0)
        tint = torch.zeros(3, high, wide)
        alpha = torch.zeros(1, high, wide)
        for kind, colour in COLOURS.items():
            mask = (classes[index] == kind).cpu()
            tint[:, mask] = torch.tensor(colour)[:, None]
        alpha[:, keep[index].cpu()] = KEPT_ALPHA
        alpha[:, ~keep[index].cpu()] = DROPPED_ALPHA
        tile = under * (1.0 - up(alpha)) + up(tint) * up(alpha)
        tile[:, ::cell, :] *= 0.55
        tile[:, :, ::cell] *= 0.55
        image = Image.fromarray((tile.permute(1, 2, 0) * 255).round().byte().numpy())
        left = (slot % across) * tile_w
        top = heading + (slot // across) * (tile_h + caption)
        canvas.paste(image, (left, top + caption))
        dropped = int((~keep[index]).sum())
        where = "picture" if frames == 1 else f"{label}, video frame {pixel_frame(index)}"
        draw.text((left + 4, top + 3),
                  f"{where}: {dropped} of {high * wide} tokens dropped ({100.0 * dropped / (high * wide):.0f}%)",
                  fill=(230, 230, 230))
    for kind, text, at, row in placed:
        base = canvas.height - legend + 4 + 20 * row
        colour = tuple(int(c * 255) for c in COLOURS[kind])
        draw.rectangle((at, base + 2, at + 10, base + 12), fill=colour, outline=(150, 150, 150))
        draw.text((at + 16, base), text, fill=(220, 220, 220))
    return torch.from_numpy(np.asarray(canvas).copy()).float() / 255.0
