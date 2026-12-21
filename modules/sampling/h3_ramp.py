"""RAMP, Reference Attention Mass Partitioning: per-reference attention strength for MiniMax H3.

Rows are positions in core's ``minimax_h3_layout``. Heads are ``[B, H, S, D]``; outputs ``[B, S, H * D]``.
"""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F

from .. import log

__all__ = ["ANCHORS_KEY", "BODIES", "BRANCHES", "CONTEXT_KEY", "SETTINGS", "mark", "settings", "EXPERIMENT_KEYS", "GUIDE", "REFERENCE_KINDS", "SCALES", "SPARSE_MODES",
           "guide_groups",
           "TILE_KEY", "AnchorLayoutError", "RampAttention", "apply", "biased_attention", "build_bias",
           "conflicts", "describe", "merge_weights", "prepare", "reference_groups", "sampling_progress"]

logger = log.get_logger("sampling.h3_ramp")

#: Pixel frames each latent frame of an H3 video covers, cycling every five latent frames.
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
#: Pixel frames between two frames the text encoder sees of a reference video.
QWEN_FRAME_STRIDE = 12
#: Log strength standing for 0, which removes a reference's keys.
MIN_LOG_STRENGTH = -30.0
#: Reference kinds, as the References node tags them.
REFERENCE_KINDS = ("Picture", "Video", "Audio")
#: Conditioning key carrying a prompt's own reference strengths, as anchors without the model patch's.
ANCHORS_KEY = "was_h3_ramp_anchors"
#: A reference's settings as written on an asset: name, then ``(least, most)`` or the allowed words.
SETTINGS = {
    "strength": (0.0, 16.0),
    "late_strength": (0.0, 16.0),
    "binding": (0.0, 8.0),
    "body": ("both", "latent", "vision"),
    "clip_start": (0.0, 1.0),
    "clip_end": (0.0, 1.0),
    "outside_strength": (0.0, 16.0),
}
#: Kind of an anchor that sets a guide frame's strength, numbered in the conditioning's keyframe order.
GUIDE = "Guide"
#: Which copy of a reference an anchor reaches.
BODIES = ("both", "latent", "vision")
#: Which guidance branches an anchor acts on.
BRANCHES = ("both", "positive")
#: How a strength below 1 is applied.
SCALES = ("share", "multiplier")
#: How anchors ride a sparse step: as extra head dimensions, or as one key bias.
SPARSE_MODES = ("accurate", "fast")
#: Bytes one head chunk of a partitioned call may take.
CHUNK_BYTES = 512 * 1024 * 1024
#: Largest element span a kernel indexes in 32 bits.
INT32_SPAN = 2 ** 31 - 1
#: Bytes one head chunk of a Spark-Attn call may take.
PATCH_CHUNK_BYTES = 4 * CHUNK_BYTES
#: Share of key blocks Spark-Attn keeps exact per query block.
SPARK_KEEP = 0.2
#: Rows in one Spark-Attn block.
SPARK_BLOCK = 64
#: Fewest tokens an anchored step runs Spark-Attn on.
SPARK_MIN_TOKENS = 12288
#: Head widths the Spark-Attn kernel takes.
SPARK_WIDTHS = (64, 96, 128, 256)
#: Segment kinds the sampler generates.
TARGET_KINDS = ("audio", "video")
#: Transformer options key marking a call whose block patch brought its own attention.
SPARSE_KEY = "was_h3_ramp_sparse_block"
#: Transformer options key the payload and plans of one model call ride under, and the wrapper key.
CONTEXT_KEY = "was_h3_ramp"
#: Transformer options key a tiled sampler puts one tile's place in the whole clip under.
TILE_KEY = "was_h3_tile"
#: Transformer options key ComfyUI reads an attention override from.
OVERRIDE_KEY = "optimized_attention_override"
#: Transformer options key H3 Reference Token Prune puts a cached step's state under.
CACHE_KEY = "was_h3_reference_cache"
#: Anchor keys only the experiment node sets, with the value each takes when absent.
EXPERIMENT_KEYS = {"full_at": None, "ramp_start": 0.0, "ramp_end": 1.0, "sound_strength": 1.0,
                   "mask_feather": 0, "window_feather": 0.0, "reference_mask": None}
#: Pixels per merged token of the text encoder's picture tokens, and its pixel count limits.
VISION_TOKEN = 32
VISION_PIXELS = (3136, 12845056)
#: Pixels per latent row of a packed picture reference along each side.
LATENT_TOKEN = 32

#: Block replacements whose own attention is the feature, by module, with their node names.
CONFLICT_BLOCKS = {"h3_scene_attention": "H3 Scene Attention"}
#: Attention overrides that route calls of their own, by module, with their node names.
CONFLICT_OVERRIDES = {"h3_world": "H3 World", "h3_prompt_relay": "MiniMax H3 Prompt Relay"}


class AnchorLayoutError(ValueError):
    """The packed layout does not account for the conditioning's references."""


class Placement(NamedTuple):
    """Where one model call's target rows sit in the whole clip.

    Attributes:
        video: Each latent frame's centre as a fraction of the clip, ``[latent_t]``, or None.
        audio: Each audio latent's centre as a fraction of the clip, ``[audio_t]``, or None.
        crop: ``(top, bottom, left, right, rows, columns)`` in tokens of the whole frame, or None.
    """

    video: torch.Tensor | None = None
    audio: torch.Tensor | None = None
    crop: tuple | None = None


def video_pixel_frames(latent_t: int) -> int:
    """Pixel frames an H3 video of ``latent_t`` latent frames holds."""
    return sum(FRAME_PER_TOKEN[k % 5] for k in range(latent_t))


def video_vision_runs(latent_t: int) -> int:
    """Vision blocks the text encoder places in the prompt for a reference video of ``latent_t`` latent frames."""
    qwen_frames = -(-video_pixel_frames(latent_t) // QWEN_FRAME_STRIDE)
    return -(-qwen_frames // 2)


def vision_runs(tags, text_len: int) -> list:
    """``(start, stop)`` of each run of vision tokens (tag 0) in the prompt."""
    if tags is None:
        return []
    values = tags.reshape(-1)[:text_len].tolist()
    runs = []
    start = None
    for i, value in enumerate(values):
        if value == 0 and start is None:
            start = i
        elif value != 0 and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(values)))
    return runs


def text_query_rows(tags, text_len: int) -> torch.Tensor:
    """``[text_len]`` bool, True on the prompt's word rows."""
    if tags is None:
        return torch.ones(text_len, dtype=torch.bool)
    flat = tags.reshape(-1)[:text_len]
    rows = torch.zeros(text_len, dtype=torch.bool)
    rows[:flat.shape[0]] = flat != 0
    return rows


def reference_groups(segments, refs, tags):
    """Each reference's rows, keyed as the References node tags it.

    Args:
        segments: The layout's ``(start, stop, kind)`` segments.
        refs: The payload's reference blocks, in packing order.
        tags: The prompt's token tags, or None.

    Returns:
        ``(groups, vision_ok)``: ``(kind, ordinal) -> {"latent": [(start, stop)], "vision": [(start, stop)]}``,
        a picture also carrying ``"grid"``, its latent rows as ``(rows, columns)``, and whether the prompt's
        vision runs matched the references.

    Raises:
        AnchorLayoutError: The reference rows do not match the references.
    """
    text_len = next((b - a for a, b, kind in segments if kind == "text"), 0)
    ref_segments = [(a, b, kind) for a, b, kind in segments if kind in ("ref_img", "ref_audio")]
    groups = {}
    expected = []
    counters = {kind: 0 for kind in REFERENCE_KINDS}
    cursor = 0

    def take(kind):
        nonlocal cursor
        if cursor >= len(ref_segments) or ref_segments[cursor][2] != kind:
            raise AnchorLayoutError("reference rows do not match the conditioning's references")
        a, b, _ = ref_segments[cursor]
        cursor += 1
        return (a, b)

    def add(kind):
        counters[kind] += 1
        key = (kind, counters[kind])
        groups[key] = {"latent": [], "vision": []}
        return key

    for blk in refs or ():
        kind = blk.get("kind")
        audio_t = int(blk.get("ref_audio_t", 0) or 0)
        if kind == "image":
            key = add("Picture")
            groups[key]["latent"].append(take("ref_img"))
            if "latent_h" in blk and "latent_w" in blk:
                groups[key]["grid"] = (int(blk["latent_h"]) // 2, int(blk["latent_w"]) // 2)
            expected.append((key, 1))
        elif kind == "audio":
            key = add("Audio")
            if audio_t > 0:
                groups[key]["latent"].append(take("ref_audio"))
        elif kind in ("video", "video_audio"):
            if audio_t > 0:
                key = add("Audio")
                groups[key]["latent"].append(take("ref_audio"))
            key = add("Video")
            groups[key]["latent"].append(take("ref_img"))
            expected.append((key, video_vision_runs(int(blk["latent_t"]))))
        else:
            raise AnchorLayoutError(f"unknown reference kind {kind!r}")
    if cursor != len(ref_segments):
        raise AnchorLayoutError("reference rows do not match the conditioning's references")

    runs = vision_runs(tags, text_len)
    vision_ok = len(runs) == sum(n for _, n in expected)
    if vision_ok:
        i = 0
        for key, n in expected:
            groups[key]["vision"].extend(runs[i:i + n])
            i += n
    return groups, vision_ok


def vision_grid(rows: int, columns: int) -> tuple:
    """``(rows, columns)`` of the text encoder's tokens for a picture packed as ``rows`` by ``columns`` latent rows."""
    from comfy.text_encoders.qwen_vl import smart_resize

    height, width = smart_resize(rows * LATENT_TOKEN, columns * LATENT_TOKEN, VISION_TOKEN, *VISION_PIXELS)
    return height // VISION_TOKEN, width // VISION_TOKEN


def token_runs(mask, rows: int, columns: int, start: int) -> list:
    """Spans of a ``rows`` by ``columns`` row-major token grid at ``start`` whose area the mask covers by half.

    Args:
        mask: ``[H, W]`` or ``[B, H, W]`` mask over the whole picture, white = covered; the first is used.
    """
    m = mask.to(torch.float32)
    while m.dim() > 2:
        m = m[0]
    cover = F.adaptive_avg_pool2d(m[None, None], (rows, columns))[0, 0].reshape(-1) >= 0.5
    spans = []
    for i in cover.nonzero().flatten().tolist():
        if spans and spans[-1][1] == start + i:
            spans[-1][1] += 1
        else:
            spans.append([start + i, start + i + 1])
    return [tuple(span) for span in spans]


def masked_rows(group: dict, mask, vision: list) -> tuple:
    """A picture reference's latent and vision spans inside a mask over the picture.

    Args:
        group: One entry of :func:`reference_groups`.
        mask: Mask over the reference picture, white = covered.
        vision: The group's vision spans, or an empty list.

    Returns:
        ``(latent, vision)`` lists of ``(start, stop)``.

    Raises:
        AnchorLayoutError: The reference is not a picture, or its rows do not match its size.
    """
    grid = group.get("grid")
    if grid is None:
        raise AnchorLayoutError("a reference mask reaches picture references only")
    rows, columns = grid
    latent = []
    for a, b in group["latent"]:
        if b - a != rows * columns:
            raise AnchorLayoutError("a picture's latent rows do not match its size")
        latent += token_runs(mask, rows, columns, a)
    picked = []
    if vision:
        v_rows, v_columns = vision_grid(rows, columns)
        for a, b in vision:
            if b - a != v_rows * v_columns + 2:
                raise AnchorLayoutError("a picture's vision tokens do not match its size")
            # The first and last tokens of a vision run open and close it and hold no part of the picture.
            picked += token_runs(mask, v_rows, v_columns, a + 1)
    return latent, picked


def guide_groups(segments, keyframes, anchors, window=None) -> dict:
    """Each guide frame's latent rows, keyed ``("Guide", ordinal)`` as its anchor names it.

    Args:
        segments: The layout's ``(start, stop, kind)`` segments, in key coordinates.
        keyframes: The payload's keyframe blocks, in packing order.
        anchors: Anchor specs; a guide anchor carries ``guide_frame``, its frame in the whole clip.
        window: The call's context window, or None for a call over the whole clip.

    Returns:
        ``{("Guide", ordinal): {"latent": [(start, stop)], "vision": []}}`` for every guide placed.
    """
    rows = [(a, b) for a, b, kind in segments if kind == "cond"]
    blocks = [kf for kf in keyframes or () if isinstance(kf, dict) and kf.get("latent") is not None]
    if len(rows) != len(blocks):
        return {}
    index = list(getattr(window, "index_list", None) or ())
    groups = {}
    if not index:
        for ordinal, span in enumerate(rows, start=1):
            groups[(GUIDE, ordinal)] = {"latent": [span], "vision": []}
        return groups
    total = int(getattr(window, "total_frames", 0) or 0)
    starts = [0]
    for k in range(max(total, index[-1] + 1)):
        starts.append(starts[-1] + FRAME_PER_TOKEN[k % 5])
    origin = starts[index[0]]
    if getattr(window, "causal_anchor_index", None) is not None:
        origin -= FRAME_PER_TOKEN[0]
    wanted = [spec for spec in anchors if spec.get("reference") == GUIDE and spec.get("guide_frame") is not None]
    for span, block in zip(rows, blocks):
        frame = origin + float(block.get("resolved_frame_index", 0))
        match = min(wanted, key=lambda spec: abs(spec["guide_frame"] - frame), default=None)
        if match is not None and abs(match["guide_frame"] - frame) <= FRAME_PER_TOKEN[1]:
            groups[(GUIDE, int(match["index"]))] = {"latent": [span], "vision": []}
    return groups


def target_segment(segments, kind: str):
    """``(start, stop)`` of the first segment of ``kind``, or None."""
    return next(((a, b) for a, b, k in segments if k == kind), None)


def _frame_fractions(latent_t: int) -> torch.Tensor:
    """Each latent frame's centre as a fraction of the clip's pixel frames."""
    spans = torch.tensor([FRAME_PER_TOKEN[k % 5] for k in range(latent_t)], dtype=torch.float32)
    starts = torch.cat([torch.zeros(1), spans.cumsum(0)[:-1]])
    return (starts + spans / 2.0) / spans.sum()


def _window(fractions, start: float, stop: float, feather: float = 0.0) -> torch.Tensor:
    """1 inside ``[start, stop]``, 0 outside, ramping linearly over ``feather`` around an inner edge."""
    if feather <= 0.0:
        return ((fractions >= start) & (fractions <= stop)).to(torch.float32)
    weight = torch.ones_like(fractions, dtype=torch.float32)
    if start > 0.0:
        weight = weight * ((fractions - (start - feather / 2.0)) / feather).clamp(0.0, 1.0)
    if stop < 1.0:
        weight = weight * (((stop + feather / 2.0) - fractions) / feather).clamp(0.0, 1.0)
    return weight


def _feathered(m: torch.Tensor, radius: int) -> torch.Tensor:
    """A ``[F, H, W]`` mask blurred with a Gaussian of ``radius`` tokens, sigma half of it."""
    sigma = max(radius / 2.0, 1e-3)
    offsets = torch.arange(-radius, radius + 1, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = kernel / kernel.sum()
    x = m[:, None]
    x = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
    x = F.conv2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1))
    return x[:, 0]


def video_region(latent_t: int, lat_h: int, lat_w: int, clip_start: float, clip_end: float, mask,
                 fractions=None, crop=None, mask_feather: int = 0, window_feather: float = 0.0):
    """Per target video row, how far it lies inside the clip window and the mask, in 0 to 1.

    Args:
        latent_t: Latent frames of the call.
        lat_h: Latent height of the call.
        lat_w: Latent width of the call.
        clip_start: Window start, a fraction of the clip.
        clip_end: Window end, a fraction of the clip.
        mask: ``[F, H, W]`` or ``[H, W]`` mask over the whole frame, or None.
        fractions: Each latent frame's place in the whole clip, or None for the call's own frames.
        crop: The call's tokens within the whole frame, as in :class:`Placement`, or None.
        mask_feather: Tokens the mask's edges are softened over.
        window_feather: Fraction of the clip the window's inner edges ramp over.

    Returns:
        ``[latent_t * (lat_h // 2) * (lat_w // 2)]`` float.
    """
    grid_h, grid_w = lat_h // 2, lat_w // 2
    if fractions is None:
        fractions = _frame_fractions(latent_t)
    window = _window(fractions, clip_start, clip_end, window_feather)
    if mask is None:
        return window[:, None].expand(latent_t, grid_h * grid_w).reshape(-1)
    m = mask.to(torch.float32)
    if m.dim() == 2:
        m = m[None]
    if crop is None:
        m = F.interpolate(m[:, None], size=(grid_h, grid_w), mode="area")[:, 0]
        if mask_feather > 0:
            m = _feathered(m, int(mask_feather))
    else:
        top, bottom, left, right, rows, columns = crop
        m = F.interpolate(m[:, None], size=(rows, columns), mode="area")[:, 0]
        if mask_feather > 0:
            m = _feathered(m, int(mask_feather))
        m = m[:, top:bottom, left:right]
        if m.shape[1:] != (grid_h, grid_w):
            m = F.interpolate(m[:, None], size=(grid_h, grid_w), mode="area")[:, 0]
    frame_idx = (fractions * (m.shape[0] - 1)).round().long().clamp(0, m.shape[0] - 1)
    m = m[frame_idx].reshape(latent_t, grid_h * grid_w)
    return (window[:, None] * m).reshape(-1)


def audio_region(audio_t: int, clip_start: float, clip_end: float, fractions=None,
                 window_feather: float = 0.0) -> torch.Tensor:
    """Per target audio row, how far it lies inside the clip window; ``[2 * audio_t]``, channel-major."""
    if fractions is None:
        fractions = (torch.arange(audio_t, dtype=torch.float32) + 0.5) / max(1, audio_t)
    return _window(fractions, clip_start, clip_end, window_feather).repeat(2)


def sampling_progress(transformer_options) -> float:
    """How far through sampling the call is, 0 on the first step to 1 on the last."""
    sample_sigmas = transformer_options.get("sample_sigmas")
    sigmas = transformer_options.get("sigmas")
    if sample_sigmas is None or sigmas is None:
        return 0.0
    schedule = sample_sigmas.flatten().float().cpu()
    current = float(sigmas.flatten()[0])
    i = int((schedule - current).abs().argmin())
    return min(1.0, i / max(1, schedule.numel() - 2))


def _log_strength(values, full_at: float = 1.0) -> torch.Tensor:
    """Log of a strength, values below 1 first mapped onto 0 to ``full_at``."""
    values = torch.as_tensor(values, dtype=torch.float32)
    values = torch.where(values < 1.0, values * full_at, values)
    return torch.log(values.clamp_min(math.exp(MIN_LOG_STRENGTH)))


def anchor_strength(spec: dict, progress: float) -> float:
    """An anchor's strength at ``progress``, moving from ``strength`` to ``late_strength``."""
    if "ramp_start" in spec or "ramp_end" in spec:
        start, end = float(spec.get("ramp_start", 0.0)), float(spec.get("ramp_end", 1.0))
        if end > start:
            progress = min(1.0, max(0.0, (progress - start) / (end - start)))
        else:
            progress = 1.0 if progress >= start else 0.0
    return spec["strength"] + (spec["late_strength"] - spec["strength"]) * progress


def is_neutral(spec: dict, progress: float) -> bool:
    """True where an anchor leaves attention as the model computes it."""
    return (anchor_strength(spec, progress) == 1.0 and spec["outside_strength"] == 1.0
            and spec["binding"] == 1.0 and spec.get("sound_strength", 1.0) == 1.0)


def ever_active(spec: dict) -> bool:
    """True where an anchor changes attention on some step."""
    return not (spec["strength"] == 1.0 and spec["late_strength"] == 1.0 and spec["outside_strength"] == 1.0
                and spec["binding"] == 1.0 and spec.get("sound_strength", 1.0) == 1.0)


def build_bias(segments, signature, groups, vision_ok, tags, anchors, progress, uncond, full_at=1.0,
               keys=None, placement=None):
    """Per-query and per-key coordinates whose product is each anchor's attention logit bias.

    Args:
        segments: The query layout's ``(start, stop, kind)`` segments.
        signature: The query layout's ``(text_len, latent_t, lat_h, lat_w, audio_t)``.
        groups: From :func:`reference_groups`, in key coordinates once ``keys`` maps them.
        vision_ok: Whether the vision runs matched the references.
        tags: The prompt's token tags, or None.
        anchors: Anchor specs.
        progress: How far through sampling, 0 to 1.
        uncond: True on the negative branch.
        full_at: Share at which a reference reads as fully present.
        keys: ``(key_len, remap)``, ``remap((start, stop))`` placing latent rows among the keys, or None.
        placement: A :class:`Placement`, or None.

    Returns:
        ``(qx [queries, R], kx [keys, R])``, query rows carrying log strength and key rows 1 on the
        anchored reference, or None where no anchor acts.
    """
    seq_len = segments[-1][1]
    key_len = seq_len if keys is None else keys[0]
    text_len, latent_t, lat_h, lat_w, audio_t = signature
    placement = placement or Placement()
    columns = []
    for spec in anchors:
        if uncond and spec.get("branches", "both") == "positive":
            continue
        group = groups.get((spec["reference"], spec["index"]))
        if group is None or is_neutral(spec, progress):
            continue
        latent, vision = group["latent"], group["vision"] if vision_ok else []
        if spec.get("reference_mask") is not None:
            latent, vision = masked_rows(group, spec["reference_mask"], vision)
        rows = []
        if spec["body"] in ("both", "latent"):
            rows += latent if keys is None else [keys[1](span) for span in latent]
        if spec["body"] in ("both", "vision"):
            rows += vision
        if rows:
            columns.append((spec, rows))
    if not columns:
        return None

    qx = torch.zeros(seq_len, len(columns), dtype=torch.float32)
    kx = torch.zeros(key_len, len(columns), dtype=torch.float32)
    text_rows = text_query_rows(tags, text_len)
    video = target_segment(segments, "video")
    audio = target_segment(segments, "audio")
    for r, (spec, rows) in enumerate(columns):
        for a, b in rows:
            kx[a:b, r] = 1.0
        inside = anchor_strength(spec, progress)
        binding = float(spec["binding"]) * inside
        if binding != 1.0:
            qx[:text_len, r][text_rows] = _log_strength(binding)
        outside = float(spec["outside_strength"])
        spec_full_at = spec["full_at"] if spec.get("full_at") else full_at
        feather = {}
        if "mask_feather" in spec or "window_feather" in spec:
            feather = {"mask_feather": int(spec.get("mask_feather", 0)),
                       "window_feather": float(spec.get("window_feather", 0.0))}
        if video is not None:
            m = video_region(latent_t, lat_h, lat_w, spec["clip_start"], spec["clip_end"], spec.get("mask"),
                             placement.video, placement.crop, **feather)
            qx[video[0]:video[1], r] = _log_strength(m * inside + (1.0 - m) * outside, spec_full_at)
        if audio is not None and audio_t:
            m = audio_region(audio_t, spec["clip_start"], spec["clip_end"], placement.audio,
                             feather.get("window_feather", 0.0))
            level = m * inside + (1.0 - m) * outside
            if "sound_strength" in spec:
                level = level * float(spec["sound_strength"])
            qx[audio[0]:audio[1], r] = _log_strength(level, spec_full_at)
    return qx, kx


INT8_BACKENDS = ("attention_comfy_kitchen_int8", "attention_sage", "attention3_sage")
EXACT_BACKENDS = ("attention_pytorch", "attention_flash", "attention_xformers", "attention_basic",
                  "attention_sub_quad", "attention_split")
SPARSE_BACKENDS = ("attention_comfy_kitchen_sol",)
_disabled = set()


def backend_id(fn) -> str:
    """A name for an attention function, partial keywords included."""
    base = getattr(fn, "func", fn)
    keywords = sorted(getattr(fn, "keywords", {}).items())
    return getattr(base, "__name__", repr(base)) + "".join(f" {k}={v}" for k, v in keywords)


def backend_kind(fn) -> str:
    """``int8``, ``exact``, ``sparse`` for a backend picking its own keys, or ``unknown``."""
    name = getattr(getattr(fn, "func", fn), "__name__", "")
    if name in INT8_BACKENDS:
        return "int8"
    if name in EXACT_BACKENDS or fn is None:
        return "exact"
    return "sparse" if name in SPARSE_BACKENDS else "unknown"


def prepare(qx, kx, device, share: bool = False) -> dict:
    """Anchor coordinates moved to ``device``, keys grouped by the anchors covering them."""
    patterns, inverse = torch.unique(kx, dim=0, return_inverse=True)
    groups = [(inverse == p).nonzero().flatten().to(device) for p in range(patterns.shape[0])]
    active = (qx != 0).any(dim=1)
    biases = (qx @ patterns.to(qx.dtype).T).T.contiguous()
    anchored = kx.any(dim=1).nonzero()
    return {
        "qx": qx.to(device),
        "kx": kx.to(device),
        "groups": groups,
        "free": next((p for p in range(patterns.shape[0]) if not patterns[p].any()), None),
        "active": active.nonzero().flatten().to(device),
        "plain": (~active).nonzero().flatten().to(device),
        "biases": biases.to(device),
        "share": bool(share),
        "pure": not share or not bool((biases < 0).any()),
        "reach": int(anchored.max()) + 1 if anchored.numel() else 0,
    }


def merge_weights(lse, bias, share: bool):
    """Per-group mixing weights from each group's log-sum-exp ``[G, ...]`` and log strength.

    Args:
        lse: Each group's log-sum-exp per query.
        bias: Each group's log strength per query.
        share: ``share`` scaling: a group below strength 1 keeps strength times its unbiased share;
            otherwise softmax of ``lse + bias``, equal to repeating a group's keys.
    """
    if not share:
        return torch.softmax(lse + bias, dim=0)
    natural = torch.softmax(lse, dim=0)
    weighted = natural * bias.exp()
    held_mask = bias < 0
    held = torch.where(held_mask, weighted, torch.zeros_like(weighted))
    free = weighted - held
    room = (1.0 - held.sum(0, keepdim=True)).clamp_min(0.0)
    free_total = free.sum(0, keepdim=True)
    tiny = torch.finfo(lse.dtype).tiny
    spread = held + free * (room / free_total.clamp_min(tiny))
    only_held = held / held.sum(0, keepdim=True).clamp_min(tiny)
    return torch.where(free_total > 0, spread, only_held)


def _sage_installed() -> bool:
    """True where SageAttention can be imported."""
    return importlib.util.find_spec("sageattention") is not None


def attention_paths(q, native, kind: str, patched: bool = False) -> list:
    """The paths to try for this backend, fastest first."""
    low = q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)
    paths = []
    if patched:
        paths.append("patch")
    if kind != "exact" and low and _sage_installed():
        paths.append("sage")
    if kind == "int8" and native is not None and "native " + backend_id(native) not in _disabled:
        paths.append("native")
    if low:
        paths.append("cudnn")
    paths.append("efficient")
    return [p for p in paths if p not in _disabled]


def _device_fault(error) -> bool:
    """True for an error the GPU raised, which no other path recovers from."""
    accelerator = getattr(torch, "AcceleratorError", None)
    message = str(error)
    return ((accelerator is not None and isinstance(error, accelerator)) or "CUDA error" in message
            or "illegal memory access" in message)


#: Errors that turn one attention path off for the session.
PATH_ERRORS = (RuntimeError, NotImplementedError, AttributeError, TypeError, ValueError, ImportError)


def _disable(name: str, error) -> None:
    """Turn a failed path off for the session and say so."""
    _disabled.add(name)
    logger.warning("H3 RAMP: the %s path failed (%s: %s) and is not tried again this session.", name,
                   type(error).__name__, str(error).splitlines()[0][:200] if str(error) else "")


def biased_attention(q, k, v, plan: dict, scale=None, native=None, kind: str = "exact", patch=None,
                     fast: bool = False):
    """Exact softmax attention with logit bias ``qx @ kx.T``; queries and keys may differ in count.

    Args:
        q: Queries, ``[B, H, S, D]``.
        k: Keys, ``[B, H, K, D]``.
        v: Values, ``[B, H, K, D]``.
        plan: The prepared bias.
        scale: Logit scale, or None for ``D ** -0.5``.
        native: The attention function ComfyUI chose, or None.
        kind: :func:`backend_kind` of ``native``.
        patch: A Spark-Attn call from :func:`spark_attention`, or None.
        fast: Whether the anchors ride the Spark-Attn call as one key bias.

    Returns:
        ``[B, S, H * D]``.
    """
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    subset = None if native is None or kind in ("sparse", "unknown") else (
        lambda qc, kc, vc, sc: _native_call(native, qc, kc, vc, sc))
    for path in attention_paths(q, native, kind, patched=patch is not None):
        try:
            if path == "patch":
                out = None
                routes = []
                if fast and hasattr(patch, "keyed"):
                    routes.append(("key bias", lambda: patch.keyed(q, k, v, plan, scale, lambda rows: biased_attention(
                        q[:, :, :rows], k, v, leading_rows(plan, rows), scale, native, kind))))
                if hasattr(patch, "widened"):
                    routes.append(("widened", lambda: patch.widened(q, k, v, plan, scale)))
                for name, route in routes:
                    if name in _disabled:
                        continue
                    try:
                        out = route()
                    except PATH_ERRORS as error:
                        if _device_fault(error):
                            raise
                        _disable(name, error)
                    if out is not None:
                        path = name
                        break
                if out is None:
                    out = corrected_attention(q, k, v, plan, scale, patch, subset)
            elif path == "native":
                out = decomposed_attention(q, k, v, plan, scale, native)
            else:
                out = partitioned_attention(q, k, v, plan, scale, LSE_KERNELS[path])
            plan["path"] = path
            return out
        except torch.OutOfMemoryError:
            raise
        except PATH_ERRORS as error:
            if _device_fault(error):
                raise
            _disable("native " + backend_id(native) if path == "native" else path, error)
    plan["path"] = "widened"
    return widened_attention(q, k, v, plan, scale)


def _math_lse_attention(q, k, v, scale):
    """Attention and log-sum-exp in plain matrix products."""
    work = torch.promote_types(q.dtype, torch.float32)
    logits = (q.to(work) @ k.to(work).transpose(-1, -2)) * scale
    lse = torch.logsumexp(logits, dim=-1)
    return (torch.softmax(logits, dim=-1) @ v.to(work)).to(v.dtype), lse


def lse_attention(q, k, v, scale):
    """Attention and log-sum-exp from PyTorch's memory-efficient or CPU flash kernel."""
    if q.is_cuda:
        out, lse = torch.ops.aten._scaled_dot_product_efficient_attention(q, k, v, None, True, scale=scale)[:2]
        return out, lse[..., :q.shape[-2]]
    if q.dtype in (torch.float32, torch.bfloat16, torch.float16):
        out, lse = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(q, k, v, scale=scale)[:2]
        return out, lse
    return _math_lse_attention(q, k, v, scale)


def cudnn_lse_attention(q, k, v, scale):
    """Attention and log-sum-exp from the cuDNN kernel."""
    out, lse = torch.ops.aten._scaled_dot_product_cudnn_attention(q, k, v, None, True, 0.0, False, False, scale=scale)[:2]
    return out, lse.reshape(out.shape[:3])


def sage_lse_attention(q, k, v, scale):
    """Attention and log-sum-exp from SageAttention."""
    from sageattention import sageattn
    return sageattn(q, k, v, tensor_layout="HND", is_causal=False, sm_scale=scale, return_lse=True)


LSE_KERNELS = {"sage": sage_lse_attention, "cudnn": cudnn_lse_attention, "efficient": lse_attention}


def _kernel_safe(t):
    """``t`` made contiguous where its element span passes what a 32-bit index reaches."""
    span = 1 + sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
    return t.contiguous() if span > INT32_SPAN else t


def _head_chunk(heads: int, per_head: int) -> int:
    """Heads one chunk takes within :data:`CHUNK_BYTES`."""
    return max(1, min(heads, CHUNK_BYTES // max(1, per_head)))


def _mix(parts, levels, bias, share, work):
    """Group outputs mixed by :func:`merge_weights`."""
    weights = merge_weights(torch.stack(levels), bias, share).unsqueeze(-1)
    acc = parts[0].to(work) * weights[0]
    for part, weight in zip(parts[1:], weights[1:]):
        acc.addcmul_(part, weight)
    return acc


def partitioned_attention(q, k, v, plan: dict, scale, kernel=lse_attention):
    """One attention per group of keys sharing an anchor pattern, merged through each group's log-sum-exp."""
    b, heads, seq, dim = q.shape
    keys = k.shape[2]
    work = torch.promote_types(v.dtype, torch.float32)
    groups, biases = plan["groups"], plan["biases"]
    chunk = _head_chunk(heads, b * max(seq, keys) * dim * (v.element_size() * (len(groups) + 3)
                                                          + 2 * torch.finfo(work).bits // 8))
    out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
    bias = biases.to(work).view(len(groups), 1, seq, 1)
    for h0 in range(0, heads, chunk):
        h1 = min(heads, h0 + chunk)
        parts, levels = [], []
        qc = _kernel_safe(q[:, h0:h1])
        for idx in groups:
            if idx.numel() == keys:
                kp, vp = _kernel_safe(k[:, h0:h1]), _kernel_safe(v[:, h0:h1])
            else:
                kp, vp = k[:, h0:h1].index_select(2, idx), v[:, h0:h1].index_select(2, idx)
            o, lse = kernel(qc, kp, vp, scale)
            parts.append(o.transpose(1, 2))
            levels.append(lse.to(work).transpose(1, 2))
            del kp, vp, o, lse
        out[:, :, h0:h1] = _mix(parts, levels, bias, plan.get("share", False), work)
        del parts, levels, qc
    return out.reshape(b, seq, heads * dim)


def corrected_attention(q, k, v, plan: dict, scale, stock, subset=None):
    """The merge on the attention in use: its output, each group's share through an indicator V, each group's own output.

    Args:
        q: Queries, ``[B, H, S, D]``.
        k: Keys, ``[B, H, S, D]``.
        v: Values, ``[B, H, S, D]``.
        plan: The prepared bias.
        scale: Logit scale.
        stock: The attention in use, ``(q, k, v, scale) -> [B, H, S, D]``.
        subset: The attention run over one group's keys, or None for ComfyUI's PyTorch attention.

    Returns:
        ``[B, S, H * D]``.

    Raises:
        ValueError: More anchored key groups than head width.
    """
    b, heads, seq, dim = q.shape
    anchored = [g for g in range(len(plan["groups"])) if g != plan["free"]]
    if not anchored:
        return stock(q, k, v, scale).transpose(1, 2).reshape(b, seq, heads * dim)
    if len(anchored) > dim:
        raise ValueError("more anchored key groups than head width")
    work = torch.promote_types(v.dtype, torch.float32)
    width = torch.finfo(work).bits // 8
    chunk = max(1, min(heads, PATCH_CHUNK_BYTES // max(1, b * seq * dim * (4 * v.element_size() + 3 * width))))
    bias = plan["biases"][anchored].to(work).T.reshape(1, 1, seq, len(anchored))
    gain = bias.exp()
    held_mask = bias < 0
    tiny = torch.finfo(work).tiny
    out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
    for h0 in range(0, heads, chunk):
        h1 = min(heads, h0 + chunk)
        qc, kc, vc = _kernel_safe(q[:, h0:h1]), _kernel_safe(k[:, h0:h1]), _kernel_safe(v[:, h0:h1])
        indicator = torch.zeros_like(vc)
        for j, g in enumerate(anchored):
            indicator[..., j].index_fill_(2, plan["groups"][g], 1.0)
        shares = stock(qc, kc, indicator, scale)[..., :len(anchored)].to(work).clamp_(0.0, 1.0)
        del indicator
        if plan.get("share", False):
            held = (shares * gain * held_mask).sum(-1, keepdim=True)
            free_total = (1.0 - (shares * held_mask).sum(-1, keepdim=True)
                          + (shares * (gain - 1.0) * ~held_mask).sum(-1, keepdim=True))
            only_held = free_total <= tiny
            factor = torch.where(only_held, torch.zeros_like(free_total),
                                 (1.0 - held).clamp_min(0.0) / free_total.clamp_min(tiny))
            coef = torch.where(held_mask, torch.where(only_held, gain * shares / held.clamp_min(tiny),
                                                      (gain - factor) * shares),
                               factor * shares * (gain - 1.0))
        else:
            norm = 1.0 + (shares * (gain - 1.0)).sum(-1, keepdim=True)
            factor = 1.0 / norm
            coef = shares * (gain - 1.0) / norm
        del shares
        acc = stock(qc, kc, vc, scale).to(work).mul_(factor)
        for j, g in enumerate(anchored):
            idx = plan["groups"][g]
            kg, vg = kc.index_select(2, idx), vc.index_select(2, idx)
            group_out = (subset or _pytorch_attention)(qc, kg, vg, scale)
            del kg, vg
            acc.addcmul_(group_out, coef[..., j:j + 1])
            del group_out
        out[:, :, h0:h1] = acc.transpose(1, 2)
        del acc, coef, factor, qc, kc, vc
    return out.reshape(b, seq, heads * dim)


def conditioning_rows(segments) -> int:
    """Rows ahead of the target sound and video: the text and every reference or keyframe."""
    return min((a for a, _, kind in segments if kind in TARGET_KINDS), default=0)


def spark_available(device, head_dim: int = 128) -> bool:
    """True where comfy-kitchen's Spark-Attn runs on ``device`` at ``head_dim``."""
    return _spark_available(str(device), head_dim)


@functools.lru_cache(maxsize=None)
def _spark_available(device: str, head_dim: int) -> bool:
    try:
        import inspect

        import comfy_kitchen as ck
    except ImportError:
        return False
    check = getattr(ck, "sol_attn_is_available", None)
    if check is None or "key_order_from" not in inspect.signature(ck.sol_attn).parameters:
        return False
    try:
        return bool(check(torch.device(device), head_dim=head_dim))
    except TypeError:
        return head_dim == 128 and bool(check(torch.device(device)))


def spark_attention(prefix: int, keep: float = SPARK_KEEP):
    """Spark-Attn through comfy-kitchen on ``[B, H, S, D]`` heads, the first ``prefix`` rows read exactly.

    Args:
        prefix: Conditioning rows ahead of the target rows.
        keep: Share of key blocks kept exact per query block.

    Returns:
        The attention call, carrying ``label``, ``widened`` and ``keyed``.
    """
    import comfy_kitchen as ck

    def sinks(seq):
        blocks = min(-(-prefix // SPARK_BLOCK), -(-seq // SPARK_BLOCK))
        return blocks, blocks * SPARK_BLOCK

    def run(qs, ks, vs, scale):
        seq = qs.shape[1]
        blocks, start = sinks(seq)
        return ck.sol_attn(qs, ks, vs, tau=1.3, scale=scale, sink_blocks=[0, blocks], sink_q=[0, blocks],
                           topk_ratio=keep, key_order_from=start if start < seq else None)

    def stock(q, k, v, scale):
        return run(*(_kernel_safe(t).transpose(1, 2) for t in (q, k, v)), scale).transpose(1, 2)

    def widened(q, k, v, plan, scale):
        """One call with the anchors as extra head dimensions, or None where that cannot hold them exactly."""
        b, heads, seq, dim = q.shape
        columns = plan["qx"].shape[1]
        width = next((w for w in SPARK_WIDTHS if w >= dim + columns and spark_available(q.device, w)), None)
        if width is None or not plan["pure"] or plan["reach"] > sinks(seq)[1]:
            return None
        extra = width - dim
        qe = torch.zeros(seq, extra, dtype=q.dtype, device=q.device)
        ke = torch.zeros(seq, extra, dtype=k.dtype, device=k.device)
        qe[:, :columns] = plan["qx"]
        ke[:, :columns] = plan["kx"] / scale
        chunk = max(1, min(heads, PATCH_CHUNK_BYTES // max(1, b * seq * width * 4 * q.element_size())))
        out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
        for h0 in range(0, heads, chunk):
            h1 = min(heads, h0 + chunk)
            n = h1 - h0
            qs = torch.cat([q[:, h0:h1], qe.expand(b, n, seq, extra)], dim=-1).transpose(1, 2)
            ks = torch.cat([k[:, h0:h1], ke.expand(b, n, seq, extra)], dim=-1).transpose(1, 2)
            vs = F.pad(v[:, h0:h1], (0, extra)).transpose(1, 2)
            out[:, :, h0:h1] = run(qs, ks, vs, scale)[..., :dim]
            del qs, ks, vs
        return out.view(b, seq, heads * dim)

    def keyed(q, k, v, plan, scale, leading):
        """One call with the anchors as a per-key bias, the conditioning rows from ``leading``, or None."""
        b, heads, seq, dim = q.shape
        key_bias = spark_key_bias(plan, prefix)
        if key_bias is None:
            return None
        blocks = sinks(seq)[0]
        chunk = max(1, min(heads, PATCH_CHUNK_BYTES // max(1, b * seq * dim * 9 * q.element_size())))
        out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
        for h0 in range(0, heads, chunk):
            h1 = min(heads, h0 + chunk)
            qs, ks, vs = (_kernel_safe(t[:, h0:h1]).transpose(1, 2) for t in (q, k, v))
            out[:, :, h0:h1] = ck.sol_attn(qs, ks, vs, tau=1.3, scale=scale, sink_blocks=[0, blocks],
                                           sink_q=[0, blocks], key_bias=key_bias, topk_ratio=keep)
            del qs, ks, vs
        out = out.view(b, seq, heads * dim)
        out[:, :prefix] = leading(prefix)
        return out

    stock.label = "Spark-Attn on comfy-kitchen"
    stock.widened = widened
    stock.keyed = keyed
    return stock


def spark_key_bias(plan: dict, prefix: int):
    """The anchors as one bias per key, cached in ``plan``, or None where the target rows' biases differ.

    Args:
        plan: The prepared bias.
        prefix: Conditioning rows ahead of the target rows.

    Returns:
        A float32 ``[S]`` bias, or None.
    """
    if "spark_key_bias" in plan:
        return plan["spark_key_bias"]
    plan["spark_key_bias"] = None
    biases = plan["biases"]
    seq = biases.shape[1]
    if not 0 < prefix < seq or not plan["pure"]:
        return None
    level = biases[:, prefix:prefix + 1]
    if not torch.equal(biases[:, prefix:], level.expand(-1, seq - prefix)):
        return None
    if plan["reach"] > min(-(-prefix // SPARK_BLOCK), -(-seq // SPARK_BLOCK)) * SPARK_BLOCK:
        return None
    key_bias = torch.zeros(seq, dtype=torch.float32, device=biases.device)
    for g, idx in enumerate(plan["groups"]):
        if g != plan["free"] and idx.numel():
            key_bias.index_fill_(0, idx, float(level[g, 0]))
    plan["spark_key_bias"] = key_bias
    return key_bias


def leading_rows(plan: dict, stop: int) -> dict:
    """``plan`` cut to its first ``stop`` query rows."""
    active, plain = plan["active"], plan["plain"]
    return {**plan, "qx": plan["qx"][:stop], "biases": plan["biases"][:, :stop],
            "active": active[active < stop], "plain": plain[plain < stop]}


_short_keys_refused = set()


def _pytorch_attention(q, k, v, scale):
    """ComfyUI's PyTorch attention over ``[B, H, S, D]`` heads, returned in the same layout."""
    from comfy.ldm.modules.attention import attention_pytorch

    return attention_pytorch(q, k, v, q.shape[1], skip_reshape=True, skip_output_reshape=True, scale=scale)


def _native_call(native, q, k, v, scale):
    """The backend ComfyUI chose; once it refuses fewer keys than queries, such calls go to PyTorch."""
    name = backend_id(native)
    short = k.shape[2] < q.shape[2]
    if short and name in _short_keys_refused:
        return _pytorch_attention(q, k, v, scale)
    try:
        return native(q, k, v, q.shape[1], skip_reshape=True, skip_output_reshape=True, scale=scale)
    except torch.OutOfMemoryError:
        raise
    except Exception as error:
        if not short or _device_fault(error):
            raise
        _short_keys_refused.add(name)
        return _pytorch_attention(q, k, v, scale)


def decomposed_attention(q, k, v, plan: dict, scale, native):
    """The same merge from plain calls to ComfyUI's backend, each group's share read through an indicator V."""
    b, heads, seq, dim = q.shape
    keys = k.shape[2]
    work = torch.promote_types(v.dtype, torch.float32)
    groups, biases, free = plan["groups"], plan["biases"], plan["free"]
    anchored = [g for g in range(len(groups)) if g != free]
    if len(anchored) > dim:
        raise ValueError("more anchor groups than head dimensions")
    active, plain = plan["active"], plan["plain"]
    rows = active.numel()
    chunk = _head_chunk(heads, b * dim * (keys * v.element_size() * 4
                                          + rows * (v.element_size() * (len(groups) + 3) + 2 * torch.finfo(work).bits // 8)))
    out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
    bias = biases.index_select(1, active).to(work).view(len(groups), 1, rows, 1)
    for h0 in range(0, heads, chunk):
        h1 = min(heads, h0 + chunk)
        qh, kh, vh = q[:, h0:h1], k[:, h0:h1], v[:, h0:h1]
        if plain.numel():
            out[:, plain, h0:h1] = _native_call(native, qh.index_select(2, plain), kh, vh, scale).transpose(1, 2).to(out.dtype)
        if not rows:
            continue
        qa = qh if rows == seq else qh.index_select(2, active)
        indicator = torch.zeros(b, h1 - h0, keys, dim, dtype=v.dtype, device=v.device)
        for j, g in enumerate(anchored):
            indicator[:, :, groups[g], j] = 1.0
        shares = _native_call(native, qa, kh, indicator, scale)[..., :len(anchored)].to(work).clamp_min(0.0)
        del indicator
        parts, levels = [None] * len(groups), [None] * len(groups)
        for j, g in enumerate(anchored):
            idx = groups[g]
            parts[g] = _native_call(native, qa, kh.index_select(2, idx), vh.index_select(2, idx), scale).transpose(1, 2)
            levels[g] = shares[..., j].log().transpose(1, 2)
        if free is not None:
            idx = groups[free]
            parts[free] = _native_call(native, qa, kh.index_select(2, idx), vh.index_select(2, idx), scale).transpose(1, 2)
            levels[free] = (1.0 - shares.sum(-1)).clamp_min(0.0).log().transpose(1, 2)
        out[:, active, h0:h1] = _mix(parts, levels, bias, plan.get("share", False), work).to(out.dtype)
        del parts, levels, shares
    return out.reshape(b, seq, heads * dim)


def widened_attention(q, k, v, plan: dict, scale):
    """The bias as extra head dimensions: query rows carry log strength, key rows ``1 / scale`` on anchored keys."""
    qx, kx = plan["qx"], plan["kx"]
    b, heads, seq, dim = q.shape
    keys = k.shape[2]
    r = qx.shape[1]
    extra = r + (-(dim + r)) % 8
    qe = torch.zeros(seq, extra, dtype=q.dtype, device=q.device)
    ke = torch.zeros(keys, extra, dtype=k.dtype, device=k.device)
    qe[:, :r] = qx.to(device=q.device, dtype=q.dtype)
    ke[:, :r] = (kx / scale).to(device=k.device, dtype=k.dtype)
    width = dim + extra
    chunk = max(1, min(heads, CHUNK_BYTES // max(1, b * max(seq, keys) * width * q.element_size() * 4)))
    out = torch.empty(b, seq, heads, dim, dtype=v.dtype, device=v.device)
    for h0 in range(0, heads, chunk):
        h1 = min(heads, h0 + chunk)
        n = h1 - h0
        qc = torch.cat([q[:, h0:h1], qe.expand(b, n, seq, extra)], dim=-1)
        kc = torch.cat([k[:, h0:h1], ke.expand(b, n, keys, extra)], dim=-1)
        vc = F.pad(v[:, h0:h1], (0, extra))
        o = _pytorch_attention(qc, kc, vc, scale)
        out[:, :, h0:h1] = o[..., :dim].transpose(1, 2)
        del qc, kc, vc, o
    return out.reshape(b, seq, heads * dim)


def _outside_allocation_graph():
    """ComfyUI's pause of its allocation graph, or a no-op where it has none."""
    try:
        import comfy.model_prefetch
        return comfy.model_prefetch.pause_malloc_graph()
    except (ImportError, AttributeError):
        return contextlib.nullcontext()


def _placement(options: dict, latent_t: int, audio_t: int, report) -> Placement:
    """Where a call's frames, sound and tokens sit in the whole clip, from a context window or a tile."""
    video = audio = crop = None
    tile = options.get(TILE_KEY)
    if isinstance(tile, dict):
        f0, f1 = tile["frames"]
        if f1 - f0 == latent_t:
            video = _frame_fractions(int(tile["total_frames"]))[f0:f1]
        a0, a1 = tile.get("audio", (0, 0))
        total = int(tile.get("audio_total", 0))
        if total and a1 - a0 == audio_t:
            audio = (torch.arange(a0, a1, dtype=torch.float32) + 0.5) / total
        rows, columns = tile["full_hw"]
        (h0, h1), (w0, w1) = tile["heights"], tile["widths"]
        crop = (h0 // 2, h1 // 2, w0 // 2, w1 // 2, rows // 2, columns // 2)
        return Placement(video, audio, crop)
    window = options.get("context_window")
    index = list(getattr(window, "index_list", None) or ())
    if not index:
        return Placement()
    total = int(getattr(window, "total_frames", 0) or 0)
    if total and len(index) == latent_t:
        video = _frame_fractions(total)[torch.tensor(index, dtype=torch.long)]
    else:
        report(("window", len(index), latent_t),
               "H3 RAMP: a context window holds %d latent frames but the call has %d, so clip_start, "
               "clip_end and the mask apply to each window rather than the whole clip.", len(index), latent_t)
    sound = (getattr(window, "modality_windows", None) or {}).get(1)
    sound_index = list(getattr(sound, "index_list", None) or ())
    sound_total = int(getattr(sound, "total_frames", 0) or 0)
    if sound_total and len(sound_index) == audio_t:
        audio = (torch.tensor(sound_index, dtype=torch.float32) + 0.5) / sound_total
    return Placement(video, audio, None)


def _cached_keys(options: dict, layout, key_len: int):
    """``(full_segments, remap)`` for a Reference Token Prune cached step, or None where it is not one."""
    state = options.get(CACHE_KEY)
    run = getattr(state, "run", None)
    if state is None or getattr(state, "full", True) or run is None:
        return None
    rows = run.rows.to("cpu")
    live = layout.seq_len
    if live != run.live.seq_len or live + rows.numel() != key_len:
        return None

    def remap(span):
        a, b = span
        first = int(torch.searchsorted(rows, torch.tensor(a)))
        if b > a and (first + (b - a) > rows.numel() or int(rows[first]) != a or int(rows[first + b - a - 1]) != b - 1):
            raise AnchorLayoutError("cached reference rows do not match the full layout")
        return (live + first, live + first + (b - a))

    return run.full.segments, remap


#: How each Spark-Attn route is named in the log.
SPARK_ROUTES = {"key bias": ", anchors as a key bias", "widened": ", anchors as head dimensions",
                "patch": ", corrected by each reference's share"}


def _computes_own_attention(attn) -> bool:
    """True where a patch replaced the attention module's forward with one not calling ComfyUI's attention."""
    forward = vars(attn).get("forward")
    return forward is not None and not getattr(forward, "_uses_optimized_attention", False)


def _stock_attention(attn):
    """The attention module's own forward, as a block's ``attention`` argument."""
    forward = type(attn).forward

    def run(h, rope_freqs=None, transformer_options={}):
        if isinstance(h, list):
            h = h.pop()
        return forward(attn, h, rope_freqs=rope_freqs, transformer_options=transformer_options)

    return run


class _RampBlock:
    """A block replacement running RAMP's attention on anchored steps in place of a patch's own.

    Attributes:
        ramp: The :class:`RampAttention` of the call.
        block: The H3 block.
        previous: The replacement this one wraps, or None.
    """

    def __init__(self, ramp, block, previous=None):
        self.ramp = ramp
        self.block = block
        self.previous = previous

    def __call__(self, args, extra):
        ramp = self.ramp
        options = args.get("transformer_options") or {}
        layout = args.get("layout") or options.get("minimax_h3_layout")
        if layout is None or ramp._plan(options, layout.seq_len, layout.seq_len, args["img"].device) is None:
            return self.previous(args, extra) if self.previous is not None else extra["original_block"](args)
        attention = None
        if _computes_own_attention(self.block.attn):
            attention = _stock_attention(self.block.attn)
            ramp._report(("own attention",), "H3 RAMP: an attention patch computes attention itself, so anchored "
                                             "steps run the model's own attention.")
        original = extra["original_block"]

        def run(inner):
            brought = inner.get("attention")
            if brought is not None and getattr(brought, "_uses_optimized_attention", False):
                return original(inner)
            if brought is not None:
                inner = {**inner, "transformer_options": {**(inner.get("transformer_options") or {}), SPARSE_KEY: True}}
                ramp._report(("block attention",), "H3 RAMP: a block patch brings its own attention, so anchored "
                                                   "steps run RAMP's in its place.")
            return original({**inner, "attention": attention})

        return self.previous(args, {**extra, "original_block": run}) if self.previous is not None else run(args)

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


class RampAttention:
    """An attention override applying each anchor's strength as an exact per-group mass.

    Attributes:
        anchors: Anchor specs.
        previous: The override already on the model, or None.
        scale: ``share`` or ``multiplier``.
        full_at: Share at which a reference reads as fully present.
        fast: Whether a sparse step carries the anchors as one key bias.
    """

    def __init__(self, anchors, previous=None, scale: str = "share", full_at: float = 1.0,
                 sparse: str = "accurate", from_conditioning: bool = False):
        self.anchors = list(anchors)
        self.from_conditioning = bool(from_conditioning)
        self.previous = previous
        self.scale = scale
        self.full_at = float(full_at)
        self.fast = sparse == "fast"
        self._reported = set()

    def wrapper(self, executor, x, timestep, context, transformer_options, *args, **kwargs):
        """A diffusion model wrapper keeping RAMP in front of later attention patches for one call."""
        anchors = self.anchors + (list(kwargs.get(ANCHORS_KEY) or ()) if self.from_conditioning else [])
        if self.from_conditioning and not any(ever_active(spec) for spec in anchors):
            return executor(x, timestep, context, transformer_options, *args, **kwargs)
        if any(ever_active(spec) for spec in anchors):
            _refuse_conflicts(conflicts(transformer_options))
        model = executor.class_obj
        state = {"payload": kwargs.get("minimax_payload") or {}, "model": model, "anchors": anchors}
        saved = {key: transformer_options[key] for key in (OVERRIDE_KEY, "patches_replace") if key in transformer_options}
        override = transformer_options.get(OVERRIDE_KEY)
        if override is not self:
            if override is not None and getattr(override, "previous", None) is not self:
                state["previous"] = override
                # Stem weights are applied together with RAMP's strengths, so only another patch is worth saying.
                if not hasattr(override, "with_ramp"):
                    self._report(("override",), "H3 RAMP: a node after H3 Apply RAMP replaced the attention patch, "
                                                "so RAMP runs in front of it.")
            transformer_options[OVERRIDE_KEY] = self
        blocks = getattr(model, "blocks", None)
        if blocks is not None:
            replace = dict(transformer_options.get("patches_replace") or {})
            dit = dict(replace.get("dit") or {})
            for index, block in enumerate(blocks):
                dit[("double_block", index)] = _RampBlock(self, block, dit.get(("double_block", index)))
            replace["dit"] = dit
            transformer_options["patches_replace"] = replace
        transformer_options[CONTEXT_KEY] = state
        try:
            return executor(x, timestep, context, transformer_options, *args, **kwargs)
        finally:
            for key in (OVERRIDE_KEY, "patches_replace"):
                if key in saved:
                    transformer_options[key] = saved[key]
                else:
                    transformer_options.pop(key, None)
            state = transformer_options.pop(CONTEXT_KEY, None)
            if state is not None:
                with _outside_allocation_graph():
                    state.clear()
                    del state

    def _previous(self, kwargs):
        """The override RAMP runs in front of on this call."""
        context = (kwargs.get("transformer_options") or {}).get(CONTEXT_KEY)
        if context is not None and "previous" in context:
            return context["previous"]
        return self.previous

    def _report(self, key, message, *fmt):
        """Log ``message`` once per ``key``."""
        if key not in self._reported:
            self._reported.add(key)
            logger.warning(message, *fmt)

    def _plan(self, transformer_options, q_len: int, k_len: int, device):
        """The prepared bias for one call, cached per layout, step, branch and key count, or None."""
        context = transformer_options.get(CONTEXT_KEY)
        layout = transformer_options.get("minimax_h3_layout")
        if context is not None and layout is None:
            self._report(("no layout",), "H3 RAMP: this ComfyUI does not share H3's sequence layout with attention "
                                         "patches, so the strengths are skipped. Update ComfyUI.")
        if context is None or layout is None or layout.seq_len != q_len:
            return None
        uncond = 1 in (transformer_options.get("cond_or_uncond") or ())
        progress = sampling_progress(transformer_options)
        index = list(getattr(transformer_options.get("context_window"), "index_list", None) or ())
        tile = transformer_options.get(TILE_KEY)
        span = (index[0], index[-1], len(index)) if index else None
        place = (tile["frames"], tile["heights"], tile["widths"]) if isinstance(tile, dict) else None
        key = (layout.signature, layout.seq_len, progress, uncond, k_len, span, place)
        cache = context.setdefault("plans", {})
        if key in cache:
            return cache[key]
        payload = context["payload"]
        anchors = context.get("anchors", self.anchors)
        tags = payload.get("text_token_tags")
        keys = None
        segments = layout.segments
        if k_len != q_len:
            cached = _cached_keys(transformer_options, layout, k_len)
            if cached is None:
                self._report(("keys", q_len, k_len),
                             "H3 RAMP: an attention call holds %d keys for %d queries and no node on the model "
                             "says where the extra keys come from, so RAMP leaves those calls as they are.",
                             k_len, q_len)
                cache[key] = None
                return None
            segments, remap = cached
            keys = (k_len, remap)
        try:
            groups, vision_ok = reference_groups(segments, payload.get("refs"), tags)
            if any(spec.get("reference") == GUIDE for spec in anchors):
                groups.update(guide_groups(segments, payload.get("keyframes"), anchors,
                                           transformer_options.get("context_window")))
            windowed = transformer_options.get("context_window") is not None
            for spec in anchors:
                if spec["reference"] == GUIDE and windowed:
                    continue
                if (spec["reference"], spec["index"]) not in groups:
                    self._report(("missing", spec["reference"], spec["index"]),
                                 "H3 RAMP: <%s %d> is not attached to this prompt, so its RAMP Reference is skipped.",
                                 spec["reference"], spec["index"])
            if not vision_ok and any(spec["body"] != "latent" for spec in anchors):
                self._report(("vision", layout.signature),
                             "H3 RAMP: the prompt's vision tokens could not be matched to the references, so "
                             "RAMP acts on the reference latents only. The conditioning must come from MiniMax "
                             "H3 Reference To Video or a node that attaches references in its order.")
            placement = _placement(transformer_options, layout.signature[1], layout.signature[4], self._report)
            bias = build_bias(layout.segments, layout.signature, groups, vision_ok, tags, anchors, progress,
                              uncond, self.full_at, keys, placement)
        except AnchorLayoutError as error:
            self._report(("layout", layout.signature, k_len), "H3 RAMP: %s, so RAMP leaves these calls as they are.",
                         error)
            cache[key] = None
            return None
        plan = None
        if bias is not None:
            with _outside_allocation_graph():
                plan = prepare(bias[0], bias[1], device, share=self.scale == "share")
                if self.fast and keys is None:
                    spark_key_bias(plan, conditioning_rows(layout.segments))
        cache[key] = plan
        return plan

    def _preferred(self, transformer_options):
        """The attention function the model chose for the current block, or None."""
        context = transformer_options.get(CONTEXT_KEY)
        index = transformer_options.get("block_index")
        if context is None or index is None:
            return None
        blocks = getattr(context["model"], "blocks", None)
        if blocks is None or index >= len(blocks):
            return None
        preferred = getattr(getattr(blocks[index], "attn", None), "comfy_attention", None)
        return getattr(preferred, "function", None)

    def _passthrough(self, args, kwargs):
        """The call as it would run without RAMP."""
        import comfy.ldm.modules.attention as comfy_attention

        previous = self._previous(kwargs)
        if previous is not None:
            if hasattr(previous, "container_function"):
                return previous.container_function(*args, **kwargs)
            tensors = tuple(c.take() for c in args[:3]) + tuple(args[3:])
            return previous(comfy_attention.optimized_attention, *tensors, **kwargs)
        preferred = self._preferred(kwargs.get("transformer_options") or {})
        if preferred is not None:
            return preferred(*args, **kwargs)
        return comfy_attention.optimized_attention(*args, **kwargs)

    def _active_plan(self, q, k, kwargs):
        """The prepared bias for a call RAMP can act on, or None."""
        if q.dim() != 4 or not kwargs.get("skip_reshape") or kwargs.get("mask") is not None:
            return None
        return self._plan(kwargs.get("transformer_options") or {}, q.shape[-2], k.shape[-2], q.device)

    def _spark(self, native, kwargs, q, k):
        """Spark-Attn for an anchored step under sparse attention, or None."""
        options = kwargs.get("transformer_options") or {}
        layout = options.get("minimax_h3_layout")
        sparse = options.get(SPARSE_KEY) or backend_kind(native) == "sparse"
        if (sparse and layout is not None and q.shape[2] == k.shape[2] and q.shape[2] >= SPARK_MIN_TOKENS
                and spark_available(q.device, q.shape[-1])):
            return spark_attention(conditioning_rows(layout.segments))
        return None

    def _biased(self, q, k, v, plan, native, kwargs):
        """The biased attention, with the path it took logged once."""
        patch = self._spark(native, kwargs, q, k)
        out = biased_attention(q, k, v, plan, native=native, kind=backend_kind(native), patch=patch, fast=self.fast)
        through = plan.get("path")
        if patch is not None and through in SPARK_ROUTES:
            through = patch.label + SPARK_ROUTES[through]
        report = ("path", through, backend_id(native))
        if report not in self._reported:
            self._reported.add(report)
            logger.info("H3 RAMP: attention through %s, ComfyUI's attention %s.", through, report[2])
        return out

    def container_function(self, *args, **kwargs):
        """Answers a call holding q, k and v in attention containers."""
        import comfy.ldm.modules.attention as comfy_attention

        plan = self._active_plan(args[0].peek(), args[1].peek(), kwargs)
        if plan is None:
            return self._passthrough(args, kwargs)
        q, k, v = (c.take() for c in args[:3])
        joined = self._with_stems(q, k, v, plan, kwargs)
        if joined is not None:
            return joined
        native = self._preferred(kwargs.get("transformer_options") or {}) or comfy_attention.optimized_attention
        return self._biased(q, k, v, plan, native, kwargs)

    def __call__(self, func, *args, **kwargs):
        """Answers a call holding q, k and v as tensors."""
        plan = self._active_plan(args[0], args[1], kwargs)
        if plan is None:
            previous = self._previous(kwargs)
            if previous is not None:
                return previous(func, *args, **kwargs)
            return func(*args, **kwargs)
        joined = self._with_stems(args[0], args[1], args[2], plan, kwargs)
        if joined is not None:
            return joined
        return self._biased(args[0], args[1], args[2], plan, func, kwargs)

    def _with_stems(self, q, k, v, plan, kwargs):
        """The call with stem weights placed behind RAMP applied together with its strengths, or None."""
        previous = self._previous(kwargs)
        return previous.with_ramp(q, k, v, plan, kwargs) if hasattr(previous, "with_ramp") else None


def conflicts(transformer_options) -> list:
    """Names of the nodes on a model whose attention RAMP cannot reach."""
    options = transformer_options or {}
    found = set()
    for patch in (options.get("patches_replace") or {}).get("dit", {}).values():
        seen = 0
        while patch is not None and seen < 64:
            name = CONFLICT_BLOCKS.get(type(patch).__module__.rsplit(".", 1)[-1])
            if name:
                found.add(name)
            patch = getattr(patch, "previous", None)
            seen += 1
    override, seen = options.get(OVERRIDE_KEY), 0
    while override is not None and seen < 64:
        module = (getattr(override, "__module__", None) or type(override).__module__).rsplit(".", 1)[-1]
        if module in CONFLICT_OVERRIDES:
            found.add(CONFLICT_OVERRIDES[module])
        override = getattr(override, "previous", None)
        seen += 1
    return sorted(found)


def _refuse_conflicts(names: list) -> None:
    """Raise for nodes whose attention RAMP cannot reach."""
    if names:
        raise ValueError(
            f"H3 Apply RAMP cannot act on a model that also has {' and '.join(names)}: that node runs its own "
            f"attention on the blocks it covers, so the RAMP strengths would be dropped there. Take one of "
            f"the two off the model, or set every RAMP Reference to strength 1.")


def apply(model, anchors, scale: str = "share", full_at: float = 0.25, sparse: str = "accurate",
          from_conditioning: bool = False):
    """A copy of a MiniMax H3 model with each anchor's attention strength applied.

    Args:
        model: The ``ModelPatcher`` to patch.
        anchors: Anchor specs, each carrying its ``branches``.
        scale: ``share`` or ``multiplier``.
        full_at: Share at which a reference reads as fully present.
        sparse: One of :data:`SPARSE_MODES`.
        from_conditioning: Also read the anchors a prompt carries under :data:`ANCHORS_KEY`.

    Returns:
        The patched clone. A second call merges its anchors into the first's, with its scale and full_at.

    Raises:
        ValueError: The model is not MiniMax H3, or carries a node whose attention RAMP cannot reach.
    """
    import comfy.patcher_extension

    try:
        from comfy.ldm.minimax.model import MiniMaxH3Model
    except ImportError as error:
        raise ValueError("H3 Apply RAMP needs a ComfyUI with MiniMax H3 support; update ComfyUI.") from error
    if not isinstance(model.get_model_object("diffusion_model"), MiniMaxH3Model):
        raise ValueError("H3 Apply RAMP takes a MiniMax H3 model. Connect the output of the loader that loads "
                         "the H3 transformer, after any LoRA.")
    patched = model.clone()
    options = dict(patched.model_options.get("transformer_options", {}))
    previous = options.get(OVERRIDE_KEY)
    specs = list(anchors)
    if isinstance(previous, RampAttention):
        specs = previous.anchors + specs
        from_conditioning = from_conditioning or previous.from_conditioning
        previous = previous.previous
    if any(ever_active(spec) for spec in specs):
        _refuse_conflicts(conflicts(options))
    attention = RampAttention(specs, previous, scale, full_at, sparse, from_conditioning)
    options[OVERRIDE_KEY] = attention
    patched.model_options["transformer_options"] = options
    patched.remove_wrappers_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, CONTEXT_KEY)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, CONTEXT_KEY, attention.wrapper)
    return patched


class _Anchors(tuple):
    """A prompt's anchors, equal only to themselves so prompts with different ones are never batched together."""

    def __eq__(self, other):
        return self is other

    def __ne__(self, other):
        return self is not other

    __hash__ = object.__hash__


def mark(conditioning, anchors):
    """A conditioning carrying its own reference strengths for a model patched with ``from_conditioning``.

    Args:
        conditioning: The conditioning.
        anchors: Anchor specs, as H3 RAMP Reference builds them.

    Returns:
        The conditioning with the anchors on every entry, or unchanged when none acts.
    """
    if not conditioning or not any(ever_active(spec) for spec in anchors):
        return conditioning
    import comfy.conds

    held = _Anchors(anchors)
    marked = []
    for tensor, options in conditioning:
        options = dict(options)
        options[ANCHORS_KEY] = held
        conds = dict(options.get("model_conds") or {})
        conds[ANCHORS_KEY] = comfy.conds.CONDConstant(held)
        options["model_conds"] = conds
        marked.append([tensor, options])
    return marked


def settings(text: str, where: str) -> dict | None:
    """A reference's settings written as ``strength=0.5, clip_end=0.6``, with the rest at their defaults.

    Args:
        text: The settings, comma or line separated.
        where: What carries them, for an error.

    Returns:
        ``strength``, ``late_strength``, ``binding``, ``body``, ``clip_start``, ``clip_end`` and
        ``outside_strength``, or None for empty text.

    Raises:
        ValueError: A name is not a setting, or a value is out of range.
    """
    parts = [part.strip() for part in str(text or "").replace("\n", ",").split(",") if part.strip()]
    if not parts:
        return None
    found = {"strength": 1.0, "late_strength": None, "binding": 1.0, "body": "both", "clip_start": 0.0,
             "clip_end": 1.0, "outside_strength": 1.0}
    for part in parts:
        name, _, value = (bit.strip().lower() for bit in part.partition("="))
        allowed = SETTINGS.get(name)
        if allowed is None or not value:
            raise ValueError(f"{where} sets `{part}`; write `name=value` with one of {', '.join(SETTINGS)}")
        if isinstance(allowed[0], str):
            if value not in allowed:
                raise ValueError(f"{where} sets {name} to `{value}`; use {', '.join(allowed)}")
            found[name] = value
            continue
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"{where} sets {name} to `{value}`, which is not a number") from None
        if not allowed[0] <= number <= allowed[1]:
            raise ValueError(f"{where} sets {name} to {number:g}; use {allowed[0]:g} to {allowed[1]:g}")
        found[name] = number
    if found["late_strength"] is None:
        found["late_strength"] = found["strength"]
    found["clip_start"], found["clip_end"] = sorted((found["clip_start"], found["clip_end"]))
    return found


def describe(conditioning, anchors) -> list:
    """One line per reference the conditioning attaches, and one per anchor naming none of them.

    Args:
        conditioning: A ComfyUI conditioning list, or None.
        anchors: Anchor specs.

    Returns:
        Lines of text; empty where the conditioning carries no references.
    """
    if not conditioning:
        return []
    cond, extra = conditioning[0][0], conditioning[0][1]
    refs = extra.get("minimax_refs") or []
    tags = extra.get("minimax_token_tags")
    guides = [kf for kf in extra.get("minimax_keyframes") or () if isinstance(kf, dict) and kf.get("latent") is not None]
    guide_lines = []
    for spec in anchors:
        if spec.get("reference") != GUIDE:
            continue
        ordinal = int(spec["index"])
        if ordinal > len(guides):
            guide_lines.append(f"<Guide {ordinal}>: not among this prompt's {len(guides)} guide frames, so it is skipped")
            continue
        frame = guides[ordinal - 1].get("resolved_frame_index", 0)
        guide_lines.append(f"<Guide {ordinal}>: frame {frame}; strength {spec['strength']:g}, outside "
                           f"{spec['outside_strength']:g}, clip {spec['clip_start']:.3f} to {spec['clip_end']:.3f}"
                           + ("" if spec.get("mask") is None else ", masked"))
    if not refs:
        return guide_lines
    try:
        from comfy.ldm.minimax.model import PackedLayout

        layout = PackedLayout(int(cond.shape[1]), 2, 2, 2, 1, refs=refs)
        groups, vision_ok = reference_groups(layout.segments, refs, tags)
    except (AnchorLayoutError, ImportError, KeyError, TypeError) as error:
        return [f"The references could not be placed: {error}."]
    named = {(spec["reference"], spec["index"]): spec for spec in anchors if spec.get("reference") != GUIDE}
    lines = list(guide_lines)
    for (kind, ordinal), group in groups.items():
        latent = sum(b - a for a, b in group["latent"])
        vision = sum(b - a for a, b in group["vision"])
        spec = named.get((kind, ordinal))
        if spec is None:
            setting = "stock"
        else:
            setting = f"strength {spec['strength']:g}"
            if spec["late_strength"] != spec["strength"]:
                setting += f" to {spec['late_strength']:g}"
            setting += f", binding {spec['binding']:g}, {spec['body']}"
            if spec.get("reference_mask") is not None:
                try:
                    part, seen = masked_rows(group, spec["reference_mask"], group["vision"] if vision_ok else [])
                    setting += (f", on {sum(b - a for a, b in part)} latent rows and "
                                f"{sum(b - a for a, b in seen)} vision tokens inside the reference mask")
                except (AnchorLayoutError, ImportError) as error:
                    setting += f", reference mask not placed: {error}"
        lines.append(f"<{kind} {ordinal}>: {latent} latent rows, {vision} vision tokens; {setting}")
    for key, spec in named.items():
        if key not in groups:
            lines.append(f"<{key[0]} {key[1]}>: not attached to this prompt, so its RAMP Reference is skipped")
    if not vision_ok:
        lines.append("The prompt's vision tokens do not match the references, so RAMP reaches the latents only.")
    return lines
