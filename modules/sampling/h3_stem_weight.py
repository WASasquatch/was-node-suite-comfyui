"""Attention weights for conditioning stems placed in a MiniMax H3 prompt.

Weight ``w`` adds ``ln(w)`` to the stem's logits and boost ``b`` extrapolates past it. A curved stem
is blended in per frame from a call without it.
"""

from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import numpy as np
import torch

from .. import log

__all__ = ["COND_KEY", "CURVES", "MAX_WEIGHT", "StemWeightAttention", "apply", "curve_value", "keys_levels", "mark",
           "with_keys"]

logger = log.get_logger("sampling.h3_stem_weight")

#: Conditioning option and model condition carrying a prompt's weighted rows.
COND_KEY = "was_h3_stem_weights"

#: Transformer option holding one call's weighted rows.
CONTEXT_KEY = "was_h3_stem_weight_call"

#: Transformer option naming the rows a call applies, by index; every row when absent.
ACTIVE_KEY = "was_h3_stem_weight_active"

#: Transformer option naming rows a call leaves out of attention altogether, by index.
MUTED_KEY = "was_h3_stem_weight_muted"

#: Transformer option holding a call's place in the sampling steps, 0 at the first and 1 at the last.
PROGRESS_KEY = "was_h3_stem_weight_progress"

#: Wrapper keys of the diffusion model wrapper and the model call wrapper.
WRAPPER_KEY = "was_h3_stem_weight"
CURVE_WRAPPER_KEY = "was_h3_stem_weight_curves"

OVERRIDE_KEY = "optimized_attention_override"

#: Largest weight a stem takes.
MAX_WEIGHT = 32.0

#: Curves a weight and boost follow over the clip; ``keys`` reads the beat keys or beat curve wired in.
CURVES = ("constant", "rise", "fall", "early", "late", "bell", "keys")

#: Most points a drawn curve holds.
MAX_POINTS = 16


def curve_value(curve, progress: np.ndarray, frame: np.ndarray) -> np.ndarray:
    """A curve's level, 0 to 1, at clip progress 0 to 1 and pixel frame.

    Args:
        curve: A name from :data:`CURVES`, drawn points as ``0/0,0.5/1,1/0.4``, or per-frame levels at 24 fps.
        progress: Share of the clip, 0 at its first frame and 1 at its last.
        frame: The pixel frame.

    Raises:
        ValueError: The curve is ``keys`` and no levels replaced it.
    """
    p = np.clip(progress, 0.0, 1.0)
    if curve == "keys":
        raise ValueError("a stem follows the `keys` curve but no beat keys reached it; wire beat keys or a beat "
                         "curve into keys on the node that encodes the prompt")
    if isinstance(curve, (tuple, list)):
        levels = np.asarray(curve, dtype=np.float64)
        return np.clip(np.interp(frame, np.arange(levels.size), levels), 0.0, 1.0) if levels.size else np.ones_like(p)
    if isinstance(curve, str) and "/" in curve:
        xs, ys = zip(*((float(a), float(b)) for a, b in (pair.split("/") for pair in curve.split(","))))
        return np.clip(np.interp(p, xs, ys), 0.0, 1.0)
    return {
        "rise": p,
        "fall": 1.0 - p,
        "early": np.maximum(0.0, 1.0 - 2.0 * p),
        "late": np.maximum(0.0, 2.0 * p - 1.0),
        "bell": 1.0 - np.abs(2.0 * p - 1.0),
    }.get(curve or "constant", np.ones_like(p))


def mark(conditioning, rows):
    """A conditioning carrying weighted prompt rows for the model call.

    Args:
        conditioning: The conditioning, one entry per prompt.
        rows: ``(first, stop, weight[, boost[, curve[, sharp[, taper[, start, end]]]]])`` per block; blocks at
            weight, boost and sharpness 1 with no curve are left out.

    Returns:
        The conditioning with the rows on every entry, or unchanged when ``rows`` is empty.
    """
    full = ((int(r[0]), int(r[1]), float(r[2]), float(r[3]) if len(r) > 3 else 1.0, r[4] if len(r) > 4 else "",
             float(r[5]) if len(r) > 5 else 1.0, float(r[6]) if len(r) > 6 else 0.0,
             float(r[7]) if len(r) > 7 else 0.0, float(r[8]) if len(r) > 8 else 1.0) for r in rows)
    rows = tuple(r for r in full if r[1] > r[0] and (r[2] != 1.0 or r[3] != 1.0 or r[5] != 1.0 or r[4]))
    if not rows:
        return conditioning
    import comfy.conds

    marked = []
    for tensor, options in conditioning:
        options = dict(options)
        options[COND_KEY] = rows
        conds = dict(options.get("model_conds") or {})
        conds[COND_KEY] = comfy.conds.CONDConstant(rows)
        options["model_conds"] = conds
        marked.append([tensor, options])
    return marked


def with_keys(conditioning, levels):
    """A conditioning whose ``keys`` curves follow per-frame levels.

    Args:
        conditioning: The conditioning, possibly carrying weighted rows.
        levels: Levels at 24 fps, 0 to 1, or None.

    Returns:
        The conditioning with every ``keys`` curve replaced by the levels.

    Raises:
        ValueError: A stem follows ``keys`` and no levels are given.
    """
    if not conditioning:
        return conditioning
    rows = conditioning[0][1].get(COND_KEY) or ()
    if not any(len(r) > 4 and r[4] == "keys" for r in rows):
        return conditioning
    if levels is None:
        raise ValueError("a stem follows the `keys` curve; wire beat keys or a beat curve into keys, or name another "
                         f"curve ({', '.join(c for c in CURVES if c != 'keys')})")
    held = tuple(float(v) for v in np.clip(np.asarray(levels, dtype=np.float64), 0.0, 1.0))
    return mark(conditioning, [r[:4] + (held,) + tuple(r[5:]) if len(r) > 4 and r[4] == "keys" else r for r in rows])


def keys_levels(conditioning):
    """The per-frame levels a conditioning's ``keys`` curves were given, or None."""
    rows = (conditioning[0][1].get(COND_KEY) or ()) if conditioning else ()
    return next((r[4] for r in rows if len(r) > 4 and isinstance(r[4], tuple)), None)


class _Plan:
    """Key groups of one call: the unweighted keys, and per group its rows, log weight, boost and sharpness."""

    def __init__(self, free, groups):
        self.free = free
        self.groups = groups


class StemWeightAttention:
    """The attention override applying stem weights to the calls that carry them."""

    def wrapper(self, executor, x, timestep, context, transformer_options, *args, **kwargs):
        """A diffusion model wrapper putting this override in front for a call whose prompt has weights."""
        rows = kwargs.get(COND_KEY)
        active = transformer_options.get(ACTIVE_KEY)
        if rows and active is not None:
            muted = transformer_options.get(MUTED_KEY) or ()
            rows = tuple(rows[i] for i in active) + tuple(rows[i][:2] + (0.0,) + rows[i][3:] for i in muted)
        if not rows:
            return executor(x, timestep, context, transformer_options, *args, **kwargs)
        saved = transformer_options.get(OVERRIDE_KEY)
        # A chosen kernel and H3 RAMP's reference strengths combine with stem weights; nothing else does.
        if saved is not None and saved is not self and not inspect.isfunction(saved) and not _is_ramp(saved):
            module = (getattr(saved, "__module__", None) or type(saved).__module__).rsplit(".", 1)[-1]
            raise ValueError(
                f"this MiniMax H3 prompt weights a stem, and the model also carries a node ({module}) that "
                f"reweights the same prompt attention, so one would undo the other. Set the stem weights to 1, "
                f"or take that node off the model"
            )
        transformer_options[OVERRIDE_KEY] = self
        transformer_options[CONTEXT_KEY] = {"rows": tuple(rows), "plans": {},
                                            "previous": saved if saved is not self else None}
        try:
            return executor(x, timestep, context, transformer_options, *args, **kwargs)
        finally:
            if saved is None:
                transformer_options.pop(OVERRIDE_KEY, None)
            else:
                transformer_options[OVERRIDE_KEY] = saved
            transformer_options.pop(CONTEXT_KEY, None)

    def _plan(self, options, seq: int, device) -> _Plan | None:
        state = options.get(CONTEXT_KEY)
        layout = options.get("minimax_h3_layout")
        if state is None or layout is None or layout.seq_len != seq:
            return None
        key = (layout.seq_len, str(device))
        if key in state["plans"]:
            return state["plans"][key]
        text = next(((a, b) for a, b, kind in layout.segments if kind == "text"), None)
        if text is None:
            return None
        first, stop = text
        progress = float(options.get(PROGRESS_KEY) or 0.0)
        weighted = torch.zeros(seq, dtype=torch.bool)
        groups = []
        for row in state["rows"]:
            a, b, w = row[:3]
            boost = float(row[3]) if len(row) > 3 else 1.0
            sharp = float(row[5]) if len(row) > 5 else 1.0
            taper = float(row[6]) if len(row) > 6 else 0.0
            a, b = first + max(0, a), min(stop, first + b)
            if b <= a:
                continue
            weighted[a:b] = True
            level = 1.0 - taper * progress
            if w > 0:
                groups.append((torch.arange(a, b, device=device), level * math.log(w), 1.0 + (boost - 1.0) * level,
                               sharp))
        plan = _Plan((~weighted).nonzero().flatten().to(device), groups)
        state["plans"][key] = plan
        return plan

    def _active(self, q, k, kwargs) -> _Plan | None:
        if q.dim() != 4 or not kwargs.get("skip_reshape") or kwargs.get("mask") is not None or q.shape[2] != k.shape[2]:
            return None
        from .h3_prompt_relay import _outside_allocation_graph

        with _outside_allocation_graph():
            return self._plan(kwargs.get("transformer_options") or {}, q.shape[2], q.device)

    def _run(self, q, k, v, plan: _Plan, kwargs, ramp=None):
        from .h3_prompt_relay import _head_chunk, _lse

        scale = kwargs.get("scale") or q.shape[-1] ** -0.5
        b, heads, seq, dim = q.shape
        work = torch.float32
        out = torch.empty_like(q)
        pieces = _ramp_pieces(ramp, plan, k.shape[2]) if ramp is not None else None
        chunk = _head_chunk(heads, b * seq * dim * (v.element_size() * (4 + (len(pieces[0]) if pieces else 0)) + 8))
        for h0 in range(0, heads, chunk):
            h1 = min(heads, h0 + chunk)
            qh, kh, vh = q[:, h0:h1], k[:, h0:h1], v[:, h0:h1]
            if pieces is not None:
                out[:, h0:h1] = _ramp_stems(qh, kh, vh, plan, pieces, scale, work).to(q.dtype)
                continue
            acc, lse = _lse(qh, kh.index_select(2, plan.free), vh.index_select(2, plan.free), scale)
            acc, lse = acc.to(work), lse.to(work)
            for rows, bias, boost, sharp in plan.groups:
                kr, vr = kh.index_select(2, rows), vh.index_select(2, rows)
                part, part_lse = _lse(qh, kr, vr, scale)
                if sharp != 1.0:
                    # The weight sets the stem's share; sharpness only moves it onto its best matching words.
                    part = _lse(qh, kr, vr, scale * sharp)[0]
                part_lse = part_lse.to(work) + bias
                total = torch.logaddexp(lse, part_lse)
                merged = acc * (lse - total).exp()[..., None] + part.to(work) * (part_lse - total).exp()[..., None]
                # A boost moves past the merge, away from the attention without this group's keys.
                acc = merged if boost == 1.0 else acc + boost * (merged - acc)
                lse = total
            out[:, h0:h1] = acc.to(q.dtype)
        if kwargs.get("skip_output_reshape"):
            return out
        return out.transpose(1, 2).reshape(b, seq, -1)

    @staticmethod
    def _previous(kwargs):
        """The attention override the model carried before this one, such as a chosen kernel, or None."""
        return ((kwargs.get("transformer_options") or {}).get(CONTEXT_KEY) or {}).get("previous")

    def _ramp_plan(self, q, k, kwargs):
        """H3 RAMP's reference strengths for this call, when RAMP sits behind this override, or None."""
        previous = self._previous(kwargs)
        return previous._active_plan(q, k, kwargs) if _is_ramp(previous) else None

    def with_ramp(self, q, k, v, ramp, kwargs):
        """The call with H3 RAMP's reference strengths and these stem weights together, or None without stems."""
        plan = self._active(q, k, kwargs)
        return None if plan is None else self._run(q, k, v, plan, kwargs, ramp)

    def __call__(self, func, *args, **kwargs):
        """Answers a call holding q, k and v as tensors."""
        plan = self._active(args[0], args[1], kwargs)
        if plan is not None:
            return self._run(args[0], args[1], args[2], plan, kwargs, self._ramp_plan(args[0], args[1], kwargs))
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
        return self._run(q, k, v, plan, kwargs, self._ramp_plan(q, k, kwargs))


def _is_ramp(override) -> bool:
    """Whether an attention override is H3 RAMP's."""
    return override is not None and type(override).__name__ == "RampAttention" and hasattr(override, "_active_plan")


def _ramp_pieces(ramp: dict, plan: _Plan, keys: int):
    """H3 RAMP's key groups split by stem, as ``(pieces, biases, share)``; a piece is ``(group, stem, rows)``, stem -1 for none."""
    device = plan.free.device
    stem_of = torch.full((keys,), -2, dtype=torch.long, device=device)
    stem_of[plan.free] = -1
    for at, (rows, _, _, _) in enumerate(plan.groups):
        stem_of[rows] = at
    pieces, kept = [], []
    for g, idx in enumerate(ramp["groups"]):
        idx = idx.to(device)
        owners = stem_of[idx]
        found = False
        for owner in torch.unique(owners[owners >= -1]).tolist():
            rows = idx[owners == owner]
            if rows.numel():
                pieces.append((len(kept), int(owner), rows))
                found = True
        if found:
            kept.append(g)
    return pieces, ramp["biases"][kept], bool(ramp.get("share", False))


def _ramp_stems(q, k, v, plan: _Plan, pieces, scale, work):
    """Attention with H3 RAMP's group strengths applied first and the stem weights, sharpness and boosts after."""
    from .h3_prompt_relay import _lse
    from .h3_ramp import merge_weights

    parts, biases, share = pieces
    outs, levels = [], []
    for _, _, rows in parts:
        o, lse = _lse(q, k.index_select(2, rows), v.index_select(2, rows), scale)
        outs.append(o.to(work))
        levels.append(lse.to(work))
    count = biases.shape[0]
    group_lse = torch.stack([torch.logsumexp(torch.stack([levels[i] for i, (g, _, _) in enumerate(parts) if g == at]), 0)
                             for at in range(count)])
    weights = merge_weights(group_lse, biases.to(work).view(count, 1, 1, -1), share)
    shares = weights.clamp_min(torch.finfo(work).tiny).log()
    # Each piece holds its group's share in proportion to the keys' own mass within the group.
    mass = [shares[g] + levels[i] - group_lse[g] for i, (g, _, _) in enumerate(parts)]

    def blend(chosen):
        total = torch.logsumexp(torch.stack([mass[i] for i in chosen]), 0)
        mixed = sum((mass[i] - total).exp()[..., None] * outs[i] for i in chosen)
        return mixed, total

    free = [i for i, (_, stem, _) in enumerate(parts) if stem == -1]
    if free:
        acc, lse = blend(free)
    else:
        acc = torch.zeros_like(outs[0])
        lse = torch.full_like(levels[0], float("-inf"))
    for at, (_, bias, boost, sharp) in enumerate(plan.groups):
        chosen = [i for i, (_, stem, _) in enumerate(parts) if stem == at]
        if not chosen:
            continue
        part, part_lse = blend(chosen)
        if sharp != 1.0:
            sharpened = [_lse(q, k.index_select(2, parts[i][2]), v.index_select(2, parts[i][2]), scale * sharp)[0].to(work)
                         for i in chosen]
            total = torch.logsumexp(torch.stack([mass[i] for i in chosen]), 0)
            part = sum((mass[i] - total).exp()[..., None] * o for i, o in zip(chosen, sharpened))
        part_lse = part_lse + bias
        total = torch.logaddexp(lse, part_lse)
        merged = acc * (lse - total).exp()[..., None] + part * (part_lse - total).exp()[..., None]
        acc = merged if boost == 1.0 else acc + boost * (merged - acc)
        lse = total
    return acc


def _frame_levels(curve, video, transformer_options, start: float = 0.0, end: float = 1.0) -> np.ndarray:
    """A curve's level per pixel frame of the whole clip this call belongs to, run between two shares of it."""
    from .h3_dials import _latent_starts

    tokens = int(video.shape[2])
    window = transformer_options.get("context_window")
    index = list(getattr(window, "index_list", None) or ())
    total = (int(getattr(window, "total_frames", 0) or 0) or tokens) if index else tokens
    frames = int(_latent_starts(total)[-1])
    at = np.arange(frames, dtype=np.float64)
    progress = np.clip((at / max(1, frames - 1) - start) / max(1e-6, end - start), 0.0, 1.0)
    return curve_value(curve, progress, at).astype(np.float32)


def _curve_wrapper(executor, x, sigma, c_concat, c_crossattn, control, transformer_options, **kwargs):
    """Run a call whose prompt has curved stems as one pass per curve, blended in frame by frame."""
    rows = kwargs.get(COND_KEY) or ()
    if any(len(row) > 6 and row[6] for row in rows):
        from .h3_dials import _position

        step, frac, count = _position(transformer_options, sigma)
        transformer_options = dict(transformer_options)
        transformer_options[PROGRESS_KEY] = min(1.0, (step + frac) / max(1, count - 1))
    curved: dict = {}
    for i, row in enumerate(rows):
        if len(row) > 4 and row[4]:
            window = (float(row[7]), float(row[8])) if len(row) > 8 else (0.0, 1.0)
            curved.setdefault((row[4], window), []).append(i)
    if not curved:
        return executor(x, sigma, c_concat, c_crossattn, control, transformer_options, **kwargs)
    from .h3_dials import _streams, _weights

    plain = [i for i, row in enumerate(rows) if not (len(row) > 4 and row[4])]

    every = [i for members in curved.values() for i in members]

    def run(active):
        options = dict(transformer_options)
        options[ACTIVE_KEY] = tuple(active)
        options[MUTED_KEY] = tuple(i for i in every if i not in active)
        return executor(x, sigma, c_concat, c_crossattn, control, options, **kwargs)

    shapes = kwargs.get("latent_shapes")
    out0 = run(plain)
    first = _streams(out0, shapes)
    acc = [s.clone() for s in first]
    for (curve, window), members in curved.items():
        levels = _frame_levels(curve, first[0], transformer_options, *window)
        entry = SimpleNamespace(curve=levels, mask=None, start_frame=0, audio="follow", _cells={})
        video_w, audio_w = _weights(entry, first[0], first[1] if len(first) > 1 else None, transformer_options)
        if not bool(video_w.any()) and (audio_w is None or not bool(audio_w.any())):
            continue
        got = _streams(run(plain + members), shapes)
        acc[0] = acc[0] + video_w * (got[0] - first[0])
        if audio_w is not None and len(acc) > 1:
            acc[1] = acc[1] + audio_w * (got[1] - first[1])
    if len(acc) > 1:
        import comfy.utils

        return comfy.utils.pack_latents(acc)[0]
    return acc[0]


def apply(model):
    """A copy of a MiniMax H3 model that honours stem weights in the prompts it is given.

    Args:
        model: The ``ModelPatcher``, or None.

    Returns:
        The patched clone, the model itself when it already carries the weights, or None for None.
    """
    if model is None:
        return None
    import comfy.patcher_extension

    kind = comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL
    if model.get_wrappers(kind, WRAPPER_KEY):
        return model
    patched = model.clone()
    patched.add_wrapper_with_key(kind, WRAPPER_KEY, StemWeightAttention().wrapper)
    patched.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.APPLY_MODEL, CURVE_WRAPPER_KEY, _curve_wrapper)
    return patched
