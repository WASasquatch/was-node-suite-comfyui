"""Spark-Attn for MiniMax H3: block-sparse attention over video tiles grouped by content.

Each query tile reads its top tiles exactly and the rest through one summary key each, on flex
attention or comfy_kitchen's Sol-Attn kernel. Tensors are ``(heads, tokens, head_dim)``.
"""

from __future__ import annotations

import math

from .. import log

__all__ = ["AUTO", "KERNELS", "LAUNCH_HEADROOM", "TILE", "Plans", "attend", "ensure_headroom", "kernel",
           "problem", "partition", "release", "reweight", "route"]

logger = log.get_logger("sampling.h3_spark")

#: Tokens in one tile, and the block size of the attention kernel.
TILE = 64

#: Landmark tokens fitted per split.
LANDMARKS = 32

#: Refinement passes over the landmarks per split.
REFINE = 2

#: Query rows sampled for the partition metric.
METRIC_ROWS = 4096

#: Dimensions the whitened keys are projected to before partitioning.
PROJECTED = 64

#: Heads processed together in the reweight pass.
HEAD_CHUNK = 8

#: Block masks and score buffers kept, one per sequence shape.
SHAPES_KEPT = 4

#: Bytes the driver must hold free outside PyTorch's pool before the kernel is launched.
LAUNCH_HEADROOM = 768 * 1024 ** 2

#: Spark's kernels in the order they are preferred: flex attention compiled with Triton, in the
#: model's precision, then comfy_kitchen's Sol-Attn kernel in INT8.
KERNELS = ("triton", "comfy_kitchen")

#: The kernel choice that takes the first of :data:`KERNELS` that runs.
AUTO = "auto"

_compiled = {}

_kernels: dict = {}


def _triton_problem(device) -> str | None:
    """Why flex attention cannot be compiled for ``device``, or ``None`` where it can."""
    import torch

    try:
        from torch.nn.attention.flex_attention import BlockMask, flex_attention  # noqa: F401
    except ImportError:
        return "this PyTorch has no flex_attention"
    try:
        from torch.utils._triton import has_triton
    except ImportError:
        return "this PyTorch cannot report Triton"
    if not has_triton():
        return "Triton is not installed"
    major, _ = torch.cuda.get_device_capability(device)
    if major < 8:
        return "flex attention needs an RTX 30-series or newer GPU (sm_80)"
    return None


def _kitchen_problem(device) -> str | None:
    """Why comfy_kitchen's Sol-Attn kernel cannot run on ``device``, or ``None`` where it can."""
    try:
        import comfy_kitchen as ck
    except ImportError:
        return "comfy_kitchen is not installed with this ComfyUI"
    if not hasattr(ck, "sol_attn") or not hasattr(ck, "sol_attn_is_available"):
        return "this comfy_kitchen has no Sol-Attn kernel"
    if not ck.sol_attn_is_available(device):
        return "comfy_kitchen's Sol-Attn kernel does not run on this GPU"
    return None


def _problems(device) -> dict:
    """``{kernel: problem}`` for every one of :data:`KERNELS` on ``device``, worked out once."""
    import torch

    device = torch.device("cuda", torch.cuda.current_device()) if device is None else torch.device(device)
    found = _kernels.get(str(device))
    if found is None:
        found = _kernels[str(device)] = {"triton": _triton_problem(device), "comfy_kitchen": _kitchen_problem(device)}
    return found


def kernel(device=None, use: str = AUTO) -> str | None:
    """The kernel Spark runs on.

    Args:
        device: A CUDA device, or ``None`` for the current one.
        use: One of :data:`KERNELS`, or :data:`AUTO` for the first of them that runs.

    Returns:
        A name from :data:`KERNELS`, or ``None`` where the kernel asked for cannot run.
    """
    import torch

    if not torch.cuda.is_available():
        return None
    problems = _problems(device)
    if use != AUTO:
        return use if problems.get(use, "unknown") is None else None
    return next((name for name in KERNELS if problems[name] is None), None)


def problem(device=None, use: str = AUTO) -> str | None:
    """Why Spark cannot run here, or ``None`` where it can.

    Args:
        device: The device to ask about, or ``None`` for the current CUDA device.
        use: One of :data:`KERNELS`, or :data:`AUTO` for either.

    Returns:
        A sentence naming what is missing.
    """
    import torch

    if not torch.cuda.is_available():
        return "Spark runs on NVIDIA GPUs only"
    if kernel(device, use) is not None:
        return None
    problems = _problems(device)
    if use != AUTO:
        return f"Spark on {use} cannot run: {problems.get(use, 'no such kernel')}"
    return f"Spark has no kernel: {problems['triton']}, and {problems['comfy_kitchen']}"


def _flex():
    """``flex_attention`` compiled once per process."""
    if "flex" not in _compiled:
        import torch
        from torch.nn.attention.flex_attention import flex_attention

        _compiled["flex"] = torch.compile(flex_attention, dynamic=False)
    return _compiled["flex"]


def _root(x, rows: int):
    """The symmetric square root of ``x``'s second-moment matrix, per head.

    Args:
        x: ``(heads, tokens, dim)``.
        rows: Tokens sampled for the estimate.

    Returns:
        ``(heads, dim, dim)`` float32.
    """
    import torch

    count = x.shape[1]
    if count > rows:
        pick = torch.randperm(count, device=x.device, generator=_generator(x.device))[:rows]
        x = x[:, pick]
    x = x.float()
    moment = x.transpose(1, 2) @ x / x.shape[1]
    values, vectors = torch.linalg.eigh(moment)
    values = values.clamp_min(values.amax(-1, keepdim=True) * 1e-6).sqrt()
    return (vectors * values.unsqueeze(1)) @ vectors.transpose(1, 2)


def _generator(device):
    """A fixed-seed generator, so a partition repeats for the same tensors."""
    import torch

    generator = torch.Generator(device=device)
    generator.manual_seed(0)
    return generator


def _normalise(x, dim: int = -1):
    """``x`` scaled to unit length along ``dim``."""
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-6)


def partition(keys, queries, landmarks: int = LANDMARKS, refine: int = REFINE):
    """The order that groups keys into tiles of tokens the queries attend alike.

    Args:
        keys: ``(heads, tokens, dim)``, ``tokens`` a multiple of :data:`TILE`.
        queries: ``(heads, rows, dim)``, sampled for the metric.
        landmarks: Landmark tokens fitted per split.
        refine: Refinement passes over the landmarks per split.

    Returns:
        ``(heads, tokens)`` int64: token indices in tile order, each run of :data:`TILE` one tile.
    """
    import torch

    heads, tokens, _ = keys.shape
    device = keys.device
    projection = torch.randn(keys.shape[-1], PROJECTED, device=device, generator=_generator(device))
    mapping = (_root(queries, METRIC_ROWS) @ projection).to(keys.dtype)
    features = _normalise((keys @ mapping).float()).half()
    dim = PROJECTED
    order = torch.arange(tokens, device=device).expand(heads, tokens).contiguous()
    nodes = [(0, tokens // TILE)]
    steps = (torch.arange(landmarks, device=device, dtype=torch.float32) + 0.5) / landmarks
    while any(blocks > 1 for _, blocks in nodes):
        starts = torch.tensor([start for start, _ in nodes], device=device)
        sizes = torch.tensor([blocks * TILE for _, blocks in nodes], device=device)
        node_of = torch.repeat_interleave(torch.arange(len(nodes), device=device), sizes)
        spots = starts[:, None] + (steps[None] * sizes[:, None]).long()
        ordered = features.gather(1, order[:, :, None].expand(-1, -1, dim))
        marks = ordered[:, spots].float()
        centre = _normalise(marks.mean(2))
        low = marks.gather(2, (marks @ centre[..., None]).argmin(2, keepdim=True).expand(-1, -1, 1, dim))[:, :, 0]
        high = marks.gather(2, (marks @ low[..., None]).argmin(2, keepdim=True).expand(-1, -1, 1, dim))[:, :, 0]
        for _ in range(refine):
            nearer = ((marks @ high[..., None]) >= (marks @ low[..., None])).float()
            high_sum = (marks * nearer).sum(2)
            low_sum = (marks * (1.0 - nearer)).sum(2)
            high = torch.where(nearer.sum(2) > 0, _normalise(high_sum), high)
            low = torch.where((1.0 - nearer).sum(2) > 0, _normalise(low_sum), low)
        direction = (high - low).half()
        delta = (ordered * direction[:, node_of]).sum(-1, dtype=torch.float32)
        key = node_of.double()[None] * 8.0 + (delta.double() + 4.0)
        order = order.gather(1, key.argsort(dim=1))
        split = []
        for start, blocks in nodes:
            if blocks == 1:
                split.append((start, 1))
                continue
            left = blocks // 2
            split.append((start, left))
            split.append((start + left * TILE, blocks - left))
        nodes = split
    return order


def route(queries, keys, keep: float):
    """The tiles each query tile reads exactly.

    Args:
        queries: ``(heads, tokens, dim)`` in tile order.
        keys: ``(heads, tokens, dim)`` in the same order.
        keep: Share of tiles kept, 0 to 1.

    Returns:
        ``(heads, tiles, tiles)`` bool, true where query tile ``i`` reads key tile ``j`` exactly;
        every tile reads itself.
    """
    import torch

    heads, tokens, dim = keys.shape
    tiles = tokens // TILE
    query_means = queries.view(heads, tiles, TILE, dim).sum(2, dtype=torch.float32) / TILE
    key_means = keys.view(heads, tiles, TILE, dim).sum(2, dtype=torch.float32) / TILE
    scores = query_means @ key_means.transpose(1, 2)
    count = max(1, min(tiles, round(keep * tiles)))
    chosen = torch.zeros(heads, tiles, tiles, dtype=torch.bool, device=keys.device)
    chosen.scatter_(2, scores.topk(count, dim=2).indices, True)
    chosen.diagonal(dim1=1, dim2=2).fill_(True)
    return chosen


def reweight(keys, values, anchor, scale: float):
    """One representative key and value per tile, with its log-mass bias.

    Args:
        keys: ``(heads, tokens, dim)`` in tile order.
        values: ``(heads, tokens, dim)`` in the same order.
        anchor: ``(heads, dim)`` float32, the mean query of each head.
        scale: Softmax scale, ``1 / sqrt(dim)``.

    Returns:
        ``(keys, values, bias)``: ``(heads, tiles, dim)`` in the input dtype twice, and
        ``(heads, tiles)`` float32.
    """
    import torch

    heads, tokens, dim = keys.shape
    tiles = tokens // TILE
    out_keys = torch.empty(heads, tiles, dim, dtype=keys.dtype, device=keys.device)
    out_values = torch.empty_like(out_keys)
    bias = torch.empty(heads, tiles, dtype=torch.float32, device=keys.device)
    for start in range(0, heads, HEAD_CHUNK):
        stop = min(heads, start + HEAD_CHUNK)
        tile_keys = keys[start:stop].view(stop - start, tiles, TILE, dim).float()
        tile_values = values[start:stop].view(stop - start, tiles, TILE, dim).float()
        point = anchor[start:stop].float()
        logits = torch.einsum("htcd,hd->htc", tile_keys, point) * scale
        weights = logits.softmax(-1)
        mixed = torch.einsum("htc,htcd->htd", weights, tile_keys)
        out_keys[start:stop] = mixed.to(keys.dtype)
        out_values[start:stop] = torch.einsum("htc,htcd->htd", weights, tile_values).to(values.dtype)
        bias[start:stop] = logits.logsumexp(-1) - torch.einsum("htd,hd->ht", mixed.to(keys.dtype).float(), point) * scale
    return out_keys, out_values, bias


class _Shape:
    """Buffers and index functions for one sequence shape, reused across calls."""

    def __init__(self, heads: int, cond: int, main: int, rest: int, device, extra: int = 0):
        import torch

        self.heads, self.cond, self.main, self.rest, self.extra = heads, cond, main, rest, int(extra)
        self.tiles = main // TILE
        self.cond_blocks = -(-cond // TILE)
        self.rest_blocks = -(-rest // TILE)
        self.rep_blocks = -(-self.tiles // TILE)
        self.extra_blocks = -(-self.extra // TILE)
        self.cond_pad = self.cond_blocks * TILE
        self.query_rows = self.cond_pad + main + self.rest_blocks * TILE
        self.rep_start = self.query_rows
        self.extra_start = self.query_rows + self.rep_blocks * TILE
        self.key_rows = self.extra_start + self.extra_blocks * TILE
        self.chosen = torch.zeros(heads, self.tiles, self.tiles, dtype=torch.bool, device=device)
        self.bias = torch.zeros(heads, self.tiles, dtype=torch.float32, device=device)
        chosen, bias = self.chosen, self.bias
        cond_end, cond_pad, rest_end = cond, self.cond_pad, self.cond_pad + main + rest
        rep_start, tiles = self.rep_start, self.tiles
        extra_start, extra_end = self.extra_start, self.extra_start + self.extra

        main_end = cond_pad + main

        def mask_mod(b, h, q, kv):
            q_main = (q >= cond_pad) & (q < main_end)
            kv_main = (kv >= cond_pad) & (kv < main_end)
            is_extra = kv >= extra_start
            is_rep = (kv >= rep_start) & ~is_extra
            q_tile = ((q - cond_pad) // TILE).clamp(0, tiles - 1)
            kv_tile = torch.where(is_rep, kv - rep_start, (kv - cond_pad) // TILE).clamp(0, tiles - 1)
            picked = chosen[h, q_tile, kv_tile]
            exact = (kv < cond_end) | (kv_main & (~q_main | picked)) | ((kv >= main_end) & (kv < rest_end))
            summary = q_main & is_rep & (kv < rep_start + tiles) & ~picked
            return torch.where(is_extra, kv < extra_end, torch.where(is_rep, summary, exact))

        def score_mod(score, b, h, q, kv):
            rep = (kv - rep_start).clamp(0, tiles - 1)
            return torch.where((kv >= rep_start) & (kv < extra_start), score + bias[h, rep], score)

        self.mask_mod = mask_mod
        self.score_mod = score_mod

    def block_mask(self, chosen):
        """The kernel's block mask for this call's tile choice.

        Args:
            chosen: ``(heads, tiles, tiles)`` bool from :func:`route`.

        Returns:
            A ``BlockMask``.
        """
        import torch
        from torch.nn.attention.flex_attention import BlockMask

        heads, device = self.heads, chosen.device
        query_blocks = self.query_rows // TILE
        key_blocks = self.key_rows // TILE
        cb, tiles, rb = self.cond_blocks, self.tiles, self.rest_blocks
        full = torch.zeros(heads, query_blocks, key_blocks, dtype=torch.bool, device=device)
        part = torch.zeros_like(full)
        whole_cond = self.cond // TILE
        full[:, :, :whole_cond] = True
        part[:, :, whole_cond:cb] = True
        part[:, :, cb + tiles:cb + tiles + rb] = True
        dense = torch.ones(query_blocks, dtype=torch.bool, device=device)
        dense[cb:cb + tiles] = False
        full[:, dense, cb:cb + tiles] = True
        full[:, cb:cb + tiles, cb:cb + tiles] = chosen
        part[:, cb:cb + tiles, query_blocks:query_blocks + self.rep_blocks] = True
        first_extra = self.extra_start // TILE
        whole_extra = self.extra // TILE
        full[:, :, first_extra:first_extra + whole_extra] = True
        part[:, :, first_extra + whole_extra:first_extra + self.extra_blocks] = True

        def indices(table, width):
            counts = table.sum(-1, dtype=torch.int32)
            order = (~table).to(torch.int8).argsort(dim=-1, stable=True)[..., :width].to(torch.int32)
            return counts[None].contiguous(), order[None].contiguous()

        part_count, part_index = indices(
            part, max(1, cb - whole_cond + rb + self.rep_blocks + self.extra_blocks - whole_extra))
        full_count, full_index = indices(full, max(1, whole_cond + tiles + whole_extra))
        return BlockMask.from_kv_blocks(
            part_count, part_index, full_count, full_index, BLOCK_SIZE=TILE,
            mask_mod=self.mask_mod, seq_lengths=(self.query_rows, self.key_rows), compute_q_blocks=False,
        )


_shapes: dict = {}


def release() -> None:
    """Drop the buffers kept for every sequence shape."""
    _shapes.clear()


def _shape(heads: int, cond: int, main: int, rest: int, device, extra: int = 0) -> _Shape:
    """The reused buffers for one sequence shape."""
    key = (heads, cond, main, rest, int(extra), str(device))
    found = _shapes.get(key)
    if found is None:
        while len(_shapes) >= SHAPES_KEPT:
            _shapes.pop(next(iter(_shapes)))
        found = _shapes[key] = _Shape(heads, cond, main, rest, device, extra)
    return found


class Plans:
    """Tile orders kept per layer between calls, rebuilt every ``replan`` calls.

    Attributes:
        replan: Calls a kept order serves before it is rebuilt; 1 rebuilds every call.
        orders: ``{plan_key: [shape, order, calls]}``, one per call site, ``order``
            ``(heads, tokens)`` int64 for the sequence ``shape`` it was built on.
    """

    def __init__(self, replan: int = 1):
        self.replan = max(1, int(replan))
        self.orders: dict = {}

    def clear(self):
        """Forget every kept order."""
        self.orders = {}


def attend(q, k, v, video_start: int, keep: float, persistent=None, plans: Plans | None = None,
           plan_key=None, extra=None, use: str | None = None):
    """Spark attention over a packed MiniMax H3 sequence whose video rows come last.

    Args:
        q: ``(tokens, heads, dim)`` after normalisation and rotary embedding.
        k: ``(tokens, heads, dim)`` likewise.
        v: ``(tokens, heads, dim)``.
        video_start: First video row; every row before it is conditioning.
        keep: Share of video tiles each query tile reads exactly, 0 to 1.
        persistent: A callable returning the context in which buffers kept across calls, and the
            tile order, are made, or ``None``. The first call for a sequence shape runs once inside it.
        plans: Where tile orders are kept between calls, or ``None`` to build one every call.
        plan_key: The caller's name for this call site in ``plans``, such as its layer.
        extra: ``(keys, values)`` with no query rows, each ``(rows, heads, dim)``, read exactly
            by every query, or ``None``.
        use: One of :data:`KERNELS`, :data:`AUTO` or ``None`` for :func:`kernel`'s choice.

    Returns:
        ``(tokens, heads, dim)``, rows in the input order.
    """
    import contextlib

    use = kernel(q.device, use or AUTO)
    if use == "comfy_kitchen":
        return _attend_kitchen(q, k, v, video_start, keep, _plan(q, k, video_start, persistent, plans, plan_key),
                               extra)
    context = persistent or contextlib.nullcontext
    tokens, heads, _ = q.shape
    video = tokens - video_start
    main = (video // TILE) * TILE
    if extra is not None and int(extra[0].shape[0]) == 0:
        extra = None
    count = 0 if extra is None else int(extra[0].shape[0])
    key = (heads, video_start, main, video - main, count, str(q.device))
    held = None
    ensure_headroom(q.device)
    # One pause on every call, with or without work inside it.
    with context():
        if key not in _shapes:
            _attend(q, k, v, video_start, keep, _shape(*key[:4], q.device, count),
                    _order(q, k, video_start, main), extra)
        if plans is not None:
            held = plans.orders.get(plan_key)
            if held is None or held[0] != key:
                # A new sequence shape replaces the order the call site kept.
                plans.orders.pop(plan_key, None)
                held = plans.orders[plan_key] = [key, _order(q, k, video_start, main), 0]
            elif held[2] >= plans.replan:
                held[1].copy_(_order(q, k, video_start, main))
                held[2] = 0
            held[2] += 1
    order = _order(q, k, video_start, main) if held is None else held[1]
    return _attend(q, k, v, video_start, keep, _shapes[key], order, extra)


def _order(q, k, video_start: int, main: int):
    """The tile order of a call's video rows, from its keys and queries."""
    return partition(k.transpose(0, 1)[:, video_start:video_start + main],
                     q.transpose(0, 1)[:, video_start:video_start + main])


def _plan(q, k, video_start: int, persistent, plans: Plans | None, plan_key):
    """A call's tile order, kept in ``plans`` and rebuilt every ``plans.replan`` calls."""
    import contextlib

    tokens, heads, _ = q.shape
    main = ((tokens - video_start) // TILE) * TILE
    if plans is None:
        return _order(q, k, video_start, main)
    key = (heads, video_start, main, str(q.device))
    with (persistent or contextlib.nullcontext)():
        held = plans.orders.get(plan_key)
        if held is None or held[0] != key:
            # A new sequence shape replaces the order the call site kept.
            plans.orders.pop(plan_key, None)
            held = plans.orders[plan_key] = [key, _order(q, k, video_start, main), 0]
        elif held[2] >= plans.replan:
            held[1].copy_(_order(q, k, video_start, main))
            held[2] = 0
        held[2] += 1
    return held[1]


def _attend_kitchen(q, k, v, video_start: int, keep: float, order, extra=None):
    """One Spark attention call on comfy_kitchen's Sol-Attn kernel, in the tile order given."""
    import comfy_kitchen as ck
    import torch

    tokens, heads, dim = q.shape
    dtype = q.dtype
    computed = dtype if dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    main = int(order.shape[1])
    end = video_start + main
    count = 0 if extra is None else int(extra[0].shape[0])
    if not count:
        extra = None
    after = main + count
    rows = tokens + count

    # Kernel rows: the content tiles on its block boundaries, the cached reference rows, then the
    # video rows past the last whole tile and the conditioning, read exactly and reading every key.
    index = (order.t() + video_start)[:, :, None].expand(-1, -1, dim)
    tail = torch.cat([torch.arange(end, tokens, device=q.device), torch.arange(0, video_start, device=q.device)])

    def packed(source, more):
        out = torch.empty(rows, heads, dim, dtype=computed, device=source.device)
        out[:main] = source.gather(0, index)
        if more is not None:
            out[main:after] = more
        out[after:] = source[tail]
        return out

    query = packed(q, None if extra is None else q.new_zeros(count, heads, dim))
    key = packed(k, None if extra is None else extra[0])
    value = packed(v, None if extra is None else extra[1])
    blocks = -(-rows // TILE)
    out = ck.sol_attn(query[None], key[None], value[None], topk_ratio=max(keep, 1e-6),
                      sink_blocks=[main // TILE, blocks], sink_q=[after // TILE, blocks])[0]
    del query, key, value
    result = torch.empty(tokens, heads, dim, dtype=dtype, device=q.device)
    result.scatter_(0, index, out[:main].to(dtype))
    result[tail] = out[after:].to(dtype)
    return result


def _driver_free(device) -> int | None:
    """Bytes the driver has free on a CUDA device across every process, or None elsewhere."""
    import torch

    if getattr(device, "type", str(device)) != "cuda" or not torch.cuda.is_available():
        return None
    try:
        used = int(torch.cuda.device_memory_used(device))
        return int(torch.cuda.get_device_properties(device).total_memory) - used
    except Exception:
        return int(torch.cuda.mem_get_info(device)[0])


def ensure_headroom(device, headroom: int = LAUNCH_HEADROOM) -> None:
    """Hand PyTorch's cached blocks back to the driver when it is short before a kernel launch.

    Args:
        device: The device the kernel runs on.
        headroom: Bytes the driver must have free.

    Raises:
        torch.OutOfMemoryError: The driver still has less than ``headroom`` free.
    """
    import torch

    free = _driver_free(device)
    if free is None or free >= headroom:
        return
    torch.cuda.empty_cache()
    free = _driver_free(device)
    if free is not None and free < headroom:
        raise torch.OutOfMemoryError(
            f"Spark held back its kernel: {free / 1024 ** 2:.0f} MiB free on {device} outside "
            f"PyTorch's pool, under the {headroom / 1024 ** 2:.0f} MiB a launch needs"
        )


def _attend(q, k, v, video_start: int, keep: float, shape: _Shape, order, extra=None):
    """One Spark attention call on a prepared sequence shape and tile order."""
    import torch

    tokens, heads, dim = q.shape
    scale = 1.0 / math.sqrt(dim)
    main, rest = shape.main, shape.rest

    qh, kh, vh = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    video_q, video_k, video_v = qh[:, video_start:], kh[:, video_start:], vh[:, video_start:]
    index = order[:, :, None].expand(-1, -1, dim)
    main_q = video_q[:, :main].gather(1, index)
    main_k = video_k[:, :main].gather(1, index)
    main_v = video_v[:, :main].gather(1, index)
    shape.chosen.copy_(route(main_q, main_k, keep))
    anchor = qh.sum(1, dtype=torch.float32) / tokens
    rep_k, rep_v, bias = reweight(main_k, main_v, anchor, scale)
    shape.bias.copy_(bias)

    def packed(cond, main_rows, rest_rows, reps=None, more=None):
        pieces = [cond]
        if shape.cond_pad > video_start:
            pieces.append(cond.new_zeros(heads, shape.cond_pad - video_start, dim))
        pieces.append(main_rows)
        if rest:
            pieces.append(rest_rows)
            pieces.append(cond.new_zeros(heads, shape.rest_blocks * TILE - rest, dim))
        if reps is not None:
            pieces.append(reps)
            pieces.append(cond.new_zeros(heads, shape.rep_blocks * TILE - shape.tiles, dim))
        if more is not None:
            pieces.append(more.transpose(0, 1).to(cond.dtype))
            pieces.append(cond.new_zeros(heads, shape.extra_blocks * TILE - shape.extra, dim))
        return torch.cat(pieces, dim=1)[None]

    more_k, more_v = (None, None) if extra is None else extra
    query = packed(qh[:, :video_start], main_q, video_q[:, main:])
    key = packed(kh[:, :video_start], main_k, video_k[:, main:], rep_k, more_k)
    value = packed(vh[:, :video_start], main_v, video_v[:, main:], rep_v, more_v)
    del main_q, main_k, main_v
    mask = shape.block_mask(shape.chosen)
    ensure_headroom(query.device)
    out = _flex()(query, key, value, score_mod=shape.score_mod, block_mask=mask, scale=scale)[0]
    del query, key, value

    result = torch.empty(heads, tokens, dim, dtype=q.dtype, device=q.device)
    result[:, :video_start] = out[:, :video_start]
    main_out = out[:, shape.cond_pad:shape.cond_pad + main]
    result[:, video_start:video_start + main].scatter_(1, index, main_out)
    if rest:
        start = shape.cond_pad + main
        result[:, video_start + main:] = out[:, start:start + rest]
    return result.transpose(0, 1)
