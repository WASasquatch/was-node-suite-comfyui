"""Spark-Attn for MiniMax H3 on flex attention compiled with Triton, in the model's precision.

Tensors are ``(heads, rows, head_dim)``. Regrouped rows form 64-row tiles in one order shared by
queries and keys; every other row reads every key exactly.
"""

from __future__ import annotations

import math

from .. import log

__all__ = ["FANOUT", "LANDMARKS", "REFINE", "RIDGE", "TILE", "WORKING_BYTES", "attend", "head_chunk",
           "hilbert_order", "orders", "plan", "problem", "reblock", "release", "reweight", "route"]

logger = log.get_logger("sampling.h3_spark")

#: Rows in one tile, and the block size of the attention kernel.
TILE = 64

#: Children each node of the regrouping tree splits into per round.
FANOUT = 16

#: Landmark rows taken from a node to fit its split.
LANDMARKS = 32

#: Refinement passes of each landmark split.
REFINE = 2

#: Ridge added to the query second moment, as a share of its mean eigenvalue.
RIDGE = 1e-3

#: Working memory one head group of an attention call may take, in bytes.
WORKING_BYTES = 768 * 1024 ** 2

#: Working bytes per head and row: the gathered queries, keys, values and the output.
BYTES_PER_HEAD_ROW = 1024

#: Bytes of float32 rows scored at once while regrouping.
SCORE_BYTES = 128 * 1024 ** 2

#: Tile tables and their mask functions kept, one per call shape.
SHAPES_KEPT = 2

#: Row plans and Hilbert samples kept, one per layout.
PLANS_KEPT = 4

#: Working bytes per head and row while regrouping: the features, their unit rows, sort keys and indices.
REGROUP_BYTES_PER_HEAD_ROW = 640

_compiled: dict = {}
_shapes: dict = {}
_plans: dict = {}
_tables: dict = {}


def problem(device=None) -> str | None:
    """Why flex attention cannot be compiled with Triton here, or ``None`` where it can.

    Args:
        device: The CUDA device to ask about, or ``None`` for ComfyUI's device.

    Returns:
        A sentence naming what is missing and what to install.
    """
    import torch

    try:
        from torch.nn.attention.flex_attention import BlockMask, flex_attention  # noqa: F401
    except ImportError:
        return (f"this PyTorch {torch.__version__} has no flex attention; update ComfyUI's PyTorch to 2.5 or "
                f"newer, or pick the comfy_kitchen kernel")
    try:
        from torch.utils._triton import has_triton
    except ImportError:
        has_triton = None
    if has_triton is None or not has_triton():
        from .. import deps

        return (f"Triton is not installed in the python that runs ComfyUI; run "
                f"`{deps.install_command('triton-windows', feature='features.triton')}` and restart ComfyUI, or "
                f"pick the comfy_kitchen kernel")
    if not torch.cuda.is_available():
        return "flex attention on Triton runs on a GPU, and PyTorch sees none"
    if device is None:
        import comfy.model_management

        device = comfy.model_management.get_torch_device()
    if getattr(device, "type", str(device)) != "cuda":
        return f"flex attention on Triton runs on a GPU, and the model is on {device}"
    if not getattr(torch.version, "hip", None):
        major, minor = torch.cuda.get_device_capability(device)
        if major < 8:
            return (f"flex attention in bfloat16 needs an RTX 30-series or newer GPU (sm_80), and this one is "
                    f"sm_{major}{minor}")
    return None


def _flex():
    """``flex_attention`` compiled once per process."""
    if "flex" not in _compiled:
        import torch
        from torch.nn.attention.flex_attention import flex_attention

        _compiled["flex"] = torch.compile(flex_attention)
    return _compiled["flex"]


def release() -> None:
    """Drop the tile tables and row plans kept between calls."""
    _shapes.clear()
    _plans.clear()


def hilbert_order(grid: tuple[int, int, int], device):
    """Raster row ids of a ``(frames, height, width)`` grid in 3-D Hilbert order.

    Args:
        grid: Frames, rows and columns of the grid.
        device: Where the result is made.

    Returns:
        ``(frames * height * width,)`` int64.
    """
    import torch

    frames, height, width = (int(side) for side in grid)
    count = frames * height * width
    ids = torch.arange(count, device=device)
    axes = [ids // (height * width), (ids // width) % height, ids % width]
    bits = max(1, (max(frames, height, width) - 1).bit_length())
    # Skilling's axes-to-transpose: undo the excess work, then Gray-code the bits.
    top = 1 << (bits - 1)
    level = top
    while level > 1:
        low = level - 1
        for axis in range(3):
            high = (axes[axis] & level) != 0
            swap = (axes[0] ^ axes[axis]) & low
            axes[0] = torch.where(high, axes[0] ^ low, axes[0] ^ swap)
            if axis:
                axes[axis] = torch.where(high, axes[axis], axes[axis] ^ swap)
        level >>= 1
    axes[1] = axes[1] ^ axes[0]
    axes[2] = axes[2] ^ axes[1]
    flip = torch.zeros_like(ids)
    level = top
    while level > 1:
        flip = torch.where((axes[2] & level) != 0, flip ^ (level - 1), flip)
        level >>= 1
    axes = [axis ^ flip for axis in axes]
    index = torch.zeros_like(ids)
    for bit in range(bits - 1, -1, -1):
        for axis in range(3):
            index = (index << 1) | ((axes[axis] >> bit) & 1)
    return ids[index.argsort(stable=True)]


def plan(layout, sinks: str, device) -> dict:
    """The rows one layout regroups, the rows read exactly and the metric's sample rows.

    Args:
        layout: The call's H3 layout.
        sinks: ``exact_kv_and_rows`` regroups the video; ``text_and_audio`` every row but text and
            sound; ``off`` every row.
        device: Where the index tensors are made.

    Returns:
        ``{"sparse", "exact", "samples", "grid"}``: regrouped rows in order, the other rows, one
        row per tile spread along the grid's Hilbert curve as positions into ``sparse``, and the
        grid.
    """
    import torch

    from .h3_sparse_attention import EXACT_KINDS

    key = (tuple(layout.signature), tuple(layout.segments), sinks, str(device))
    found = _plans.get(key)
    if found is not None:
        return found
    segments = list(layout.segments)
    if sinks == "off":
        chosen = segments
    elif sinks == "text_and_audio":
        chosen = [segment for segment in segments if segment[2] not in EXACT_KINDS]
    else:
        chosen = [segment for segment in segments if segment[2] == "video"]
    picked = torch.zeros(int(layout.seq_len), dtype=torch.bool)
    for start, end, _ in chosen:
        picked[start:end] = True
    sparse = torch.nonzero(picked).flatten()
    exact = torch.nonzero(~picked).flatten()
    _, frames, height, width, _ = layout.signature
    grid = (int(frames), int(height) // 2, int(width) // 2)
    video = [(start, end) for start, end, kind in chosen if kind == "video"]
    if len(chosen) != 1 or not video or math.prod(grid) != sparse.numel():
        grid = (1, 1, int(sparse.numel()))
    count = max(1, int(sparse.numel()) // TILE)
    order = hilbert_order(grid, "cpu")
    positions = ((torch.arange(count, dtype=torch.float64) + 0.5) * order.numel() / count).long()
    samples = order[positions.clamp_max(order.numel() - 1)]
    found = {"sparse": sparse.to(device), "exact": exact.to(device), "samples": samples.to(device), "grid": grid}
    while len(_plans) >= PLANS_KEPT:
        _plans.pop(next(iter(_plans)))
    _plans[key] = found
    return found


def _metric(samples):
    """A factor ``L`` of the ridged second moment of query samples, ``L @ L.T = E[q q^T]``.

    Args:
        samples: ``(heads, rows, dim)`` query rows.

    Returns:
        ``(heads, dim, dim)`` float32.
    """
    import torch

    rows = samples.float()
    moment = rows.transpose(1, 2) @ rows / rows.shape[1]
    moment = 0.5 * (moment + moment.transpose(1, 2))
    trace = moment.diagonal(dim1=-2, dim2=-1).mean(-1)
    moment.diagonal(dim1=-2, dim2=-1).add_(RIDGE * trace[:, None])
    return torch.linalg.cholesky_ex(moment)[0]


def _budgets(leaves: int) -> tuple[int, ...]:
    """Tiles each child of a node holding ``leaves`` tiles takes: a power of two at most :data:`FANOUT`, halved evenly."""
    count = 1
    while count * 2 <= min(leaves, FANOUT):
        count *= 2
    frontier = (int(leaves),)
    while len(frontier) < count:
        frontier = tuple(part for budget in frontier for part in ((budget + 1) // 2, budget // 2))
    return frontier


def _tree_tables(capacities: tuple[int, ...], device) -> list:
    """Per depth of one round's binary tree: each node's left and right capacity and its first row.

    Returns:
        ``[(left, right, starts), ...]`` int64 tensors, one entry per depth, nodes left to right.
    """
    import torch

    key = (capacities, str(device))
    found = _tables.get(key)
    if found is None:
        found, spans = [], [(0, len(capacities))]
        while spans:
            totals = [sum(capacities[a:b]) for a, b in spans]
            found.append((torch.tensor([sum(capacities[a:(a + b) // 2]) for a, b in spans], device=device),
                          torch.tensor([sum(capacities[(a + b) // 2:b]) for a, b in spans], device=device),
                          torch.tensor([0] + totals[:-1], device=device).cumsum(0)))
            spans = [(a, b) for start, end in spans for a, b in ((start, (start + end) // 2), ((start + end) // 2, end))
                     if b - a > 1]
        _tables[key] = found
    return found


def _unit(x):
    """``x`` in float32 scaled to unit length along its last axis."""
    x = x.float()
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _tree(name: str):
    """:func:`_directions` or :func:`_labels`, compiled once per process with dynamic shapes."""
    if name not in _compiled:
        import torch

        _compiled[name] = torch.compile({"directions": _directions, "labels": _labels}[name], dynamic=True)
    return _compiled[name]


def _directions(centers, weights, tables: list):
    """The split direction of every inner node of one round's binary tree, fitted on landmarks.

    Args:
        centers: ``(nodes, landmarks, dim)`` float32 landmark rows.
        weights: ``(landmarks,)`` int64 rows each landmark stands for.
        tables: The round's :func:`_tree_tables`.

    Returns:
        ``(nodes, children - 1, dim)`` float32, breadth first; a row scoring below a node's
        cut goes to its left child.
    """
    import torch

    nodes, landmarks, dim = centers.shape
    unit = _unit(centers)
    distance = 1.0 - unit @ unit.transpose(1, 2)
    upper = torch.ones(landmarks, landmarks, dtype=torch.bool, device=centers.device).triu(1)
    active = weights.long().expand(nodes, 1, landmarks)
    found = []
    for left_cap, right_cap, _ in tables:
        count = left_cap.shape[0]
        valid = active > 0
        pairs = valid[..., :, None] & valid[..., None, :] & upper
        pair = distance[:, None].masked_fill(~pairs, -math.inf).flatten(2).argmax(2)
        first, second = pair // landmarks, pair % landmarks
        alone = valid.sum(2) < 2
        only = valid.int().argmax(2)
        first = torch.where(alone, only, first)
        second = torch.where(alone, only, second)
        spread = centers[:, None].expand(-1, count, -1, -1)
        left = spread.gather(2, first[..., None, None].expand(-1, -1, 1, dim)).squeeze(2)
        right = spread.gather(2, second[..., None, None].expand(-1, -1, 1, dim)).squeeze(2)
        for _ in range(REFINE):
            scores = (unit @ (_unit(right) - _unit(left)).transpose(1, 2)).transpose(1, 2)
            order = scores.argsort(dim=2, stable=True)
            ordered = active.expand(-1, count, -1).gather(2, order)
            before = ordered.cumsum(2) - ordered
            take = torch.minimum((left_cap[None, :, None] - before).clamp_min(0), ordered)
            left_weight = torch.zeros_like(ordered).scatter(2, order, take)
            right_weight = active - left_weight
            left = (left_weight.float() @ centers) / left_cap[None, :, None]
            right = (right_weight.float() @ centers) / right_cap[None, :, None]
        found.append(_unit(right) - _unit(left))
        active = torch.stack((left_weight, right_weight), dim=2).reshape(nodes, count * 2, landmarks)
    return torch.cat(found, dim=1)


def _labels(scores, ids, tables: list):
    """Which child each row of a node goes to, every inner node taking exactly its left capacity.

    Args:
        scores: ``(nodes, rows, children - 1)`` float32, each row's score at every inner node.
        ids: ``(nodes, rows)`` int64 original row ids, which break ties lowest first.
        tables: The round's :func:`_tree_tables`.

    Returns:
        ``(nodes, rows)`` int64 child of each row, in the input order.
    """
    import torch

    nodes, rows, inner = scores.shape
    by_id = ids.argsort(dim=1)
    ranked = scores.gather(1, by_id[..., None].expand(-1, -1, inner))
    place = torch.arange(rows, device=scores.device).expand(nodes, -1)
    at = torch.zeros(nodes, rows, dtype=torch.long, device=scores.device)
    for depth, (lefts, _, starts) in enumerate(tables):
        local = at - ((1 << depth) - 1)
        # Rows sort by node, then score, then id, the id order coming from the stable sort.
        key = local.double() * 8.0 + ranked.gather(2, at[..., None]).squeeze(2).double()
        order = key.argsort(dim=1, stable=True)
        rank = torch.empty_like(order).scatter_(1, order, place)
        at = torch.where(rank - starts[local] < lefts[local], 2 * at + 1, 2 * at + 2)
    labels = torch.empty_like(at)
    labels.scatter_(1, by_id, at - inner)
    return labels


def _product(rows, directions):
    """``rows @ directions`` in float16 operands, accumulated and returned in float32."""
    import torch

    directions = directions.half()
    if _compiled.get("out_dtype", True):
        try:
            return torch.bmm(rows, directions, out_dtype=torch.float32)
        except torch.OutOfMemoryError:
            raise
        except (TypeError, RuntimeError):
            _compiled["out_dtype"] = False
    return torch.bmm(rows.float(), directions.float())


def _scores(units, rows, ids, directions):
    """Every row's cosine score at each inner node, in float32, a bounded slab of rows at a time.

    Args:
        units: ``(heads, rows, dim)`` float16 unit-length features.
        rows: ``(nodes,)`` head of each node.
        ids: ``(nodes, rows)`` the node's rows.
        directions: ``(nodes, inner nodes, dim)`` float32 from :func:`_directions`.
    """
    import torch

    nodes, count = ids.shape
    dim = units.shape[-1]
    out = torch.empty(nodes, count, directions.shape[1], dtype=torch.float32, device=units.device)
    step = max(1, SCORE_BYTES // max(1, count * dim * 4))
    for start in range(0, nodes, step):
        stop = min(nodes, start + step)
        out[start:stop] = _product(units[rows[start:stop, None], ids[start:stop]],
                                   directions[start:stop].transpose(1, 2))
    return out


def reblock(features):
    """The row order grouping rows whose features point alike into 64-row tiles, head by head.

    Args:
        features: ``(heads, rows, dim)`` regrouping features in the model's dtype.

    Returns:
        ``(heads, rows)`` int64 positions: whole tiles first, then the ``rows % 64`` rows of
        largest norm, which no tile takes, in their own order.
    """
    import torch

    heads, count, _ = features.shape
    spare = count % TILE
    active = count - spare
    leaves = active // TILE
    device = features.device
    norms = torch.stack([features[head].float().square().sum(-1) for head in range(heads)])
    units = torch.empty(heads, count, features.shape[-1], dtype=torch.float16, device=device)
    for head in range(heads):
        units[head] = features[head].float() / norms[head].sqrt().clamp_min(1e-12)[:, None]
    left_out = torch.zeros(heads, count, dtype=torch.bool, device=device)
    if spare:
        left_out.scatter_(1, (-norms).argsort(dim=1, stable=True)[:, :spare], True)
    del norms
    split = left_out.to(torch.int8).argsort(dim=1, stable=True)
    blocks = torch.empty(heads, leaves, TILE, dtype=torch.long, device=device)
    every = torch.arange(heads, device=device)
    frontier = [(split[:, :active], every, torch.zeros(heads, dtype=torch.long, device=device), leaves)]
    if leaves == 1:
        blocks[:, 0] = split[:, :active]
        frontier = []
    while frontier:
        grouped: dict = {}
        for node in frontier:
            grouped.setdefault((node[0].shape[1], node[3]), []).append(node)
        frontier = []
        for (size, budget), parts in grouped.items():
            ids = torch.cat([part[0] for part in parts])
            rows = torch.cat([part[1] for part in parts])
            starts = torch.cat([part[2] for part in parts])
            budgets = _budgets(budget)
            capacities = tuple(TILE * part for part in budgets)
            marks = min(LANDMARKS, size)
            index = torch.arange(marks, device=device)
            low = index * size // marks
            high = (index + 1) * size // marks
            centers = features[rows[:, None], ids[:, low + (high - low) // 2]].float()
            tables = _tree_tables(capacities, device)
            directions = _tree("directions")(centers, high - low, tables)
            labels = _tree("labels")(_scores(units, rows, ids, directions), ids, tables)
            mapped = ids.gather(1, labels.argsort(dim=1, stable=True))
            offset = leaf = 0
            for capacity, part in zip(capacities, budgets):
                child = mapped[:, offset:offset + capacity]
                if part == 1:
                    blocks[rows, starts + leaf] = child
                else:
                    frontier.append((child, rows, starts + leaf, part))
                offset += capacity
                leaf += part
    return torch.cat([blocks.view(heads, active), split[:, active:]], dim=1)


def route(queries, keys, keep: float):
    """The key tiles each query tile reads exactly, by the dot product of their mean rows.

    Args:
        queries: ``(heads, tiles * 64, dim)`` in tile order.
        keys: ``(heads, tiles * 64, dim)`` in the same order.
        keep: Share of tiles kept, 0 to 1.

    Returns:
        ``(heads, tiles, count)`` int64 kept tiles.
    """
    import torch

    heads, rows, dim = queries.shape
    tiles = rows // TILE
    query_means = queries.view(heads, tiles, TILE, dim).sum(2, dtype=torch.float32) / TILE
    key_means = keys.view(heads, tiles, TILE, dim).sum(2, dtype=torch.float32) / TILE
    scores = query_means @ key_means.transpose(1, 2)
    count = max(1, min(tiles, round(keep * tiles)))
    return scores.topk(count, dim=2).indices


def reweight(keys, values, anchor, scale: float, out_keys, out_values, out_bias) -> None:
    """One summary key and value per tile, weighted by the anchor's softmax, with its log-mass bias.

    Args:
        keys: ``(heads, tiles * 64, dim)`` in tile order.
        values: ``(heads, tiles * 64, dim)`` in the same order.
        anchor: ``(heads, dim)`` float32, each head's mean regrouped query.
        scale: Softmax scale.
        out_keys: ``(heads, tiles, dim)`` written with the summary keys.
        out_values: ``(heads, tiles, dim)`` written with the summary values.
        out_bias: ``(heads, tiles)`` float32 written with ``logsumexp(a.k) - a.k_summary``, scaled.
    """
    heads, rows, dim = keys.shape
    tiles = rows // TILE
    for head in range(heads):
        tile_keys = keys[head].view(tiles, TILE, dim).float()
        logits = (tile_keys @ anchor[head]) * scale
        weights = logits.softmax(-1)
        summary = (weights[:, None, :] @ tile_keys).squeeze(1).to(keys.dtype)
        del tile_keys
        out_keys[head] = summary
        out_values[head] = (weights[:, None, :] @ values[head].view(tiles, TILE, dim).float()).squeeze(1)
        out_bias[head] = logits.logsumexp(-1) - (summary.float() @ anchor[head]) * scale


class _Shape:
    """The tile table, summary bias and mask functions of one call shape, reused across calls."""

    def __init__(self, heads: int, tiles: int, rows: int, device):
        import torch

        self.heads, self.tiles, self.rows = heads, tiles, rows
        self.main = tiles * TILE
        self.rep_start = -(-rows // TILE) * TILE
        self.rep_blocks = -(-tiles // TILE)
        self.key_rows = self.rep_start + self.rep_blocks * TILE
        self.chosen = torch.zeros(heads, tiles, tiles, dtype=torch.bool, device=device)
        self.bias = torch.zeros(heads, tiles, dtype=torch.float32, device=device)
        chosen, bias, main, rep_start = self.chosen, self.bias, self.main, self.rep_start

        def mask_mod(b, h, q, kv):
            q_tile = (q // TILE).clamp(0, tiles - 1)
            rep = (kv - rep_start).clamp(0, tiles - 1)
            is_rep = kv >= rep_start
            summary = (kv < rep_start + tiles) & ~chosen[h, q_tile, rep]
            exact = (kv < rows) & ((kv >= main) | chosen[h, q_tile, (kv // TILE).clamp(0, tiles - 1)])
            return torch.where(is_rep, summary, exact)

        def score_mod(score, b, h, q, kv):
            rep = (kv - rep_start).clamp(0, tiles - 1)
            return torch.where(kv >= rep_start, score + bias[h, rep], score)

        self.mask_mod = mask_mod
        self.score_mod = score_mod

    def block_mask(self, picked, exact_rows: int):
        """The kernel's block mask: kept tiles and whole exact blocks full, the rest partial.

        Args:
            picked: ``(heads, tiles, count)`` int64 kept tiles from :func:`route`.
            exact_rows: Rows after the tiles that every query reads exactly.

        Returns:
            A ``BlockMask``.
        """
        import torch
        from torch.nn.attention.flex_attention import BlockMask

        heads, tiles, device = self.heads, self.tiles, picked.device
        whole = exact_rows // TILE
        full = [picked.to(torch.int32)]
        if whole:
            full.append(torch.arange(tiles, tiles + whole, dtype=torch.int32, device=device).expand(heads, tiles, -1))
        full = torch.cat(full, dim=2)
        partial = list(range(self.rep_start // TILE, self.rep_start // TILE + self.rep_blocks))
        if exact_rows % TILE:
            partial.insert(0, tiles + whole)
        partial = torch.tensor(partial, dtype=torch.int32, device=device).expand(heads, tiles, -1)
        counts = torch.full((1, heads, tiles), full.shape[2], dtype=torch.int32, device=device)
        part_counts = torch.full((1, heads, tiles), partial.shape[2], dtype=torch.int32, device=device)
        return BlockMask.from_kv_blocks(
            part_counts, partial[None].contiguous(), counts, full[None].contiguous(), BLOCK_SIZE=TILE,
            mask_mod=self.mask_mod, seq_lengths=(self.main, self.key_rows), compute_q_blocks=False,
        )


def _shape(heads: int, tiles: int, rows: int, device, persistent) -> _Shape:
    """The reused tables of one call shape, made inside ``persistent`` the first time."""
    key = (heads, tiles, rows, str(device))
    found = _shapes.get(key)
    if found is None:
        while len(_shapes) >= SHAPES_KEPT:
            _shapes.pop(next(iter(_shapes)))
        with persistent():
            found = _shapes[key] = _Shape(heads, tiles, rows, device)
        logger.info("H3 Sparse Attention: Spark-Attn on Triton compiles its kernel for %d rows, once per "
                    "session and size.", rows)
    return found


def head_chunk(heads: int, rows: int, per_row: int = BYTES_PER_HEAD_ROW) -> int:
    """Heads worked on together: the most that divide ``heads`` evenly within :data:`WORKING_BYTES`.

    Args:
        heads: Heads in the call.
        rows: Rows in the call.
        per_row: Working bytes per head and row.
    """
    most = max(1, WORKING_BYTES // max(1, rows * per_row))
    return max(size for size in range(1, heads + 1) if heads % size == 0 and size <= most)


def orders(q, k, rows: dict):
    """Every head's tile order of the regrouped rows, as row ids of the call.

    Args:
        q: ``(1, heads, tokens, dim)`` queries.
        k: Keys in the same layout.
        rows: The layout's row plan from :func:`plan`.

    Returns:
        ``(heads, regrouped rows)`` int64: whole tiles first, then the rows no tile takes.
    """
    import torch

    _, heads, tokens, _ = q.shape
    sparse, samples = rows["sparse"], rows["samples"]
    found = torch.empty(heads, sparse.numel(), dtype=torch.long, device=q.device)
    group = head_chunk(heads, tokens, REGROUP_BYTES_PER_HEAD_ROW)
    for first in range(0, heads, group):
        qh, kh = q[0, first:first + group], k[0, first:first + group]
        factor = _metric(qh.index_select(1, sparse.index_select(0, samples)))
        features = torch.bmm(kh.index_select(1, sparse), factor.to(kh.dtype))
        del factor
        found[first:first + group] = sparse[reblock(features)]
        del features
    return found


def attend(q, k, v, rows: dict, keep: float, dense, persistent):
    """Spark-Attn over one packed H3 call.

    Args:
        q: ``(1, heads, tokens, dim)`` queries after normalisation and rotation.
        k: Keys in the same layout.
        v: Values in the same layout.
        rows: The layout's row plan from :func:`plan`.
        keep: Share of tiles each query tile reads exactly, 0 to 1.
        dense: ``dense(q, k, v, heads)`` exact attention of ``(1, heads, n, dim)`` queries over
            whole keys, returning ``(1, n, heads * dim)``.
        persistent: A callable returning the context buffers kept across calls are made in.

    Returns:
        ``(1, tokens, heads * dim)`` in the queries' dtype, and the head group size.
    """
    import torch

    _, heads, tokens, dim = q.shape
    exact = rows["exact"]
    tiles = int(rows["sparse"].numel()) // TILE
    main = tiles * TILE
    scale = dim ** -0.5
    every = orders(q, k, rows)
    out = torch.empty(tokens, heads, dim, dtype=q.dtype, device=q.device)
    group = head_chunk(heads, tokens)
    shape = _shape(group, tiles, tokens, q.device, persistent)
    flex = _flex()
    for first in range(0, heads, group):
        qh, kh, vh = q[0, first:first + group], k[0, first:first + group], v[0, first:first + group]
        order = every[first:first + group]
        key_rows = torch.cat([order, exact.expand(group, -1)], dim=1)
        queries = torch.empty(1, group, main, dim, dtype=q.dtype, device=q.device)
        keys = torch.empty(1, group, shape.key_rows, dim, dtype=q.dtype, device=q.device)
        values = torch.empty_like(keys)
        keys[0, :, tokens:].zero_()
        values[0, :, tokens:].zero_()
        for head in range(group):
            torch.index_select(qh[head], 0, order[head, :main], out=queries[0, head])
            torch.index_select(kh[head], 0, key_rows[head], out=keys[0, head, :tokens])
            torch.index_select(vh[head], 0, key_rows[head], out=values[0, head, :tokens])
        picked = route(queries[0], keys[0, :, :main], keep)
        shape.chosen.zero_()
        shape.chosen.scatter_(2, picked, True)
        anchor = queries[0].sum(1, dtype=torch.float32) / main
        reps = slice(shape.rep_start, shape.rep_start + tiles)
        reweight(keys[0, :, :main], values[0, :, :main], anchor, scale, keys[0, :, reps], values[0, :, reps],
                 shape.bias)
        mask = shape.block_mask(picked, tokens - main)
        del picked
        result = flex(queries, keys, values, score_mod=shape.score_mod, block_mask=mask, scale=scale)[0]
        del queries, mask
        for head in range(group):
            out[:, first + head].index_copy_(0, order[head, :main], result[head])
        del result
        if tokens > main:
            asked = key_rows[:, main:]
            exact_q = torch.stack([qh[head].index_select(0, asked[head]) for head in range(group)])[None]
            answer = dense(exact_q, kh[None], vh[None], group).view(asked.shape[1], group, dim)
            for head in range(group):
                out[:, first + head].index_copy_(0, asked[head], answer[:, head])
            del exact_q, answer
        del keys, values, order, key_rows
    del every
    return out.view(1, tokens, heads * dim), group
