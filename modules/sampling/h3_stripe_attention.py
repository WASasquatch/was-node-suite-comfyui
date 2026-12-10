"""StripeAttn for MiniMax H3.

Rows ahead of the video read every key. Each video row reads those rows, the frames around its
own, its own stripe in every frame and the routed blocks, under one softmax.
"""

from __future__ import annotations

import math

from .. import log
from .h3_sparse_attention import _outside_graph, blocks_of

__all__ = ["ANCHOR", "BLOCK", "BUDGET", "STRIPES", "WEIGHTS", "WINDOW", "anchor_blocks", "describe",
           "kernel_problem", "patch", "routed_count", "stripe_edges"]

logger = log.get_logger("sampling.h3_stripe_attention")

#: Video rows in one routing block.
BLOCK = 64

#: Stripes a frame is cut into.
STRIPES = 8

#: Frames on each side of a row's own frame read whole.
WINDOW = 1

#: Share of the routing blocks every video row reads.
BUDGET = 0.04

#: Share of the routed blocks placed at even spacing.
ANCHOR = 0.25

#: Weights of the audio, text and video scores.
WEIGHTS = (0.4, 0.3, 0.3)

#: Segment kinds whose queries make the audio score.
AUDIO_KINDS = ("audio", "cond_audio", "ref_audio")

#: Segment kinds whose queries make the text score.
TEXT_KINDS = ("text",)

#: Scores one routing pass holds at once.
SCORE_CHUNK = 1 << 25

#: Key tables kept for reuse, one per latent shape.
TABLES_KEPT = 4

#: Kernel block sizes and launch settings by query block: ``(key block, warps, stages)``.
LAUNCH = {64: (128, 8, 2), 128: (64, 8, 3)}

#: The tally entry of a call that ran sparse.
SPARSE = "sparse"

#: Kernel variants already launched in this process.
_COMPILED: set = set()


def kernel_problem(device=None) -> str | None:
    """Why the paged kernel cannot run here, or ``None`` where it can.

    Args:
        device: The device to ask about, or ``None`` for any CUDA device.

    Returns:
        A sentence naming what is missing.
    """
    import torch

    if getattr(torch.version, "hip", None) or not torch.cuda.is_available():
        return "its kernel runs on NVIDIA GPUs only"
    if device is not None and device.type != "cuda":
        return f"its kernel runs on NVIDIA GPUs only, and the model is on {device}"
    return None


def stripe_edges(lines: int, stripes: int, columns: int = 1) -> list[int]:
    """Where each stripe of a frame starts, as a token position within the frame, and the frame's size last.

    Args:
        lines: Token rows in one frame.
        stripes: Stripes the frame is cut into, at most ``lines``.
        columns: Tokens in one token row.

    Returns:
        ``stripes + 1`` positions; stripe ``s`` holds whole token rows, positions ``[edges[s], edges[s + 1])``.
    """
    stripes = max(1, min(int(stripes), int(lines)))
    return [(stripe * lines + stripes - 1) // stripes * columns for stripe in range(stripes + 1)]


def routed_count(blocks: int, budget: float, anchor: float) -> tuple[int, int]:
    """How many routing blocks are read, and how many of those are anchors.

    Args:
        blocks: Routing blocks in the video.
        budget: Share of them read, 0 to 1.
        anchor: Share of the read blocks placed at even spacing, 0 to 1.

    Returns:
        ``(read, anchors)``.
    """
    read = min(int(blocks), int(math.floor(budget * blocks + 1e-9)))
    return read, min(read, int(math.ceil(anchor * read - 1e-9)))


def anchor_blocks(blocks: int, anchors: int) -> list[int]:
    """Anchor blocks at the midpoints of ``anchors`` equal spans of the video.

    Args:
        blocks: Routing blocks in the video.
        anchors: Anchors to place.

    Returns:
        The block indices, ascending.
    """
    return [((2 * index + 1) * blocks) // (2 * anchors) for index in range(anchors)]


def describe(stripes: int, window: int, budget: float, anchor: float, weights, start_percent: float,
             end_percent: float) -> str:
    """One line naming the settings a patched model runs under.

    Returns:
        The summary.
    """
    total = sum(weights)
    audio, text, video = (weight / total for weight in weights)
    routing = (f"{budget * 100:g}% of blocks routed, {anchor * 100:g}% of those as anchors, weights audio "
               f"{audio:.2g}, text {text:.2g}, video {video:.2g}") if budget > 0 else "no routed blocks"
    return (f"stripe-attn: {stripes} stripes, window of {2 * window + 1} frames, {routing}, "
            f"steps {start_percent * 100:g}% to {end_percent * 100:g}%")


class _Table:
    """The key lists of one latent shape, a row per query stripe, and the query blocks reading them."""

    def __init__(self, prefix: int, frames: int, rows: int, columns: int, stripes: int, window: int, routed: int,
                 device):
        import torch

        edges = stripe_edges(rows // columns, stripes, columns)
        stripes = len(edges) - 1
        self.prefix, self.frames, self.rows, self.stripes, self.window = prefix, frames, rows, stripes, window
        self.columns = columns
        self.block_m = 64 if max(edges[index + 1] - edges[index] for index in range(stripes)) <= 64 else 128
        video = torch.arange(frames * rows, dtype=torch.int32).view(frames, rows) + prefix
        head = torch.arange(prefix, dtype=torch.int32)
        lists, starts, lengths, owners = [], [], [], []
        for frame in range(frames):
            low, high = max(0, frame - window), min(frames - 1, frame + window)
            near = video[low:high + 1].reshape(-1)
            far = torch.cat([video[:low], video[high + 1:]])
            for stripe in range(stripes):
                lists.append(torch.cat([head, near, far[:, edges[stripe]:edges[stripe + 1]].reshape(-1)]))
                first, last = (prefix + frame * rows + edges[stripe + index] for index in (0, 1))
                for begin in range(first, last, self.block_m):
                    starts.append(begin)
                    lengths.append(min(self.block_m, last - begin))
                    owners.append(frame * stripes + stripe)
        fixed = torch.tensor([found.numel() for found in lists], dtype=torch.int64)
        # One spare column takes the routed rows a list already holds.
        self.width = int(fixed.max()) + routed + 1
        keys = torch.zeros(len(lists), self.width, dtype=torch.int32)
        for index, found in enumerate(lists):
            keys[index, :found.numel()] = found
        tokens = prefix + frames * rows
        as_int = lambda values: torch.tensor(values, dtype=torch.int32, device=device)  # noqa: E731
        self.keys = keys.to(device)
        self.fixed = fixed.to(device)
        self.count = fixed.to(device=device, dtype=torch.int32)
        self.starts, self.lengths, self.owners = as_int(starts), as_int(lengths), as_int(owners)
        self.edges = torch.tensor(edges[1:], dtype=torch.int64, device=device)
        self.frame_index = torch.arange(frames, device=device).view(frames, 1)
        self.stripe_index = torch.arange(stripes, device=device).view(stripes, 1)
        self.block_rows = torch.arange(BLOCK, device=device)
        # Rows ahead of the video read one list holding every row.
        self.every = torch.arange(tokens, dtype=torch.int32, device=device).view(1, tokens)
        self.every_count = as_int([tokens])
        ahead = list(range(0, prefix, self.block_m))
        self.ahead_starts = as_int(ahead)
        self.ahead_lengths = as_int([min(self.block_m, prefix - begin) for begin in ahead])
        self.ahead_owners = torch.zeros(len(ahead), dtype=torch.int32, device=device)

    def write_routed(self, blocks):
        """Append the rows of the routed blocks to every list that does not hold them yet.

        Args:
            blocks: Routing block indices, a 1D integer tensor.

        Returns:
            Mean keys a video row reads, counting the rows ahead of the video.
        """
        import torch

        if blocks is None or blocks.numel() == 0:
            self.count.copy_(self.fixed)
            return float(self.fixed.double().mean())
        rows = (blocks.view(-1, 1) * BLOCK + self.block_rows).reshape(-1)
        rows = rows[rows < self.frames * self.rows]
        frame = torch.div(rows, self.rows, rounding_mode="floor")
        stripe = torch.bucketize(rows - frame * self.rows, self.edges, right=True)
        near = (frame.view(1, -1) - self.frame_index).abs() <= self.window
        own = stripe.view(1, -1) == self.stripe_index
        keep = ~(near.unsqueeze(1) | own.unsqueeze(0)).view(self.frames * self.stripes, -1)
        column = torch.where(keep, self.fixed.view(-1, 1) + keep.cumsum(1) - 1, self.width - 1)
        self.keys.scatter_(1, column, (rows + self.prefix).to(torch.int32).expand(column.shape))
        count = self.fixed + keep.sum(1)
        self.count.copy_(count)
        return float(count.double().mean())


class _Shared:
    """What every patched layer of one model shares: the settings, the key tables and the run's tally."""

    def __init__(self, stripes: int, window: int, budget: float, anchor: float, weights, high: float, low: float):
        self.stripes, self.window = int(stripes), int(window)
        self.budget, self.anchor = float(budget), float(anchor)
        total = float(sum(weights))
        self.weights = tuple(float(weight) / total for weight in weights)
        self.high, self.low = high, low
        self.tables: dict = {}
        self.tally: dict = {}
        self.reported: set = set()

    def reset(self):
        """Log the run's tally, then forget it and the key tables."""
        if self.tally:
            ran = self.tally.get(SPARSE, 0)
            dense = {cause: calls for cause, calls in self.tally.items() if cause != SPARSE}
            if dense:
                causes = ", ".join(f"{calls} {cause}" for cause, calls in sorted(dense.items(), key=lambda item: -item[1]))
                logger.info("H3 Stripe Attention: %d layer calls ran sparse and %d ran dense: %s.", ran,
                            sum(dense.values()), causes)
            else:
                logger.info("H3 Stripe Attention: all %d layer calls ran sparse.", ran)
        self.tally, self.tables, self.reported = {}, {}, set()

    def report(self, key, level: str, message: str, *values):
        """Log a message once per run."""
        if key not in self.reported:
            self.reported.add(key)
            getattr(logger, level)(message, *values)

    def in_window(self, options) -> bool:
        """Whether a step's noise level lies where sparse attention runs."""
        sigmas = (options or {}).get("sigmas")
        if sigmas is None:
            return True
        sigma = float(sigmas.flatten()[0]) if hasattr(sigmas, "flatten") else float(sigmas[0])
        return self.low <= sigma <= self.high

    def geometry(self, x, options, layout) -> dict | None:
        """The row layout one block call runs sparse under, or ``None`` where it runs dense, tallied either way.

        Returns:
            ``{"prefix", "frames", "rows", "columns", "audio", "text"}``: the rows ahead of the video, its
            frames, rows per frame and tokens per patch row, and the row spans scored as audio and as text.
        """
        found, cause = self._geometry(x, options, layout)
        outcome = SPARSE if cause is None else cause
        self.tally[outcome] = self.tally.get(outcome, 0) + 1
        return found

    def _geometry(self, x, options, layout):
        if not self.in_window(options):
            return None, "outside start_percent to end_percent"
        tokens = int(x.shape[0])
        segments = list(getattr(layout, "segments", ()))
        if getattr(layout, "seq_len", None) != tokens or not segments or segments[-1][2] != "video":
            self.report(("layout",), "warning", "H3 Stripe Attention runs dense: the call carries no MiniMax H3 "
                        "layout matching its %d rows.", tokens)
            return None, "without the H3 layout"
        start, end, _ = segments[-1]
        frames = int(layout.signature[1])
        columns = int(layout.signature[3]) // 2
        if frames <= 0 or columns <= 0 or (end - start) % (frames * columns):
            self.report(("grid",), "warning", "H3 Stripe Attention runs dense: %d video rows do not divide into "
                        "%d frames of %d columns.", end - start, frames, columns)
            return None, "without a frame grid"
        if frames <= 2 * self.window + 1:
            self.report(("short",), "info", "H3 Stripe Attention runs dense: the %d latent frames all lie inside "
                        "the window of %d.", frames, 2 * self.window + 1)
            return None, "with every frame inside the window"
        problem = kernel_problem(x.device)
        if problem is not None:
            self.report(("kernel",), "warning", "H3 Stripe Attention runs dense: %s.", problem)
            return None, "off an NVIDIA GPU"
        spans = lambda kinds: [(a, b) for a, b, kind in segments if kind in kinds]  # noqa: E731
        return {"prefix": start, "frames": frames, "rows": (end - start) // frames, "columns": columns,
                "audio": spans(AUDIO_KINDS), "text": spans(TEXT_KINDS)}, None

    def table(self, geometry: dict, device) -> _Table:
        """The key table of a row layout, made once per latent shape."""
        blocks = -(-geometry["frames"] * geometry["rows"] // BLOCK)
        routed = routed_count(blocks, self.budget, self.anchor)[0] * BLOCK
        key = (geometry["prefix"], geometry["frames"], geometry["rows"], geometry["columns"], str(device))
        found = self.tables.get(key)
        if found is None:
            with _outside_graph():
                found = _Table(geometry["prefix"], geometry["frames"], geometry["rows"], geometry["columns"],
                               self.stripes, self.window, routed, device)
            while len(self.tables) >= TABLES_KEPT:
                self.tables.pop(next(iter(self.tables)))
            self.tables[key] = found
        return found

    def route(self, q, k, geometry: dict):
        """The routing blocks every video row reads at this layer and step.

        Args:
            q: Queries as ``(heads, rows, width)``.
            k: Keys in the same layout.
            geometry: The row layout from :meth:`geometry`.

        Returns:
            Block indices as a 1D tensor, or ``None`` where no block is routed.
        """
        import torch

        prefix, video = geometry["prefix"], geometry["frames"] * geometry["rows"]
        blocks = -(-video // BLOCK)
        read, anchors = routed_count(blocks, self.budget, self.anchor)
        if read == 0:
            return None
        placed = torch.tensor(anchor_blocks(blocks, anchors), dtype=torch.int64, device=q.device)
        if anchors == read:
            return placed
        heads, _, width = q.shape
        scale = width ** -0.5

        def means(x):
            whole = video // BLOCK
            found = x[:, prefix:prefix + whole * BLOCK].reshape(heads, whole, BLOCK, width).sum(2, dtype=torch.float32)
            found /= BLOCK
            if whole < blocks:
                found = torch.cat([found, x[:, prefix + whole * BLOCK:prefix + video].float().mean(1, keepdim=True)], 1)
            return found

        key_means = means(k).transpose(1, 2)

        def share(queries):
            # The mean over a modality's queries and the heads of each query's softmax over the blocks.
            count = queries.shape[1]
            if count == 0:
                return torch.full((blocks,), 1.0 / blocks, dtype=torch.float32, device=q.device)
            total = torch.zeros(blocks, dtype=torch.float32, device=q.device)
            step = max(1, SCORE_CHUNK // (heads * blocks))
            for begin in range(0, count, step):
                scores = torch.bmm(queries[:, begin:begin + step].float(), key_means) * scale
                total += scores.softmax(-1).sum((0, 1))
            return total / (count * heads)

        def gathered(spans):
            if not spans:
                return q[:, :0]
            return q[:, spans[0][0]:spans[0][1]] if len(spans) == 1 else torch.cat([q[:, a:b] for a, b in spans], 1)

        score = torch.zeros(blocks, dtype=torch.float32, device=q.device)
        for weight, queries in zip(self.weights, (lambda: gathered(geometry["audio"]),
                                                  lambda: gathered(geometry["text"]), lambda: means(q))):
            if weight > 0:
                score += weight * share(queries())
        score[placed] = -math.inf
        return torch.cat([placed, score.topk(read - anchors).indices])

    def attend(self, q, k, v, geometry: dict):
        """Attention of one layer over each row's key list.

        Args:
            q: Queries as ``(1, heads, rows, width)``, normed and rotated.
            k: Keys in the same layout.
            v: Values in the same layout.
            geometry: The row layout from :meth:`geometry`.

        Returns:
            ``(1, rows, heads * width)`` in the queries' dtype.
        """
        import torch

        from .h3_stripe_kernel import paged_attention

        q, k, v = (x[0] if x.stride(-1) == 1 else x[0].contiguous() for x in (q, k, v))
        heads, tokens, width = q.shape
        table = self.table(geometry, q.device)
        read = table.write_routed(self.route(q, k, geometry))
        out = torch.empty(tokens, heads, width, dtype=q.dtype, device=q.device)
        block_n, warps, stages = LAUNCH[table.block_m]
        strides = [stride for x in (q, k, v) for stride in (x.stride(1), x.stride(0))]

        def launch(keys, count, owners, starts, lengths):
            if starts.numel():
                paged_attention[(starts.numel(), heads)](
                    q, k, v, out, keys, count, owners, starts, lengths, keys.shape[1], *strides, width ** -0.5,
                    HEADS=heads, WIDTH=width, BLOCK_M=table.block_m, BLOCK_N=block_n, num_warps=warps,
                    num_stages=stages)

        variant = (table.block_m, heads, width, str(q.dtype))
        if variant not in _COMPILED:
            _COMPILED.add(variant)
            logger.info("H3 Stripe Attention: compiling its kernel for %d heads of width %d, once per session.",
                        heads, width)
        launch(table.every, table.every_count, table.ahead_owners, table.ahead_starts, table.ahead_lengths)
        launch(table.keys, table.count, table.owners, table.starts, table.lengths)
        video = table.frames * table.rows
        self.report(("sparse", tokens), "info",
                    "H3 Stripe Attention: %d rows, %d ahead of the video read every key; %d frames of %d by %d "
                    "patches in %d stripes of whole patch rows, each video row reading about %.1f%% of the video "
                    "keys.", tokens, table.prefix, table.frames, table.rows // table.columns, table.columns,
                    table.stripes, (read - table.prefix) / video * 100.0)
        return out.view(1, tokens, heads * width)


class _StripeBlock:
    """A block replacement running one H3 block with StripeAttn as its attention."""

    def __init__(self, shared: _Shared, attn, previous=None):
        self.shared = shared
        self.attn = attn
        self.previous = previous

    def __call__(self, args, extra_args):
        geometry = self.shared.geometry(args["img"], args.get("transformer_options"), args.get("layout"))
        if geometry is not None:

            def override(func, q, k, v, heads, **kwargs):
                return self.shared.attend(q, k, v, geometry)

            def attention(h, rope_freqs=None, transformer_options={}):
                options = {**(transformer_options or {}), "optimized_attention_override": override}
                return self.attn(h, rope_freqs=rope_freqs, transformer_options=options)

            args = {**args, "attention": attention}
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
        """Forget the run's tally and key tables after sampling."""
        self.shared.reset()
        if hasattr(self.previous, "cleanup"):
            self.previous.cleanup()


def patch(model, stripes: int = STRIPES, window: int = WINDOW, budget: float = BUDGET, anchor: float = ANCHOR,
          weights=WEIGHTS, start_percent: float = 0.0, end_percent: float = 1.0):
    """A clone of a MiniMax H3 model whose every layer attends with StripeAttn.

    Args:
        model: A MiniMax H3 model patcher.
        stripes: Stripes each frame is cut into.
        window: Frames on each side of a row's own frame read whole.
        budget: Share of the 64-row routing blocks every video row reads, 0 to 1.
        anchor: Share of the routed blocks placed at even spacing, 0 to 1.
        weights: Weights of the audio, text and video scores, scaled to sum to 1.
        start_percent: Point in the noise schedule sparse attention starts.
        end_percent: Point in the noise schedule it stops.

    Returns:
        The patched clone.

    Raises:
        ValueError: The model is not MiniMax H3, or a setting is out of range.
    """
    if stripes < 1 or window < 0:
        raise ValueError(f"H3 Stripe Attention takes at least 1 stripe and a window of 0 or more, and was given "
                         f"{stripes} stripes and a window of {window}.")
    if not 0.0 <= budget <= 1.0 or not 0.0 <= anchor <= 1.0:
        raise ValueError(f"H3 Stripe Attention takes a routing share and an anchor share from 0 to 1, and was "
                         f"given {budget:g} and {anchor:g}.")
    if len(weights) != 3 or min(weights) < 0 or sum(weights) <= 0:
        raise ValueError("H3 Stripe Attention takes three routing weights of 0 or more, at least one above 0.")
    blocks = blocks_of(model)
    sampling = model.get_model_object("model_sampling")
    high = math.inf if start_percent <= 0.0 else float(sampling.percent_to_sigma(start_percent))
    low = -math.inf if end_percent >= 1.0 else float(sampling.percent_to_sigma(end_percent))
    shared = _Shared(stripes, window, budget, anchor, weights, high, low)
    patched = model.clone()
    for layer, block in enumerate(blocks):
        options = patched.model_options.get("transformer_options", {})
        previous = options.get("patches_replace", {}).get("dit", {}).get(("double_block", layer))
        patched.set_model_patch_replace(_StripeBlock(shared, block.attn, previous), "dit", "double_block", layer)
    return patched
