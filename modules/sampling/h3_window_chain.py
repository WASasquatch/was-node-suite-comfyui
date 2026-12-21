"""MiniMax H3 context windows sampled one after another while structure forms, then together.

The noisy steps run a window at a time, each holding the frames it shares with the windows
before; the rest run over every window at once.
"""

from __future__ import annotations

import json
from typing import NamedTuple

from .. import log
from ..latent import h3_keyframes
from ..lora.schedule import RUN_SIGMAS

__all__ = ["BLOCKS", "KEY", "SPANS", "SPREADS", "TAKE_FROM", "Settings", "block_list", "check_grid", "install"]

logger = log.get_logger("sampling.h3_window_chain")

#: The name the sampling wrapper is filed under on a model.
KEY = "was_h3_window_chain"

#: The ``transformer_options`` key a chained pass files its window under: ``(start, end)`` in each stream.
SPANS = "was_h3_window_spans"

#: The ``model_options`` key a take's director is handed to the chained sampler under.
DIRECTION = "was_h3_window_direction"

#: The axis of a video latent that runs through time.
TIME = 2

#: Latents in one block of the video latent, the first of which holds a single frame.
BLOCK = 5

#: The blocks anchor attention acts in unless others are typed.
BLOCKS = "31-33, 36-44, 47"

#: The most blocks a list may name.
MAX_BLOCKS = 256

#: How carry noise is spread over the held frames, the first being the default.
SPREADS = ("fade to the join", "even", "eased fade", "taper at the join")

#: Held latents the taper spread fades over before the join.
TAPER = 4

#: What gives up attention when anchor attention weighs the anchors up, the first being the default.
TAKE_FROM = ("held frames", "everything")

#: Picture size, in latents a side, the sound is first sampled at with ``sound_first``.
SOUND_GRID = 4

#: A held frame counts as context for anchor attention below this hold value.
HELD_BELOW = 0.5

#: Added to each pass's seed, so a sampler that draws noise does not repeat it window to window.
SEED_STRIDE = 7919


class Settings(NamedTuple):
    """How a run is chained.

    Attributes:
        latents: Video latents in the whole clip.
        chain_until: Steps starting above this sigma run a window at a time; 0 chains every
            step, 1 none.
        opening: ``{window: latent}`` for each window, from 0, that opens a scene, and the
            latent of the window the scene starts at.
        front: Hold the scene's first frame at the head of its later windows.
        back: Hold the scene's first window's last single frame after the end of its later
            windows.
        finish: Hand every window's finished frames to the next, not its last estimate.
        carry_noise: Share of each step's noise the held frames are given, 0 to 1.
        carry_spread: One of :data:`SPREADS`.
        balance: How many times the anchor frames outweigh the held frames in attention; 1
            leaves attention alone.
        blocks: The blocks attention is moved in, as :data:`BLOCKS`.
        voice: Hold the sound of the scene's first window after the end of its later windows.
        tone: How far each later window's closing frames are drawn back to the brightness of
            its scene's first window, 0 to 1.
        in_ram: Keep the whole clip's latents and every window's prompt in system RAM, the window being
            sampled on the device.
        front_step: The step, from 0, the first frame is held from in later windows.
        back_step: The step, from 0, the first window's last frame is held from.
        freenoise: Repeat the first window's starting noise in every later window.
        take_from: One of :data:`TAKE_FROM`.
        anchor_latent: A video latent ``[B, C, 1, H, W]`` held as the first frame in place of
            the first window's, or None.
        sound_first: Sample the sound alone on a small picture, then the picture with that
            sound held.
        resume: Keep each finished window on disk until the run ends, and pick a run that
            stopped back up from its last kept window.
    """

    latents: int
    chain_until: float = 0.0
    opening: dict = {0: 0}
    front: bool = False
    back: bool = False
    finish: bool = True
    carry_noise: float = 0.0
    carry_spread: str = SPREADS[0]
    balance: float = 1.0
    blocks: str = BLOCKS
    voice: bool = False
    tone: float = 0.0
    in_ram: bool = True
    front_step: int = 0
    back_step: int = 0
    freenoise: bool = False
    take_from: str = TAKE_FROM[0]
    anchor_latent: object = None
    sound_first: bool = False
    resume: bool = False


def _channel_means(video):
    """The mean of every channel of a video latent, shaped to add back onto it."""
    return video.float().mean(dim=(0, 2, 3, 4), keepdim=True)


def _light(model, channels: int):
    """How to read and lift a video latent's brightness, or None.

    Args:
        model: The model being sampled, whose latent format maps latents to colours.
        channels: Channels in the video latent.

    Returns:
        ``(measure, lift)``, each shaped like :func:`_channel_means`: per-channel weights giving
        brightness, and the smallest channel shift that raises red, green and blue by one each.
    """
    import torch

    factors = getattr(getattr(model, "latent_format", None), "latent_rgb_factors", None)
    if not factors or len(factors) != channels:
        return None
    rgb = torch.tensor(factors, dtype=torch.float64)
    measure = rgb @ torch.tensor([0.299, 0.587, 0.114], dtype=torch.float64)
    lift = rgb @ torch.linalg.solve(rgb.T @ rgb, torch.ones(3, dtype=torch.float64))
    shape = (1, channels, 1, 1, 1)
    return measure.float().view(shape), lift.float().view(shape)


def block_list(text: str, count: int) -> list[int]:
    """Block numbers from a list such as ``31-33, 36-44, 47``.

    Args:
        text: Numbers and ranges, comma separated.
        count: Blocks the model has.

    Returns:
        The blocks named, in order, each once.

    Raises:
        ValueError: An entry is not a number or a range, or names a block the model lacks.
    """
    found: list[int] = []
    for part in str(text or "").split(","):
        entry = part.strip()
        if not entry:
            continue
        first, _, last = entry.partition("-")
        try:
            low = int(first)
            high = int(last) if last.strip() else low
        except ValueError:
            raise ValueError(
                f"`{entry}` is not a block or a range of blocks. Type numbers such as {BLOCKS}.") from None
        if low > high or low < 0 or high >= count or high - low >= MAX_BLOCKS:
            raise ValueError(f"`{entry}` is outside this model's blocks, 0 to {count - 1}.")
        found.extend(index for index in range(low, high + 1) if index not in found)
    return found[:MAX_BLOCKS]


def _attend(attn, q, k, v, options):
    """Attention for ``(rows, heads, head_dim)`` queries, keys and values, as ``(rows, heads, head_dim)``."""
    import comfy.ldm.modules.attention as attention

    out = attention.optimized_attention(
        q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0),
        int(attn.heads), preferred_attention=getattr(attn, "comfy_attention", None), mask=None,
        skip_reshape=True, transformer_options=options)
    return out.reshape(q.shape[0], q.shape[1], -1)


#: Window sizes whose anchor attention shares were logged, so each is logged once.
_SHARES_LOGGED: set = set()


def _report_shares(tokens: int, anchors: int, context: int, balance: float, before, after) -> None:
    """Logs, once per window size, the share of attention the anchor frames take before and after balancing."""
    key = (tokens, anchors, context, balance)
    if key in _SHARES_LOGGED:
        return
    if len(_SHARES_LOGGED) > 64:
        _SHARES_LOGGED.clear()
    _SHARES_LOGGED.add(key)
    logger.info(
        "H3 window chain: anchor attention x%g over %d anchor and %d held rows of %d tokens: the anchor "
        "frames take %.1f%% of attention, %.1f%% after balancing", balance, anchors, context, tokens,
        100.0 * float(before.mean()), 100.0 * float(after.mean()))


def anchor_attention(attn, x, rope_freqs, options, anchors, context, balance: float, everything: bool = False):
    """One block's attention with the anchor frames outweighing the held frames, or every other token.

    Args:
        attn: The block's attention module.
        x: The normalised block input, ``(tokens, hidden)``.
        rope_freqs: The call's rotation table, or None.
        options: The call's transformer options.
        anchors: Rows of the anchor frames, a long tensor.
        context: Rows of the held frames, a long tensor.
        balance: The weight on the anchor frames when each token's attention to anchor and
            held frames together is split between them again.
        everything: Weigh the anchor frames against every token, as if each anchor key's
            score were multiplied by ``balance``; ``context`` is then unused.

    Returns:
        The attention output after ``out_proj``, ``(tokens, hidden)``.
    """
    import torch

    import comfy.model_management
    import comfy.quant_ops

    count = x.shape[0]
    heads, width = int(attn.heads), int(attn.head_dim)
    q, k, v = attn.qkv_proj(x).split(heads * width, dim=-1)
    v = v.view(count, heads, width)
    if rope_freqs is not None:
        q = q.view(1, count, heads, width)
        k = k.view(1, count, heads, width)
        qw = comfy.model_management.cast_to(attn.q_norm.weight, device=x.device)
        kw = comfy.model_management.cast_to(attn.k_norm.weight, device=x.device)
        turned = rope_freqs.shape[-3] * 2
        if comfy.model_management.in_training:
            q, k = comfy.quant_ops.ck.rms_rope_split_half(q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps,
                                                          rot_dim=turned)
        else:
            comfy.quant_ops.ck.rms_rope_split_half_(q, k, rope_freqs, qw, kw, epsilon=attn.q_norm.eps,
                                                    rot_dim=turned)
        q, k = q[0], k[0]
    else:
        q = attn.q_norm(q.view(count, heads, width))
        k = attn.k_norm(k.view(count, heads, width))

    out = _attend(attn, q, k, v, options)
    if everything:
        # The anchor share a, read back with a marker value, becomes b*a / (1 + (b - 1)*a).
        marks = torch.zeros_like(v)
        marks[anchors, :, 0] = 1
        on_anchor = _attend(attn, q, k, marks, options)[..., 0:1].float().clamp_(0.0, 1.0)
        del marks
        _report_shares(count, len(anchors), 0, float(balance), on_anchor,
                       float(balance) * on_anchor / (1.0 + (float(balance) - 1.0) * on_anchor))
        drawn = _attend(attn, q, k.index_select(0, anchors), v.index_select(0, anchors), options)
        gain = ((float(balance) - 1.0) * on_anchor).to(out.dtype)
        out = (out + drawn * gain) / (1.0 + gain)
        return attn.out_proj(out.reshape(count, heads * width))
    # Two marker values read each token's share of attention on the anchor and on the held
    # frames back out of the same attention the block runs.
    marks = torch.zeros_like(v)
    marks[anchors, :, 0] = 1
    marks[context, :, 1] = 1
    shares = _attend(attn, q, k, marks, options)
    del marks
    on_anchor = shares[..., 0:1].float().clamp_(0.0, 1.0)
    on_context = shares[..., 1:2].float().clamp_(0.0, 1.0)
    del shares
    weighed = float(balance) * on_anchor + on_context
    wanted = torch.where(weighed > 1e-12,
                         (on_anchor + on_context) * float(balance) * on_anchor / weighed.clamp_min(1e-12),
                         on_anchor)
    _report_shares(count, len(anchors), len(context), float(balance), on_anchor, wanted)
    moved = (wanted - on_anchor).to(out.dtype)
    del on_anchor, on_context, weighed, wanted
    drawn = _attend(attn, q, k.index_select(0, anchors), v.index_select(0, anchors), options)
    drawn -= _attend(attn, q, k.index_select(0, context), v.index_select(0, context), options)
    out += drawn * moved
    return attn.out_proj(out.reshape(count, heads * width))


class _AnchorBlock:
    """A block replacement applying anchor attention while an anchored window is sampled."""

    def __init__(self, state: dict, attn, previous=None):
        self.state = state
        self.attn = attn
        self.previous = previous

    def __call__(self, args, extra_args):
        watch, layout = self.state.get("attention"), args.get("layout")
        if watch is not None and layout is not None:
            video = next(((a, b) for a, b, kind in getattr(layout, "segments", ()) if kind == "video"), None)
            signature = getattr(layout, "signature", None)
            frames = int(signature[1]) if signature else 0
            if video is not None and frames == watch["frames"] and (video[1] - video[0]) % frames == 0:
                import torch

                rows = (video[1] - video[0]) // frames
                device = args["img"].device
                spread = torch.arange(rows, device=device)
                anchors = torch.cat([video[0] + row * rows + spread for row in watch["anchors"]])
                everything = bool(watch.get("everything"))
                context = (anchors[:0] if everything else
                           torch.cat([video[0] + row * rows + spread for row in watch["context"]]))
                balance = watch["balance"]

                def anchored(h, rope_freqs=None, transformer_options={}):
                    return anchor_attention(self.attn, h, rope_freqs, transformer_options, anchors, context, balance,
                                            everything)

                anchored._uses_optimized_attention = True
                args = {**args, "attention": anchored}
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


def _noised_rows(first: int, last: int, strength: float, spread: str) -> list[tuple[int, float]]:
    """The hold value each held latent from ``first`` to ``last`` takes, as ``(latent, value)``."""
    if strength <= 0.0 or last < first:
        return []
    if spread == SPREADS[1]:
        return [(row, float(strength)) for row in range(first, last + 1)]
    if spread == SPREADS[3]:
        rows = [(row, float(strength) * min(1.0, (last - row) / TAPER)) for row in range(first, last + 1)]
        return [(row, value) for row, value in rows if value > 0.0]
    if last == first:
        return []
    power = 2 if spread == SPREADS[2] else 1
    return [(row, float(strength) * ((last - row) / (last - first)) ** power) for row in range(first, last)]


def _taper_mask(previous, rows, shapes, utils):
    """A denoise mask function scaling the tapered rows by the next noise level over the current one each step.

    Args:
        previous: The function already set, or None.
        rows: ``(latent, value)`` of the window's partly held video latents.
        shapes: The pass's stream shapes.
        utils: ``comfy.utils``.
    """
    import torch

    def scaled(sigma, mask, extra_options):
        if previous is not None:
            mask = previous(sigma, mask, extra_options)
        sigmas = extra_options.get("sigmas")
        if sigmas is None:
            return mask
        table = sigmas.flatten().float().cpu()
        level = float(torch.as_tensor(sigma).flatten()[0])
        index = int(torch.argmin((table - level).abs()))
        following = float(table[index + 1]) if index + 1 < table.numel() else 0.0
        ratio = max(0.0, min(1.0, following / level)) if level > 0 else 0.0
        try:
            parts = [part.clone() for part in utils.unpack_latents(mask, shapes)]
        except Exception:
            return mask
        for row, value in rows:
            parts[0].narrow(TIME, row, 1).fill_(value * ratio)
        return utils.pack_latents(parts)[0]

    return scaled


class _Run:
    """One sampling run chained over its windows."""

    def __init__(self, settings: Settings, state: dict, executor, guider, sigmas, extra_args, callback, noise,
                 latent_image, denoise_mask, disable_pbar, handler):
        import torch

        import comfy.utils

        self.torch, self.utils = torch, comfy.utils
        self.settings, self.shared = settings, state
        self.executor, self.guider, self.sigmas = executor, guider, sigmas
        self.extra_args, self.callback, self.disable_pbar = extra_args, callback, disable_pbar
        self.noise, self.latent_image, self.denoise_mask = noise, latent_image, denoise_mask
        self.device = latent_image.device
        self.handler = handler
        self.inner = guider.inner_model
        self.sampling = self.inner.model_sampling
        self.scale = float(getattr(self.sampling, "noise_scale", 1.0))
        self.shapes = list(self.inner.latent_shapes)
        self.dims = self.inner.context_window_modality_dims(self.shapes, TIME)
        self.conds = guider.conds
        self.cond_lists = list(self.conds.values())
        if settings.in_ram:
            # The prompts every window holds wait in RAM; the model moves the one it is given to its device.
            for entries in self.cond_lists:
                for entry in entries or []:
                    for value in (entry.get("model_conds") or {}).values():
                        held = getattr(value, "cond", None)
                        if isinstance(held, torch.Tensor) and held.device.type != "cpu":
                            value.cond = held.to("cpu")
        handler._model = self.inner
        # Chained windows keep the layout of step 0 whatever schedule the steps sampled together use.
        handler._step = 0
        self.window_state = handler._build_window_state(noise, self.cond_lists, self.inner)
        self.windows = [
            self.window_state.prepare_window(window, self.inner)
            for window in handler.get_context_windows(self.inner, self.window_state.latents[0],
                                                      extra_args["model_options"])
        ]
        self.spans = [self._spans(window) for window in self.windows]
        self.passes = 0
        self.done = 0
        self.total = 1
        self.direction = extra_args["model_options"].get(DIRECTION)
        self.anchor_latent = None
        self.shown = None
        self.anchors = {}
        given = settings.anchor_latent
        video = self.shapes[0]
        if given is not None:
            fmt = getattr(self.inner, "latent_format", None)
            given = fmt.process_in(given.float()) if fmt is not None else given.float()
            if (given.ndim != 5 or int(given.shape[1]) != int(video[1])
                    or tuple(given.shape[3:]) != tuple(int(each) for each in video[3:])):
                raise ValueError(
                    f"anchor_latent is {tuple(given.shape)} and the clip's video latent is {tuple(video)}: its first "
                    f"frame has to match the clip's channels and size. Encode the picture at the clip's size.")
            self.anchor_latent = given[:, :, :1].expand(int(video[0]), -1, -1, -1, -1).clone()

    def _spans(self, window):
        """Where a window sits in each stream, as ``(start, end)``, or None for a broken run."""
        found = []
        for index in range(len(self.shapes)):
            rows = sorted(window.get_window_for_modality(index).index_list)
            if not rows or rows != list(range(rows[0], rows[-1] + 1)):
                return None
            found.append((rows[0], rows[-1] + 1))
        return found

    def unpack(self, packed, shapes=None):
        return list(self.utils.unpack_latents(packed, shapes or self.shapes))

    def usable(self) -> bool:
        return len(self.windows) > 1 and all(spans is not None for spans in self.spans)

    def _args(self, windowed: bool, spans=None) -> dict:
        """The sampler arguments for one pass: its own seed, its window, the whole run's levels on record."""
        options = dict(self.extra_args["model_options"])
        if windowed:
            options.pop("context_handler", None)
        options["transformer_options"] = {**options.get("transformer_options", {}), RUN_SIGMAS: self.sigmas}
        if spans is not None:
            options["transformer_options"][SPANS] = [tuple(span) for span in spans]
        args = {**self.extra_args, "model_options": options}
        if args.get("seed") is not None and self.passes:
            args["seed"] = (int(args["seed"]) + SEED_STRIDE * self.passes) % (2 ** 63)
        return args

    def one_pass(self, number: int, levels, source, front, back, voice=None, tail=None):
        """Sample one window over ``levels`` from the noisy state ``source``.

        Args:
            tail: Latents at the end of the window held as made, by stream, or None.

        Returns:
            ``(noisy, estimate)``: the window's streams at the last level and the sampler's
            last clean estimate of them, each a list by stream.
        """
        torch = self.torch
        spans = self.spans[number]
        clean, hold, noisy = [], [], []
        held_video = 0
        for index, (start, end) in enumerate(spans):
            dim = self.dims[index]
            piece = self.clean[index].narrow(dim, start, end - start).to(self.device, copy=True)
            mask = self.base[index].narrow(dim, start, end - start).to(self.device, copy=True)
            held = max(0, min(end, self.owned[index]) - start)
            if held:
                piece.narrow(dim, 0, held).copy_(self.pins[index].narrow(dim, start, held))
                mask.narrow(dim, 0, held).zero_()
            closing = int(tail[index]) if tail else 0
            if closing > 0:
                piece.narrow(dim, end - start - closing, closing).copy_(
                    self.pins[index].narrow(dim, end - closing, closing))
                mask.narrow(dim, end - start - closing, closing).zero_()
            if index == 0:
                held_video = held
            clean.append(piece)
            hold.append(mask)
            noisy.append(source[index].narrow(dim, start, end - start).to(self.device, copy=True))

        anchors, redrawn = [], []
        first_held = 0
        if front is not None and held_video >= 1:
            clean[0].narrow(TIME, 0, 1).copy_(front.to(clean[0]))
            anchors.append(0)
            first_held = 1
        redrawn = _noised_rows(first_held, held_video - 1, self.settings.carry_noise, self.settings.carry_spread)
        for row, value in redrawn:
            hold[0].narrow(TIME, row, 1).fill_(value)
        length = int(clean[0].shape[TIME])
        if back is not None:
            clean[0] = torch.cat([clean[0], back.to(clean[0])], dim=TIME)
            hold[0] = torch.cat([hold[0], torch.zeros_like(hold[0].narrow(TIME, 0, 1))], dim=TIME)
            noisy[0] = torch.cat([noisy[0], torch.zeros_like(noisy[0].narrow(TIME, 0, 1))], dim=TIME)
            anchors.append(length)
        sound = None
        if voice is not None and len(clean) > 1:
            # The sound of the scene's first window follows this one as held rows, and is cut off again below.
            along = self.dims[1]
            sound = int(clean[1].shape[along])
            extra = list(hold[1].shape)
            extra[along] = int(voice.shape[along])
            clean[1] = torch.cat([clean[1], voice.to(clean[1])], dim=along)
            hold[1] = torch.cat([hold[1], hold[1].new_zeros(extra)], dim=along)
            noisy[1] = torch.cat([noisy[1], torch.zeros_like(voice).to(noisy[1])], dim=along)

        level = float(levels[0])
        drawn = [(state - (1.0 - level) * piece) / (level * self.scale) for state, piece in zip(noisy, clean)]
        if redrawn:
            # A partly held latent starts from noise of its own, as any latent being drawn does.
            generator = torch.Generator(device="cpu").manual_seed(
                int(self.extra_args.get("seed") or 0) + 104729 * (number + 1))
            for row, _ in redrawn:
                spot = drawn[0].narrow(TIME, row, 1)
                spot.copy_(torch.randn(spot.shape, generator=generator).to(spot))
        packed_clean, shapes = self.utils.pack_latents(clean)
        packed_hold = self.utils.pack_latents(hold)[0]
        packed_noise = self.utils.pack_latents(drawn)[0]
        del clean, hold, noisy, drawn

        window = self.windows[number]
        conds = [self.handler.get_resized_cond(cond, self.window_state.latents[0], window) for cond in self.cond_lists]
        self.window_state.patch_latent_shapes(conds, shapes)
        reader = getattr(self.inner, "denoise_mask_conds", None) or getattr(self.inner, "_denoise_mask_conds")
        marks = reader(packed_hold, shapes)
        for cond in conds:
            for item in cond or []:
                item["model_conds"].update(marks)

        context = [row for row in range(first_held, held_video)
                   if all(row != noised or value < HELD_BELOW for noised, value in redrawn)]
        everything = self.settings.take_from == TAKE_FROM[1]
        if anchors and (context or everything) and self.settings.balance > 1.0:
            self.shared["attention"] = {
                "frames": length + (1 if back is not None else 0), "anchors": anchors, "context": context,
                "balance": float(self.settings.balance), "everything": everything,
            }
        kept = {}
        offset, total = self.done, self.total
        capture = self.shared.get("capture")

        def report(step, x0, x, steps):
            kept["estimate"] = x0
            if capture is not None:
                capture.append([part.to("cpu", copy=True) for part in self.unpack(x, shapes)])
            if self.callback is not None:
                try:
                    view = self._whole(x0, shapes, spans, length, sound)
                    self.callback(offset + step, view, view, total)
                except Exception as error:
                    logger.debug("a window preview could not be drawn (%s)", type(error).__name__)

        full_shapes = self.inner.latent_shapes
        self.guider.conds = dict(zip(self.conds.keys(), conds))
        self.inner.latent_shapes = shapes
        args = self._args(True, spans)
        if redrawn and self.settings.carry_spread == SPREADS[3]:
            options = args["model_options"]
            options["denoise_mask_function"] = _taper_mask(options.get("denoise_mask_function"), redrawn, shapes,
                                                           self.utils)
        try:
            out = self.executor(self.guider, levels, args, report, packed_noise, packed_clean,
                                packed_hold, self.disable_pbar)
        finally:
            self.guider.conds, self.inner.latent_shapes = self.conds, full_shapes
            self.shared.pop("attention", None)
        self.passes += 1
        self.done += len(levels) - 1
        ending = float(levels[-1])
        noisy = [part * (1.0 - ending) for part in self.unpack(out, shapes)]
        estimate = self.unpack(kept["estimate"], shapes) if "estimate" in kept else [part.clone() for part in noisy]
        noisy[0], estimate[0] = noisy[0].narrow(TIME, 0, length), estimate[0].narrow(TIME, 0, length)
        if sound is not None:
            noisy[1] = noisy[1].narrow(self.dims[1], 0, sound)
            estimate[1] = estimate[1].narrow(self.dims[1], 0, sound)
        return noisy, estimate

    def _whole(self, packed, shapes, spans, length, sound=None):
        """A window's estimate set into the whole clip's estimates so far, for the preview."""
        parts = self.unpack(packed, shapes)
        parts[0] = parts[0].narrow(TIME, 0, length)
        if sound is not None:
            parts[1] = parts[1].narrow(self.dims[1], 0, sound)
        whole = [pin.clone() for pin in self.pins]
        for index, (start, end) in enumerate(spans):
            whole[index].narrow(self.dims[index], start, end - start).copy_(parts[index].to(whole[index]))
        return self.utils.pack_latents(whole)[0].to(self.device)

    def _placed(self, number: int, parts):
        """The noisy state with a window's streams written over it."""
        placed = [part.clone() for part in self.state]
        for index, (start, end) in enumerate(self.spans[number]):
            placed[index].narrow(self.dims[index], start, end - start).copy_(parts[index].to(placed[index]))
        return placed

    def _closing(self, levels):
        """Levels from the last of ``levels`` down to zero at the pace ``levels`` kept, or ``None`` at zero."""
        ending = float(levels[-1])
        if ending <= 0.0:
            return None
        table = getattr(self.sampling, "sigmas", None)
        closing = []
        if table is not None and table.numel() > 2:
            table = table.flatten().float().cpu()
            position = int(self.torch.searchsorted(table, self.torch.tensor(ending)))
            pace = (table.numel() - position) / max(1, len(levels) - 1)
            count = max(1, round(position / max(pace, 1e-6)))
            closing = [float(table[round(position * (count - step) / count)]) for step in range(1, count)]
        return levels.new_tensor([ending] + [level for level in closing if 0.0 < level < ending] + [0.0])

    def _new_span(self, number: int):
        """``(first, count)`` of the video latents a window makes that no window before it made."""
        start, end = self.spans[number][0]
        first = max(0, self.owned[0] - start)
        return first, end - start - first

    def _new_means(self, number: int, video, closing: bool):
        """Channel means over a window's new video latents, or its last block of them, or None."""
        first, count = self._new_span(number)
        if count <= 0:
            return None
        part = video.narrow(TIME, first, count)
        if closing:
            part = part.narrow(TIME, max(0, count - BLOCK), min(BLOCK, count))
        return _channel_means(part)

    def _hold_tone(self, number: int, noisy, handed, reference, level: float):
        """Shift a window's new video latents along brightness alone, from none at the first to ``reference``'s at the last."""
        torch = self.torch
        closing = self._new_means(number, handed[0], closing=True)
        if closing is None:
            return
        first, count = self._new_span(number)
        light = _light(self.inner, int(closing.shape[1]))
        if light is None:
            logger.info("H3 window chain: this model's latent has no brightness map, so tone is not held")
            return
        measure, lift = (part.to(closing) for part in light)
        wanted = float(((reference.to(closing) - closing) * measure).sum())
        shift = lift * (wanted * float(self.settings.tone))
        ramp = torch.linspace(0.0, 1.0, count, device=closing.device).view(1, 1, count, 1, 1)
        targets = [(handed[0], 1.0)]
        if noisy[0] is not handed[0]:
            targets.append((noisy[0], 1.0 - level))
        for video, share in targets:
            if share > 0.0:
                part = video.narrow(TIME, first, count)
                part.add_((shift * ramp * share).to(part))
        logger.info("H3 window chain: window %d tone held, brightness moved %+.4f", number + 1,
                    wanted * float(self.settings.tone))

    def _keep(self, number: int, noisy, handed, shown=None, tail=None):
        """Give a window the positions no window before it made, short of a held ``tail``."""
        for index, (start, end) in enumerate(self.spans[number]):
            dim = self.dims[index]
            local = max(0, self.owned[index] - start)
            width = end - start - local - (int(tail[index]) if tail else 0)
            if width > 0:
                self.state[index].narrow(dim, start + local, width).copy_(
                    noisy[index].narrow(dim, local, width).to(self.state[index]))
                self.pins[index].narrow(dim, start + local, width).copy_(
                    handed[index].narrow(dim, local, width).to(self.pins[index]))
                if self.shown is not None and shown is not None:
                    self.shown[index].narrow(dim, start + local, width).copy_(
                        shown[index].narrow(dim, local, width).to(self.shown[index]))
            self.owned[index] = max(self.owned[index], end)

    def _gated(self, number: int, levels, first: int, source, front, back, voice, tail=None):
        """Sample one window over ``levels``, each anchor held only from its own step.

        Args:
            first: The run's step, from 0, the first of ``levels`` is.

        Returns:
            ``(noisy, estimate)`` of the last pass, as :meth:`one_pass`.
        """
        settings = self.settings
        count = len(levels) - 1

        def holding(step):
            return (front is not None and step >= settings.front_step,
                    back is not None and step >= settings.back_step)

        cuts = [0] + [index for index in range(1, count) if holding(first + index) != holding(first + index - 1)]
        cuts.append(count)
        current, result = source, None
        for start, end in zip(cuts, cuts[1:]):
            on_front, on_back = holding(first + start)
            result = self.one_pass(number, levels[start:end + 1], current, front if on_front else None,
                                   back if on_back else None, voice, tail)
            if end < count:
                current = self._placed(number, result[0])
        return result

    def _levels(self, chained: int):
        """``(early, finishing, clean_end)`` for a run chaining its first ``chained`` steps."""
        sigmas, steps = self.sigmas, len(self.sigmas) - 1
        settings = self.settings
        anchored = settings.front or settings.back or settings.voice
        early, late = sigmas[:chained + 1], sigmas[chained:]
        finishing = late if steps > chained else (
            self._closing(early) if (anchored or settings.finish or self.direction is not None) else None)
        return early, finishing, steps == chained and float(sigmas[-1]) <= 0.0

    def _take_anchors(self, number: int, made) -> None:
        """Take the anchors a scene opening at window ``number`` holds in its later windows."""
        settings = self.settings
        source = made[0]
        length = int(source.shape[TIME])
        single = BLOCK * ((length - 1) // BLOCK)
        row = min(single, -(-int(settings.opening[number]) // BLOCK) * BLOCK)
        front = source.narrow(TIME, row, 1).clone()
        if number == 0 and self.anchor_latent is not None:
            front = self.anchor_latent
        self.anchors.update(front=front, back=source.narrow(TIME, single, 1).clone(),
                            voice=made[1].clone() if settings.voice and len(made) > 1 else None)

    def _window(self, number: int, early, finishing, first_late: int, clean_end: bool, tail=None,
                capture: bool = False, show: bool = False):
        """Make one window: its chained steps, a finish where one is wanted, its anchors.

        Args:
            first_late: The run's step ``finishing`` starts at.
            capture: Keep the window's state at every step of its finish.
            show: Finish the last window too, for showing it.

        Returns:
            ``{step: streams}`` of the captured states, or None.
        """
        settings, anchors = self.settings, self.anchors
        opens = number in settings.opening
        anchored = settings.front or settings.back or settings.voice
        front = None if opens or not settings.front else anchors.get("front")
        back = None if opens or not settings.back else anchors.get("back")
        voice = None if opens else anchors.get("voice")
        noisy, estimate = self._gated(number, early, 0, self.state, front, back, voice, tail)
        finished = noisy if clean_end else None
        last = number == len(self.windows) - 1
        late = None
        if (finishing is not None and finished is None and (not last or show)
                and (settings.finish or (opens and anchored))):
            # The window is carried to its end to hand its finished frames on, or to be shown.
            if capture:
                self.shared["capture"] = []
            try:
                finished, _ = self._gated(number, finishing, first_late, self._placed(number, noisy), front, back,
                                          voice, tail)
            finally:
                taken = self.shared.pop("capture", None)
            if taken:
                late = {first_late + index: self._trim(number, parts) for index, parts in enumerate(taken) if index}
        if opens and anchored:
            self._take_anchors(number, finished if finished is not None else estimate)
        handed = finished if settings.finish and finished is not None else estimate
        if settings.tone > 0.0:
            if opens:
                anchors["tone"] = self._new_means(number, handed[0], closing=False)
            elif anchors.get("tone") is not None:
                self._hold_tone(number, noisy, handed, anchors["tone"], float(early[-1]))
        self._keep(number, noisy, handed, finished if finished is not None else estimate, tail)
        return late

    def _trim(self, number: int, parts):
        """A window's captured streams cut back to the window, without anchors held after it."""
        return [part.narrow(self.dims[index], 0, end - start).to("cpu", copy=True)
                for index, (part, (start, end)) in enumerate(zip(parts, self.spans[number]))]

    def _finish(self, chained: int):
        """Sample the steps after the chained ones over every window together, or hand the state back."""
        sigmas = self.sigmas
        packed = self.utils.pack_latents(self.state)[0].to(self.device)
        if len(sigmas) - 1 <= chained:
            return self.sampling.inverse_noise_scaling(sigmas[-1], packed)
        level = float(sigmas[chained])
        packed -= (1.0 - level) * self.latent_image
        packed /= level * self.scale
        offset, total = self.done, self.total

        def report(step, x0, x, steps_):
            if self.callback is not None:
                self.callback(offset + step, x0, x, total)

        self.state = self.pins = self.clean = self.base = self.shown = None
        return self.executor(self.guider, sigmas[chained:], self._args(False), report, packed, self.latent_image,
                             self.denoise_mask, self.disable_pbar)

    def _save(self, take, number: int, before, late=None) -> None:
        """Keep a window's own latents, the anchors in force after it, and any captured later steps."""
        tensors, ranges = {}, []
        for index, (start, end) in enumerate(self.spans[number]):
            dim, first = self.dims[index], int(before[index])
            ranges.append([first, end])
            if end > first:
                tensors[f"state.{index}"] = self.state[index].narrow(dim, first, end - first)
                tensors[f"pins.{index}"] = self.pins[index].narrow(dim, first, end - first)
                if self.shown is not None:
                    tensors[f"shown.{index}"] = self.shown[index].narrow(dim, first, end - first)
                for step, parts in (late or {}).items():
                    tensors[f"late.{step}.{index}"] = parts[index].narrow(dim, first - start, end - first)
        for key, value in self.anchors.items():
            if value is not None:
                tensors[f"anchor.{key}"] = value
        take.save_window(number + 1, tensors, {"ranges": ranges, "passes": int(self.passes),
                                               "late": sorted(int(step) for step in (late or {}))})

    def _load(self, take, count: int, late_step: int | None = None):
        """Put windows 1 to ``count`` of a take back.

        Args:
            late_step: Put each window's state at this later step in place of its chained one.

        Raises:
            ValueError: A window is missing, unreadable, made with other settings, or lacks
                ``late_step``.
        """
        for number in range(count):
            tensors, info = take.load_window(number + 1)
            ranges = info.get("ranges") or []
            if len(ranges) != len(self.shapes):
                raise ValueError(f"window {number + 1} of take '{take.name}' was made for another clip. Press Reset "
                                 f"to start a new take.")
            for index, (first, end) in enumerate(ranges):
                if end <= first:
                    continue
                dim = self.dims[index]
                key = f"late.{late_step}.{index}" if late_step is not None else f"state.{index}"
                if key not in tensors:
                    raise ValueError(
                        f"window {number + 1} of take '{take.name}' kept no state at step {late_step + 1}: "
                        f"keep_later_steps was off, or finished_handoff was off, when it was made. Set chain_until "
                        f"back to the take's.")
                for name, store in ((key, self.state), (f"pins.{index}", self.pins), (f"shown.{index}", self.shown)):
                    if store is None or name not in tensors:
                        continue
                    piece = tensors[name]
                    if int(piece.shape[dim]) != end - first or end > int(store[index].shape[dim]):
                        raise ValueError(f"window {number + 1} of take '{take.name}' was made for another clip. "
                                         f"Press Reset to start a new take.")
                    store[index].narrow(dim, first, end - first).copy_(piece.to(store[index]))
                self.owned[index] = max(self.owned[index], self.spans[number][index][1])
            self.anchors = {key[len("anchor."):]: value for key, value in tensors.items() if key.startswith("anchor.")}
            self.passes = int(info.get("passes", self.passes))

    def _fresh(self, number: int, reroll: int, first, tail=None) -> None:
        """Put starting noise back on the latents a window makes: the run's own, or new for a re-roll."""
        torch = self.torch
        generator = torch.Generator(device="cpu").manual_seed(
            (int(self.extra_args.get("seed") or 0) + 1000003 * reroll + SEED_STRIDE * (number + 1)) % (2 ** 63))
        original = self.unpack(self.noise) if reroll <= 0 else None
        level = self.sigmas[0]
        for index, (start, end) in enumerate(self.spans[number]):
            dim, low = self.dims[index], int(first[index])
            high = end - (int(tail[index]) if tail else 0)
            if high <= low:
                continue
            target = self.state[index].narrow(dim, low, high - low)
            if original is not None:
                noise = original[index].narrow(dim, low, high - low).to(self.device)
            else:
                noise = torch.randn(target.shape, generator=generator).to(self.device)
            clean = self.clean[index].narrow(dim, low, high - low).to(self.device)
            target.copy_(self.sampling.noise_scaling(level, noise, clean).to(target))

    def _status(self, take, meta: dict, message: str) -> dict:
        """What a take holds, for the node's panel."""
        from ..latent import h3_windows

        video = self.shapes[0]
        windows = [[h3_windows.frames_in(spans[0][0]) if spans[0][0] else 0, h3_windows.frames_in(spans[0][1])]
                   for spans in self.spans]
        return {"run": take.name, "total": len(self.windows), "approved": int(meta.get("approved", 0)),
                "pending": int(meta.get("pending", 0)), "blended": bool(meta.get("blended")),
                "joined": bool(meta.get("joined")), "message": message,
                "previews": {str(number): stamp for number, stamp in take.previews().items()},
                "windows": windows, "aspect": round(float(video[-1]) / max(1.0, float(video[-2])), 4)}

    def _directed(self, chained: int):
        """Make one window of a take, or finish a take, as the take's director asks."""
        direction = self.direction
        direction.dims = list(self.dims)
        take, count = direction.take, len(self.windows)
        steps = len(self.sigmas) - 1
        settings = self.settings
        signature = {"shapes": [[int(each) for each in shape] for shape in self.shapes],
                     "spans": [[list(span) for span in spans] for spans in self.spans],
                     "sigmas": [round(float(level), 5) for level in self.sigmas],
                     "finish": bool(settings.finish), "sound_first": bool(settings.sound_first)}
        meta = take.meta()
        if not meta or not isinstance(meta.get("signature"), dict):
            meta = {"signature": signature, "chained": int(chained), "approved": 0, "pending": 0, "rerolls": {},
                    "seed": int(self.extra_args.get("seed") or 0)}
        else:
            names = {"shapes": "the clip's length or size", "spans": "context_length or context_overlap",
                     "sigmas": "the steps or the scheduler", "finish": "finished_handoff",
                     "sound_first": "sound_first"}
            changed = [label for key, label in names.items() if meta["signature"].get(key) != signature[key]]
            if changed:
                message = (f"take '{take.name}' was made with other settings: {', '.join(changed)} changed. Set them "
                           f"back, or press Reset to start a new take")
                direction.status = self._status(take, meta, message)
                raise ValueError(message + ".")
        meta["total"] = count
        made_at = int(meta.get("chained", chained))
        approved, pending = int(meta.get("approved", 0)), int(meta.get("pending", 0))
        rerolls = meta.setdefault("rerolls", {})
        action = direction.action

        def done(message: str, span):
            take.write_meta(meta)
            direction.status = self._status(take, meta, message)
            direction.span = span
            logger.info("H3 window director: take '%s': %s", take.name, message)

        def whole():
            return [(0, int(shape[self.dims[index]])) for index, shape in enumerate(self.shapes)]

        if action in ("blend", "join"):
            approved, pending = max(approved, pending), 0
            if approved < count:
                message = f"{approved} of {count} windows made. Make every window before finishing the take"
                direction.status = self._status(take, meta, message)
                raise ValueError(message + ".")
            if action == "blend" and chained < steps:
                if chained < made_at:
                    message = (f"take '{take.name}' chained {made_at} steps, and chain_until now chains {chained}. "
                               f"A take finishes from its own step or a later one: set chain_until back")
                    direction.status = self._status(take, meta, message)
                    raise ValueError(message + ".")
                self._load(take, count, chained if chained > made_at else None)
                self.total = steps - chained
                meta.update(approved=count, pending=0, blended=True, joined=False)
                done((f"step {steps}" if steps - chained == 1 else f"steps {chained + 1}-{steps}")
                     + f" sampled over all {count} windows together", whole())
                self.shown = None
                return self._finish(chained)
            self._load(take, count)
            if not settings.finish:
                logger.warning("H3 window director: take '%s' was made with finished_handoff off, so its windows "
                               "are joined at unfinished frames and the joins may show. Blend instead, or remake "
                               "the take with finished_handoff on.", take.name)
            meta.update(approved=count, pending=0, blended=True, joined=True)
            done(f"all {count} windows joined as made", whole())
            return self.utils.pack_latents(self.shown)[0].to(self.device)

        early, finishing, clean_end = self._levels(made_at)
        capture = direction.keep_late and settings.finish and made_at < steps
        self.total = (len(early) - 1) + (len(finishing) - 1 if finishing is not None else 0)

        if action == "replace":
            target = max(1, min(direction.window, count))
            approved, pending = max(approved, pending), 0
            if approved < count:
                message = f"{approved} of {count} windows made. Replace works once every window is made; Rewind instead"
                direction.status = self._status(take, meta, message)
                raise ValueError(message + ".")
            if target == 1:
                message = "window 1 sets the anchors every later window was made with, so it cannot be replaced alone"
                direction.status = self._status(take, meta, message)
                raise ValueError(message + ". Rewind to window 1 instead.")
            number = target - 1
            self._load(take, count)
            owned = list(self.owned)
            _, info = take.load_window(target)
            first = [int(each[0]) for each in info.get("ranges") or []]
            tail = [max(0, self.spans[number][index][1] - self.spans[number + 1][index][0]) if target < count else 0
                    for index in range(len(self.shapes))]
            if direction.new_seed:
                rerolls[str(target)] = int(rerolls.get(str(target), 0)) + 1
            reroll = int(rerolls.get(str(target), 0))
            tensors, before_info = take.load_window(target - 1)
            self.anchors = {key[len("anchor."):]: value for key, value in tensors.items() if key.startswith("anchor.")}
            self.passes = int(before_info.get("passes", 0)) + 9973 * reroll
            self.owned = list(first)
            self._fresh(number, reroll, first, tail)
            late = self._window(number, early, finishing, made_at, clean_end, tail, capture, show=True)
            self.owned = [max(a, b) for a, b in zip(owned, self.owned)]
            self._save(take, number, first, late)
            self._preview(take, number)
            meta.update(approved=count, pending=0, blended=False, joined=False)
            done(f"window {target} of {count} made again between its neighbours", self._shown_span(number))
            return self.utils.pack_latents(self.shown)[0].to(self.device)

        if action == "approve":
            if pending:
                approved, pending = pending, 0
            target = approved + 1
        elif action == "rewind":
            target = max(1, min(direction.window, count))
            approved = min(approved, target - 1)
            if direction.new_seed:
                rerolls[str(target)] = int(rerolls.get(str(target), 0)) + 1
        else:
            target = pending or (approved + 1)
            if target > count:
                target, approved = count, count - 1
            if direction.new_seed and (take.has(target) or pending):
                rerolls[str(target)] = int(rerolls.get(str(target), 0)) + 1
        reroll = int(rerolls.get(str(target), 0))
        if target > count:
            self._load(take, count)
            meta.update(approved=count, pending=0)
            done(f"all {count} windows made. Blend or join them", self._shown_span(count - 1))
            return self.utils.pack_latents(self.shown)[0].to(self.device)

        number = target - 1
        self._load(take, number)
        first = list(self.owned)
        self.passes += 9973 * reroll
        if reroll:
            self._fresh(number, reroll, first)
        late = self._window(number, early, finishing, made_at, clean_end, None, capture, show=True)
        self._save(take, number, first, late)
        self._preview(take, number)
        meta.update(approved=target - 1, pending=target, blended=False, joined=False, chained=made_at)
        take.drop_from(target + 1)
        done(f"window {target} of {count} ready to look at", self._shown_span(number))
        return self.utils.pack_latents(self.shown)[0].to(self.device)

    def _shown_span(self, number: int):
        """``(start, end)`` of each stream to hand on after window ``number``: the window, or every window so far."""
        if self.direction.preview == "all windows so far":
            return [(0, end) for start, end in self.spans[number]]
        return [tuple(span) for span in self.spans[number]]

    def _preview(self, take, number: int) -> None:
        """Draw a window's previews from what it shows."""
        factors = getattr(getattr(self.inner, "latent_format", None), "latent_rgb_factors", None)
        if not factors:
            return
        bias = getattr(self.inner.latent_format, "latent_rgb_factors_bias", None)
        start, end = self.spans[number][0]
        take.save_preview(number + 1, self.shown[0].narrow(TIME, start, end - start), factors, bias)

    def _resume_take(self, chained: int):
        """The take a resumable run keeps its windows in, cleared when it belongs to another run."""
        import hashlib

        from . import h3_window_takes

        settings = self.settings
        marks = [int(self.extra_args.get("seed") or 0), [list(map(int, shape)) for shape in self.shapes],
                 [round(float(level), 5) for level in self.sigmas], self.spans, int(chained),
                 {key: value for key, value in settings._asdict().items() if key != "anchor_latent"}]
        for entries in self.cond_lists:
            for entry in entries or []:
                for value in (entry or {}).values():
                    if hasattr(value, "shape") and hasattr(value, "float"):
                        marks.append([list(value.shape), round(float(value.float().sum()), 3)])
        run = hashlib.sha256(json.dumps(marks, default=str).encode("utf-8")).hexdigest()[:16]
        take = h3_window_takes.Take(h3_window_takes.folder_for("resume"), "resume")
        meta = take.meta()
        if meta and meta.get("run") != run:
            take.clear()
            meta = None
        if not meta:
            meta = {"run": run, "made": 0}
            take.write_meta(meta)
        return take, meta

    def sample(self, chained: int):
        """Chain the first ``chained`` steps window by window, then sample the rest together."""
        torch, settings = self.torch, self.settings
        sigmas, steps = self.sigmas, len(self.sigmas) - 1
        mask = self.denoise_mask if self.denoise_mask is not None else torch.ones_like(self.latent_image)
        home = torch.device("cpu") if settings.in_ram else self.device
        self.base = [part.to(home, copy=True) for part in self.unpack(mask)]
        del mask
        self.clean = [part.to(home, copy=True) for part in self.unpack(self.latent_image)]
        self.state = [part.to(home, copy=True) for part in
                      self.unpack(self.sampling.noise_scaling(sigmas[0], self.noise.clone(), self.latent_image))]
        self.pins = [part.clone() for part in self.clean]
        self.shown = [part.clone() for part in self.clean] if self.direction is not None else None
        self.owned = [0] * len(self.shapes)
        self.anchors = {}
        if self.direction is not None:
            self.direction.handled = True
            return self._directed(chained)

        early, finishing, clean_end = self._levels(chained)
        anchored = settings.front or settings.back or settings.voice
        finishes = 0
        if finishing is not None:
            finishes = (len(self.windows) - 1) if settings.finish else (len(settings.opening) if anchored else 0)
        self.total = len(self.windows) * chained + finishes * (len(finishing) - 1 if finishes else 0) + steps - chained
        take = meta = None
        start = 0
        if settings.resume:
            take, meta = self._resume_take(chained)
            start = min(int(meta.get("made", 0)), len(self.windows))
            if start:
                self._load(take, start)
                logger.info("H3 window chain: picking the run back up after window %d of %d", start,
                            len(self.windows))
        for number in range(start, len(self.windows)):
            before = list(self.owned)
            self._window(number, early, finishing, chained, clean_end)
            if take is not None:
                self._save(take, number, before)
                meta["made"] = number + 1
                take.write_meta(meta)
        result = self._finish(chained)
        if take is not None:
            take.clear()
        return result


def _check_grid(executor, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None,
                disable_pbar=False, seed=None, latent_shapes=None):
    """Outer sampling wrapper refusing keyframes encoded for a latent of another size."""
    video = (latent_shapes or [tuple(latent_image.shape)])[0]
    if len(video) == 5:
        height, width = int(video[-2]), int(video[-1])
        for entries in (getattr(executor.class_obj, "conds", None) or {}).values():
            for entry in entries or ():
                found = h3_keyframes.stale(entry.get("minimax_keyframes") if isinstance(entry, dict) else None,
                                           height, width)
                if found:
                    raise ValueError(
                        f"the conditioning holds a picture encoded at {found[0][1] * 16}x{found[0][0] * 16}, and "
                        f"the latent being sampled is {width * 16}x{height * 16}. Put MiniMax H3 Conditioning "
                        f"Upscale between the conditioning and the guider, with this latent wired into it.")
    return executor(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed,
                    latent_shapes=latent_shapes)


def install(model, settings: Settings):
    """Chain a windowed MiniMax H3 model's noisy steps.

    Args:
        model: A model already set to sample in context windows.
        settings: How the run is chained.

    Returns:
        The model, patched in place.

    Raises:
        ValueError: ``settings.blocks`` names a block the model lacks, or anchor attention is
            asked of a model with no such blocks.
    """
    import comfy.model_sampling
    import comfy.patcher_extension

    state: dict = {}
    if settings.balance > 1.0 and (settings.front or settings.back):
        network = model.get_model_object("diffusion_model")
        layers = getattr(network, "blocks", None)
        if layers is None:
            raise ValueError("anchor attention patches MiniMax H3 video models, and this model has no such blocks.")
        for layer in block_list(settings.blocks, len(layers)):
            options = model.model_options.get("transformer_options", {})
            previous = options.get("patches_replace", {}).get("dit", {}).get(("double_block", layer))
            model.set_model_patch_replace(_AnchorBlock(state, layers[layer].attn, previous), "dit",
                                          "double_block", layer)

    def wrapper(executor, guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar):
        def plain():
            return executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)

        inner = guider.inner_model
        shapes = getattr(inner, "latent_shapes", None)
        options = extra_args.get("model_options", {})
        handler = options.get("context_handler")
        directed = options.get(DIRECTION) is not None
        steps = len(sigmas) - 1
        chained = sum(1 for step in range(steps) if float(sigmas[step]) > settings.chain_until + 1e-6)
        if state.get("sound_pass"):
            return plain()
        if handler is not None and shapes and len(shapes) > 1 and int(shapes[0][TIME]) != int(settings.latents):
            logger.warning(
                "H3 window chain: the windows were laid out for %d video latents and the sampler was handed %d, "
                "so this run's steps are sampled over all windows together. Wire the latent the sampler takes "
                "into the context windows node.", int(settings.latents), int(shapes[0][TIME]))
        reason = None
        if handler is None or not shapes or len(shapes) < 2:
            reason = "the model is not set to sample a MiniMax H3 video and sound latent in context windows"
        elif chained < 1:
            reason = f"no step starts above chain_until {settings.chain_until:g}"
        elif int(shapes[0][TIME]) != int(settings.latents):
            reason = "the latent wired into the context windows node is not the one sampled"
        elif not isinstance(inner.model_sampling, comfy.model_sampling.CONST):
            reason = "the model does not sample a flow"
        run = None
        if reason is None:
            run = _Run(settings, state, executor, guider, sigmas, extra_args, callback, noise, latent_image,
                       denoise_mask, disable_pbar, handler)
            if not run.usable():
                reason = "the clip fits in one window" if len(run.windows) < 2 else "a window is not one unbroken run"
        if reason is not None:
            if directed:
                raise ValueError(f"the window director makes a take one window at a time, and here {reason}.")
            return plain()
        if settings.freenoise:
            conds = [guider.conds.get("positive", guider.conds.get("negative", []))]
            run.noise = handler._apply_freenoise(noise.clone(), conds, extra_args.get("seed") or 0, inner)
        logger.info("H3 window chain: %d window(s), %d of %d step(s) one window at a time",
                    len(run.windows), chained, steps)
        return run.sample(chained)

    def sound_first(executor, noise, latent_image, sampler, sigmas, denoise_mask=None, callback=None,
                    disable_pbar=False, seed=None, latent_shapes=None):
        if state.get("sound_pass") or not latent_shapes or len(latent_shapes) < 2:
            return executor(noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed,
                            latent_shapes=latent_shapes)
        return _sound_first(state, executor, noise, latent_image, sampler, sigmas, denoise_mask, callback,
                            disable_pbar, seed, latent_shapes)

    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, KEY, wrapper)
    if settings.sound_first:
        model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, KEY, sound_first)
    return model


def _small_keyframes(conds: dict, size: int) -> dict:
    """Copies of a guider's conditioning with every MiniMax H3 keyframe picture shrunk to ``size`` latents a side."""
    import torch.nn.functional as functional

    shrunk = {}
    for name, entries in (conds or {}).items():
        copied = []
        for entry in entries or []:
            frames = entry.get("minimax_keyframes") if isinstance(entry, dict) else None
            if frames:
                entry = dict(entry)
                small = []
                for frame in frames:
                    frame = dict(frame)
                    picture = frame.get("latent")
                    if picture is not None and picture.ndim == 5:
                        batch, channels, length = picture.shape[:3]
                        flat = picture.permute(0, 2, 1, 3, 4).reshape(batch * length, channels, *picture.shape[3:])
                        flat = functional.interpolate(flat.float(), size=(size, size), mode="area").to(picture)
                        frame["latent"] = flat.reshape(batch, length, channels, size, size).permute(0, 2, 1, 3, 4)
                    small.append(frame)
                entry["minimax_keyframes"] = small
            copied.append(entry)
        shrunk[name] = copied
    return shrunk


def _sound_first(state, executor, noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed,
                 latent_shapes):
    """Sample the sound alone over a small picture, then the clip with that sound held."""
    import copy

    import torch

    import comfy.nested_tensor
    import comfy.utils

    guider = executor.class_obj
    video_noise, sound_noise = comfy.utils.unpack_latents(noise, latent_shapes)[:2]
    video, sound = comfy.utils.unpack_latents(latent_image, latent_shapes)[:2]
    if denoise_mask is not None:
        video_mask, sound_mask = comfy.utils.unpack_latents(denoise_mask, latent_shapes)[:2]
    else:
        video_mask, sound_mask = torch.ones_like(video), torch.ones_like(sound)
    side = SOUND_GRID
    small = tuple(video.shape[:3]) + (side, side)
    small_noise = torch.zeros(small, dtype=video_noise.dtype, device=video_noise.device)
    high, wide = min(side, int(video_noise.shape[3])), min(side, int(video_noise.shape[4]))
    small_noise[:, :, :, :high, :wide] = video_noise[:, :, :, :high, :wide]
    nested = comfy.nested_tensor.NestedTensor
    bar = comfy.utils.ProgressBar(len(sigmas) - 1)

    def progress(step, x0, x, total):
        bar.update_absolute(step + 1, total, None)

    pass_guider = copy.copy(guider)
    pass_guider.conds = _small_keyframes(guider.conds, side)
    logger.info("H3 window chain: sampling the sound first, the picture at %dx%d", side * 16, side * 16)
    state["sound_pass"] = True
    try:
        made = pass_guider.sample(
            nested([small_noise, sound_noise.clone()]),
            nested([torch.zeros(small, dtype=video.dtype, device=video.device), sound.clone()]), sampler, sigmas,
            denoise_mask=nested([torch.ones(small, dtype=video_mask.dtype, device=video_mask.device),
                                 sound_mask.clone()]),
            callback=progress, disable_pbar=disable_pbar, seed=seed)
    finally:
        state.pop("sound_pass", None)
    made_sound = made.unbind()[1].to(device=sound.device, dtype=sound.dtype)
    held = comfy.utils.pack_latents([video, made_sound])[0]
    place = denoise_mask.device if denoise_mask is not None else guider.model_patcher.load_device
    mask = comfy.utils.pack_latents([video_mask.float(), torch.zeros_like(sound_mask).float()])[0].to(place)
    logger.info("H3 window chain: sound made, held while the picture is sampled")
    return executor(noise, held, sampler, sigmas, mask, callback, disable_pbar, seed, latent_shapes=latent_shapes)


def check_grid(model):
    """Refuse a run whose MiniMax H3 keyframes were encoded for a latent of another size.

    Args:
        model: The model patcher to wrap.

    Returns:
        The model, patched in place.
    """
    import comfy.patcher_extension

    model.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, KEY, _check_grid)
    return model
