"""Reference token pruning for MiniMax H3.

A token is one 2x2 latent patch. Tokens repeating the last kept token at their place and
frame-group slot, or all their neighbours, leave the sequence. Latents are
``[1, C, T, H, W]``.
"""

from __future__ import annotations

import copy
from typing import NamedTuple

import torch

from .. import log

__all__ = ["ANCHOR", "CHANGED", "CLASS_NAMES", "COPIED", "FLAT", "KEY", "KINDS", "MOVED", "NEW",
           "Settings", "apply", "classify", "counts", "reference_latents", "sheet"]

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

#: Overlay colours of the kept classes, as RGB in 0 to 1.
COLOURS = {MOVED: (0.89, 0.36, 0.25), CHANGED: (0.27, 0.62, 0.86), NEW: (0.68, 0.36, 0.80)}

#: Pixels one token covers on a sheet.
CELL = 14

#: Latent frames one video shows on a sheet.
SHEET_FRAMES = 4


class Settings(NamedTuple):
    """How reference tokens are pruned.

    Attributes:
        motion: Distance under which a token repeats the last kept token at its position and
            slot of the VAE's frame group, as a share of the clip's token size. 0 keeps every
            token.
        flat: Distance under which a token repeats all its neighbours. 0 keeps every token.
        anchor: Spacing of the grid on which flat tokens are kept.
        kinds: One of :data:`KINDS`.
    """

    motion: float
    flat: float
    anchor: int = ANCHOR
    kinds: str = KINDS[0]

    @property
    def active(self) -> bool:
        return self.motion > 0.0 or self.flat > 0.0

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


def _period() -> int:
    """Latent frames in one group of the video VAE, whose slots each hold a different span."""
    from comfy.ldm.minimax import model

    return max(1, len(getattr(model, "FRAME_PER_TOKEN", (1,))))


def classify(latent: torch.Tensor, settings: Settings) -> tuple[torch.Tensor, torch.Tensor]:
    """Class every token of a reference latent and mark the ones kept.

    Args:
        latent: ``[1, C, T, H, W]``, a picture where ``T`` is 1.
        settings: The thresholds.

    Returns:
        ``(classes, keep)``: ``[T, h, w]`` uint8 of :data:`CLASS_NAMES` indexes, and
        ``[T, h, w]`` bool. The first frame's corner token is always kept.
    """
    rows = _rows(latent)
    frames, high, wide, _ = rows.shape
    scale = rows.pow(2).mean().sqrt().clamp_min(1e-6)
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
            flat = _flat(frame, scale, settings.flat) & ~anchor & (classes[index] != COPIED)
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
    """One patched model's settings and its prepared layouts."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.prepared: list = []
        self.said: set = set()

    def find(self, signature, latents):
        for entry in self.prepared:
            if entry[0] == signature and len(entry[1]) == len(latents) and all(
                    a is b for a, b in zip(entry[1], latents)):
                return entry[2]
        return None

    def keep(self, signature, latents, value) -> None:
        self.prepared.append((signature, list(latents), value))
        del self.prepared[:-KEPT]


def _prune(payload: dict, signature: tuple, settings: Settings):
    """A payload's pruned layout and condition latents, or None where nothing is dropped."""
    from comfy.ldm.minimax.model import PackedLayout

    layout = payload.get("layout")
    if layout is None or layout.signature != signature:
        layout = PackedLayout(*signature, keyframes=payload.get("keyframes"), refs=payload.get("refs"))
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
        keep = classify(latent, settings)[1].reshape(-1).cpu()
        if keep.numel() != b - a or bool(keep.all()):
            continue
        kept[a:b] = keep
        latents[first + index] = _strip(latent, keep)
        dropped += int((~keep).sum())
    if not dropped:
        return None
    moved_to = kept.cumsum(0) - 1
    pruned = copy.copy(layout)
    pruned.seq_len = int(kept.sum())
    pruned.position_ids = layout.position_ids[kept]
    video_rows = kept[layout.img_pos]
    pruned.img_pos = moved_to[layout.img_pos[video_rows]]
    pruned.img_update = layout.img_update[video_rows]
    pruned.audio_pos = moved_to[layout.audio_pos]
    segments, at = [], 0
    for a, b, kind in layout.segments:
        size = int(kept[a:b].sum())
        segments.append((at, at + size, kind))
        at += size
    pruned.segments = segments
    return pruned, latents, dropped, layout.seq_len


def _diffusion_wrapper(executor, x, timestep, context, transformer_options=None, *args, **kwargs):
    options = transformer_options if isinstance(transformer_options, dict) else {}
    holder = options.get(KEY)
    payload = kwargs.get("minimax_payload")
    if isinstance(holder, _Holder) and isinstance(payload, dict) and payload.get("refs"):
        frames, high, wide, audio = _shape_of(x)
        signature = (int(context.shape[1]), frames, high, wide, audio)
        latents = list(payload.get("cond_video_latents") or ())
        found = holder.find(signature, latents)
        if found is None:
            found = _prune(payload, signature, holder.settings) or ()
            holder.keep(signature, latents, found)
            if found and signature not in holder.said:
                holder.said.add(signature)
                logger.info("H3 Reference Token Prune dropped %d reference tokens: %d to %d in the sequence",
                            found[2], found[3], found[3] - found[2])
        if found:
            payload = dict(payload)
            payload["layout"] = found[0]
            payload["cond_video_latents"] = found[1]
            kwargs["minimax_payload"] = payload
    return executor(x, timestep, context, transformer_options, *args, **kwargs)


def apply(model, settings: Settings):
    """A copy of a MiniMax H3 model that samples without the repeated reference tokens.

    Args:
        model: The ``ModelPatcher`` to patch.
        settings: The thresholds. With both at 0 the copy samples as the model does.

    Raises:
        ValueError: The model is not MiniMax H3.
    """
    import comfy.patcher_extension
    from comfy.ldm.minimax.model import MiniMaxH3Model

    patched = model.clone()
    if not isinstance(patched.get_model_object("diffusion_model"), MiniMaxH3Model):
        raise ValueError(
            "H3 Reference Token Prune takes a MiniMax H3 model. The model connected is another "
            "kind; connect the output of the loader that loads the H3 transformer.")
    if settings.active:
        patched.model_options.setdefault("transformer_options", {})[KEY] = _Holder(settings)
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, KEY, _diffusion_wrapper)
    return patched


def _picture(latent: torch.Tensor) -> torch.Tensor:
    """A rough picture of a latent as ``[T, H, W, 3]`` in 0 to 1."""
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


def sheet(latent: torch.Tensor, classes: torch.Tensor, keep: torch.Tensor, title: str) -> torch.Tensor:
    """A reference's class map drawn over a rough picture of it.

    Args:
        latent: ``[1, C, T, H, W]``.
        classes: ``[T, h, w]`` from :func:`classify`.
        keep: ``[T, h, w]`` from :func:`classify`.
        title: Text opening each tile's caption.

    Returns:
        ``[H, W, 3]`` in 0 to 1: up to four latent frames, each captioned with its share kept,
        over a legend.
    """
    from PIL import Image, ImageDraw

    frames, high, wide = classes.shape
    chosen = sorted({round(k * (frames - 1) / max(1, SHEET_FRAMES - 1)) for k in range(SHEET_FRAMES)})
    picture = _picture(latent)
    tile_w, tile_h, caption = wide * CELL, high * CELL, 18
    across = 2 if len(chosen) > 1 else 1
    down = (len(chosen) + across - 1) // across
    canvas = Image.new("RGB", (across * tile_w, down * (tile_h + caption) + 22), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for slot, index in enumerate(chosen):
        under = torch.nn.functional.interpolate(
            picture[index].permute(2, 0, 1)[None], size=(tile_h, tile_w), mode="bilinear")[0]
        tint = torch.zeros(3, high, wide)
        strength = torch.zeros(1, high, wide)
        for kind, colour in COLOURS.items():
            mask = (classes[index] == kind).cpu()
            tint[:, mask] = torch.tensor(colour)[:, None]
            strength[:, mask] = 0.55
        dim = (~keep[index].cpu()).float()[None] * 0.45
        up = lambda t: torch.nn.functional.interpolate(t[None], size=(tile_h, tile_w), mode="nearest")[0]
        tile = under * (1.0 - up(dim))
        tile = tile * (1.0 - up(strength)) + up(tint) * up(strength)
        image = Image.fromarray((tile.permute(1, 2, 0) * 255).round().byte().numpy())
        left, top = (slot % across) * tile_w, (slot // across) * (tile_h + caption)
        canvas.paste(image, (left, top + caption))
        share = 100.0 * float(keep[index].float().mean())
        draw.text((left + 4, top + 3), f"{title}  latent frame {index}  kept {share:.0f}%", fill=(230, 230, 230))
    base = canvas.height - 18
    at = 8
    for kind in (MOVED, CHANGED, NEW):
        colour = tuple(int(c * 255) for c in COLOURS[kind])
        draw.rectangle((at, base + 2, at + 10, base + 12), fill=colour)
        draw.text((at + 16, base), CLASS_NAMES[kind], fill=colour)
        at += 90
    draw.text((at, base), "dimmed: copied and flat, dropped", fill=(200, 200, 200))
    import numpy as np

    return torch.from_numpy(np.asarray(canvas).copy()).float() / 255.0
