"""Picture rows for MiniMax H3 conditioning, video or picture.

A picture row is the mean vision row of a flat grey picture. Copies join the text span tagged ``0``,
after the prompt or just before it.
"""

from __future__ import annotations

import weakref

import torch

__all__ = [
    "AFTER", "BEFORE", "PLACEMENTS", "ROWS_PER_PICTURE", "add_block", "add_rows", "held_rows", "picture_row", "row_count",
    "video_rows",
]

#: Vision rows a 1024 px picture adds to the text span, its start and end marks included.
ROWS_PER_PICTURE = 1026

#: Side of the grey picture the row is read from, in pixels.
BLANK_SIDE = 1024

#: Grey level of that picture, 0 to 1: ``#808080``.
BLANK_GREY = 128 / 255

#: How MiniMax H3 Image labels a picture in the prompt.
PICTURE_LABEL = "Picture %d: "

#: Where the rows go in the text span.
AFTER = "after prompt"
BEFORE = "before prompt"
PLACEMENTS = (AFTER, BEFORE)

_ROWS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def row_count(strength: float, held: int = 0) -> int:
    """Rows to add for ``strength``, where ``1`` is one picture's worth.

    Args:
        strength: Picture rows wanted in the text span, in pictures' worth.
        held: Vision rows the span already holds, from reference pictures.
    """
    return max(0, int(round(float(strength) * ROWS_PER_PICTURE)) - max(0, int(held)))


def held_rows(conditioning: list) -> int:
    """Vision rows the first entry's text span holds, ``0`` with no reference pictures."""
    if not conditioning:
        return 0
    tags = conditioning[0][1].get("minimax_token_tags")
    return 0 if tags is None else int((tags.reshape(-1) == 0).sum())


def picture_row(clip) -> torch.Tensor:
    """The mean vision row of a grey picture, ``[1, 1, C]`` on the CPU, kept per encoder and patch set.

    Raises:
        ValueError: The text encoder does not tag vision rows, so it is not MiniMax H3's.
    """
    model = clip.cond_stage_model
    key = getattr(clip.patcher, "patches_uuid", None)
    kept = _ROWS.get(model)
    if kept is not None and key in kept:
        return kept[key]
    picture = torch.full((1, BLANK_SIDE, BLANK_SIDE, 3), BLANK_GREY, dtype=torch.float32)
    cond = clip.encode_from_tokens_scheduled(clip.tokenize("", images=[picture], picture_label=PICTURE_LABEL))
    rows, extras = cond[0][0], cond[0][1]
    tags = extras.get("minimax_token_tags")
    vision = None if tags is None else tags.reshape(-1).to(rows.device) == 0
    if vision is None or not bool(vision.any()):
        raise ValueError(
            "Picture rows need a MiniMax H3 text encoder: Load CLIP with type minimax."
        )
    row = rows[:, vision].mean(dim=1, keepdim=True).cpu()
    _ROWS.setdefault(model, {})[key] = row
    return row


#: Frames a second the text encoder reads a clip at.
VIDEO_READ_FPS = 2

#: Frames a second a clip handed to :func:`video_rows` is taken to run at.
VIDEO_FPS = 24

#: Longest side, in pixels, a clip's frames are read at.
VIDEO_SIDE = 832


def video_rows(clip, frames: torch.Tensor, seconds: float) -> torch.Tensor:
    """The vision rows the text encoder writes reading the first ``seconds`` of a clip, ``[1, N, C]`` on the CPU.

    Args:
        clip: The MiniMax H3 text encoder.
        frames: ``[T, H, W, 3]`` frames at :data:`VIDEO_FPS`.
        seconds: Seconds of the clip read, at :data:`VIDEO_READ_FPS`.

    Raises:
        ValueError: The clip holds no frames, or the text encoder does not tag vision rows.
    """
    import comfy.utils

    if frames is None or frames.ndim != 4 or frames.shape[0] < 1:
        raise ValueError("The video holds no frames. Wire the frames of a clip.")
    step = VIDEO_FPS // VIDEO_READ_FPS
    count = max(2, int(round(float(seconds) * VIDEO_READ_FPS)))
    picked = frames[::step][:count].float()
    height, width = int(picked.shape[1]), int(picked.shape[2])
    scale = min(1.0, VIDEO_SIDE / max(height, width))
    height, width = max(32, int(height * scale) // 32 * 32), max(32, int(width * scale) // 32 * 32)
    picked = comfy.utils.common_upscale(picked.movedim(-1, 1), width, height, "bilinear", "disabled").movedim(1, -1)
    item = {"type": "video", "data": picked, "timestamps": [index / VIDEO_READ_FPS for index in range(len(picked))]}
    cond = clip.encode_from_tokens_scheduled(clip.tokenize("", minimax_ref_items=[item]))
    rows, extras = cond[0][0], cond[0][1]
    tags = extras.get("minimax_token_tags")
    vision = None if tags is None else tags.reshape(-1).to(rows.device) == 0
    if vision is None or not bool(vision.any()):
        raise ValueError("Video rows need a MiniMax H3 text encoder: Load CLIP with type minimax.")
    return rows[:, vision].cpu()


def add_block(conditioning: list, block: torch.Tensor, repeats: int, placement: str = AFTER) -> list:
    """Conditioning with ``repeats`` copies of a ``[1, N, C]`` block of vision rows added to each text span."""
    if repeats <= 0 or block.shape[1] == 0:
        return conditioning
    block = block.repeat(1, int(repeats), 1)
    out = []
    for rows, extras in conditioning:
        tags = extras.get("minimax_token_tags")
        tags = torch.ones(rows.shape[1], dtype=torch.long) if tags is None else tags.reshape(-1)
        at = rows.shape[1] if placement == AFTER else _prompt_start(tags)
        added = block.to(device=rows.device, dtype=rows.dtype).expand(rows.shape[0], -1, -1)
        zeros = torch.zeros(added.shape[1], dtype=tags.dtype, device=tags.device)
        entry = dict(extras)
        entry["minimax_token_tags"] = torch.cat([tags[:at], zeros, tags[at:]])
        out.append([torch.cat([rows[:, :at], added, rows[:, at:]], dim=1), entry])
    return out


def _prompt_start(tags: torch.Tensor) -> int:
    """Index of the first prompt row: just past the last vision row, or ``0`` with no pictures."""
    vision = (tags == 0).nonzero()
    return int(vision[-1]) + 1 if len(vision) else 0


def add_rows(conditioning: list, row: torch.Tensor, count: int, placement: str = AFTER) -> list:
    """Conditioning with ``count`` copies of ``row`` added to each entry's text span.

    Args:
        conditioning: MiniMax H3 CONDITIONING.
        row: A ``[1, 1, C]`` picture row.
        count: Rows to add; ``0`` returns the conditioning as it is.
        placement: ``AFTER`` the prompt, or ``BEFORE`` it, after any reference pictures.

    Returns:
        New CONDITIONING; the input is left as it was.
    """
    if count <= 0:
        return conditioning
    out = []
    for rows, extras in conditioning:
        tags = extras.get("minimax_token_tags")
        tags = torch.ones(rows.shape[1], dtype=torch.long) if tags is None else tags.reshape(-1)
        at = rows.shape[1] if placement == AFTER else _prompt_start(tags)
        block = row.to(device=rows.device, dtype=rows.dtype).expand(rows.shape[0], count, rows.shape[2])
        zeros = torch.zeros(count, dtype=tags.dtype, device=tags.device)
        entry = dict(extras)
        entry["minimax_token_tags"] = torch.cat([tags[:at], zeros, tags[at:]])
        out.append([torch.cat([rows[:, :at], block, rows[:, at:]], dim=1), entry])
    return out
