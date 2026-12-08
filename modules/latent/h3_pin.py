"""A source video held in place on the windows of a MiniMax H3 extend loop.

Frames run at 24 fps from the finished clip's frame 0. Positions are canvas pixels.
"""

from __future__ import annotations

from . import h3_control, h3_extend

__all__ = [
    "DIM",
    "describe",
    "held_cells",
    "kept_cells",
    "laid",
    "pinned",
    "window_frames",
]

#: Brightness the preview leaves on the part of the canvas the sampler redraws.
DIM = 0.3


def kept_cells(x: int, y: int, width: int, height: int, scale: int, high: int,
               wide: int) -> tuple[int, int, int, int]:
    """Latent cells a video placed on the canvas covers, rounded out to whole cells.

    Args:
        x: Left edge of the video on the canvas.
        y: Top edge of the video on the canvas.
        width: Video width.
        height: Video height.
        scale: Canvas pixels per latent cell.
        high: Cells down the canvas.
        wide: Cells across the canvas.

    Returns:
        ``(top, bottom, left, right)`` in cells, bottom and right exclusive.
    """
    top = max(0, int(y) // scale)
    left = max(0, int(x) // scale)
    bottom = min(int(high), -(-(int(y) + int(height)) // scale))
    right = min(int(wide), -(-(int(x) + int(width)) // scale))
    return top, bottom, left, right


def laid(frames, x: int, y: int, width: int, height: int):
    """Frames laid on a black canvas at ``(x, y)``, clipped to its edges.

    Args:
        frames: A ``[T, H, W, C]`` tensor; one channel is read as grey.
        x: Left edge on the canvas.
        y: Top edge on the canvas.
        width: Canvas width.
        height: Canvas height.

    Returns:
        A ``[T, height, width, 3]`` float32 tensor.
    """
    import torch

    colour = frames[..., :3].float()
    if colour.shape[-1] == 1:
        colour = colour.expand(*colour.shape[:-1], 3)
    canvas = torch.zeros((int(colour.shape[0]), int(height), int(width), 3), dtype=torch.float32)
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1 = min(int(width), int(x) + int(colour.shape[2]))
    y1 = min(int(height), int(y) + int(colour.shape[1]))
    if x1 > x0 and y1 > y0:
        canvas[:, y0:y1, x0:x1] = colour[:, y0 - int(y):y1 - int(y), x0 - int(x):x1 - int(x)].cpu()
    return canvas


def _from_file(video, first: int, count: int, width: int, height: int, fit: str):
    """One window's frames read from a video's file, retimed to 24 fps and sized.

    Args:
        video: A ``VIDEO`` read from a file.
        first: The clip frame at the window's frame 0.
        count: Frames the window holds.
        width: Width the frames are brought to, 0 for the file's own.
        height: Height the frames are brought to, 0 for the file's own.
        fit: One of the resize modes Load Video offers.

    Returns:
        ``(frames, available)``: a ``[count, H, W, 3]`` batch, and the clip frames the
        video covers.

    Raises:
        ValueError: The video is not read from a file, or no frame of it decodes.
    """
    import torch

    from ..media import reader

    source = video.get_stream_source()
    if not isinstance(source, str):
        raise ValueError(
            "the video wired into H3 Pin Video is held in memory rather than read from a "
            "file. Load it with Load Video (Advanced), or wire its images output instead"
        )
    header = reader.probe(source)
    rate = float(header.fps) if header.fps and header.fps > 0 else h3_extend.FPS
    start, span = video.get_active_trim_window()
    base = max(0, int(round(float(start) * rate)))
    frames = max(1, int(header.frame_count) - base)
    if span and float(span) > 0:
        frames = max(1, min(frames, int(round(float(span) * rate))))
    step = rate / h3_extend.FPS
    available = max(1, round(frames / step))
    wanted = [base + min(frames - 1, int(clip * step)) for clip in range(first, first + count)]
    clip = reader.read(source, start=min(wanted), end=max(wanted), width=int(width),
                       height=int(height), resize_mode=fit, limit=len(set(wanted)) + 1)
    position = {number: index for index, number in enumerate(clip.indices)}
    picked = []
    for number in wanted:
        while number not in position and number > min(wanted):
            number -= 1
        picked.append(position.get(number, 0))
    return clip.images[torch.tensor(picked)][..., :3], available


def window_frames(video, first: int, count: int, width: int = 0, height: int = 0,
                  fit: str = "fill and crop"):
    """The frames of a video one window holds, at the size they are held at.

    Args:
        video: An ``IMAGE`` batch of the whole clip at 24 fps, or a ``VIDEO`` read from a file.
        first: The clip frame at the window's frame 0.
        count: Frames the window holds.
        width: Width the frames are brought to, 0 to keep theirs.
        height: Height the frames are brought to, 0 to keep theirs.
        fit: One of the resize modes Load Video offers.

    Returns:
        ``(frames, available)``: a ``[count, H, W, 3]`` batch holding the last frame past the
        video's end, and the clip frames the video covers.

    Raises:
        ValueError: The video holds no frames or cannot be read.
    """
    if hasattr(video, "get_stream_source"):
        return _from_file(video, first, count, width, height, fit)
    if int(video.shape[0]) < 1:
        raise ValueError("the video wired into H3 Pin Video holds no frames. Wire a video that does")
    frames = h3_control.taken(video, first, count)
    if width or height:
        from ..image import sizing

        target = (int(width) or int(frames.shape[2]), int(height) or int(frames.shape[1]))
        frames = sizing.fit_frames(frames[..., :3], target, mode=fit, pad=(0, 0, 0, 255))
    return frames[..., :3], int(video.shape[0])


def held_cells(mask, cells: tuple[int, int, int, int], scale: int, high: int, wide: int):
    """Latent cells held, from a canvas mask or from the video's own area.

    Args:
        mask: ``[N, H, W]`` or ``[H, W]`` mask, 0 where held, or None for the video's area.
        cells: ``(top, bottom, left, right)`` the video covers, read without a mask.
        scale: Canvas pixels per latent cell.
        high: Cells down the canvas.
        wide: Cells across the canvas.

    Returns:
        A ``[high, wide]`` bool tensor, True where a cell is held.
    """
    import torch

    if mask is None:
        top, bottom, left, right = cells
        held = torch.zeros((int(high), int(wide)), dtype=torch.bool)
        held[top:bottom, left:right] = True
        return held
    import comfy.utils
    import torch.nn.functional as functional

    plane = mask.reshape(-1, mask.shape[-2], mask.shape[-1])[:1].float().cpu()
    plane = comfy.utils.common_upscale(plane.unsqueeze(1), int(wide) * scale, int(high) * scale,
                                       "bilinear", "disabled")
    share = functional.avg_pool2d(plane, scale)[0, 0]
    return share < 0.5


def _masks(window: dict, video, audio):
    """The window's video and audio noise masks, all ones where it carries none.

    Args:
        window: An H3 joint latent.
        video: Its video half, ``[B, 24, T, H, W]``.
        audio: Its audio half, ``[B, 32, 2, L]``.

    Returns:
        ``(video_mask, audio_mask)``, shaped ``[B, 1, T, H, W]`` and ``[B, 1, 2, L]``.
    """
    import torch

    held = window.get("noise_mask")
    tensors = getattr(held, "tensors", None)
    want = (video.shape[0], 1, *video.shape[2:])
    if tensors is not None and len(tensors) == 2:
        video_mask = tensors[0].to(torch.float32).clone()
        if tuple(video_mask.shape) != tuple(want):
            video_mask = video_mask.expand(*want).clone()
        return video_mask, tensors[1]
    video_mask = torch.ones(want, dtype=torch.float32, device=video.device)
    audio_mask = torch.ones((audio.shape[0], 1, *audio.shape[2:]), dtype=torch.float32,
                            device=audio.device)
    return video_mask, audio_mask


def pinned(window: dict, vae, video, x: int, y: int, mask=None, width: int = 0, height: int = 0,
           fit: str = "fill and crop", divider: int = 0) -> tuple[dict, dict]:
    """The window with the video encoded into the cells it covers, on every row the pass samples.

    Args:
        window: The H3 joint latent a pass samples, placed by H3 Extend Window or not.
        vae: The H3 video VAE.
        video: ``[N, H, W, C]`` frames of the whole source at 24 fps, or a ``VIDEO`` read from
            a file.
        x: Left edge of the video on the canvas.
        y: Top edge of the video on the canvas.
        mask: Canvas mask, 0 where held and 1 where redrawn, or None to hold the video's area.
        width: Width the video is held at, 0 to keep its own.
        height: Height the video is held at, 0 to keep its own.
        fit: One of the resize modes Load Video offers.
        divider: Height of a white line drawn across the canvas under the video, 0 for none.

    Returns:
        ``(window, info)``: the pinned latent, and ``{"first", "frames", "head", "short", "total",
        "held", "cells", "canvas", "scale", "preview"}`` describing what was held, ``preview`` a
        ``[1, H, W, 3]`` frame with the redrawn part dimmed.

    Raises:
        ValueError: The window is not an H3 latent, the video holds no frames or lies off the
            canvas, nothing is held, or the VAE answers another shape.
    """
    import torch

    from ..image import sizing

    place = h3_control.placement(window)
    video_half, audio_half = h3_extend.split(window)
    tokens, high, wide = (int(size) for size in video_half.shape[2:])
    frames = h3_extend.frames_for(tokens)
    scale = int(vae.spacial_compression_encode())
    width_px, height_px = wide * scale, high * scale
    sizing.check_canvas(width_px, height_px, "The window's canvas",
                        "Sample a smaller canvas in the H3 conditioning node.")
    first = int(place["first"])
    picked, total = window_frames(video, first, frames, width, height, fit)
    top, bottom, left, right = kept_cells(x, y, int(picked.shape[2]), int(picked.shape[1]), scale,
                                          high, wide)
    if bottom <= top or right <= left:
        raise ValueError(
            f"the video, {int(picked.shape[2])}x{int(picked.shape[1])} at x {int(x)}, y {int(y)}, "
            f"lies off the {width_px}x{height_px} canvas the window samples. Set x and y inside it"
        )
    held = held_cells(mask, (top, bottom, left, right), scale, high, wide)
    if not bool(held.any()):
        raise ValueError(
            "the mask wired into H3 Pin Video holds nothing: it is 1 everywhere. Make it 0 "
            "over the area to hold, such as the top strip of a side-by-side canvas"
        )

    head_frames = int(place["head"])
    head = h3_extend.tokens_for(head_frames) if head_frames > 0 else 0
    pixels = laid(picked, x, y, width_px, height_px)
    line_top = int(y) + int(picked.shape[1])
    del picked
    if int(divider) > 0 and 0 <= line_top < height_px:
        # The divider runs the full canvas width under the video.
        pixels[:, line_top:min(height_px, line_top + int(divider))] = 1.0
    shown = pixels[min(head_frames, frames - 1)].clone()
    encoded = vae.encode(pixels).float()
    del pixels
    target = (1, int(video_half.shape[1]), tokens, high, wide)
    if tuple(encoded.shape) != target:
        raise ValueError(
            f"the vae encoded the video to {tuple(encoded.shape)} and the window is {target}. "
            f"Wire the MiniMax H3 video VAE into H3 Pin Video's vae"
        )

    cells = held.to(video_half.device)
    held_video = video_half.clone()
    rows = held_video[:, :, head:]
    rows[..., cells] = encoded[:, :, head:][..., held.to(encoded.device)].to(device=rows.device,
                                                                          dtype=rows.dtype)
    video_mask, audio_mask = _masks(window, video_half, audio_half)
    video_mask[:, :, head:][..., cells.to(video_mask.device)] = 0.0

    out = dict(window)
    out["samples"] = h3_extend.join(held_video, audio_half)["samples"]
    out["noise_mask"] = h3_extend.join(video_mask, audio_mask)["samples"]

    # The part the sampler redraws is dimmed on the preview.
    dim = torch.where(held.repeat_interleave(scale, 0).repeat_interleave(scale, 1)[..., None],
                      1.0, DIM)
    info = {
        "first": first,
        "frames": frames,
        "head": head_frames,
        "short": max(0, first + frames - total),
        "total": total,
        "held": int(held.sum()),
        "cells": int(held.numel()),
        "canvas": (width_px, height_px),
        "scale": scale,
        "preview": (shown * dim).unsqueeze(0),
    }
    return out, info


def describe(info: dict) -> str:
    """One line saying what a window held and where.

    Args:
        info: The second value :func:`pinned` returns.

    Returns:
        The report.
    """
    start = info["first"] + info["head"]
    end = info["first"] + info["frames"] - 1
    line = (
        f"held video frames {start} to {end} of {info['total']} in {info['held']} of the "
        f"{info['cells']} latent cells of the {info['canvas'][0]}x{info['canvas'][1]} canvas"
    )
    if info["head"]:
        line += f"; the {info['head']} carried frames kept as the clip has them"
    if info["short"]:
        line += f"; the video ends {info['short']} frames early, its last frame held"
    return line
