"""A source video held in place on the windows of a MiniMax H3 extend loop.

Frames run at 24 fps from the finished clip's frame 0. Positions are canvas pixels.
"""

from __future__ import annotations

from . import h3_control, h3_extend

__all__ = [
    "DIM",
    "FRAME_PER_TOKEN",
    "describe",
    "held_cells",
    "kept_cells",
    "laid",
    "pinned",
    "redraw_cells",
    "token_spans",
    "window_frames",
]

#: Brightness the preview leaves on the part of the canvas the sampler redraws.
DIM = 0.3

#: Pixel frames each latent frame of a clip covers, repeating.
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)


def token_spans(tokens: int) -> list[tuple[int, int]]:
    """The window frames each latent frame covers.

    Args:
        tokens: Latent frames in the window.

    Returns:
        ``(first, stop)`` per latent frame, half open, counted from the window's first frame.
    """
    spans, start = [], 0
    for k in range(int(tokens)):
        step = FRAME_PER_TOKEN[k % len(FRAME_PER_TOKEN)]
        spans.append((start, start + step))
        start += step
    return spans


def redraw_cells(mask, first: int, tokens: int, high: int, wide: int):
    """How much of each latent cell is redrawn, per latent frame, from a mask with a plane per clip frame.

    Args:
        mask: ``[N, H, W]`` or ``[H, W]`` mask, 0 where held and 1 where redrawn; plane ``n`` is clip frame ``n``,
            the last plane holding past the end.
        first: The clip frame the window starts on.
        tokens: Latent frames in the window.
        high: Cells down the canvas.
        wide: Cells across the canvas.

    Returns:
        A ``[tokens, high, wide]`` float32 tensor in ``[0, 1]``.
    """
    import torch
    import torch.nn.functional as functional

    planes = mask.reshape(-1, mask.shape[-2], mask.shape[-1]).float().cpu()
    count = int(planes.shape[0])
    out = torch.empty((int(tokens), int(high), int(wide)), dtype=torch.float32)
    for k, (a, b) in enumerate(token_spans(tokens)):
        picked = [min(count - 1, int(first) + j) for j in range(a, b)]
        plane = planes[picked].mean(dim=0)[None, None]
        out[k] = functional.interpolate(plane, size=(int(high), int(wide)), mode="area")[0, 0]
    return out.clamp(0.0, 1.0)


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
        video: A ``VIDEO``; one with no file is read from its frames in memory.
        first: The clip frame at the window's frame 0.
        count: Frames the window holds.
        width: Width the frames are brought to, 0 for the file's own.
        height: Height the frames are brought to, 0 for the file's own.
        fit: One of the resize modes Load Video offers.

    Returns:
        ``(frames, available)``: a ``[count, H, W, 3]`` batch, and the clip frames the
        video covers.

    Raises:
        ValueError: No frame of the video decodes.
    """
    import torch

    from ..media import reader

    source = video.get_stream_source()
    if not isinstance(source, str):
        return _from_memory(video, first, count, width, height, fit)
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


def _from_memory(video, first: int, count: int, width: int, height: int, fit: str):
    """One window's frames from a ``VIDEO`` held in memory, retimed to 24 fps and sized.

    Args:
        video: A ``VIDEO`` whose frames are held in memory.
        first: The clip frame at the window's frame 0.
        count: Frames the window holds.
        width: Width the frames are brought to, 0 for their own.
        height: Height the frames are brought to, 0 for their own.
        fit: One of the resize modes Load Video offers.

    Returns:
        ``(frames, available)``, as :func:`_from_file` answers them.

    Raises:
        ValueError: The video holds no frames.
    """
    import torch

    parts = video.get_components()
    images = parts.images
    if images is None or int(images.shape[0]) < 1:
        raise ValueError("the video wired into H3 Pin Video holds no frames. Wire a video that does")
    rate = float(parts.frame_rate) if parts.frame_rate and float(parts.frame_rate) > 0 else h3_extend.FPS
    total = int(images.shape[0])
    step = rate / h3_extend.FPS
    available = max(1, round(total / step))
    wanted = [min(total - 1, int(clip * step)) for clip in range(first, first + count)]
    frames = images[torch.tensor(wanted)][..., :3]
    if width or height:
        from ..image import sizing

        target = (int(width) or int(frames.shape[2]), int(height) or int(frames.shape[1]))
        frames = sizing.fit_frames(frames, target, mode=fit, pad=(0, 0, 0, 255))
    return frames[..., :3], available


def window_frames(video, first: int, count: int, width: int = 0, height: int = 0,
                  fit: str = "fill and crop"):
    """The frames of a video one window holds, at the size they are held at.

    Args:
        video: An ``IMAGE`` batch of the whole clip at 24 fps, or a ``VIDEO``.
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
    head_frames = int(place["head"])
    head = h3_extend.tokens_for(head_frames) if head_frames > 0 else 0
    graded = None
    if mask is not None:
        planes = mask.reshape(-1, mask.shape[-2], mask.shape[-1])
        hard = bool(((planes == 0) | (planes == 1)).all())
        if int(planes.shape[0]) > 1 or not hard:
            # A mask batch or a soft mask sets each latent frame's cells on their own.
            graded = redraw_cells(planes, first, tokens, high, wide)
            if hard:
                graded = (graded >= 0.5).float()
    if graded is not None:
        held = graded[min(head, tokens - 1)] < 1.0
        if not bool((graded[head:] < 1.0).any()):
            raise ValueError(
                "the mask wired into H3 Pin Video holds nothing: it is 1 on every frame this window "
                "samples. Lower it where the video should hold: 0 holds a cell, 0.5 redraws half of it"
            )
    else:
        held = held_cells(mask, (top, bottom, left, right), scale, high, wide)
        if not bool(held.any()):
            raise ValueError(
                "the mask wired into H3 Pin Video holds nothing: it is 1 everywhere. Make it 0 "
                "over the area to hold, such as the top strip of a side-by-side canvas"
            )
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

    held_video = video_half.clone()
    video_mask, audio_mask = _masks(window, video_half, audio_half)
    if graded is not None:
        # Every cell starts from the video; the mask sets how far each is redrawn.
        amounts = graded[head:].to(device=video_mask.device, dtype=video_mask.dtype)
        held_video[:, :, head:] = encoded[:, :, head:].to(device=held_video.device, dtype=held_video.dtype)
        video_mask[:, :, head:] = torch.minimum(video_mask[:, :, head:], amounts[None, None])
        shade = graded[min(head, tokens - 1)].repeat_interleave(scale, 0).repeat_interleave(scale, 1)
        dim = 1.0 - (1.0 - DIM) * shade[..., None]
    else:
        cells = held.to(video_half.device)
        rows = held_video[:, :, head:]
        rows[..., cells] = encoded[:, :, head:][..., held.to(encoded.device)].to(device=rows.device,
                                                                              dtype=rows.dtype)
        video_mask[:, :, head:][..., cells.to(video_mask.device)] = 0.0
        # The part the sampler redraws is dimmed on the preview.
        dim = torch.where(held.repeat_interleave(scale, 0).repeat_interleave(scale, 1)[..., None],
                          1.0, DIM)

    out = dict(window)
    out["samples"] = h3_extend.join(held_video, audio_half)["samples"]
    out["noise_mask"] = h3_extend.join(video_mask, audio_mask)["samples"]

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
        "graded": None if graded is None else {
            "mean": float(graded[head:].mean()),
            "least": float(graded[head:].min()),
            "most": float(graded[head:].max()),
            "planes": int(mask.reshape(-1, mask.shape[-2], mask.shape[-1]).shape[0]),
        },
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
    graded = info.get("graded")
    if graded:
        line = (
            f"held video frames {start} to {end} of {info['total']} under a {graded['planes']} plane mask on the "
            f"{info['canvas'][0]}x{info['canvas'][1]} canvas, cells redrawn {graded['mean']:.2f} on average, "
            f"{graded['least']:.2f} to {graded['most']:.2f}"
        )
    else:
        line = (
            f"held video frames {start} to {end} of {info['total']} in {info['held']} of the "
            f"{info['cells']} latent cells of the {info['canvas'][0]}x{info['canvas'][1]} canvas"
        )
    if info["head"]:
        line += f"; the {info['head']} carried frames kept as the clip has them"
    if info["short"]:
        line += f"; the video ends {info['short']} frames early, its last frame held"
    return line
