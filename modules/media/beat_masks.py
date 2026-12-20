"""Masks that move with a song: a pattern lit, grown or pumped by a beat curve, one plane per video frame.

Masks are float32 ``[frames, height, width]`` in ``[0, 1]`` at the beat map's rate; lengths are frame heights.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .beat_keys import Keys
from .beats import Beats

__all__ = ["DRIVES", "MAX_MASK_PIXELS", "PATTERNS", "REACTIONS", "describe", "drive_curve", "masks", "phases",
           "plot"]

#: Shapes a mask can take.
PATTERNS = ("noise", "cells", "rings", "spiral", "tunnel", "lattice", "stripes", "kaleidoscope")

#: What moves the mask: the wired keys' envelope, or a curve of the beat map.
DRIVES = ("keys", "loudness", "onsets", "kick", "snare", "hi-hat", "notes", "beat", "downbeat", "low", "mid", "high")

#: How the drive changes the mask.
REACTIONS = ("strength", "spread", "zoom")

#: Mask pixels one call may hold across all its frames.
MAX_MASK_PIXELS = 1 << 28

#: Frames computed together.
CHUNK = 8

#: Value noise octaves and the lattice period they wrap on.
OCTAVES = 3
NOISE_PERIOD = 64

#: Mirrors of the kaleidoscope, arms of the spiral, spokes of the tunnel.
MIRRORS = 6
ARMS = 3
SPOKES = 8

#: Most moving points the cells pattern places.
MOST_CELLS = 160

#: How far the zoom reaction scales shapes at full drive.
ZOOM = 0.6


def drive_curve(beats: Beats, keys: Keys | None, drive: str) -> np.ndarray:
    """The per-frame drive, ``0`` to ``1``, its strongest frame at ``1``.

    Args:
        beats: The beat map, which sets the frame count and rate.
        keys: Keys from Beat Keys, read by the ``keys`` drive.
        drive: An entry of :data:`DRIVES`.

    Returns:
        A float32 array, one value per frame of the map.

    Raises:
        ValueError: The drive is unknown, ``keys`` is picked with no keys wired, or the map holds no such curve.
    """
    if drive not in DRIVES:
        raise ValueError(f"drive {drive!r} is not one of {', '.join(DRIVES)}")
    frames = max(1, int(round(float(beats.duration) * float(beats.fps))))
    if drive == "keys":
        if keys is None:
            raise ValueError(
                "drive `keys` reads the keys input, and none is wired. Wire Beat Keys into keys, or pick a curve "
                "such as `kick` or `loudness`"
            )
        source = np.asarray(keys.envelope or [], dtype=np.float64)
        rate = float(keys.fps)
    elif drive == "loudness":
        source, rate = np.asarray(beats.energy or [], dtype=np.float64), float(beats.fps)
    elif drive == "onsets":
        source, rate = np.asarray(beats.onset or [], dtype=np.float64), float(beats.fps)
    else:
        found = (beats.curves or {}).get(drive)
        if found is None:
            held = ", ".join(sorted((beats.curves or {}).keys())) or "none"
            raise ValueError(
                f"the beat map holds no `{drive}` curve (it holds: {held}). `beat` and `downbeat` come from the "
                f"Beat This! trackers on Audio Beat Map; pick another drive or switch the tracker"
            )
        source, rate = np.asarray(found, dtype=np.float64), float(beats.fps)
    if source.size == 0:
        return np.zeros(frames, dtype=np.float32)
    if abs(rate - float(beats.fps)) > 1e-6 or source.size != frames:
        when = np.arange(frames, dtype=np.float64) / float(beats.fps)
        source = np.interp(when * rate, np.arange(source.size, dtype=np.float64), source)
    source = np.clip(source, 0.0, None)
    top = float(source.max())
    return (source / top if top > 0 else source).astype(np.float32)


def phases(curve: np.ndarray, fps: float, motion: float, surge: float) -> np.ndarray:
    """How far the pattern has travelled at each frame, in cycles.

    Args:
        curve: The per-frame drive.
        fps: Frames per second.
        motion: Cycles a second at rest.
        surge: Cycles a second of full drive adds.

    Returns:
        A float64 array the length of ``curve``.
    """
    seconds = np.arange(curve.size, dtype=np.float64) / max(1e-6, float(fps))
    pushed = np.cumsum(curve.astype(np.float64)) / max(1e-6, float(fps))
    return float(motion) * seconds + float(surge) * pushed


def _grid(height: int, width: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Pixel centres in frame heights from the frame's centre, ``(x, y)`` each ``[height, width]``."""
    ys = (torch.arange(height, device=device, dtype=torch.float32) + 0.5 - height / 2.0) / height
    xs = (torch.arange(width, device=device, dtype=torch.float32) + 0.5 - width / 2.0) / height
    return xs[None, :].expand(height, width), ys[:, None].expand(height, width)


def _lattice(seed: int, device) -> torch.Tensor:
    """Random lattice values for the value noise, ``[OCTAVES, P, P, P]``."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    table = torch.rand((OCTAVES, NOISE_PERIOD, NOISE_PERIOD, NOISE_PERIOD), generator=generator)
    return table.to(device)


def _value_noise(table: torch.Tensor, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Fractal value noise in ``[0, 1]`` at points ``(x, y, z)`` of equal shape."""
    total = torch.zeros_like(x)
    amplitude, weight, scale = 1.0, 0.0, 1.0
    for octave in range(OCTAVES):
        px, py, pz = x * scale, y * scale, z * scale
        ix, iy, iz = torch.floor(px), torch.floor(py), torch.floor(pz)
        fx, fy, fz = px - ix, py - iy, pz - iz
        fx, fy, fz = (t * t * (3.0 - 2.0 * t) for t in (fx, fy, fz))
        ix, iy, iz = (i.long() % NOISE_PERIOD for i in (ix, iy, iz))
        jx, jy, jz = ((i + 1) % NOISE_PERIOD for i in (ix, iy, iz))
        values = table[octave]

        def at(a, b, c):
            return values[c, b, a]

        bottom = torch.lerp(torch.lerp(at(ix, iy, iz), at(jx, iy, iz), fx),
                            torch.lerp(at(ix, jy, iz), at(jx, jy, iz), fx), fy)
        top = torch.lerp(torch.lerp(at(ix, iy, jz), at(jx, iy, jz), fx),
                         torch.lerp(at(ix, jy, jz), at(jx, jy, jz), fx), fy)
        total = total + amplitude * torch.lerp(bottom, top, fz)
        weight += amplitude
        amplitude *= 0.5
        scale *= 2.0
    value = total / weight
    # The octave sum is stretched back out to the full range.
    return torch.clamp(0.5 + (value - 0.5) * 2.4, 0.0, 1.0)


def _cells(points: torch.Tensor, drift: torch.Tensor, x: torch.Tensor, y: torch.Tensor, frequency: float,
           phase: torch.Tensor) -> torch.Tensor:
    """Bright cell bodies around moving points, ``[f, H, W]`` in ``[0, 1]``."""
    out = []
    for f in range(phase.shape[0]):
        turn = 2.0 * math.pi * (float(phase[f]) + drift[:, 2])
        px = points[:, 0] + drift[:, 0] * torch.cos(turn)
        py = points[:, 1] + drift[:, 1] * torch.sin(turn * 0.7)
        nearest = None
        for start in range(0, px.shape[0], 32):
            dx = x[None] - px[start:start + 32, None, None]
            dy = y[None] - py[start:start + 32, None, None]
            part = torch.sqrt(dx * dx + dy * dy).amin(dim=0)
            nearest = part if nearest is None else torch.minimum(nearest, part)
        out.append(torch.clamp(1.0 - nearest * frequency * 1.5, 0.0, 1.0))
    return torch.stack(out)


def _pattern(name: str, x: torch.Tensor, y: torch.Tensor, frequency: float, phase: torch.Tensor,
             table: torch.Tensor, points: torch.Tensor, drift: torch.Tensor) -> torch.Tensor:
    """One pattern's raw values for a run of frames, ``[f, H, W]`` in ``[0, 1]``."""
    p = phase.to(x.dtype)[:, None, None]
    tau = 2.0 * math.pi
    radius = torch.sqrt(x * x + y * y)[None]
    angle = torch.atan2(y, x)[None]
    if name == "rings":
        return 0.5 + 0.5 * torch.cos(tau * (radius * frequency - p))
    if name == "spiral":
        return 0.5 + 0.5 * torch.cos(tau * (radius * frequency + ARMS * angle / tau - p))
    if name == "tunnel":
        depth = 0.25 / (radius + 0.04)
        return 0.5 + 0.5 * torch.cos(tau * (depth * frequency * 0.5 + p)) * torch.cos(SPOKES * angle)
    if name == "stripes":
        across = x * math.cos(math.pi / 6) + y * math.sin(math.pi / 6)
        return (0.5 + 0.5 * torch.cos(tau * (across[None] * frequency - p))).expand(p.shape[0], -1, -1)
    if name == "lattice":
        waves = 0.0
        for k in range(3):
            theta = k * tau / 3.0
            along = (x * math.cos(theta) + y * math.sin(theta))[None]
            waves = waves + torch.cos(tau * (along * frequency - p))
        return torch.clamp((waves + 1.5) / 4.5, 0.0, 1.0)
    if name == "cells":
        return _cells(points, drift, x, y, frequency, phase)
    if name == "kaleidoscope":
        wedge = tau / MIRRORS
        turned = angle + 0.05 * tau * p
        folded = torch.abs(torch.remainder(turned, wedge) - wedge / 2.0)
        kx, ky = radius * torch.cos(folded), radius * torch.sin(folded)
        return _value_noise(table, kx * frequency, ky * frequency, p.expand_as(kx))
    return _value_noise(table, (x * frequency)[None].expand(p.shape[0], -1, -1),
                        (y * frequency)[None].expand(p.shape[0], -1, -1), p.expand(-1, x.shape[0], x.shape[1]))


def _edge(values: torch.Tensor, threshold, softness: float) -> torch.Tensor:
    """Values pushed through a soft step at ``threshold``, ``softness`` wide."""
    width = max(0.01, float(softness))
    low = threshold - width / 2.0
    t = torch.clamp((values - low) / width, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def masks(beats: Beats, keys: Keys | None, pattern: str, drive: str, react: str, floor: float, peak: float,
          size: float, softness: float, motion: float, surge: float, seed: int, width: int, height: int,
          device=None) -> tuple[torch.Tensor, np.ndarray]:
    """The mask sequence for a beat map.

    Args:
        beats: The beat map.
        keys: Keys from Beat Keys, or None.
        pattern: An entry of :data:`PATTERNS`.
        drive: An entry of :data:`DRIVES`.
        react: An entry of :data:`REACTIONS`.
        floor: Mask value where the drive or the pattern is at rest.
        peak: Mask value inside the pattern at full drive.
        size: Size of the pattern's shapes in frame heights.
        softness: Width of the shapes' edges, ``0`` hard to ``1`` fully graded.
        motion: Cycles a second the pattern travels at rest.
        surge: Cycles a second of full drive adds.
        seed: Seed for the noise and the cells.
        width: Mask width.
        height: Mask height.
        device: Where the planes are computed, or None for the CPU.

    Returns:
        ``(masks, curve)``: float32 ``[frames, height, width]`` on the CPU, and the drive per frame.

    Raises:
        ValueError: An unknown pattern or reaction, a drive that cannot be read, or more mask pixels than
            :data:`MAX_MASK_PIXELS`.
    """
    if pattern not in PATTERNS:
        raise ValueError(f"pattern {pattern!r} is not one of {', '.join(PATTERNS)}")
    if react not in REACTIONS:
        raise ValueError(f"react {react!r} is not one of {', '.join(REACTIONS)}")
    curve = drive_curve(beats, keys, drive)
    frames, width, height = int(curve.size), int(width), int(height)
    if frames * width * height > MAX_MASK_PIXELS:
        raise ValueError(
            f"{frames} frames of {width}x{height} masks is {frames * width * height / 1e6:.0f} million pixels, past "
            f"the {MAX_MASK_PIXELS / 1e6:.0f} million one run holds. Lower width and height; MiniMax H3 reads a mask "
            f"per 16 pixel cell, so 336x192 carries everything a 1344x768 clip uses"
        )
    device = torch.device("cpu") if device is None else torch.device(device)
    frequency = 1.0 / max(1e-3, float(size))
    travel = phases(curve, float(beats.fps), motion, surge)
    x, y = _grid(height, width, device)
    table = _lattice(seed, device)
    aspect = width / max(1, height)
    count = int(min(MOST_CELLS, max(4, math.ceil(frequency * frequency * aspect))))
    generator = torch.Generator(device="cpu").manual_seed((int(seed) + 1) & 0xFFFFFFFFFFFFFFFF)
    spread = torch.rand((count, 2), generator=generator)
    points = torch.stack([(spread[:, 0] - 0.5) * aspect, spread[:, 1] - 0.5], dim=1).to(device)
    drift = (torch.rand((count, 3), generator=generator) * torch.tensor([0.4 / frequency, 0.4 / frequency, 1.0])
             ).to(device)
    low, high = float(floor), float(peak)
    out = torch.empty((frames, height, width), dtype=torch.float32)
    level = torch.from_numpy(curve).to(device)
    for start in range(0, frames, CHUNK):
        stop = min(frames, start + CHUNK)
        phase = torch.from_numpy(travel[start:stop]).to(device=device, dtype=torch.float32)
        d = level[start:stop][:, None, None]
        if react == "zoom":
            values = torch.stack([
                _pattern(pattern, x / (1.0 + ZOOM * float(level[start + i])), y / (1.0 + ZOOM * float(level[start + i])),
                         frequency, phase[i:i + 1], table, points, drift)[0]
                for i in range(stop - start)
            ])
            shaped = _edge(values, 0.5, softness)
        else:
            values = _pattern(pattern, x, y, frequency, phase, table, points, drift)
            if react == "spread":
                shaped = _edge(values, 1.0 - d, softness)
            else:
                shaped = _edge(values, 0.5, softness) * d
        out[start:stop] = (low + (high - low) * shaped).clamp(0.0, 1.0).to("cpu", torch.float32)
    return out, curve


def plot(planes: torch.Tensor, curve: np.ndarray, width: int = 1280, height: int = 300, thumbs: int = 10):
    """Mask frames across the clip above the drive and the mask's mean value.

    Args:
        planes: Masks ``[frames, H, W]``.
        curve: The drive per frame.
        width: Picture width.
        height: Picture height.
        thumbs: Frames shown.

    Returns:
        An IMAGE tensor ``[1, height, width, 3]``.
    """
    import torch.nn.functional as F
    from PIL import Image, ImageDraw

    frames = int(planes.shape[0])
    canvas = Image.new("RGB", (width, height), (18, 20, 26))
    draw = ImageDraw.Draw(canvas, "RGBA")
    gap = 6
    thumb_w = (width - gap * (thumbs + 1)) // thumbs
    thumb_h = max(8, min(height // 2, int(thumb_w * planes.shape[1] / max(1, planes.shape[2]))))
    means = planes.float().mean(dim=(1, 2)).numpy()
    # Each thumbnail is the fullest frame of its share of the clip.
    edges = [int(round(i * frames / thumbs)) for i in range(thumbs + 1)]
    picks = sorted({a + int(np.argmax(means[a:b])) for a, b in zip(edges, edges[1:]) if b > a})
    small = F.interpolate(planes[picks][:, None].float(), size=(thumb_h, thumb_w), mode="area")[:, 0]
    for i, frame in enumerate(picks):
        left = gap + i * (thumb_w + gap)
        tile = Image.fromarray((small[i].clamp(0, 1).numpy() * 255).astype("uint8"), "L").convert("RGB")
        canvas.paste(tile, (left, 8))
        draw.text((left + 3, 10), str(frame), fill=(255, 210, 90))
    top, bottom = thumb_h + 22, height - 10

    def line(values, colour):
        if frames < 2:
            return
        points = [(int(f / (frames - 1) * (width - 1)), bottom - int(float(v) * (bottom - top)))
                  for f, v in enumerate(values)]
        draw.line(points, fill=colour, width=2)

    line(curve, (120, 236, 160, 220))
    line(means, (110, 190, 255, 230))
    for frame in picks:
        x = int(frame / max(1, frames - 1) * (width - 1))
        draw.line([(x, top), (x, bottom)], fill=(255, 210, 90, 70), width=1)
    draw.text((8, top + 2), "drive", fill=(120, 236, 160))
    draw.text((60, top + 2), "mask mean", fill=(110, 190, 255))
    return torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0)[None]


def describe(planes: torch.Tensor, curve: np.ndarray, pattern: str, drive: str, react: str, fps: float) -> str:
    """One line on what the masks hold.

    Args:
        planes: Masks ``[frames, H, W]``.
        curve: The drive per frame.
        pattern: The pattern used.
        drive: The drive used.
        react: The reaction used.
        fps: Frames per second.

    Returns:
        The report.
    """
    means = planes.float().mean(dim=(1, 2))
    strong = int((curve >= 0.5).sum())
    peak = int(torch.argmax(means)) if means.numel() else 0
    return (f"{pattern}, {react} on {drive}: {planes.shape[0]} frames at {planes.shape[2]}x{planes.shape[1]} "
            f"({planes.shape[0] / max(1e-6, fps):.2f}s at {fps:g} fps); mask mean {float(means.mean()):.3f}, "
            f"range {float(planes.min()):.2f} to {float(planes.max()):.2f}, fullest at frame {peak}; drive at half "
            f"or more on {strong} frames")
