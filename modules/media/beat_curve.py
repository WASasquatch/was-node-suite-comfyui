"""A strength curve over a clip, from a beat map curve or drawn points, handed on as beat keys.

Values are per video frame at the map's rate; drawn points are ``x,y;x,y`` on 0 to 255.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .beat_keys import Keys
from .beats import Beats

__all__ = ["INTERPOLATIONS", "SOURCES", "curve", "describe", "keys_of", "plot"]

#: Where the curve comes from: the points drawn on the node, a beat map curve, or the map's sections: a rise
#: across each build into its drop, and each drop held at full.
SOURCES = ("drawn", "loudness", "onsets", "kick", "snare", "hi-hat", "notes", "beat", "downbeat", "low", "mid", "high",
           "builds", "drops")

#: How drawn points are joined: the editor's smooth curve, straight lines, or held until the next point.
INTERPOLATIONS = ("smooth", "linear", "step")

#: Height a peak reaches, on the shaped 0 to 1 curve, to be handed on as a key.
PEAK_LEVEL = 0.5


def _points(text: str) -> tuple[tuple[int, int], ...]:
    """Control points from ``x,y;x,y`` text; fewer than two give the rising diagonal."""
    from ..image import curves

    pairs = []
    for item in str(text or "").split(curves.POINT):
        x, _, y = item.partition(curves.PAIR)
        pairs.append((x.strip(), y.strip()))
    return curves._clean(pairs)


def _drawn(text: str, frames: int, interp: str) -> np.ndarray:
    """Drawn points sampled at ``frames`` positions across the clip, 0 to 1."""
    from ..lora import curve as lora_curve

    points = _points(text)
    xs = np.array([x for x, _ in points], dtype=np.float64) / 255.0
    ys = np.array([y for _, y in points], dtype=np.float64) / 255.0
    where = np.arange(frames, dtype=np.float64) / max(1, frames - 1)
    if interp == "linear":
        return np.interp(where, xs, ys)
    if interp == "step":
        slot = np.clip(np.searchsorted(xs, where, side="right") - 1, 0, len(xs) - 1)
        return ys[slot]
    return np.array([lora_curve.share(points, float(p)) for p in where], dtype=np.float64)


def _source(beats: Beats, source: str) -> np.ndarray:
    """A beat map curve scaled to 0 to 1 over the map, one value per frame.

    Raises:
        ValueError: The map holds no curve of that name.
    """
    if source in ("builds", "drops"):
        frames = max(1, int(round(float(beats.duration) * float(beats.fps))))
        values = np.zeros(frames, dtype=np.float64)
        for section in beats.sections or []:
            a = max(0, int(round(section.start * beats.fps)))
            b = min(frames, int(round(section.end * beats.fps)))
            if b <= a:
                continue
            if source == "builds" and section.build:
                values[a:b] = np.linspace(0.0, 1.0, b - a, endpoint=False) + 1.0 / (b - a)
            elif source == "drops" and section.drop:
                values[a:b] = 1.0
        return values
    if source == "loudness":
        values = np.asarray(beats.energy or [], dtype=np.float64)
    elif source == "onsets":
        values = np.asarray(beats.onset or [], dtype=np.float64)
    else:
        found = (beats.curves or {}).get(source)
        if found is None:
            held = ", ".join(sorted((beats.curves or {}).keys())) or "none"
            raise ValueError(f"the beat map holds no `{source}` curve (it holds: {held}); pick another source, or run "
                             f"Audio Beat Map again for the newer curves")
        values = np.asarray(found, dtype=np.float64)
    values = np.clip(values, 0.0, None)
    top = float(values.max()) if values.size else 0.0
    return values / top if top > 0 else values


def _follow(values: np.ndarray, fps: float, attack: float, release: float) -> np.ndarray:
    """A curve that rises over ``attack`` seconds and falls over ``release`` seconds, about 63% per time constant."""
    rise = 1.0 - math.exp(-1.0 / (attack * fps)) if attack > 0 else 1.0
    fall = 1.0 - math.exp(-1.0 / (release * fps)) if release > 0 else 1.0
    out = np.empty_like(values)
    level = float(values[0]) if values.size else 0.0
    for i, target in enumerate(values):
        level += (float(target) - level) * (rise if target > level else fall)
        out[i] = level
    return out


def curve(beats: Beats, source: str, points: str, interp: str, gain: float, offset: float, threshold: float,
          attack: float, release: float, invert: bool, modulate: Keys | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The shaped curve and the strength it gives.

    Args:
        beats: The beat map, which sets the frame count and rate.
        source: An entry of :data:`SOURCES`.
        points: Drawn points, read when ``source`` is ``drawn``.
        interp: An entry of :data:`INTERPOLATIONS`.
        gain: Multiplier on the shaped curve.
        offset: Added after the gain.
        threshold: Values below it become 0 and the rest are stretched back to 0 to 1.
        attack: Seconds the curve takes to rise.
        release: Seconds it takes to fall.
        invert: Whether the curve is turned upside down first.
        modulate: Keys whose envelope multiplies the shaped curve, or None.

    Returns:
        ``(shaped, strength)``: the curve after invert, threshold, attack, release and modulate, and
        ``offset + gain * shaped``, one value per frame.

    Raises:
        ValueError: The source is unknown or the map holds no such curve.
    """
    if source not in SOURCES:
        raise ValueError(f"source {source!r} is not one of {', '.join(SOURCES)}")
    frames = max(1, int(round(float(beats.duration) * float(beats.fps))))
    if source == "drawn":
        values = _drawn(points, frames, interp)
    else:
        values = _source(beats, source)
        if values.size != frames:
            where = np.linspace(0.0, max(0, values.size - 1), frames) if values.size else np.zeros(frames)
            values = np.interp(where, np.arange(values.size), values) if values.size else np.zeros(frames)
    if invert:
        values = 1.0 - values
    limit = min(max(float(threshold), 0.0), 0.999)
    if limit > 0:
        values = np.where(values >= limit, (values - limit) / (1.0 - limit), 0.0)
    values = _follow(values, float(beats.fps), max(0.0, float(attack)), max(0.0, float(release)))
    if modulate is not None and modulate.envelope:
        source_env = np.asarray(modulate.envelope, dtype=np.float64)
        seconds = np.arange(frames, dtype=np.float64) / float(beats.fps)
        values = values * np.interp(seconds * float(modulate.fps), np.arange(source_env.size), source_env)
    return values, float(offset) + float(gain) * values


def keys_of(beats: Beats, source: str, shaped: np.ndarray, strength: np.ndarray) -> Keys:
    """Beat keys at the shaped curve's peaks above :data:`PEAK_LEVEL`, carrying the strength as their envelope."""
    fps = float(beats.fps)
    frames = []
    for i in range(len(shaped)):
        left = shaped[i - 1] if i > 0 else -1.0
        right = shaped[i + 1] if i + 1 < len(shaped) else -1.0
        if shaped[i] >= PEAK_LEVEL and shaped[i] > left and shaped[i] >= right:
            frames.append(i)
    return Keys(
        times=[round(f / fps, 4) for f in frames],
        frames=frames,
        strengths=[round(float(shaped[f]), 4) for f in frames],
        labels=[f"{source} peak"] * len(frames),
        fps=fps,
        duration=float(beats.duration),
        envelope=np.round(strength, 4).tolist(),
    )


def _font(size: int):
    """PIL's own face at a pixel size, or its fixed bitmap face where that cannot scale."""
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def plot(beats: Beats, shaped: np.ndarray, strength: np.ndarray, keys: Keys, width: int = 960,
         height: int = 300) -> torch.Tensor:
    """The strength across the clip over the map's loudness, each key marked.

    Returns:
        An IMAGE tensor ``[1, height, width, 3]``.
    """
    from PIL import Image, ImageDraw

    canvas = Image.new("RGB", (width, height), (18, 20, 26))
    draw = ImageDraw.Draw(canvas, "RGBA")
    left, right, top, bottom = 14, width - 14, 34, height - 30
    title_font, label_font = _font(19), _font(15)
    count = max(2, len(strength))
    low, high = min(0.0, float(np.min(strength))), max(1.0, float(np.max(strength)))
    span = (high - low) or 1.0

    def x_of(i):
        return left + int(i / (count - 1) * (right - left))

    def y_of(value):
        return bottom - int((float(value) - low) / span * (bottom - top))

    loud = np.asarray(beats.energy or [], dtype=np.float64)
    if loud.size > 1:
        where = np.linspace(0, loud.size - 1, count)
        level = np.interp(where, np.arange(loud.size), loud)
        draw.polygon([(left, bottom)] + [(x_of(i), bottom - int(v * (bottom - top) * 0.5)) for i, v in enumerate(level)]
                     + [(right, bottom)], fill=(90, 96, 112, 70))
    for frame in keys.frames:
        draw.line([(x_of(frame), top), (x_of(frame), bottom)], fill=(236, 120, 72, 110), width=1)
    draw.line([(left, y_of(0.0)), (right, y_of(0.0))], fill=(80, 84, 96), width=1)
    points = [(x_of(i), y_of(v)) for i, v in enumerate(strength)]
    if len(points) == 1:
        points = points * 2
    draw.polygon([(points[0][0], y_of(0.0))] + points + [(points[-1][0], y_of(0.0))], fill=(255, 196, 90, 60))
    draw.line(points, fill=(255, 196, 90), width=2)
    every = max(1, int(math.ceil(beats.duration / 12)))
    for second in range(0, int(beats.duration) + 1, every):
        x = x_of(second * float(beats.fps))
        draw.line([(x, bottom), (x, bottom + 4)], fill=(120, 124, 136), width=1)
        draw.text((min(x + 2, right - 36), bottom + 7), f"{second}s", fill=(150, 154, 166), font=label_font)
    draw.text((left, 6), f"strength {float(np.min(strength)):.2f} to {float(np.max(strength)):.2f}, "
                         f"{len(keys.frames)} key(s) at peaks", fill=(230, 232, 238), font=title_font)
    data = np.asarray(canvas, dtype=np.float32) / 255.0
    return torch.from_numpy(data)[None]


def describe(source: str, strength: np.ndarray, keys: Keys, fps: float) -> str:
    """One line on the curve: its source, range, mean and keys."""
    return (f"{source}: {len(strength)} frames at {fps:g} fps, strength {float(np.min(strength)):.3f} to "
            f"{float(np.max(strength)):.3f}, mean {float(np.mean(strength)):.3f}; {len(keys.frames)} key(s) at peaks")
