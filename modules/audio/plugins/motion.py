"""Knobs that move by themselves: wobbles in time with the music, ramps, steps, and a rise and fall on every note.

A movement is ``(knob name, seconds, values)``, its values 0 to 1.
"""

from __future__ import annotations

import re

import numpy as np

from ..synth.notes import STEPS

__all__ = ["MODES", "SHAPES", "curve", "picture", "rate_of"]

MODES = ("wobble", "steps", "ramp", "on every note")
SHAPES = ("sine", "triangle", "saw up", "saw down", "square")

#: Values kept a second, seconds one movement lasts and words of a pattern.
A_SECOND, MAX_SECONDS, MAX_WORDS = 1000, 1000.0, 4096


def rate_of(word: str) -> float | None:
    """Beats one turn of a rate such as ``1/8``, ``1/8t`` (triplet) or ``1/8d`` (dotted) lasts, or ``None``."""
    found = re.fullmatch(r"(\d{1,2})/(\d{1,2})([td]?)", word.strip().lower())
    if not found or not int(found[1]) or not int(found[2]):
        return None
    return 4.0 * int(found[1]) / int(found[2]) * {"": 1.0, "t": 2 / 3, "d": 1.5}[found[3]]


def _turned(shape: str, turn):
    """A shape from 0 at the start of its turn, 0 to 1."""
    turn = turn % 1
    if shape == "sine":
        return 0.5 - 0.5 * np.cos(2 * np.pi * turn)
    if shape == "triangle":
        return 1 - np.abs(turn * 2 - 1)
    if shape == "saw up":
        return turn
    if shape == "saw down":
        return 1 - turn
    return (turn < 0.5).astype(np.float64)


def _words(pattern: str) -> list[str]:
    words = str(pattern).replace("|", " ").replace(",", " ").split()
    if not words or len(words) > MAX_WORDS:
        raise ValueError("no pattern is written. Try `1/4 1/8 1/8t 1/16`" if not words else f"the pattern holds more than {MAX_WORDS:,} words")
    return words


def _wobble(beats, words, step, shape):
    """Turns at the rate each step names; ``.`` rests and ``-`` carries on."""
    rates, before = [], None
    for word in words:
        rate = before if word == "-" else 0.0 if word == "." else rate_of(word)
        if rate is None:
            raise ValueError(f"`{word[:20]}` is not a rate. Write `1/8`, `1/8t` for a triplet, `1/8d` for dotted, `.` for a rest and `-` to carry on")
        rates.append(rate)
        before = rate
    # A rate carried on turns from where it began.
    begun, starts = 0, []
    for index, word in enumerate(words):
        begun = begun if word == "-" and index else index
        starts.append(begun)
    place = np.floor(beats / step + 1e-9).astype(np.int64)
    rate, start = np.array(rates)[place % len(words)], np.array(starts)[place % len(words)]
    into = beats - (place - place % len(words) + start) * step
    return np.where(rate > 0, _turned(shape, into / np.where(rate > 0, rate, 1.0)), 0.0)


def _steps(beats, words, step):
    values = []
    for word in words:
        if word == "-" and values:
            values.append(values[-1])
            continue
        try:
            value = float(word)
        except ValueError:
            value = -1.0
        if not 0 <= value <= 1:
            raise ValueError(f"`{word[:20]}` is not a place from 0 to 1. Write `0.2 0.8 0.5`, with `-` to hold the last")
        values.append(value)
    return np.array(values)[np.floor(beats / step + 1e-9).astype(np.int64) % len(values)]


def _struck(time, score, attack, release):
    """A rise and fall on each note, the stronger the note the higher."""
    level = np.zeros_like(time)
    for note in score.notes:
        start, hold = note.start * score.beat, note.length * score.beat
        first, last = np.searchsorted(time, (start, start + max(attack, hold) + release * 1.5))
        into = time[first:last] - start
        shape = np.clip(into / max(attack, 1e-4), 0, 1)
        shape = shape * np.exp(-4.6 * np.clip(into - max(attack, 0.0), 0, None) / max(release, 1e-3))
        level[first:last] = np.maximum(level[first:last], shape * note.strength)
    return level


def curve(mode: str, pattern: str, step: str, shape: str, low: float, high: float, bpm: float, seconds: float, attack: float,
          release: float, score=None):
    """How a knob moves, as ``(seconds, values)``.

    Args:
        mode: One of :data:`MODES`.
        pattern: Rates for a wobble, places for steps.
        step: How long each word of the pattern lasts, a key of ``STEPS``.
        shape: One of :data:`SHAPES`.
        low: Where the knob stands at rest.
        high: Where it stands at the top.
        bpm: Beats a minute.
        seconds: How long it moves for.
        attack: Seconds each note takes to rise.
        release: Seconds each note takes to fall.
        score: Notes that set it off, or ``None``.

    Raises:
        ValueError: The pattern could not be read, or notes are wanted and none are wired.
    """
    seconds = min(MAX_SECONDS, max(0.01, float(seconds)))
    time = np.arange(int(seconds * A_SECOND) + 1) / A_SECOND
    beats = time * bpm / 60
    if mode == "wobble":
        level = _wobble(beats, _words(pattern), STEPS[step], shape)
    elif mode == "steps":
        level = _steps(beats, _words(pattern), STEPS[step])
    elif mode == "ramp":
        level = time / seconds
    else:
        if score is None:
            raise ValueError("`on every note` needs notes. Wire them in, or choose another mode")
        level = _struck(time, score, attack, release)
    return time, np.clip(low + (high - low) * level, 0.0, 1.0)


def picture(moves, width: int = 960, height: int = 240):
    """Movements drawn over time, as ``(1, height, width, 3)``."""
    import torch
    from PIL import Image, ImageDraw, ImageFont

    from ..synth.notes import INKS

    page = Image.new("RGB", (width, height), (24, 26, 31))
    draw, small = ImageDraw.Draw(page), ImageFont.load_default(13)
    long = max((float(times[-1]) for _, times, _ in moves), default=1.0) or 1.0
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = height - 24 - share * (height - 44)
        draw.line((8, y, width - 8, y), fill=(50, 54, 64))
    for index, (name, times, values) in enumerate(moves):
        ink = INKS[index % len(INKS)]
        across = np.linspace(0, long, width - 16)
        points = np.interp(across, times, values)
        draw.line([(8 + x, height - 24 - value * (height - 44)) for x, value in enumerate(points.tolist())], fill=ink, width=2)
        draw.text((12 + index * 230, height - 18), str(name)[:30], fill=ink, font=small)
    draw.text((width - 10, height - 18), f"{long:.1f} s", fill=(150, 155, 168), font=small, anchor="ra")
    return torch.from_numpy(np.asarray(page, np.float32) / 255)[None]
