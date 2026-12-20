"""Moments picked from a beat map to key a video to, and an envelope that rises and falls on them.

Times are seconds from the start of the analysed audio; frames are video frames at the map's rate.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .beats import HIT_KINDS, Beats

__all__ = ["CURVES", "Keys", "SOURCES", "eased", "envelope", "merged", "parse_pattern", "select", "summary"]

#: Where keys come from: the beat grid, its divisions, each drum hit kind, and the song's sections.
SOURCES = ("downbeats", "beats", "1/2 beats", "1/3 beats", "1/4 beats", "1/6 beats", "1/8 beats",
           "kick", "snare", "hi-hat", "percussion", "notes", "section starts", "drops")

#: Shapes of an envelope's rise and fall.
CURVES = ("linear", "ease in", "ease out", "ease in-out", "exponential")

#: Section level words a filter may name.
LEVEL_WORDS = ("quiet", "steady", "loud")

#: Share of one pattern step a key may sit from it and still count as on it.
STEP_TOLERANCE = 0.3


@dataclass
class Keys:
    """Moments of a song to key a video to.

    Attributes:
        times: Seconds, rising.
        frames: The video frame of each, after any shift.
        strengths: How hard each lands, ``0`` to ``1``.
        labels: What each is, as ``downbeat``, ``kick 1/2`` or ``section B``.
        fps: Video frames per second.
        duration: Seconds of audio the map covers.
        envelope: Per video frame, rising into each key and falling after it: ``0`` to ``1`` from Beat Keys, any
            strength from Beat Curve.
    """

    times: list[float]
    frames: list[int]
    strengths: list[float]
    labels: list[str]
    fps: float
    duration: float
    envelope: list[float] = field(default_factory=list)

    @property
    def frame_count(self) -> int:
        """Video frames the map covers."""
        return int(math.floor(self.duration * self.fps))

    def segments(self, start_frame: int = 0, end_frame: int | None = None) -> list[tuple[int, int]]:
        """Spans between consecutive keys, from ``start_frame`` to ``end_frame``.

        Args:
            start_frame: First frame of the first span.
            end_frame: Frame the last span ends before, or None for the whole map.

        Returns:
            ``(first, stop)`` pairs, half open, covering the range.
        """
        stop = self.frame_count if end_frame is None else int(end_frame)
        cuts = sorted({f for f in self.frames if start_frame < f < stop})
        edges = [int(start_frame)] + cuts + [stop]
        return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


def parse_pattern(text: str) -> str:
    """A per-bar pattern of ``x`` and ``.`` steps from what was typed, spaces and bar lines dropped.

    Args:
        text: As ``x...x...`` or ``x. x. | x. xx``.

    Returns:
        The steps, or an empty string for no pattern.

    Raises:
        ValueError: The text holds anything but ``x``, ``X``, ``.``, ``-``, spaces and ``|``.
    """
    cleaned = re.sub(r"[\s|]", "", text or "").replace("X", "x").replace("-", ".")
    if cleaned and set(cleaned) - {"x", "."}:
        raise ValueError(
            f"pattern holds {''.join(sorted(set(cleaned) - {'x', '.'}))!r}. Write one bar as x for a step "
            f"that keys and . for one that does not, as x...x..."
        )
    return cleaned


def _candidates(beats: Beats, source: str) -> list[tuple[float, float, str]]:
    """``(time, strength, label)`` for every moment the source offers."""
    if source == "downbeats":
        return [(t, 1.0, "downbeat") for t in beats.downbeats]
    if source == "beats":
        numbers = beats.numbers or [0] * len(beats.times)
        return [(t, 1.0 if n == 1 else 0.75, f"beat {n}" if n else "beat") for t, n in zip(beats.times, numbers)]
    match = re.fullmatch(r"1/(\d+) beats", source)
    if match:
        divisor = int(match.group(1))
        ticks, places = beats.ticks(divisor, steps=True)
        out = []
        for t, step in zip(ticks, places):
            out.append((float(t), 1.0 if step == 0 else 0.6, "beat" if step == 0 else f"1/{divisor}"))
        return out
    if source in HIT_KINDS:
        return [(t, s, f"{source} 1/{d}" if d else source) for t, s, d in beats.hits.get(source, [])]
    if source == "section starts":
        return [(s.start, 1.0, f"section {s.label}") for s in beats.sections]
    if source == "drops":
        return [(s.start, 1.0, f"drop {s.label}") for s in beats.sections if s.drop]
    raise ValueError(f"source {source!r} is not one of {', '.join(SOURCES)}")


def _bar_phase(beats: Beats, seconds: float) -> float | None:
    """Where a time sits in its bar, ``0`` at the downbeat up to just under ``1``, or None before the first bar."""
    downs = np.asarray(beats.downbeats, dtype=np.float64)
    if not len(downs):
        return None
    index = int(np.searchsorted(downs, seconds + 1e-6)) - 1
    if index < 0:
        return None
    start = downs[index]
    end = downs[index + 1] if index + 1 < len(downs) else start + beats.bar_seconds
    return float((seconds - start) / max(end - start, 1e-6))


def _in_sections(beats: Beats, seconds: float, wanted: set[str]) -> bool:
    if not wanted:
        return True
    for section in beats.sections:
        if section.start <= seconds < section.end:
            return (section.label.upper() in wanted or section.level in wanted
                    or ("drop" in wanted and section.drop) or ("build" in wanted and section.build))
    return False


def eased(t, curve: str = "linear"):
    """How far along a rise is at ``t``, both from ``0`` to ``1``.

    Args:
        t: Share of the rise passed, a number or an array.
        curve: An entry of :data:`CURVES`.

    Returns:
        The level; a fall is ``1`` less this.

    Raises:
        ValueError: The curve is not one of :data:`CURVES`.
    """
    t = np.clip(np.asarray(t, dtype=np.float64), 0.0, 1.0)
    if curve == "linear":
        return t
    if curve == "ease in":
        return t * t
    if curve == "ease out":
        return 1.0 - (1.0 - t) ** 2
    if curve == "ease in-out":
        return t * t * (3.0 - 2.0 * t)
    if curve == "exponential":
        return (1.0 - np.exp(-6.0 * t)) / (1.0 - math.exp(-6.0))
    raise ValueError(f"curve {curve!r} is not one of {', '.join(CURVES)}")


def envelope(frames: list[int], strengths: list[float], count: int, fps: float, attack: float,
             hold: float, release: float, curve: str = "linear", rounded: bool = True) -> list[float]:
    """Per-frame level rising over ``attack`` seconds into each key, held, then falling over ``release``.

    Args:
        frames: Key frames.
        strengths: Each key's peak.
        count: Frames wanted.
        fps: Video frames per second.
        attack: Seconds of rise before a key.
        hold: Seconds at full after it.
        release: Seconds of fall after the hold.
        curve: Shape of the rise and the fall, an entry of :data:`CURVES`.
        rounded: Round each level to four places.

    Returns:
        ``count`` values, the highest key's level where envelopes overlap.
    """
    out = np.zeros(max(0, count), dtype=np.float64)
    index = np.arange(len(out), dtype=np.float64)
    for frame, strength in zip(frames, strengths):
        a, h, r = attack * fps, hold * fps, release * fps
        rel = index - frame
        level = np.zeros_like(index)
        if a > 0:
            rising = (rel < 0) & (rel >= -a)
            level[rising] = eased(1.0 + rel[rising] / a, curve)
        held = (rel >= 0) & (rel <= h)
        level[held] = 1.0
        if r > 0:
            falling = (rel > h) & (rel <= h + r)
            level[falling] = 1.0 - eased((rel[falling] - h) / r, curve)
        out = np.maximum(out, level * float(strength))
    out = np.clip(out, 0.0, 1.0)
    return out.round(4).tolist() if rounded else out.tolist()


def select(beats: Beats, source: str, every: int = 1, offset: int = 0, pattern: str = "",
           only_in: str = "", start: float = 0.0, end: float = 0.0, min_strength: float = 0.0,
           min_gap: float = 0.0, most: int = 0, shift_frames: int = 0, attack: float = 0.0,
           hold: float = 0.0, release: float = 0.25, curve: str = "linear") -> Keys:
    """Keys from a beat map.

    Args:
        beats: The beat map.
        source: An entry of :data:`SOURCES`.
        every: Keep every this many of the moments left after the filters.
        offset: Moments skipped before the first kept one.
        pattern: One bar of steps as ``x...x...``; only moments on an ``x`` step stay. Empty keeps all.
        only_in: Section letters and level words a moment must fall in, as ``B, D`` or ``loud``.
        start: Seconds before which nothing is kept.
        end: Seconds after which nothing is kept, ``0`` for the end.
        min_strength: Weakest strength kept.
        min_gap: Seconds closer than which only the stronger of two moments stays.
        most: Most moments kept, the strongest, ``0`` for no limit.
        shift_frames: Frames every key moves, negative for earlier.
        attack: Envelope seconds rising into a key.
        hold: Envelope seconds held after it.
        release: Envelope seconds falling after the hold.
        curve: Shape of the envelope's rise and fall, an entry of :data:`CURVES`.

    Returns:
        The keys.
    """
    steps = parse_pattern(pattern)
    wanted = {word.strip().upper() if len(word.strip()) == 1 else word.strip().lower()
              for word in re.split(r"[,\s]+", only_in or "") if word.strip()}
    stop = float(end) if float(end) > 0 else beats.duration
    moments = [(t, s, label) for t, s, label in _candidates(beats, source)
               if float(start) <= t <= stop and s >= float(min_strength) and _in_sections(beats, t, wanted)]
    if steps:
        kept = []
        for t, s, label in moments:
            phase = _bar_phase(beats, t)
            if phase is None:
                continue
            position = phase * len(steps)
            step = int(round(position)) % len(steps)
            if abs(position - round(position)) <= STEP_TOLERANCE and steps[step] == "x":
                kept.append((t, s, label))
        moments = kept
    moments = moments[max(0, int(offset))::max(1, int(every))]
    if float(min_gap) > 0 and moments:
        thinned = []
        for moment in sorted(moments, key=lambda m: -m[1]):
            if all(abs(moment[0] - other[0]) >= float(min_gap) for other in thinned):
                thinned.append(moment)
        moments = sorted(thinned)
    if int(most) > 0 and len(moments) > int(most):
        moments = sorted(sorted(moments, key=lambda m: -m[1])[:int(most)])
    fps = float(beats.fps)
    count = int(math.floor(beats.duration * fps))
    # A key shifted off either end of the song is dropped, and two keys on one frame keep the stronger.
    by_frame = {}
    for t, s, label in moments:
        frame = int(round(t * fps)) + int(shift_frames)
        if 0 <= frame < count and (frame not in by_frame or s > by_frame[frame][1]):
            by_frame[frame] = (t, s, label)
    frames = sorted(by_frame)
    strengths = [round(float(by_frame[f][1]), 3) for f in frames]
    return Keys(
        times=[round(float(by_frame[f][0]), 4) for f in frames],
        frames=frames,
        strengths=strengths,
        labels=[by_frame[f][2] for f in frames],
        fps=fps,
        duration=float(beats.duration),
        envelope=envelope(frames, strengths, count, fps, float(attack), float(hold), float(release), curve),
    )


def summary(beats: Beats, keys: Keys | None = None, most_points: int = 1200, most_hits: int = 3000) -> dict:
    """The beat map as a small dictionary for drawing: beats, bar lines, sections, loudness, drum hits and keys.

    Args:
        beats: The beat map.
        keys: The keys picked from it, or None.
        most_points: Most loudness values kept, each the loudest of the frames it stands for.
        most_hits: Most hits kept per drum.

    Returns:
        ``{fps, duration, tempo, beats_per_bar, beats, numbers, downbeats, sections, energy, energy_rate, hits,
        keys}``, times in seconds, each hit ``[time, strength, divisor]`` and each key ``[frame, label, strength]``.
    """
    energy = np.asarray(beats.energy, dtype=np.float64)
    step = max(1, int(math.ceil(len(energy) / max(1, most_points))))
    if len(energy):
        padded = np.pad(energy, (0, (-len(energy)) % step))
        energy = padded.reshape(-1, step).max(axis=1)
    return {
        "fps": float(beats.fps),
        "duration": float(beats.duration),
        "tempo": float(beats.tempo),
        "beats_per_bar": int(beats.beats_per_bar),
        "beats": [round(float(t), 3) for t in beats.times],
        "numbers": [int(n) for n in beats.numbers],
        "downbeats": [round(float(t), 3) for t in beats.downbeats],
        "sections": [{"start": s.start, "end": s.end, "label": s.label, "level": s.level, "drop": s.drop,
                      "build": s.build} for s in beats.sections],
        "energy": np.round(energy, 3).tolist(),
        "energy_rate": float(beats.fps) / step,
        "hits": {kind: [[float(t), float(s), int(d)] for t, s, d in beats.hits.get(kind, [])[:most_hits]]
                 for kind in ("kick", "snare", "hi-hat")},
        "keys": [] if keys is None else [[int(f), str(label), float(s)]
                                         for f, label, s in zip(keys.frames, keys.labels, keys.strengths)],
    }


def plot(beats: Beats, keys: Keys, width: int = 1280, height: int = 300):
    """The beat map strip with each key marked and the envelope drawn over it.

    Args:
        beats: The beat map the keys came from.
        keys: The keys.
        width: Picture width.
        height: Picture height.

    Returns:
        An IMAGE tensor ``[1, height, width, 3]``.
    """
    import torch
    from PIL import Image, ImageDraw

    from .beats import plot as beat_plot

    picture = Image.fromarray((beat_plot(beats, width, height)[0].numpy() * 255).astype("uint8"))
    draw = ImageDraw.Draw(picture, "RGBA")
    count = max(1, keys.frame_count)
    top, bottom = 34, height - 60

    def x_of(frame: float) -> int:
        return int(frame / count * (width - 1))

    points = [(x_of(f), bottom - int(level * (bottom - top))) for f, level in enumerate(keys.envelope)]
    if len(points) > 1:
        draw.line(points, fill=(120, 236, 160, 220), width=2)
    for frame, strength in zip(keys.frames, keys.strengths):
        x = x_of(frame)
        draw.line([(x, top), (x, bottom)], fill=(120, 236, 160, int(90 + 140 * strength)), width=2)
        draw.polygon([(x - 4, top - 8), (x + 4, top - 8), (x, top)], fill=(120, 236, 160, 255))
    draw.rectangle([width - 250, 4, width - 4, 20], fill=(18, 20, 26, 230))
    draw.text((width - 246, 6), f"{len(keys.frames)} keys", fill=(120, 236, 160))
    return torch.from_numpy(np.asarray(picture.convert("RGB"), dtype=np.float32) / 255.0)[None]


def merged(first: Keys | None, second: Keys) -> Keys:
    """Two sets of keys as one, a moment in both kept once at its stronger strength.

    Args:
        first: Keys arriving from upstream, or None.
        second: This node's keys.

    Returns:
        The union, in time order, its envelope the louder of the two at every frame.
    """
    if first is None:
        return second
    if abs(first.fps - second.fps) > 1e-6:
        raise ValueError(
            f"the keys wired in run at {first.fps:g} fps and this beat map at {second.fps:g} fps. Analyse "
            f"both with the same fps on Audio Beat Map"
        )
    by_frame: dict[int, tuple] = {}
    for keys in (first, second):
        for t, f, s, label in zip(keys.times, keys.frames, keys.strengths, keys.labels):
            if f not in by_frame or s > by_frame[f][2]:
                by_frame[f] = (t, f, s, label)
    rows = sorted(by_frame.values(), key=lambda row: row[1])
    length = max(len(first.envelope), len(second.envelope))
    a = np.pad(np.asarray(first.envelope, dtype=np.float64), (0, length - len(first.envelope)))
    b = np.pad(np.asarray(second.envelope, dtype=np.float64), (0, length - len(second.envelope)))
    return Keys(
        times=[r[0] for r in rows], frames=[r[1] for r in rows], strengths=[r[2] for r in rows],
        labels=[r[3] for r in rows], fps=second.fps, duration=max(first.duration, second.duration),
        envelope=np.maximum(a, b).round(4).tolist(),
    )
