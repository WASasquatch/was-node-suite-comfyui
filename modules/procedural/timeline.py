"""A timeline of looks and curves, written as text.

One line holds one clip, one name or one curve: ``look 1 = Neon``, ``look 1: 0-1.17 in 0.1 blend add``,
``knob 1: 0=0.2, 1.5=1 smooth``. Times are seconds.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import torch

from .core import COLOR, VALUE, Field, constant
from .fields import BLENDS, mix
from .formula import formula

__all__ = ["KNOBS", "LOOKS", "Clip", "Timeline", "crossfade", "cuts", "direct", "knob_field", "parse"]

#: Looks and curves one timeline holds.
LOOKS, KNOBS = 8, 4

#: Ways a curve travels to its next point.
EASES = ("straight", "smooth", "hold")

_NAME = re.compile(r"^(look|knob)\s+(\d+)\s*=\s*(.*)$", re.I)
_ENTRY = re.compile(r"^(look|knob)\s+(\d+)\s*:\s*(.*)$", re.I)
_SPAN = re.compile(r"^(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)(?:\s+(.*))?$")
_KEY = re.compile(r"^(\d+(?:\.\d+)?)\s*=\s*(-?\d+(?:\.\d+)?)(?:\s+(\w+))?$")


@dataclass
class Clip:
    """One look playing for one stretch.

    Attributes:
        look: Its lane, from 1.
        start: Seconds it begins at.
        end: Seconds it ends at.
        come: Seconds it takes to come in.
        go: Seconds it takes to go.
        amount: How strongly it shows, 0 to 1.
        blend: How it meets what is under it.
    """

    look: int
    start: float
    end: float
    come: float = 0.0
    go: float = 0.0
    amount: float = 1.0
    blend: str = "normal"

    def level(self, seconds: float, frame: float) -> float:
        """How much of the clip shows at a moment, for a frame lasting ``frame`` seconds."""
        if not self.start - frame / 2 <= seconds < self.end - frame / 2:
            return 0.0
        into, left = seconds - self.start + frame, self.end - seconds
        rise = min(1.0, into / self.come) if self.come > 0 else 1.0
        return max(0.0, min(rise, left / self.go if self.go > 0 else 1.0)) * self.amount


@dataclass
class Timeline:
    """What a timeline's text holds."""

    clips: list[Clip] = field(default_factory=list)
    curves: dict[int, list[tuple[float, float, str]]] = field(default_factory=dict)
    names: dict[tuple[str, int], str] = field(default_factory=dict)

    def shots(self, look: int) -> list[tuple[float, float]]:
        """``(start, end)`` of every clip on one lane, in the order they play."""
        return sorted((clip.start, clip.end) for clip in self.clips if clip.look == look)


def _clip(number: int, text: str) -> Clip | None:
    found = _SPAN.match(text.strip())
    if not found:
        return None
    clip = Clip(number, *sorted((float(found[1]), float(found[2]))))
    words = (found[3] or "").split()
    for name, value in zip(words[::2], words[1::2]):
        if name == "blend" and value in BLENDS:
            clip.blend = value
        elif name in ("in", "out", "amount"):
            setattr(clip, {"in": "come", "out": "go", "amount": "amount"}[name], max(0.0, float(value)))
        else:
            return None
    return clip if len(words) % 2 == 0 else None


def parse(text: str) -> Timeline:
    """Read a timeline.

    Args:
        text: Its lines. A blank line, or one starting with ``#``, is passed over.

    Returns:
        The timeline, its clips in the order written.

    Raises:
        ValueError: A line cannot be read.
    """
    made = Timeline()
    for at, line in enumerate(str(text).splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            named, entry = _NAME.match(line), _ENTRY.match(line)
            kind, number = (named or entry)[1].lower(), int((named or entry)[2])
            if not 1 <= number <= (LOOKS if kind == "look" else KNOBS):
                raise ValueError
            if entry and kind == "look":
                clip = _clip(number, entry[3])
                if clip is None:
                    raise ValueError
                made.clips.append(clip)
            elif entry:
                keys = []
                for part in entry[3].split(","):
                    key = _KEY.match(part.strip())
                    if part.strip():
                        keys.append((float(key[1]), float(key[2]), key[3] if key[3] in EASES else "straight"))
                made.curves[number] = sorted(keys)
            else:
                made.names[(kind, number)] = named[3].strip()
        except (TypeError, ValueError):
            raise ValueError(f"line {at} of the timeline, `{line[:60]}`, cannot be read. Write a clip as "
                             f"`look 1: 0-2.5 in 0.2 out 0.2 amount 1 blend normal`, a curve as "
                             f"`knob 1: 0=0, 2.5=1 smooth`, or a name as `look 1 = Neon`") from None
    return made


def curve_at(keys: list[tuple[float, float, str]], seconds: float) -> float:
    """A curve's value at a moment, held flat before its first point and after its last."""
    if not keys:
        return 0.0
    if seconds <= keys[0][0]:
        return keys[0][1]
    for (start, low, ease), (end, high, _) in zip(keys, keys[1:]):
        if seconds < end:
            share = (seconds - start) / max(1e-9, end - start)
            share = 0.0 if ease == "hold" else share * share * (3 - 2 * share) if ease == "smooth" else share
            return low + (high - low) * share
    return keys[-1][1]


def _now(read) -> Field:
    return Field(VALUE, lambda place: place.xy.new_full((*place.xy.shape[:-1], 1), read(place.run)), timed=True, plain=True)


def knob_field(timeline: Timeline, number: int) -> Field:
    """One curve as a field."""
    keys = timeline.curves.get(number, [])
    made = _now(lambda run: curve_at(keys, run.seconds))
    made.op = ("keys", {"keys": tuple(keys)})
    return made


def _through(level: Field, wipe: Field | None, soft: float) -> Field:
    """How much shows at each place while a level rises: everywhere alike, or where a field is brightest first."""
    if wipe is None:
        return level
    soft = max(1e-3, float(soft))

    def body(place):
        share = level.at(place, VALUE)
        edge = ((wipe.at(place, VALUE).clamp(0, 1) - 1 + share * (1 + soft)) / soft).clamp(0, 1)
        return edge * edge * (3 - 2 * edge)

    return Field(VALUE, body, (level, wipe), plain=True, op=("wiped", {"level": level, "wipe": wipe, "soft": soft}))


def direct(timeline: Timeline, looks: dict[int, Field], under: Field | None = None, wipe: Field | None = None,
           soft: float = 0.2) -> Field:
    """Every look laid over the one before it while its clips play.

    Args:
        timeline: The clips.
        looks: Each lane's look, by number.
        under: What lies beneath them all, or ``None`` for nothing.
        wipe: Where a clip fading in shows first, or ``None`` to fade evenly.
        soft: Softness of that edge.

    Returns:
        A colour field. A look is worked out only while it shows.
    """
    made = under if under is not None else constant((0.0, 0.0, 0.0, 0.0), COLOR)
    for number in sorted(looks):
        for blend in BLENDS:
            clips = [clip for clip in timeline.clips if clip.look == number and clip.blend == blend]
            if clips:
                level = _now(lambda run, clips=clips: max(clip.level(run.seconds, 1 / run.fps) for clip in clips))
                made = mix(made, looks[number], _through(level, wipe, soft), blend)
    return made


def crossfade(a: Field, b: Field, amount: Field, mask: Field | None = None, way: str = "dissolve",
              soft: float = 0.2) -> Field:
    """One look turned into another.

    Args:
        a: Shown at 0.
        b: Shown at 1.
        amount: Where between them it stands.
        mask: Where ``b`` may show in a dissolve or a cut, and the order it arrives in for a wipe: left to right where ``None``.
        way: ``dissolve``, ``wipe`` or ``cut``.
        soft: Softness of a wipe's edge.
    """
    if way == "cut":
        share = Field(VALUE, lambda place: (amount.at(place, VALUE) >= 0.5).to(place.xy.dtype), (amount,), plain=True, op=("written", {"parts": (amount,), "kind": VALUE, "text": "float({0} >= 0.5)"}))
    else:
        share = amount
    level = share
    if way == "wipe":
        share, mask = _through(share, formula("1 - x / wide", {}) if mask is None else mask, soft), None
    kind = max((a.kind, b.kind), key=("value", "vector", "color").index)

    def body(place):
        part = share.at(place, VALUE).clamp(0, 1)
        if mask is not None:
            part = part * mask.at(place, VALUE).clamp(0, 1)
        if not bool((part > 0).any()):
            return a.at(place, kind)
        if bool((part >= 1).all()):
            return b.at(place, kind)
        first = a.at(place, kind)
        return first + (b.at(place, kind) - first) * part

    return Field(kind, body, (a, b, share, mask), op=("crossed", {"a": a, "b": b, "share": share, "level": level, "mask": mask}))


def cuts(frames, fps: float) -> list[float]:
    """Seconds a clip cuts to another shot at.

    Args:
        frames: ``(n, height, width, channels)``, as codes 0 to 1 or 8-bit.
        fps: Frames a second.
    """
    import torch.nn.functional as F

    small = []
    for start in range(0, len(frames), 32):
        part = frames[start:start + 32, ..., :3].float() / (1.0 if frames.is_floating_point() else 255.0)
        small.append(F.interpolate(part.permute(0, 3, 1, 2), size=(54, 96), mode="area"))
    planes = torch.cat(small)
    if len(planes) < 3:
        return []
    bins = (planes * 15.999).long().clamp(0, 15) + torch.arange(3)[None, :, None, None] * 16
    counts = torch.zeros(len(planes), 48).scatter_add_(1, bins.flatten(1), torch.ones(1).expand_as(bins.flatten(1)))
    apart = (counts[1:] - counts[:-1]).abs().sum(1) / counts[0].sum()
    moved = (planes[1:] - planes[:-1]).abs().mean((1, 2, 3))
    return [round((index + 1) / fps, 4) for index in range(len(apart))
            if apart[index] > 0.45 and moved[index] > 0.11
            and apart[index] >= apart[max(0, index - 3):index + 4].max()]
