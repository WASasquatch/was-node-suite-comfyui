"""Blocks that read music as fields.

Every reading takes a delay in seconds that may vary from place to place.
"""

from __future__ import annotations

import math

import torch

from .core import VALUE, Field, sample

__all__ = ["HEARD", "beat", "levels", "moments", "scaled", "spectrum"]

#: What a beat map's hits are read as.
HEARD = ("beats", "downbeats", "kick", "snare", "hi-hat", "percussion", "notes")

#: Seconds answered before the first hit.
LONG_AGO = 1000.0

#: Readings of a curve kept in one row of a shader's table.
ROW = 4096


def scaled(reading: Field, amount: Field, rest: Field) -> Field:
    """A 0 to 1 reading moved to rise by ``amount`` from ``rest``."""
    return Field(VALUE, lambda place: rest.at(place, VALUE) + reading.at(place, VALUE) * amount.at(place, VALUE),
                 (reading, amount, rest), plain=True,
                 op=("scaled", {"parts": (reading, amount, rest)}))


def moments(source, listen: str) -> tuple[list[float], list[float]]:
    """When something happens in a song, and how hard.

    Args:
        source: A ``modules.media.beats.Beats``, or a ``modules.media.beat_keys.Keys``.
        listen: One of :data:`HEARD`, read from a beat map only.

    Returns:
        ``(seconds, strengths)``, rising in time.
    """
    if hasattr(source, "strengths"):
        found = list(zip(source.times, source.strengths))
    elif listen == "beats":
        found = [(time, 1.0) for time in source.times]
    elif listen == "downbeats":
        found = [(time, 1.0) for time in source.downbeats]
    else:
        found = [(hit[0], hit[1]) for hit in source.hits.get(listen, [])]
    found.sort()
    return [float(time) for time, _ in found], [float(strength) for _, strength in found]


def _heard(delay: Field, start: float):
    """Seconds into the song at each position of a request."""
    return lambda place: place.run.seconds + float(start) - delay.at(place, VALUE)


def beat(source, listen: str, fall: float, delay: Field, start: float = 0.0, sensitivity: float = 0.0) -> dict:
    """The hits of a song as fields.

    Args:
        source: As in :func:`moments`.
        listen: As in :func:`moments`.
        fall: Seconds a pulse takes to die away.
        delay: Seconds each position hears the song late.
        start: Where in the song the clip begins, in seconds.
        sensitivity: Hits softer than this are not heard, 0 to 1.

    Returns:
        ``pulse``, ``since``, ``phase``, ``count`` and ``strength`` fields.
    """
    times, strengths = moments(source, listen)
    kept = [(time, strength) for time, strength in zip(times, strengths) if strength >= sensitivity]
    seconds = _heard(delay, start)
    held: dict = {}

    def found(place):
        key = (tables, "hit")
        if key not in place.memo:
            now = seconds(place)
            if tables not in held or held[tables][0].device != now.device:
                held[tables] = (now.new_tensor([-LONG_AGO] + [time for time, _ in kept] + [LONG_AGO * 100]),
                                now.new_tensor([0.0] + [strength for _, strength in kept] + [0.0]))
            at, hard = held[tables]
            index = (torch.searchsorted(at, now.contiguous(), right=True) - 1).clamp(0, len(at) - 2)
            place.memo[key] = (now, index, at, hard)
        return place.memo[key]

    def since(place):
        now, index, at, _ = found(place)
        return (now - at[index]).clamp(0, LONG_AGO)

    def pulse(place):
        now, index, at, hard = found(place)
        return hard[index] * torch.exp(-3.0 * since(place) / max(1e-3, float(fall)))

    def phase(place):
        now, index, at, _ = found(place)
        inside = (index > 0) & (index < len(at) - 2)
        return torch.where(inside, (now - at[index]) / (at[index + 1] - at[index]).clamp_min(1e-4),
                           torch.zeros_like(now)).clamp(0, 1)

    tables = object()
    parents = (delay,)
    given = {"times": [-LONG_AGO] + [time for time, _ in kept] + [LONG_AGO * 100],
             "strengths": [0.0] + [strength for _, strength in kept] + [0.0], "fall": fall, "delay": delay,
             "start": start, "tables": tables}
    return {
        "pulse": Field(VALUE, pulse, parents, timed=True, plain=True,
                       op=("beat", {**given, "which": "pulse"})),
        "since": Field(VALUE, since, parents, timed=True, plain=True,
                       op=("beat", {**given, "which": "since"})),
        "phase": Field(VALUE, phase, parents, timed=True, plain=True,
                       op=("beat", {**given, "which": "phase"})),
        "count": Field(VALUE, lambda place: found(place)[1].to(place.xy.dtype), parents, timed=True, plain=True,
                       op=("beat", {**given, "which": "count"})),
        "strength": Field(VALUE, lambda place: found(place)[3][found(place)[1]], parents, timed=True, plain=True,
                          op=("beat", {**given, "which": "strength"})),
    }


def _track(values, rate: float, delay: Field, start: float) -> Field:
    """A curve sampled ``rate`` times a second, read ``delay`` seconds late from ``start``."""
    count, seconds = max(1, len(values)), _heard(delay, start)

    def body(place):
        spot = (seconds(place) * rate).clamp(0, count - 1)
        table = place.run.whole(field, lambda: torch.tensor(values or [0.0], dtype=torch.float32,
                                                            device=place.run.device))
        low = spot.floor().long()
        high = (low + 1).clamp(max=count - 1)
        value = table[low] + (table[high] - table[low]) * (spot - low)
        return torch.where(seconds(place) < 0, torch.zeros_like(value), value)

    def folded(run):
        rows = math.ceil(count / ROW)
        table = torch.zeros(rows * ROW, dtype=torch.float32, device=run.device)
        table[:count] = torch.tensor(values or [0.0], dtype=torch.float32, device=run.device)
        return table.reshape(rows, ROW, 1)

    field = Field(VALUE, body, (delay,), timed=True, plain=True,
                  op=("track", {"table": folded, "delay": delay, "start": start, "count": count, "rate": rate}))
    return field


def _eased(values, rate: float, seconds: float) -> list[float]:
    """A curve that rises at once and falls no faster than ``seconds`` allows."""
    keep = math.exp(-1.0 / max(1e-3, rate * float(seconds))) if seconds > 0 else 0.0
    level, out = 0.0, []
    for value in values:
        level = max(float(value), level * keep)
        out.append(level)
    return out


def levels(source, delay: Field, start: float = 0.0, smooth: float = 0.15) -> dict:
    """How loud a song is, and where it stands, as fields.

    Args:
        source: A ``modules.media.beats.Beats``.
        delay: Seconds each position hears the song late.
        start: Where in the song the clip begins, in seconds.
        smooth: Seconds a level takes to fall.

    Returns:
        ``loudness``, ``low``, ``mid``, ``high``, ``bar`` (0 to 1 through each bar) and ``section``
        (0 to 1, alike for parts that sound alike) fields.
    """
    seconds, rate = _heard(delay, start), float(source.fps)

    def curve(values):
        return _track(_eased(values, rate, smooth), rate, delay, start)

    found = {name: curve(source.curves.get(name) or []) for name in ("low", "mid", "high")}
    found["loudness"] = curve(source.energy)
    found["bar"] = beat(source, "downbeats", 1.0, delay, start)["phase"]
    names = sorted({section.label for section in source.sections})
    spots = [section.start for section in source.sections]
    marks = [names.index(section.label) / max(1, len(names) - 1) for section in source.sections]

    def section(place):
        now = seconds(place)
        if not spots:
            return torch.zeros_like(now)
        index = (torch.searchsorted(now.new_tensor(spots), now.contiguous(), right=True) - 1).clamp_min(0)
        return now.new_tensor(marks)[index]

    found["section"] = Field(VALUE, section, (delay,), timed=True, plain=True, op=None if not spots else ("beat", {
        "times": [-LONG_AGO] + spots + [LONG_AGO * 100], "strengths": [marks[0]] + marks + [0.0], "fall": 1.0,
        "delay": delay, "start": start, "tables": object(), "which": "strength"}))
    return found


def spectrum(samples, rate: int, across: Field, delay: Field, start: float = 0.0, bands: int = 64,
             low: float = 40.0, high: float = 12000.0, smooth: float = 0.2) -> Field:
    """How loud each pitch of a song is, spread along a field.

    Args:
        samples: Mono samples.
        rate: Samples a second.
        across: Which pitch each position reads, 0 the lowest and 1 the highest.
        delay: Seconds each position hears the song late.
        start: Where in the song the clip begins, in seconds.
        bands: Pitches told apart.
        low: The lowest pitch, in hertz.
        high: The highest pitch, in hertz.
        smooth: Seconds a pitch takes to fall.
    """
    frames, size = 60, 4096
    count = max(2, int(bands))
    seconds = _heard(delay, start)

    def make(run):
        sound = torch.as_tensor(samples, dtype=torch.float32, device=run.device).reshape(-1)
        hop = max(1, round(rate / frames))
        sound = torch.nn.functional.pad(sound, (size // 2, size // 2 + hop))
        power = torch.stft(sound, size, hop, window=torch.hann_window(size, device=run.device), center=False,
                           return_complex=True).abs() ** 2
        tones = torch.arange(power.shape[0], device=run.device) * (rate / size)
        edges = torch.logspace(math.log10(max(1.0, low)), math.log10(min(high, rate / 2)), count + 2,
                               device=run.device)
        # Bands narrower than one tone read between their neighbours.
        rise = (tones[None] - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
        drop = (edges[2:, None] - tones[None]) / (edges[2:] - edges[1:-1])[:, None]
        weight = torch.minimum(rise, drop).clamp_min(0)
        nearest = torch.zeros_like(weight).scatter_(1, (edges[1:-1] / (rate / size)).round().long()[:, None], 1.0)
        weight = torch.where(weight.sum(1, keepdim=True) > 0.5, weight, nearest)
        loud = 10 * torch.log10((weight / weight.sum(1, keepdim=True)) @ power + 1e-10)
        # Higher pitches carry less power, so each is lifted 3 dB an octave.
        loud = loud + 3 * torch.log2(edges[1:-1] / edges[1])[:, None]
        top = torch.quantile(loud.max(0).values, 0.98)
        level = ((loud - top + 42) / 42).clamp(0, 1)
        keep = math.exp(-1.0 / max(1e-3, frames * smooth)) if smooth > 0 else 0.0
        if keep:
            held = level[:, 0]
            for index in range(1, level.shape[1]):
                held = torch.maximum(level[:, index], held * keep)
                level[:, index] = held
        return level[..., None]

    def body(place):
        table = place.run.whole(field, lambda: make(place.run))
        now = seconds(place)
        pitch = across.at(place, VALUE).clamp(0, 1)
        column = (now * frames * hop_rate + 0.5) / table.shape[1]
        spot = torch.cat((column, (pitch * (count - 1) + 0.5) / count), -1)
        return sample(table, spot, 1.0) * (now >= 0)

    # Frames fall on whole samples, so the true rate is a shade off the one asked for.
    hop_rate = rate / frames / max(1, round(rate / frames))
    field = Field(VALUE, body, (across, delay), timed=True, plain=True,
                  op=("spectrum", {"table": lambda run: run.whole(field, lambda: make(run)), "across": across,
                                   "delay": delay, "start": start, "count": count, "rate": frames * hop_rate}))
    return field
