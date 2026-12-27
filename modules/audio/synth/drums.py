"""Drums made from tones and noise, in kits."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .notes import drum_name
from .tools import coloured, falling, generator, moved, noise, placed, ramp, seconds, tone
from .voices import played

__all__ = ["KITS", "Kit", "hit", "kit_played", "roomed"]


@dataclass(frozen=True)
class Kit:
    """What makes one kit's drums its own.

    Attributes:
        low: Hertz the kick settles at.
        fall: Hertz above that it starts from.
        speed: How fast it falls.
        long: Seconds the kick lasts.
        click: Level of the beater.
        push: How hard the drums are driven.
        body: Hertz of the snare's shell.
        rattle: Level of the snare's wires against its shell.
        snap: Seconds the snare lasts.
        shine: Hertz the hats and cymbals begin at.
        ring: How long the cymbals last against the usual.
        dull: Hertz the whole kit is dulled above.
        room: Level of the room round it.
        size: Seconds the room rings.
    """

    low: float = 48.0
    fall: float = 190.0
    speed: float = 34.0
    long: float = 0.42
    click: float = 0.35
    push: float = 0.35
    body: float = 185.0
    rattle: float = 0.62
    snap: float = 0.24
    shine: float = 7000.0
    ring: float = 1.0
    dull: float = 20000.0
    room: float = 0.0
    size: float = 0.3


KITS = {
    "studio": Kit(low=54, fall=120, speed=42, long=0.36, click=0.5, push=0.2, body=196, rattle=0.66, snap=0.26, shine=6200, ring=1.15,
                  room=0.10, size=0.45),
    "house": Kit(low=49, fall=210, speed=36, long=0.44, click=0.45, push=0.45, body=190, rattle=0.68, snap=0.20, shine=7600, ring=0.9),
    "boom": Kit(low=42, fall=120, speed=24, long=1.5, click=0.25, push=0.55, body=178, rattle=0.72, snap=0.20, shine=8200, ring=0.75),
    "dusty": Kit(low=50, fall=90, speed=30, long=0.30, click=0.28, push=0.6, body=176, rattle=0.55, snap=0.22, shine=5200, ring=0.7,
                 dull=7200, room=0.07, size=0.22),
    "cinematic": Kit(low=36, fall=70, speed=15, long=1.9, click=0.3, push=0.35, body=120, rattle=0.5, snap=0.6, shine=5000, ring=1.7,
                     dull=13000, room=0.42, size=2.6),
    "chip": Kit(low=60, fall=420, speed=48, long=0.16, click=0.0, push=0.9, body=240, rattle=0.9, snap=0.12, shine=6000, ring=0.35),
}

#: Hertz of the six square waves a hat or a cymbal is made of, no two in tune.
METAL = (431.1, 639.2, 776.2, 1097.7, 1134.0, 1680.0)

#: Where each drum stands between the speakers.
SIDES = {"kick": 0, "snare": 0.05, "rim": -0.2, "clap": 0.12, "hat": 0.35, "open hat": 0.35, "low tom": 0.5, "mid tom": 0.1,
         "high tom": -0.35, "crash": -0.5, "ride": 0.5, "cowbell": 0.25, "shaker": -0.4}

#: Seconds each drum lasts where the kit does not say.
LONGS = {"rim": 0.06, "clap": 0.30, "low tom": 0.62, "mid tom": 0.5, "high tom": 0.4, "cowbell": 0.28, "shaker": 0.10}

#: Seconds a hat or a cymbal rings, against the kit's own ring.
RINGS = {"hat": 0.055, "open hat": 0.42, "crash": 2.4, "ride": 1.6}

#: Hertz each tom settles at.
TOMS = {"low tom": 82.0, "mid tom": 118.0, "high tom": 165.0}


def _metal(time, rate, tune, made):
    """Six square waves that never agree, as one sound."""
    turns = torch.rand(6, 1, generator=made, dtype=torch.float64)
    hertz = torch.tensor(METAL, dtype=torch.float64)[:, None] * tune
    return tone("square", hertz.expand(-1, len(time)), rate, turns).sum(0) / 6


def _dropping(time, low, above, speed):
    """A sine falling from ``low + above`` hertz to ``low``."""
    return torch.sin(2 * math.pi * (low * time + above * (1 - torch.exp(-speed * time)) / speed))


def _high(sound, rate, hertz, steep=4):
    """A sound without what lies below a pitch."""
    return coloured(sound, rate, lambda each: (each / hertz) ** steep / (1 + (each / hertz) ** steep))


def _kick(time, long, kit, hard, rate, tune, made):
    sound = _dropping(time, kit.low * tune, kit.fall * tune * (0.6 + 0.4 * hard), kit.speed) * falling(time, long)
    beater = _high(noise(len(time), made)[0], rate, 1600.0, 2) * falling(time, 0.012)
    sound = sound + beater * kit.click * (0.4 + 0.6 * hard)
    return torch.tanh(sound * (1 + 3 * kit.push)) / math.tanh(1 + 3 * kit.push) * 0.92


def _snare(time, long, kit, hard, rate, tune, made):
    hertz = kit.body * tune
    shell = _dropping(time, hertz, hertz * 0.55, 60.0) + 0.55 * _dropping(time, hertz * 1.78, hertz * 0.5, 70.0)
    wires = _high(noise(len(time), made)[0], rate, 1500.0, 3)
    sound = shell * falling(time, long * 0.55) * (1 - kit.rattle) * 0.9
    sound = sound + wires * falling(time, long * (0.7 + 0.3 * hard)) * kit.rattle * 0.55
    return torch.tanh(sound * (1 + 2 * kit.push)) * 0.62


def _clap(time, long, rate, made):
    hands = 0.9 * falling((time - 0.034).clamp_min(0), long) * (time >= 0.034)
    for at in (0.0, 0.011, 0.023):
        hands = hands + falling((time - at).clamp_min(0), 0.022) * (time >= at)
    return coloured(noise(len(time), made)[0], rate,
                    lambda each: 1 / (1 + ((each - 1250) / 720) ** 2) + 0.28 * (each / (each + 3000))) * hands * 0.75


def _hat(name, time, long, kit, rate, tune, made):
    if name == "shaker":
        sound = _high(noise(len(time), made)[0] * 0.6, rate, kit.shine * 0.75, 5)
        return sound * ramp(time, 0, long * 0.4) * falling((time - long * 0.4).clamp_min(0), long * 0.7) * 0.5
    sound = _high(_metal(time, rate, tune, made) * 1.3 + noise(len(time), made)[0] * 0.34, rate, kit.shine, 5)
    return sound * falling(time, long) * 0.62


def _cymbal(name, time, long, kit, rate, tune, made):
    ride = name == "ride"
    sound = _metal(time, rate, tune * (1.32 if ride else 1.0), made) * (0.8 if ride else 0.55)
    sound = sound + noise(len(time), made)[0] * (0.10 if ride else 0.42)
    shine = kit.shine * 0.45

    def washed(each, gone):
        return (each / shine) ** 3 / (1 + (each / shine) ** 3) * torch.exp(-gone * (each / 9000) ** 0.9)

    sound = moved(sound, rate, washed, (time / long * 5).float()) * falling(time, long) * 0.85
    if ride:
        sound = sound + 0.10 * torch.sin(2 * math.pi * 2310 * tune * time) * falling(time, long * 0.5)
    return sound * ramp(time, 0, 0.002)


def _tom(name, time, long, kit, rate, tune, made):
    hertz = TOMS[name] * tune
    sound = _dropping(time, hertz, hertz * 0.7, 26.0) * falling(time, long)
    sound = sound + _high(noise(len(time), made)[0], rate, 900.0, 2) * falling(time, 0.03) * 0.18
    return torch.tanh(sound * (1 + kit.push)) * 0.8


def _cowbell(time, long, rate, tune):
    pair = torch.tensor([[562.0], [845.0]], dtype=torch.float64) * tune
    sound = tone("square", pair.expand(-1, len(time)), rate).sum(0) * 0.5
    sound = coloured(sound, rate, lambda each: 1 / (1 + ((each - 900 * tune) / 700) ** 2))
    return sound * (0.6 * falling(time, long) + 0.4 * falling(time, 0.05))


def _rim(time, long, rate, tune, made):
    sound = torch.sin(2 * math.pi * 1720 * tune * time) + 0.6 * torch.sin(2 * math.pi * 455 * tune * time)
    return sound * falling(time, long) * 0.6 + _high(noise(len(time), made)[0], rate, 2500.0, 2) * falling(time, 0.008) * 0.3


def hit(pitch: float, strength: float, kit: Kit, rate: int, tune: float, stretch: float, width: float, made):
    """One stroke of a drum, as ``(2, samples)``.

    Args:
        pitch: The drum's General MIDI number.
        strength: How hard it is struck, 0 to 1.
        kit: The kit.
        rate: Samples a second.
        tune: What its pitch is multiplied by.
        stretch: What its length is multiplied by.
        width: How far the drums stand apart, 0 to 1.
        made: Random numbers of its own.
    """
    name = drum_name(pitch)
    tune = tune * (1 + float(torch.randn(1, generator=made)) * 0.006)
    long = {"kick": kit.long, "snare": kit.snap}.get(name) or LONGS.get(name) or RINGS[name] * kit.ring
    long = long * stretch
    time = seconds(max(64, int((long * 1.25 + 0.02) * rate)), rate)
    if name == "kick":
        sound = _kick(time, long, kit, strength, rate, tune, made)
    elif name == "snare":
        sound = _snare(time, long, kit, strength, rate, tune, made)
    elif name == "clap":
        sound = _clap(time, long, rate, made)
    elif name in ("hat", "open hat", "shaker"):
        sound = _hat(name, time, long, kit, rate, tune, made)
    elif name in ("crash", "ride"):
        sound = _cymbal(name, time, long, kit, rate, tune, made)
    elif name in TOMS:
        sound = _tom(name, time, long, kit, rate, tune, made)
    elif name == "cowbell":
        sound = _cowbell(time, long, rate, tune)
    else:
        sound = _rim(time, long, rate, tune, made)
    sound = (sound * (1 - ramp(time, long * 1.2, long * 1.25 + 0.02))).float()
    darker = min(kit.dull, 3500 + 18000 * strength)
    if darker < 19000 and name != "kick":
        sound = coloured(sound, rate, lambda each: 1 / (1 + (each / darker) ** 4) ** 0.5)
    return placed(sound * strength ** 1.25, SIDES[name] * width)


def roomed(sound, rate: int, level: float, size: float, made):
    """A sound with the room it stands in.

    Args:
        sound: ``(2, samples)``.
        rate: Samples a second.
        level: The room's level.
        size: Seconds it rings.
        made: Random numbers for its walls.
    """
    time = seconds(max(64, int(size * 1.1 * rate)), rate)
    walls = noise(len(time), made, 2) * (falling(time, size) * ramp(time, 0.004, 0.012)).float()
    walls = coloured(walls, rate, lambda each: (each / (each + 90)) / (1 + (each / 4200) ** 2))
    walls = walls / walls.square().sum(-1, keepdim=True).sqrt()
    long = sound.shape[-1] + walls.shape[-1]
    return sound + torch.fft.irfft(torch.fft.rfft(sound, long) * torch.fft.rfft(walls, long), long)[..., :sound.shape[-1]] * level


def kit_played(score, kit: Kit, rate: int, tune: float, stretch: float, room: float, width: float, ending: str, seed: int, step=None):
    """A drum pattern played on a kit, as ``(2, samples)``.

    Args:
        score: The drums.
        kit: The kit.
        rate: Samples a second.
        tune: What every pitch is multiplied by.
        stretch: What every length is multiplied by.
        room: Room added round the kit's own, 0 to 1.
        width: How far the drums stand apart, 0 to 1.
        ending: One of :data:`.voices.ENDINGS`.
        seed: Where each stroke's random numbers start from.
        step: Called after each stroke.
    """
    # A closed hat chokes the open one before it.
    shut = sorted(note.start for note in score.notes if drum_name(note.pitch) in ("hat", "open hat"))

    def stroke(note, hold, made, before):
        sound = hit(note.pitch, note.strength, kit, rate, tune, stretch, width, made)
        if drum_name(note.pitch) == "open hat":
            after = next((start for start in shut if start > note.start + 1e-6), None)
            if after is not None:
                until = (after - note.start) * score.beat
                sound = sound * (1 - ramp(seconds(sound.shape[-1], rate), until, until + 0.015)).float()
        return sound

    walls, size = kit.room + room * 0.5, max(kit.size, 0.35 + 1.4 * room)
    if walls <= 0:
        return played(score, stroke, rate, ending, seed, step)

    def heard(note, hold, made, before):
        dry = stroke(note, hold, made, before)
        return torch.nn.functional.pad(dry, (0, int(size * rate)))

    # The room is laid over the whole kit at once, after each stroke has been given the time to ring in it.
    return roomed(played(score, heard, rate, ending, seed, step), rate, walls, size, generator(seed, 999_983))
