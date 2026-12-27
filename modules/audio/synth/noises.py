"""Weather, machines and film effects made from noise."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .tools import coloured, falling, generator, moved, noise, ramp, seconds

__all__ = ["NOISES", "ONCE", "STEADY", "made", "once"]

#: Noises that go on for as long as they are asked to, and those that happen once.
STEADY = ("white noise", "pink noise", "brown noise", "wind", "rain", "sea", "fire", "stream", "vinyl crackle", "room tone", "engine")
ONCE = ("riser", "downer", "whoosh", "impact", "thunder", "sub drop", "bubbles")
NOISES = STEADY + ONCE

#: Most drops one noise is made of.
MOST_DROPS = 60_000


def _slow(count: int, rate: int, hertz: float, given, channels: int = 1):
    """A curve ``(channels, count)`` that wanders between about -1 and 1, ``hertz`` times a second."""
    points = max(4, int(count / rate * hertz * 2) + 4)
    drawn = torch.randn(channels, 1, points, generator=given)
    drawn = F.conv1d(F.pad(drawn, (1, 1), mode="replicate"), torch.tensor([[[0.25, 0.5, 0.25]]])) * 1.3
    return F.interpolate(drawn, size=count, mode="linear", align_corners=True)[:, 0].clamp(-2, 2)


def _tilted(count: int, rate: int, given, tilt: float, channels: int = 2):
    """Noise whose power falls by ``tilt`` times 3 decibels an octave."""
    return coloured(noise(count, given, channels), rate, lambda each: (each.clamp_min(20.0) / 1000) ** (-tilt / 2) * (each / (each + 12)))


def _drops(count: int, rate: int, a_second: float, given, low: float, high: float, long: float):
    """Short ringing sounds scattered in time, as ``(2, count)``."""
    out = torch.zeros(2, count)
    number = min(MOST_DROPS, int(torch.poisson(torch.tensor(float(a_second) * count / rate), generator=given)))
    if not number:
        return out
    # Drops alike in pitch share one shape, so thousands cost no more than a few.
    kinds = 24
    time = seconds(int(long * 3 * rate) + 32, rate)
    starts = (torch.rand(number, generator=given) * count).long().clamp_max(count - 1)
    which = torch.randint(0, kinds, (number,), generator=given)
    loud, sides = torch.rand(number, generator=given) ** 3, torch.rand(number, generator=given)
    for kind in range(kinds):
        hertz = low * (high / low) ** float(torch.rand(1, generator=given))
        each = long * (0.4 + 1.2 * float(torch.rand(1, generator=given)))
        shape = (torch.sin(2 * math.pi * hertz * time * (1 + time * 6)) * falling(time, each)).float()
        here = which == kind
        spots = torch.stack([torch.zeros(count).index_add_(0, starts[here], loud[here] * share[here].sqrt()) for share in (1 - sides, sides)])
        size = count + len(shape)
        out += torch.fft.irfft(torch.fft.rfft(spots, size) * torch.fft.rfft(shape, size), size)[:, :count]
    return out


def _band(each, middle, wide: float):
    """How much of each pitch a band ``wide`` octaves either side of ``middle`` lets through."""
    return 1 / (1 + ((each / middle).clamp_min(1e-4).log2() / wide) ** 4)


def _plain(kind, count, rate, amount, brightness, motion, given):
    sound = _tilted(count, rate, given, {"white": 0.0, "pink": 1.0, "brown": 2.0}[kind.split()[0]])
    sound = sound * (1 + 0.6 * motion * _slow(count, rate, 0.4, given))
    return coloured(sound, rate, lambda each: (each.clamp_min(20.0) / 1000) ** ((brightness - 0.5) * 2))


def _wind(count, rate, amount, opened, motion, given):
    strong = (0.55 + (0.2 + 0.4 * amount) * _slow(count, rate, 0.25 + 0.5 * motion, given)[0]).clamp(0.05, 2)
    howl = moved(_tilted(count, rate, given, 0.8), rate,
                 lambda each, up: _band(each, 260 * opened * 2 ** (up * 1.6), 0.55 - 0.3 * amount), strong) * strong
    hiss = moved(_tilted(count, rate, given, 0.5), rate,
                 lambda each, up: 1 / (1 + (each / (700 * opened * 2 ** (up * 1.5))) ** 2), strong) * strong ** 1.5
    return howl * 1.4 + hiss * 0.5


def _rain(count, rate, amount, opened, motion, given):
    sheet = coloured(noise(count, given, 2), rate, lambda each: (each / (each + 900)) / (1 + (each / (7500 * opened)) ** 2))
    sheet = sheet * (0.10 + 0.30 * amount) * (1 + 0.35 * motion * _slow(count, rate, 0.5, given))
    near = _drops(count, rate, 60 + 1400 * amount ** 1.5, given, 1500 * min(opened, 1.8), 7000 * min(opened, 1.6), 0.007)
    return sheet + near * 0.9 + _drops(count, rate, 4 + 40 * amount, given, 380, 1300, 0.03) * 0.35


def _sea(count, rate, amount, opened, motion, given):
    time = seconds(count, rate)
    swell = (0.5 + 0.5 * torch.sin(2 * math.pi * time / (9.5 - 3 * motion) + _slow(count, rate, 0.1, given)[0] * 0.8)).float() ** 2.2
    foam = moved(noise(count, given, 2), rate,
                 lambda each, up: (each / (each + 500)) / (1 + (each / (500 * opened * 2 ** (up * 4))) ** 2), swell)
    return _tilted(count, rate, given, 1.5) * (0.35 + 0.35 * swell) + foam * swell ** 1.6 * (0.35 + 0.7 * amount)


def _fire(count, rate, amount, opened, motion, given):
    roar = _tilted(count, rate, given, 2.0) * (0.5 + 0.35 * _slow(count, rate, 1 + 4 * motion, given)) * 0.8
    crackle = _drops(count, rate, 3 + 60 * amount ** 2, given, 900 * min(opened, 2), 6000 * min(opened, 1.6), 0.005)
    return roar + crackle * 2.6 + _drops(count, rate, 0.4 + 2.5 * amount, given, 500, 2200, 0.02) * 2.2


def _stream(count, rate, amount, opened, motion, given):
    run = _slow(count, rate, 2 + 8 * motion, given, 2)
    base = coloured(noise(count, given, 2), rate, lambda each: _band(each, 900 * opened, 1.4)) * (0.6 + 0.25 * run) * (0.3 + 0.4 * amount)
    return base + _drops(count, rate, 40 + 260 * amount, given, 350, 1900 * min(opened, 2), 0.045) * 0.55


def _vinyl(count, rate, amount, opened, motion, given):
    time = seconds(count, rate)
    turning = (1 + 0.5 * motion * torch.sin(2 * math.pi * time * 0.555)).float()
    sound = _drops(count, rate, 4 + 70 * amount ** 1.5, given, 1200, 5000 * min(opened, 2), 0.0016) * 3.0
    hiss = coloured(noise(count, given, 2), rate, lambda each: _band(each, 2200 * opened, 1.5)) * 0.10
    return (sound + hiss) * turning + (0.06 * torch.sin(2 * math.pi * 50 * time)).float()


def _room(count, rate, amount, opened, given):
    time = seconds(count, rate)
    hum = torch.sin(2 * math.pi * 60 * time) + 0.4 * torch.sin(2 * math.pi * 120 * time)
    air = coloured(noise(count, given, 2), rate, lambda each: _band(each, 420 * opened, 1.0)) * 0.12
    return _tilted(count, rate, given, 2.1) * 0.7 + air + (amount * 0.12 * hum).float()


def _engine(count, rate, amount, opened, motion, given):
    speed = 28 * opened ** 0.5 * (1 + 0.12 * motion * _slow(count, rate, 0.6, given)[0].double())
    turns = 2 * math.pi * torch.cumsum(speed / rate, 0)
    beat = sum(torch.sin(turns * number + number) / number ** 0.8 for number in (1, 2, 3, 4, 6, 8, 12)).float()
    air = _tilted(count, rate, given, 1.2) * (0.6 + 0.4 * torch.sin(turns * 2)).float()
    return torch.tanh(beat * (0.5 + amount)) * 0.5 + air * (0.25 + 0.35 * amount)


def _rising(kind, count, rate, amount, opened, motion, given):
    time = seconds(count, rate)
    part = (time * rate / count).float()
    rise = (part if kind == "riser" else 1 - part) ** (1.4 + 1.4 * motion)
    sound = moved(_tilted(count, rate, given, 0.3), rate, lambda each, to: _band(each, 220 * opened * 2 ** (to * 5.2), 0.9), rise)
    hertz = 90 * opened ** 0.5 * 2.0 ** (rise.double() * (2 + 2 * amount))
    held = sum(torch.sin(2 * math.pi * torch.cumsum(hertz * each / rate, 0) + each) for each in (1.0, 1.005, 2.0, 2.99)).float() / 4
    loud = 0.04 + 0.96 * rise if kind == "riser" else falling(part.double(), 1.6).float()
    return (sound * 1.5 + held * 0.55 * amount) * loud * (1 - ramp(time, count / rate - 0.012, count / rate)).float()


def _whoosh(count, rate, amount, opened, motion, given):
    part = (seconds(count, rate) * rate / count).float()
    peak = 0.42 + 0.16 * motion
    near = torch.exp(-((part - peak) / torch.where(part < peak, 0.17, 0.13)) ** 2)
    sound = moved(_tilted(count, rate, given, 0.6), rate,
                  lambda each, to: _band(each, 240 * opened * 2 ** (to * (2.0 + 2 * amount)), 0.8), near) * near ** 1.3
    turn = (((part - peak) * 2.6).clamp(-1, 1) * motion + 1) * (math.pi / 4)
    return sound * torch.stack((torch.cos(turn), torch.sin(turn)))


def _impact(count, rate, amount, opened, given):
    time, long = seconds(count, rate), count / rate
    part = (time / long).float()
    boom = torch.sin(2 * math.pi * (31 * time + 62 * (1 - torch.exp(-7 * time)) / 7)) * falling(time, min(long, 2.6))
    crack = coloured(noise(count, given, 2), rate, lambda each: 1 / (1 + (each / (2600 * opened)) ** 2)) * falling(time, 0.16 + 0.2 * amount).float()
    wash = moved(noise(count, given, 2), rate,
                 lambda each, gone: (each / (each + 150)) / (1 + (each / (5200 * opened * 2 ** (-gone * 4.5))) ** 2), part)
    return torch.tanh((boom.float() * 0.95 + crack * (0.25 + 0.5 * amount) + wash * falling(time, long).float() * 0.32) * (1 + amount))


def _thunder(count, rate, amount, opened, given):
    time, long = seconds(count, rate), count / rate
    claps = torch.zeros(count)
    for _ in range(3 + int(7 * amount)):
        at = float(torch.rand(1, generator=given)) ** 1.6 * long * 0.55
        loud = 0.3 + float(torch.rand(1, generator=given))
        claps += (loud * falling((time - at).clamp_min(0), long * 0.35) * ramp(time, at, at + 0.05)).float()
    return moved(_tilted(count, rate, given, 1.7), rate,
                 lambda each, gone: 1 / (1 + (each / (900 * opened * 2 ** (-gone * 3.4))) ** 2), (time / long).float()) * claps


def _sub_drop(count, rate, amount, opened):
    time, long = seconds(count, rate), max(0.2, count / rate)
    turns = 30 * time + 85 * opened ** 0.5 * (1 - torch.exp(-3.2 * time / long)) * long / 3.2
    sound = (torch.sin(2 * math.pi * turns) * falling(time, long * 1.2) * ramp(time, 0, 0.006)).float()
    return torch.tanh(sound * (1 + 2 * amount)).expand(2, -1)


def _bubbles(count, rate, amount, opened, given):
    time, sound = seconds(count, rate), torch.zeros(2, count)
    for _ in range(1 + int(10 * amount)):
        each, where, tall, side = torch.rand(4, generator=given).tolist()
        each = 0.04 + 0.10 * each
        some = (time - where * max(0.0, count / rate - each)).clamp_min(0)
        hertz = (260 + 800 * tall) * opened ** 0.5
        one = torch.sin(2 * math.pi * (hertz * some + hertz * 0.9 * some * some / each)) * torch.sin(math.pi * (some / each).clamp(0, 1)) ** 2
        sound += torch.stack((one * math.sqrt(1 - side), one * math.sqrt(side))).float()
    return sound


def made(kind: str, count: int, rate: int, amount: float, brightness: float, motion: float, given):
    """One noise.

    Args:
        kind: One of :data:`NOISES`.
        count: Samples.
        rate: Samples a second.
        amount: How much of it there is, 0 to 1: gusts, drops, crackles, or how violent it is.
        brightness: 0 dark, 0.5 as made, 1 bright.
        motion: How much it changes as it goes, 0 to 1.
        given: Random numbers of its own.

    Returns:
        ``(2, count)``, about as loud as the others.
    """
    opened = 2.0 ** ((brightness - 0.5) * 4)
    if kind.endswith("noise"):
        sound = _plain(kind, count, rate, amount, brightness, motion, given)
    elif kind == "wind":
        sound = _wind(count, rate, amount, opened, motion, given)
    elif kind == "rain":
        sound = _rain(count, rate, amount, opened, motion, given)
    elif kind == "sea":
        sound = _sea(count, rate, amount, opened, motion, given)
    elif kind == "fire":
        sound = _fire(count, rate, amount, opened, motion, given)
    elif kind == "stream":
        sound = _stream(count, rate, amount, opened, motion, given)
    elif kind == "vinyl crackle":
        sound = _vinyl(count, rate, amount, opened, motion, given)
    elif kind == "room tone":
        sound = _room(count, rate, amount, opened, given)
    elif kind == "engine":
        sound = _engine(count, rate, amount, opened, motion, given)
    elif kind in ("riser", "downer"):
        sound = _rising(kind, count, rate, amount, opened, motion, given)
    elif kind == "whoosh":
        sound = _whoosh(count, rate, amount, opened, motion, given)
    elif kind == "impact":
        sound = _impact(count, rate, amount, opened, given)
    elif kind == "thunder":
        sound = _thunder(count, rate, amount, opened, given)
    elif kind == "sub drop":
        sound = _sub_drop(count, rate, amount, opened)
    else:
        sound = _bubbles(count, rate, amount, opened, given)
    if kind in STEADY:
        loud = 0.045 if kind == "vinyl crackle" else 0.10
        sound = sound * (loud / sound.square().mean().sqrt().clamp_min(1e-6)) * (0.55 + 0.45 * amount)
        # Lone drops and crackles are rounded off below full level.
        return torch.tanh(sound / 0.8) * 0.8
    end = (1 - ramp(seconds(count, rate), count / rate * 0.85, count / rate)).float() if kind in ("impact", "thunder", "sub drop") else 1
    return sound * end * (0.72 / sound.abs().amax().clamp_min(1e-6))


def once(kind: str, count: int, rate: int, amount: float, brightness: float, motion: float, seed: int, seamless: bool = False):
    """One noise from a seed, its end laid into its start where it is to go round.

    Args:
        kind: One of :data:`NOISES`.
        count: Samples.
        rate: Samples a second.
        amount: How much of it there is, 0 to 1.
        brightness: 0 dark, 0.5 as made, 1 bright.
        motion: How much it changes as it goes, 0 to 1.
        seed: Which take it is.
        seamless: Whether its end runs into its start.
    """
    over = min(count // 2, int(1.5 * rate)) if seamless and kind in STEADY else 0
    sound = made(kind, count + over, rate, amount, brightness, motion, generator(seed))
    if over:
        turn = torch.linspace(0, math.pi / 2, over)
        sound[:, :over] = sound[:, :over] * torch.sin(turn) + sound[:, count:] * torch.cos(turn)
        sound = sound[:, :count]
    return sound
