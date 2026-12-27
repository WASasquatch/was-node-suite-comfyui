"""The voices that play notes: one made of waves and a moving filter, and those with a body of their own."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

from .notes import Note, Score
from .tools import coloured, envelope, falling, generator, ladder, moved, noise, placed, ramp, seconds, tone

__all__ = ["ENDINGS", "INSTRUMENTS", "Patch", "Touch", "hertz_of", "instrument", "played", "voiced"]

#: What happens to sound that rings on past the last beat.
ENDINGS = ("ring out", "cut at the end", "wrap round")

#: Seconds one note may sound for, and a score may ring on after its last beat.
LONGEST, TAIL = 40.0, 20.0


@dataclass(frozen=True)
class Patch:
    """A voice made of waves, a filter and envelopes.

    Attributes:
        wave: The first wave.
        other: The second wave.
        blend: How much of the second there is against the first, 0 to 1.
        interval: Semitones the second stands above the first.
        width: Share of a ``pulse`` wave that is up.
        voices: Copies of the waves played together.
        detune: Cents the copies are spread over.
        sub: Level of a sine one octave below.
        breath: Level of noise.
        modulation: Turns a sine pushes the first wave by.
        ratio: That sine's pitch against the note's.
        cutoff: Hertz the filter closes at for middle C.
        track: How far the cutoff follows the note, 0 to 1.
        sweep: Octaves the filter opens by on each note.
        opening: Seconds it takes to open.
        closing: Seconds it takes to close again.
        resonance: How much the filter rings, 0 to 1.
        attack: Seconds to full strength.
        decay: Seconds from there to ``sustain``.
        sustain: Strength while held, 0 to 1.
        release: Seconds to silence once let go.
        vibrato: Cents the pitch sways by.
        sway: Sways a second.
        settle: Seconds before it sways.
        glide: Seconds it slides from the note before.
        drive: How hard it is pushed into saturation, 0 to 1.
        level: Its loudness beside the others.
    """

    wave: str = "saw"
    other: str = "saw"
    blend: float = 0.0
    interval: float = 0.0
    width: float = 0.5
    voices: int = 1
    detune: float = 0.0
    sub: float = 0.0
    breath: float = 0.0
    modulation: float = 0.0
    ratio: float = 1.0
    cutoff: float = 20000.0
    track: float = 0.5
    sweep: float = 0.0
    opening: float = 0.002
    closing: float = 0.3
    resonance: float = 0.0
    attack: float = 0.005
    decay: float = 0.3
    sustain: float = 0.8
    release: float = 0.15
    vibrato: float = 0.0
    sway: float = 5.2
    settle: float = 0.25
    glide: float = 0.0
    drive: float = 0.0
    level: float = 1.0


@dataclass(frozen=True)
class Touch:
    """What a player changes about any voice.

    Attributes:
        brightness: 0 dark, 0.5 as made, 1 bright.
        attack: Seconds to full strength, or ``None`` for the voice's own.
        release: Seconds to silence once let go, or ``None`` for the voice's own.
        width: How far it spreads between the speakers, 0 to 1.
        vibrato: Cents of sway added.
    """

    brightness: float = 0.5
    attack: float | None = None
    release: float | None = None
    width: float = 0.6
    vibrato: float = 0.0

    @property
    def open(self) -> float:
        """What the brightness multiplies a cutoff by."""
        return 2.0 ** ((self.brightness - 0.5) * 5)


def hertz_of(pitch: float) -> float:
    """The pitch of a MIDI number in hertz."""
    return 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)


def _span(hold: float, tail: float, rate: int):
    return seconds(max(64, int(min(LONGEST, hold + tail) * rate)), rate)


def voiced(patch: Patch, note: Note, hold: float, rate: int, touch: Touch, made, before: float | None = None):
    """One note of a :class:`Patch`, as ``(2, samples)``.

    Args:
        patch: The voice.
        note: What is played.
        hold: Seconds the key is down.
        rate: Samples a second.
        touch: What the player changes.
        made: Random numbers of its own.
        before: The pitch before it, to slide from.
    """
    attack = patch.attack if touch.attack is None else touch.attack
    release = patch.release if touch.release is None else touch.release
    time = _span(hold, release + 0.02, rate)
    pitch = torch.full_like(time, note.pitch)
    if patch.glide > 0 and before is not None:
        pitch = pitch + (before - note.pitch) * torch.exp(-time * 4.6 / patch.glide)
    sway = patch.vibrato + touch.vibrato
    if sway:
        begun = float(torch.rand(1, generator=made)) * 2 * math.pi
        pitch = pitch + sway / 100 * torch.sin(2 * math.pi * patch.sway * time + begun) * ramp(
            time, patch.settle * 0.5, patch.settle * 1.8 + 0.05)
    hertz = 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)
    count = max(1, int(patch.voices))
    spread = torch.linspace(-1, 1, count, dtype=torch.float64) if count > 1 else torch.zeros(1, dtype=torch.float64)
    begin = torch.zeros(1, 1, dtype=torch.float64)
    if count > 1:
        spread = spread + (torch.rand(count, generator=made, dtype=torch.float64) - 0.5) * 0.35 / count
        spread = spread - spread.mean()
        begin = torch.rand(count, 1, generator=made, dtype=torch.float64)
    cents = 2.0 ** (spread[:, None] * patch.detune / 2 / 1200)
    bend = None
    if patch.modulation:
        pushed = patch.modulation * (0.25 + 0.75 * falling(time, patch.closing * 2)) * (0.4 + 0.6 * note.strength) * touch.open ** 0.4
        bend = pushed * torch.sin(2 * math.pi * torch.cumsum(hertz * patch.ratio / rate, 0))
    sound = tone(patch.wave, hertz * cents, rate, begin, bend, patch.width)
    if patch.blend > 0:
        other = tone(patch.other, hertz * cents * 2.0 ** (patch.interval / 12), rate, begin + 0.37, None, patch.width)
        sound = sound * (1 - patch.blend) + other * patch.blend
    sound = placed(sound, spread * touch.width) / math.sqrt(count)
    if patch.sub:
        sound = sound + patch.sub * tone("sine", hertz / 2, rate)
    if patch.breath:
        middle = float(hertz[-1])
        sound = sound + patch.breath * coloured(
            noise(len(time), made, 2), rate, lambda each: 1 / (1 + ((each - middle * 2).abs() / (middle * 1.5 + 200)) ** 2))
    if patch.cutoff < 19000 or patch.sweep or touch.open != 1.0:
        opened = ramp(time, 0, patch.opening) * falling((time - patch.opening).clamp_min(0), patch.closing * 1.6)
        closes = patch.cutoff * (float(hertz[-1]) / 261.63) ** patch.track * touch.open * 2.0 ** (
            patch.sweep * opened * (0.45 + 0.55 * note.strength))
        sound = moved(sound, rate, lambda each, close: ladder(each, close, patch.resonance), closes.clamp(30, 0.49 * rate))
    if patch.drive:
        push = 1 + patch.drive * 5
        sound = torch.tanh(sound * push) / math.tanh(push) * (1 - 0.25 * patch.drive)
    loud = envelope(time, hold, attack, patch.decay, patch.sustain, release) * (0.25 + 0.75 * note.strength)
    return sound * loud.float() * patch.level


#: The instruments made of waves.
PATCHES = {
    "synth bass": Patch("saw", "square", 0.4, sub=0.45, cutoff=420, track=0.35, sweep=2.4, closing=0.28, resonance=0.25,
                        attack=0.003, decay=0.5, sustain=0.65, release=0.09, drive=0.25, level=0.52),
    "sub bass": Patch("sine", "triangle", 0.18, attack=0.006, decay=0.8, sustain=0.85, release=0.12, drive=0.22, level=0.34),
    "acid bass": Patch("saw", cutoff=330, track=0.3, sweep=3.4, closing=0.22, resonance=0.86, attack=0.002, decay=0.4, sustain=0.55,
                       release=0.05, glide=0.05, drive=0.4, level=0.40),
    "warm pad": Patch("saw", "triangle", 0.35, 12, voices=5, detune=22, cutoff=900, track=0.45, sweep=1.1, opening=1.1, closing=5.0,
                      resonance=0.08, attack=0.7, decay=3, sustain=0.85, release=1.4, vibrato=4, sway=0.7, settle=0, level=0.66),
    "strings": Patch("saw", voices=7, detune=20, cutoff=2600, track=0.35, sweep=0.5, opening=0.35, closing=3.0, attack=0.22, decay=2,
                     sustain=0.9, release=0.45, vibrato=9, sway=5.4, settle=0.3, level=0.40),
    "brass": Patch("saw", voices=3, detune=9, cutoff=640, track=0.55, sweep=2.5, opening=0.09, closing=2.6, resonance=0.06,
                   attack=0.055, decay=1.2, sustain=0.85, release=0.18, vibrato=7, sway=5.1, settle=0.5, level=0.46),
    "supersaw": Patch("saw", "saw", 0.3, 12, voices=7, detune=34, sub=0.12, cutoff=7500, track=0.4, sweep=0.7, closing=0.6,
                      attack=0.006, decay=0.6, sustain=0.85, release=0.22, level=0.38),
    "synth lead": Patch("square", "saw", 0.45, voices=2, detune=10, cutoff=2400, track=0.6, sweep=1.4, closing=0.45, resonance=0.22,
                        attack=0.006, decay=0.5, sustain=0.8, release=0.14, vibrato=14, sway=5.6, settle=0.35, glide=0.05, level=0.36),
    "chip lead": Patch("pulse", width=0.25, attack=0.001, decay=0.12, sustain=0.72, release=0.03, vibrato=12, sway=6.2, settle=0.3,
                       level=0.30),
    "soft lead": Patch("triangle", "sine", 0.4, breath=0.02, cutoff=3800, attack=0.03, decay=0.6, sustain=0.85, release=0.2, vibrato=12,
                       settle=0.35, glide=0.06, level=0.75),
}


def _partials(numbers, levels, longs, time, rate, begin=None):
    """Sines at fixed pitches, each dying away in its own time, as ``(samples,)``."""
    keep = numbers < 0.46 * rate
    numbers, levels, longs = numbers[keep], levels[keep], longs[keep]
    begin = torch.zeros(len(numbers), dtype=torch.float64) if begin is None else begin[keep]
    sound = torch.zeros(len(time))
    for index in range(len(numbers)):
        last = min(len(time), int(float(longs[index]) * 1.15 * rate) + 64)
        some = time[:last]
        turns = (numbers[index] * some + begin[index]) % 1
        sound[:last] += (levels[index] * torch.sin(2 * math.pi * turns) * falling(some, float(longs[index]))).float()
    return sound


def _let_go(sound, time, hold, release):
    """A sound damped once its key is let go."""
    return sound * ((1 - ramp(time, hold, hold + max(0.004, release))) ** 2).float()


def _piano(note, hold, rate, touch, made):
    hertz, hard = hertz_of(note.pitch), note.strength
    long = min(16.0, 15.0 * 2.0 ** (-(note.pitch - 33) / 15))
    release = 0.16 if touch.release is None else touch.release
    time = _span(min(hold, long * 1.2), release + 0.02, rate)
    number = torch.arange(1, max(1, min(46, int(0.45 * rate / hertz))) + 1, dtype=torch.float64)
    stiff = 0.00022 * 2.0 ** ((note.pitch - 48) / 13)
    pitches = hertz * number * torch.sqrt((1 + stiff * number ** 2) / (1 + stiff))
    soft = (900 + 5200 * hard ** 1.6) * touch.open
    levels = number ** -0.75 * torch.sin(math.pi * number / 7.6).abs().clamp_min(0.06) * torch.exp(-pitches / soft)
    levels = levels / levels.square().sum().sqrt()
    longs = long / (1 + 0.22 * (number - 1) ** 1.05)
    body = torch.zeros(len(time))
    for string, (level, last) in enumerate(((0.5, 0.42), (0.62, 1.0))):
        off = 2.0 ** ((string - 0.5) * (1.1 + 0.02 * abs(note.pitch - 60)) / 1200)
        begin = torch.rand(len(number), generator=made, dtype=torch.float64)
        body += _partials(pitches * off, levels * level, longs * last, time, rate, begin)
    knock = coloured(noise(len(time), made)[0], rate, lambda each: (each / (each + 60)) / (1 + (each / (240 + 900 * hard)) ** 4))
    body = body + knock * falling(time, 0.09).float() * (0.10 + 0.25 * hard)
    body = _let_go(body * ramp(time, 0, 0.0016 + (touch.attack or 0)).float(), time, hold, release) * hard ** 1.1
    return placed(body, (note.pitch - 64) / 40 * touch.width) * 0.50


def _electric_piano(note, hold, rate, touch, made):
    hertz, hard = hertz_of(note.pitch), note.strength
    release = 0.18 if touch.release is None else touch.release
    time = _span(hold, release + 0.02, rate)
    turns = 2 * math.pi * ((hertz * time) % 1)
    bark = 1.3 * hard ** 1.5 * touch.open ** 0.7 * (0.25 + 0.75 * falling(time, 1.5)) * min(1.0, 700 / hertz)
    sound = torch.sin(turns + bark * torch.sin(turns))
    if hertz * 14.02 < 0.45 * rate:
        sound = sound + 0.16 * hard * touch.open ** 0.5 * falling(time, 0.28) * torch.sin(2 * math.pi * hertz * 14.02 * time)
    sound = sound + 0.10 * falling(time, 1.1) * torch.sin(4 * turns)
    sound = sound * falling(time, 6.5 * 2.0 ** (-(note.pitch - 60) / 24)) * ramp(time, 0, 0.002 + (touch.attack or 0))
    sound = _let_go(sound.float(), time, hold, release) * hard
    swing = torch.sin(2 * math.pi * 4.6 * time).float() * 0.5 * touch.width
    return torch.stack((sound * (1 + swing) ** 0.5, sound * (1 - swing) ** 0.5)) * 0.46


def _plucked(note, hold, rate, touch, made, long=5.0, damp=0.11, spot=5.3, ring=0.9):
    hertz, hard = hertz_of(note.pitch), note.strength
    release = ring if touch.release is None else touch.release
    time = _span(min(hold, 8.0), release + 0.02, rate)
    number = torch.arange(1, max(1, min(60, int(0.45 * rate / hertz))) + 1, dtype=torch.float64)
    pitches = hertz * number * torch.sqrt((1 + 0.00006 * number ** 2) / 1.00006)
    levels = torch.sin(math.pi * number / spot).abs().clamp_min(0.03) / number ** 0.9
    levels = levels * torch.exp(-pitches / ((2600 + 5200 * hard) * touch.open))
    levels = levels / levels.square().sum().sqrt()
    base = long * 2.0 ** (-(note.pitch - 52) / 20)
    sound = _partials(pitches, levels, base / (1 + damp * (number - 1) ** 1.35), time, rate,
                      torch.rand(len(number), generator=made, dtype=torch.float64) * 0.35)
    snap = coloured(noise(len(time), made)[0], rate, lambda each: (each / (each + 900)) / (1 + (each / 5200) ** 2))
    sound = sound + snap * falling(time, 0.02).float() * 0.16 * hard
    sound = _let_go(sound * ramp(time, 0, 0.0008 + (touch.attack or 0)).float(), time, hold, release) * hard
    return placed(sound, (float(torch.rand(1, generator=made)) - 0.5) * 0.9 * touch.width) * 0.44


#: Pitches of a struck bar and of a church bell against their note, how loud each is and how long it rings.
BAR = ((1.0, 2.756, 5.404, 8.933, 13.34), (1.0, 0.38, 0.17, 0.07, 0.03), (1.0, 0.45, 0.2, 0.1, 0.06))
CHURCH = ((0.5, 1.0, 1.183, 1.506, 2.0, 2.514, 2.662, 3.011, 4.166, 5.433), (0.55, 0.95, 0.62, 0.35, 0.80, 0.36, 0.3, 0.3, 0.22, 0.13),
          (1.0, 0.82, 0.7, 0.55, 0.5, 0.3, 0.28, 0.25, 0.16, 0.1))


def _struck(note, hold, rate, touch, made, kind, long, loud):
    hertz, hard = hertz_of(note.pitch), note.strength
    long = min(18.0, long * 2.0 ** (-(note.pitch - 60) / 26))
    if touch.release is not None:
        long = max(0.05, touch.release)
    time = _span(long, 0.02, rate)
    pitches, levels, longs = (torch.tensor(each, dtype=torch.float64) for each in kind)
    levels = levels * (torch.arange(len(levels)) + 1.0) ** ((touch.brightness - 0.5) * 2 + (hard - 0.75))
    sound = _partials(hertz * pitches, levels, long * longs, time, rate)
    sound = sound + _partials(hertz * pitches * 1.0011, levels * 0.5, long * longs, time, rate)
    sound = sound * (ramp(time, 0, 0.0007 + (touch.attack or 0)) * (1 - ramp(time, long, long + 0.02))).float() * hard
    return placed(sound, (float(torch.rand(1, generator=made)) - 0.5) * touch.width) * 0.42 * loud


def _organ(note, hold, rate, touch, made):
    release = 0.06 if touch.release is None else touch.release
    time = _span(hold, release + 0.02, rate)
    hertz, turn = hertz_of(note.pitch), 2 * math.pi * 6.1 * time
    sound = torch.zeros(2, len(time))
    for ratio, level in ((0.5, 0.8), (1.0, 1.0), (1.5, 0.75), (2.0, 0.55), (3.0, 0.32), (4.0, 0.26), (6.0, 0.14), (8.0, 0.16)):
        if hertz * ratio > 0.45 * rate:
            continue
        level = level * ratio ** ((touch.brightness - 0.5) * 1.6)
        for side, lean in ((0, 0.0), (1, math.pi)):
            wobble = 0.0011 * touch.width * hertz * ratio / 6.1 * torch.sin(turn + lean)
            sound[side] += (level * torch.sin(2 * math.pi * ((hertz * ratio * time) % 1) + wobble)
                            * (1 + 0.16 * touch.width * torch.sin(turn + lean + 0.7))).float()
    click = coloured(noise(len(time), made)[0], rate, lambda each: each / (each + 1500)) * falling(time, 0.012).float() * 0.08
    sound = torch.tanh((sound + click) * 0.42)
    sound = sound * envelope(time, hold, 0.004 if touch.attack is None else touch.attack, 1, 1, release).float()
    return sound * (0.55 + 0.45 * note.strength) * 0.44


#: Where a mouth resounds in hertz, how wide and how loud, for "oh" and for "ah".
OH = ((480, 80, 1.0), (880, 90, 0.35), (2700, 150, 0.10), (3400, 220, 0.05))
AH = ((730, 90, 1.0), (1150, 110, 0.5), (2750, 160, 0.22), (3500, 220, 0.10))


def _choir(note, hold, rate, touch, made):
    patch = Patch("saw", voices=6, detune=26, attack=0.35, decay=2, sustain=0.95, release=0.7, vibrato=15, sway=5.3, settle=0.25)
    raw = voiced(patch, note, hold, rate, replace(touch, brightness=0.5), made)
    time = seconds(raw.shape[-1], rate)
    air = coloured(noise(len(time), made, 2), rate, lambda each: (each / (each + 1800)) / (1 + (each / 7000) ** 2))
    raw = raw + air * envelope(time, hold, 0.3, 2, 1, 0.5).float() * 0.05
    shift = 1 + 0.10 * max(0.0, (note.pitch - 60) / 24)

    def mouth(each, opened):
        answer = 0.03
        for closed, wide in zip(OH, AH):
            middle, span, level = (a + (b - a) * opened for a, b in zip(closed, wide))
            answer = answer + level / (1 + ((each - middle * shift) / (span * 1.3)) ** 2)
        return answer

    return moved(raw, rate, mouth, (0.25 + 0.75 * ramp(time, 0, 0.9)) * min(1.0, 0.4 + touch.brightness)) * 0.95


def _flute(note, hold, rate, touch, made):
    release = 0.12 if touch.release is None else touch.release
    time = _span(hold, release + 0.02, rate)
    sway = torch.sin(2 * math.pi * 5.0 * time + 1.0) * ramp(time, 0.3, 0.9)
    middle, hard = hertz_of(note.pitch), note.strength
    hertz = middle * 2.0 ** ((sway * (9 + touch.vibrato) - 22 * falling(time, 0.09)) / 1200)
    turns = 2 * math.pi * torch.cumsum(hertz / rate, 0)
    sound = torch.zeros_like(time)
    for number, level in ((1, 1.0), (2, 0.30 * hard * touch.open ** 0.5), (3, 0.16 * hard * touch.open ** 0.7), (4, 0.05 * touch.open)):
        if middle * number < 0.44 * rate:
            sound = sound + level * torch.sin(turns * number)
    air = coloured(noise(len(time), made)[0], rate, lambda each: 1 / (1 + ((each - middle) / (middle * 0.35 + 90)) ** 2)
                   + 0.35 / (1 + ((each - 2800) / 1900) ** 2))
    sound = sound * (1 + 0.10 * sway) + air * (0.10 + 0.5 * falling(time, 0.11)) * (0.5 + 0.5 * hard) * 0.45
    sound = sound * envelope(time, hold, 0.05 if touch.attack is None else touch.attack, 0.5, 0.92, release)
    return placed(sound.float() * (0.4 + 0.6 * hard), 0.0) * 0.27


#: The instruments with a body of their own.
BODIES = {
    "piano": _piano,
    "electric piano": _electric_piano,
    "guitar": _plucked,
    "harp": lambda *given: _plucked(*given, long=6.5, damp=0.055, spot=2.6, ring=2.6),
    "music box": lambda *given: _struck(*given, BAR, 3.2, 0.62),
    "bell": lambda *given: _struck(*given, CHURCH, 9.0, 0.30),
    "organ": _organ,
    "choir": _choir,
    "flute": _flute,
}

#: Every instrument by name.
INSTRUMENTS = ("piano", "electric piano", "organ", "guitar", "harp", "music box", "bell", "strings", "brass", "flute", "choir", "warm pad",
               "synth bass", "sub bass", "acid bass", "supersaw", "synth lead", "soft lead", "chip lead")


def instrument(name: str, note: Note, hold: float, rate: int, touch: Touch, made, before: float | None = None):
    """One note of a named instrument, as ``(2, samples)``."""
    if name in BODIES:
        return BODIES[name](note, hold, rate, touch, made)
    return voiced(PATCHES[name], note, hold, rate, touch, made, before)


def played(score: Score, sound, rate: int, ending: str = "ring out", seed: int = 0, step=None):
    """Every note of a score, sounded and laid down in its place.

    Args:
        score: The notes.
        sound: Given a note, the seconds it is held, its random numbers and the pitch before it, answers ``(2, samples)``.
        rate: Samples a second.
        ending: One of :data:`ENDINGS`.
        seed: Where each note's random numbers start from.
        step: Called after each note.

    Returns:
        ``(2, samples)``.
    """
    whole = max(1, round(score.seconds * rate))
    out = torch.zeros(2, whole + (0 if ending == "cut at the end" else int(TAIL * rate)))
    before: dict[int, float] = {}
    last = whole
    for index, note in enumerate(score.notes):
        made = sound(note, note.length * score.beat, generator(seed, index), before.get(note.part))
        before[note.part] = note.pitch
        start = round(note.start * score.beat * rate)
        made = made[:, :max(0, out.shape[-1] - start)]
        out[:, start:start + made.shape[-1]] += made
        last = max(last, start + made.shape[-1])
        if step is not None:
            step()
    if ending == "wrap round":
        tail, out = out[:, whole:last], out[:, :whole].clone()
        for begin in range(0, tail.shape[-1], whole):
            some = tail[:, begin:begin + whole]
            out[:, :some.shape[-1]] += some
        return out
    if ending == "cut at the end":
        fade = min(whole, int(0.004 * rate))
        out[:, whole - fade:] *= torch.linspace(1, 0, fade)
        return out
    return out[:, :last].clone()
