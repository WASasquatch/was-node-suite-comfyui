"""What every synthesized sound is built with: waves, envelopes and filters that move."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

__all__ = ["WAVES", "coloured", "envelope", "falling", "generator", "moved", "noise", "placed", "ramp", "seconds", "tone", "wave"]

#: Waves a tone may have.
WAVES = ("sine", "triangle", "saw", "square", "pulse")

#: Numbers one turn of a wave is kept as.
TURN = 8192

#: Samples each frame of a moving filter spans, and between two frames.
WINDOW, HOP = 2048, 256


def generator(seed: int, number: int = 0) -> torch.Generator:
    """Random numbers that are the same for the same seed and note."""
    return torch.Generator().manual_seed((int(seed) * 1_000_003 + int(number) * 7919) % (1 << 63))


def seconds(count: int, rate: int):
    """The time of each of ``count`` samples."""
    return torch.arange(count, dtype=torch.float64) / rate


def noise(count: int, made: torch.Generator, channels: int = 1):
    """White noise ``(channels, count)``."""
    return torch.randn(channels, count, generator=made)


def ramp(time, start: float, end: float):
    """0 before ``start`` and 1 after ``end``, rising evenly between."""
    return ((time - start) / max(1e-6, end - start)).clamp(0, 1)


def falling(time, long: float):
    """1 at time 0, a thousandth after ``long`` seconds."""
    return torch.exp(-6.9078 * time / max(1e-4, long))


def envelope(time, hold: float, attack: float, decay: float, sustain: float, release: float):
    """The rise and fall of a held note.

    Args:
        time: The time of each sample.
        hold: Seconds the key is down.
        attack: Seconds to full strength.
        decay: Seconds from there to ``sustain``.
        sustain: Strength while it is held, 0 to 1.
        release: Seconds to silence once it is let go.
    """
    risen = torch.sin(ramp(time, 0.0, max(attack, 0.001)) * (math.pi / 2)) ** 2
    held = sustain + (1 - sustain) * falling((time - attack).clamp_min(0), decay * 1.6)
    gone = ramp(time, hold, hold + max(release, 0.004))
    return risen * held * (1 - gone) ** 2.2


def wave(kind: str, highest: int, width: float = 0.5):
    """One turn of a wave holding ``highest`` harmonics and none above, its first number again at the end."""
    number = torch.arange(1, highest + 1, dtype=torch.float64)
    sines, cosines = torch.zeros_like(number), torch.zeros_like(number)
    if kind == "sine":
        sines[0] = 1.0
    elif kind == "triangle":
        odd = number % 2 == 1
        sines[odd] = (8 / math.pi ** 2) * (1 - 2 * (((number[odd] - 1) / 2) % 2)) / number[odd] ** 2
    elif kind == "saw":
        sines = 2 / (math.pi * number)
    elif kind == "square":
        sines = torch.where(number % 2 == 1, 4 / (math.pi * number), 0.0)
    else:
        turn = 2 * math.pi * number * width
        sines, cosines = 2 * (1 - torch.cos(turn)) / (math.pi * number), 2 * torch.sin(turn) / (math.pi * number)
    # The last harmonics are eased out, so the wave's corners do not ring.
    if highest > 8:
        sines, cosines = (each * (0.54 + 0.46 * torch.cos(math.pi * number / (highest + 1))) ** 0.5 for each in (sines, cosines))
    whole = torch.zeros(TURN // 2 + 1, dtype=torch.complex128)
    whole[1:highest + 1] = torch.complex(cosines, -sines) * (TURN / 2)
    table = torch.fft.irfft(whole, TURN)
    return torch.cat((table, table[:1])).float()


def tone(kind: str, hertz, rate: int, start=0.0, bend=None, width: float = 0.5):
    """A wave at a pitch that may move.

    Args:
        kind: One of :data:`WAVES`.
        hertz: ``(..., samples)`` float64 pitches.
        rate: Samples a second.
        start: Where in its turn each begins, 0 to 1, ``(..., 1)`` or a number.
        bend: ``(..., samples)`` turns its place is pushed by, for frequency modulation.
        width: Share of a ``pulse`` wave that is up.
    """
    turns = torch.cumsum(hertz / rate, -1) + start
    if bend is not None:
        turns = turns + bend
    if kind == "sine":
        return torch.sin((turns % 1) * (2 * math.pi)).float()
    highest = max(1, min(TURN // 8, int(0.46 * rate / max(1.0, float(hertz.max())))))
    table = wave(kind, highest, width)
    place = (turns % 1) * TURN
    whole = place.long().clamp(0, TURN - 1)
    part = (place - whole).float()
    return table[whole] * (1 - part) + table[whole + 1] * part


def coloured(sound, rate: int, gain):
    """A sound with each pitch turned up or down, the same all through.

    Args:
        sound: ``(..., samples)``.
        rate: Samples a second.
        gain: Given pitches in hertz, answers their gains.
    """
    count = sound.shape[-1]
    size = count + rate // 5
    hertz = torch.fft.rfftfreq(size, 1 / rate).to(sound.dtype)
    return torch.fft.irfft(torch.fft.rfft(sound, size) * gain(hertz), size)[..., :count]


def moved(sound, rate: int, gain, *curves):
    """A sound with each pitch turned up or down by an amount that changes.

    Args:
        sound: ``(..., samples)``.
        rate: Samples a second.
        gain: Given pitches ``(bins, 1)`` and each curve as ``(1, frames)``, answers ``(bins, frames)`` gains.
        curves: ``(samples,)`` numbers the gain depends on.
    """
    count = sound.shape[-1]
    flat = F.pad(sound.reshape(-1, count).float(), (WINDOW, WINDOW))
    window = torch.hann_window(WINDOW)
    seen = torch.stft(flat, WINDOW, HOP, window=window, center=False, return_complex=True)
    middle = (torch.arange(seen.shape[-1]) * HOP - WINDOW // 2).clamp(0, count - 1)
    hertz = torch.fft.rfftfreq(WINDOW, 1 / rate)[:, None]
    seen = seen * gain(hertz, *(curve[middle][None].float() for curve in curves))
    back = torch.fft.irfft(seen, WINDOW, dim=1) * window[:, None]
    long = flat.shape[-1]
    summed = F.fold(back, (1, long), (1, WINDOW), stride=(1, HOP))[:, 0, 0]
    weight = F.fold((window ** 2)[None, :, None].expand(1, -1, back.shape[-1]).contiguous(), (1, long), (1, WINDOW), stride=(1, HOP))
    out = summed / weight[0, 0, 0].clamp_min(1e-3)
    return out[:, WINDOW:WINDOW + count].reshape(sound.shape)


def ladder(hertz, cutoff, resonance: float):
    """How much of each pitch a four-pole low pass lets through, ringing at its cutoff as ``resonance`` nears 1."""
    back = 3.7 * resonance
    turn = 1 + 1j * (hertz / cutoff.clamp_min(10.0))
    return (1 + back * 0.45) / (turn ** 4 + back).abs().clamp_min(1e-6)


def placed(sound, side):
    """A sound ``(samples,)`` or ``(voices, samples)`` put between the speakers, as ``(2, samples)``.

    Args:
        sound: The sound.
        side: -1 left to 1 right, one for each voice, at even loudness all the way across.
    """
    sound = sound if sound.ndim == 2 else sound[None]
    side = torch.as_tensor(side, dtype=torch.float32).reshape(-1, 1).clamp(-1, 1)
    turn = (side + 1) * (math.pi / 4)
    return torch.stack(((sound * torch.cos(turn)).sum(0), (sound * torch.sin(turn)).sum(0))) * math.sqrt(2)
