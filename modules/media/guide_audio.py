"""Guide sound rendered from beat keys or a curve: punches on each key, a whoosh or a tone following the strength.

Waveforms are ``[1, 2, samples]`` float tensors at :data:`RATE`, in ``-1`` to ``1``.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from .beat_keys import Keys

__all__ = ["RATE", "SOUNDS", "describe", "render"]

#: Samples per second of a rendered guide.
RATE = 48000

#: What each key or the strength becomes: a low thump with a click on each key, a short noise burst on each key,
#: noise swelling with the strength, or a steady tone swelling with it.
SOUNDS = ("punch", "clap", "whoosh", "tone")

#: Seconds a punch or clap rings for.
RING = 0.25


def _envelope(keys: Keys, samples: int) -> np.ndarray:
    """The keys' envelope at the sample rate."""
    values = np.asarray(keys.envelope or [], dtype=np.float64)
    if values.size == 0:
        return np.zeros(samples)
    where = np.arange(samples, dtype=np.float64) / RATE * float(keys.fps)
    return np.interp(where, np.arange(values.size, dtype=np.float64), values)


def _hits(keys: Keys, samples: int, sound: str, pitch: float, seed: int) -> np.ndarray:
    """A punch or clap at every key, scaled by the key's strength."""
    out = np.zeros(samples)
    length = int(RING * RATE)
    t = np.arange(length) / RATE
    rng = np.random.default_rng(int(seed))
    if sound == "punch":
        sweep = pitch * (1.0 + 1.5 * np.exp(-t / 0.02))
        body = np.sin(2.0 * math.pi * np.cumsum(sweep) / RATE) * np.exp(-t / 0.07)
        click = rng.standard_normal(length) * np.exp(-t / 0.004) * 0.5
        shape = body + click
    else:
        noise = rng.standard_normal(length)
        # A first difference tilts the noise toward the bright end, as hand claps are.
        noise = np.concatenate([[0.0], np.diff(noise)])
        shape = noise * np.exp(-t / 0.03) * 0.6
    for frame, strength in zip(keys.frames, keys.strengths or [1.0] * len(keys.frames)):
        start = int(round(float(frame) / float(keys.fps) * RATE))
        if start >= samples:
            continue
        stop = min(samples, start + length)
        out[start:stop] += float(strength) * shape[:stop - start]
    return out


def _bed(keys: Keys, samples: int, sound: str, pitch: float, seed: int) -> np.ndarray:
    """A whoosh or tone whose loudness follows the keys' envelope."""
    level = np.clip(_envelope(keys, samples), 0.0, None)
    if sound == "tone":
        t = np.arange(samples) / RATE
        carrier = np.sin(2.0 * math.pi * pitch * t) + 0.3 * np.sin(4.0 * math.pi * pitch * t)
        return carrier * level * 0.7
    rng = np.random.default_rng(int(seed))
    noise = rng.standard_normal(samples)
    # A one pole low pass whose corner rises with the level makes the whoosh brighten as it swells.
    from scipy.signal import lfilter

    block = RATE // 100
    out = np.empty(samples)
    last = 0.0
    for start in range(0, samples, block):
        stop = min(samples, start + block)
        corner = pitch * (0.5 + 3.0 * float(level[start:stop].mean()))
        alpha = 1.0 - math.exp(-2.0 * math.pi * corner / RATE)
        out[start:stop], _ = lfilter([alpha], [1.0, alpha - 1.0], noise[start:stop], zi=[(1.0 - alpha) * last])
        last = float(out[stop - 1])
    peak = float(np.abs(out).max()) or 1.0
    return out / peak * level


def render(keys: Keys, sound: str, pitch: float, gain: float, seed: int = 0, under: dict | None = None) -> dict:
    """A guide track the length of the keys' beat map.

    Args:
        keys: Beat keys, from Beat Keys or Beat Curve.
        sound: An entry of :data:`SOUNDS`.
        pitch: Hertz: a punch's thump or a tone's pitch; a whoosh's brightness.
        gain: Peak level, ``0`` to ``1``.
        seed: Noise seed for claps and whooshes.
        under: A ComfyUI audio the guide is mixed over, or None.

    Returns:
        A ComfyUI audio, ``{"waveform": [1, 2, samples], "sample_rate": RATE}``.

    Raises:
        ValueError: The sound is unknown.
    """
    if sound not in SOUNDS:
        raise ValueError(f"sound {sound!r} is not one of {', '.join(SOUNDS)}")
    samples = max(1, int(round(float(keys.duration) * RATE)))
    if sound in ("punch", "clap"):
        wave = _hits(keys, samples, sound, float(pitch), seed)
    else:
        wave = _bed(keys, samples, sound, float(pitch), seed)
    peak = float(np.abs(wave).max())
    if peak > 0:
        wave = wave / peak * float(gain)
    guide = torch.from_numpy(np.stack([wave, wave])).float()[None]
    if under is not None:
        base = under["waveform"][:1].float()
        rate = int(under["sample_rate"])
        if rate != RATE:
            import comfy.audio

            base = comfy.audio.resample(base, rate, RATE)
        if base.shape[1] == 1:
            base = base.expand(-1, 2, -1)
        length = max(int(base.shape[-1]), int(guide.shape[-1]))
        base = torch.nn.functional.pad(base[:, :2], (0, length - int(base.shape[-1])))
        guide = torch.nn.functional.pad(guide, (0, length - int(guide.shape[-1])))
        guide = (base + guide).clamp(-1.0, 1.0)
    return {"waveform": guide, "sample_rate": RATE}


def describe(keys: Keys, sound: str, audio: dict) -> str:
    """One line on the guide: its sound, length and how many keys it strikes."""
    seconds = int(audio["waveform"].shape[-1]) / int(audio["sample_rate"])
    struck = f"{len(keys.frames)} key(s) struck" if sound in ("punch", "clap") else "following the envelope"
    return f"{sound} guide, {seconds:.2f} s at {audio['sample_rate']} Hz, {struck}"
