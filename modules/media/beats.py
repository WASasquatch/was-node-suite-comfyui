"""A song's beat map at a video frame rate: beats, bar lines, meter, tempo, drum hits, note starts, sections, loudness.

Drum hits are SuperFlux onsets on the percussive part of a median-filtered split. Times are seconds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

#: Sample rate the spectral-flux tracker runs at, and its hop and window in samples.
ANALYSIS_RATE = 22050
HOP = 512
WINDOW = 2048
MELS = 96

#: Tempo search range and the prior's centre and width in octaves, for the spectral-flux tracker.
MIN_BPM = 50.0
MAX_BPM = 220.0
PRIOR_BPM = 120.0
PRIOR_OCTAVES = 1.0

#: How strongly the spectral-flux tracker keeps beats at the tempo's period.
TIGHTNESS = 100.0

#: Mel bands at or below this many hertz count as bass for the spectral-flux tracker's downbeats.
BASS_HZ = 200.0

#: The low, mid and high loudness bands of a beat map, in hertz.
BANDS = {"low": (0.0, 250.0), "mid": (250.0, 2000.0), "high": (2000.0, float("inf"))}

#: Every beat tracker, the network ones first.
TRACKERS = ("beat this", "beat this small", "spectral flux")

#: Sample rate, hop, window and filterbank of the drum and section analysis.
DRUM_RATE = 44100
DRUM_HOP = 441
DRUM_WINDOW = 2048
BANDS_PER_OCTAVE = 24
DRUM_F_MIN = 30.0
DRUM_F_MAX = 17000.0

#: Frames and bands the harmonic and percussive median filters span.
HARMONIC_SPAN = 31
PERCUSSIVE_SPAN = 13

#: Bands in hertz each drum is heard in.
KICK_BAND = (30.0, 150.0)
SNARE_BODY = (150.0, 1200.0)
SNARE_NOISE = (1500.0, 6000.0)
HAT_BAND = (6000.0, 17000.0)
NOTE_BAND = (80.0, 5000.0)

#: Peak picking in seconds: history the threshold averages, the span a peak must top, the closest two hits.
PRE_AVG = 0.15
PRE_MAX = 0.01
POST_MAX = 0.05
COMBINE = 0.03

#: Margin a percussive onset tops its recent average by, as a multiple of the base margin.
PERCUSSIVE_MARGIN = 3.0

#: Band level, of its 99.5th percentile, that names a percussive hit as that drum.
CLASS_LEVEL = 0.45

#: Hit kinds, in drawing order.
HIT_KINDS = ("kick", "snare", "hi-hat", "percussion", "notes")

#: Beat divisions a hit or a key can land on, simplest first, as osu! counts them.
DIVISORS = (1, 2, 4, 3, 8, 6, 12, 16)

#: Beats either side of a beat the section novelty kernel spans, and the fewest bars a section lasts.
NOVELTY_BEATS = 16
MIN_SECTION_BARS = 4

#: Cosine similarity at which two sections take the same letter.
SAME_SECTION = 0.72

#: How beats heard at half or double the song's main tempo are handled.
OCTAVES = ("one tempo", "as tracked")

#: Fractional change in local tempo that starts a new tempo, and the fewest beats it must last.
TEMPO_CHANGE = 0.04
TEMPO_HOLD = 8


@dataclass
class Section:
    """A stretch of the song between two bar lines.

    Attributes:
        start: Seconds.
        end: Seconds.
        label: A letter; sections that sound alike share one.
        level: ``quiet``, ``steady`` or ``loud``.
        drop: True where the music lands hard at its start.
        build: True where it rises into a drop.
    """

    start: float
    end: float
    label: str
    level: str
    drop: bool = False
    build: bool = False


@dataclass
class Beats:
    """A song's rhythm and shape, at a video frame rate.

    Attributes:
        times: Beat times in seconds from the start, downbeats included.
        downbeats: The beats that open a bar.
        tempo: Beats per minute over the whole stretch.
        duration: Length of the analysed audio in seconds.
        fps: Video frames per second the per-frame curves are sampled at.
        beats_per_bar: The usual number of beats in a bar.
        energy: Loudness per video frame, ``0`` to ``1``.
        onset: Percussive onset strength per video frame, ``0`` to ``1``.
        tracker: The beat tracker used, an entry of :data:`TRACKERS`.
        numbers: Each beat's place in its bar, ``1`` on a downbeat.
        local_tempo: Beats per minute at each beat.
        tempo_map: ``(time, bpm)`` where each held tempo starts.
        hits: Per kind of :data:`HIT_KINDS`, ``(time, strength, divisor)`` with strength ``0`` to ``1``
            and the beat division the hit lands nearest.
        sections: The song's sections, in order.
        curves: Per-frame ``0`` to ``1`` curves by name: ``kick``, ``snare``, ``hi-hat``, ``notes``,
            ``beat``, ``downbeat``, and the ``low``, ``mid`` and ``high`` loudness bands of :data:`BANDS`.
        resampler: How the audio reached the network's rate, ``soxr``, ``sinc`` or empty.
    """

    times: list[float]
    downbeats: list[float]
    tempo: float
    duration: float
    fps: float
    beats_per_bar: int
    energy: list[float] = field(default_factory=list)
    onset: list[float] = field(default_factory=list)
    tracker: str = "spectral flux"
    numbers: list[int] = field(default_factory=list)
    local_tempo: list[float] = field(default_factory=list)
    tempo_map: list[tuple[float, float]] = field(default_factory=list)
    hits: dict = field(default_factory=dict)
    sections: list[Section] = field(default_factory=list)
    curves: dict = field(default_factory=dict)
    resampler: str = ""

    @property
    def bar_seconds(self) -> float:
        """Length of one bar at the detected tempo."""
        return 60.0 / max(self.tempo, 1e-6) * self.beats_per_bar

    def renewals(self, which: str, every: int) -> list[float]:
        """Times the noise renews at.

        Args:
            which: ``beats`` or ``downbeats``.
            every: Keep every this many of them.

        Returns:
            Times in seconds, rising.
        """
        source = self.downbeats if which == "downbeats" else self.times
        return list(source[::max(1, int(every))])

    def ticks(self, divisor: int, steps: bool = False):
        """Every ``1/divisor`` beat tick across the stretch, spaced evenly inside each beat.

        Args:
            divisor: Ticks per beat.
            steps: Also return each tick's place inside its beat, ``0`` on the beat.

        Returns:
            Tick times in seconds, rising, from the first tick at or after 0 to the last before the end; with
            ``steps``, a pair of the times and their places.
        """
        beats = np.asarray(self.times, dtype=np.float64)
        divisor = max(1, int(divisor))
        if len(beats) < 2:
            period = 60.0 / max(self.tempo, 1e-6)
            start = beats[0] if len(beats) else 0.0
            beats = np.array([start, start + period])
        first_period = beats[1] - beats[0]
        last_period = beats[-1] - beats[-2]
        before = math.ceil(beats[0] / first_period) if first_period > 0 else 0
        after = math.ceil((self.duration - beats[-1]) / last_period) if last_period > 0 else 0
        grid = np.concatenate([beats[0] - first_period * np.arange(before, 0, -1), beats,
                               beats[-1] + last_period * np.arange(1, after + 1)])
        fractions = np.arange(divisor) / divisor
        ticks = (grid[:-1, None] + np.diff(grid)[:, None] * fractions[None, :]).reshape(-1)
        ticks = np.append(ticks, grid[-1])
        places = np.append(np.tile(np.arange(divisor), len(grid) - 1), 0)
        keep = (ticks >= -1e-9) & (ticks < self.duration)
        return (ticks[keep], places[keep]) if steps else ticks[keep]

    def snap(self, seconds: float, divisors=DIVISORS, tolerance: float = 0.035) -> tuple[float, int]:
        """The simplest beat division a time lands on.

        Args:
            seconds: The time.
            divisors: Divisions to try, simplest first.
            tolerance: Seconds a tick may be from the time.

        Returns:
            ``(tick time, divisor)``, or ``(seconds, 0)`` where no tick is that close.
        """
        for divisor in divisors:
            ticks = self.ticks(divisor)
            if not len(ticks):
                continue
            nearest = ticks[int(np.argmin(np.abs(ticks - seconds)))]
            if abs(nearest - seconds) <= tolerance:
                return float(nearest), int(divisor)
        return float(seconds), 0


def mono(audio: dict) -> tuple[np.ndarray, int]:
    """A ComfyUI audio's first item as a mono float array.

    Args:
        audio: ``{"waveform": [B, C, L], "sample_rate": int}``.

    Returns:
        ``(samples, rate)``.
    """
    waveform = audio["waveform"][0].float().mean(dim=0)
    return waveform.cpu().numpy(), int(audio["sample_rate"])


def trimmed(audio: dict, start: float, length: float) -> dict:
    """A ComfyUI audio cut to a span.

    Args:
        audio: ``{"waveform": [B, C, L], "sample_rate": int}``.
        start: Seconds to skip.
        length: Seconds to keep, ``0`` for the rest.

    Returns:
        The cut audio in the same format.
    """
    rate = int(audio["sample_rate"])
    first = max(0, int(round(float(start) * rate)))
    last = audio["waveform"].shape[-1] if float(length) <= 0 else first + int(round(length * rate))
    return {"waveform": audio["waveform"][..., first:last].contiguous(), "sample_rate": rate}


def _htk_filters(n_freqs: int, f_min: float, f_max: float, n_mels: int, rate: int) -> torch.Tensor:
    """``(n_freqs, n_mels)`` triangular HTK mel filters, not area normalised."""
    all_freqs = torch.linspace(0, rate // 2, n_freqs)
    mels = torch.linspace(2595.0 * math.log10(1.0 + f_min / 700.0), 2595.0 * math.log10(1.0 + f_max / 700.0),
                          n_mels + 2)
    freqs = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    diff = freqs[1:] - freqs[:-1]
    slopes = freqs[None, :] - all_freqs[:, None]
    return torch.minimum(-slopes[:, :-2] / diff[:-1], slopes[:, 2:] / diff[1:]).clamp_min(0.0)


def _mel_frames(samples: np.ndarray, rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Log mel spectrogram frames and each band's centre frequency, at :data:`ANALYSIS_RATE`."""
    import comfy.audio

    wave = torch.from_numpy(np.ascontiguousarray(samples)).float()
    if rate != ANALYSIS_RATE:
        wave = comfy.audio.resample(wave, int(rate), ANALYSIS_RATE)
    window = torch.hann_window(WINDOW)
    spec = torch.stft(wave, WINDOW, HOP, WINDOW, window, center=True, pad_mode="reflect",
                      onesided=True, return_complex=True).abs().pow(2.0)
    filters = _htk_filters(WINDOW // 2 + 1, 0.0, ANALYSIS_RATE / 2, MELS, ANALYSIS_RATE)
    mel = (spec.T @ filters).T.clamp(min=1e-10)
    log_mel = 10.0 * torch.log10(mel)
    log_mel = torch.maximum(log_mel, log_mel.max() - 80.0)
    freqs = torch.linspace(0, ANALYSIS_RATE / 2, WINDOW // 2 + 1)
    band_hz = (filters * freqs[:, None]).sum(0) / filters.sum(0).clamp(min=1e-10)
    return log_mel.numpy(), band_hz.numpy()


def onset_envelope(log_mel: np.ndarray, bands: np.ndarray | None = None) -> np.ndarray:
    """Positive spectral flux summed over mel bands, one value per analysis frame.

    Args:
        log_mel: ``[mels, frames]`` in decibels.
        bands: Rows to sum over, every row when None.

    Returns:
        The envelope, mean-removed and clipped at zero.
    """
    rows = log_mel if bands is None else log_mel[bands]
    flux = np.maximum(0.0, np.diff(rows, axis=1, prepend=rows[:, :1])).mean(axis=0)
    flux = flux - np.convolve(flux, np.ones(16) / 16.0, mode="same")
    return np.maximum(flux, 0.0)


def estimate_tempo(envelope: np.ndarray, frame_rate: float) -> float:
    """Beats per minute from the envelope's autocorrelation under a log-normal prior.

    Args:
        envelope: From :func:`onset_envelope`.
        frame_rate: Envelope frames per second.

    Returns:
        The tempo, refined between lags.
    """
    centred = envelope - envelope.mean()
    size = 1 << int(math.ceil(math.log2(max(2, 2 * len(centred)))))
    spectrum = np.fft.rfft(centred, size)
    auto = np.fft.irfft(spectrum * np.conj(spectrum))[:len(centred)]
    lags = np.arange(len(auto), dtype=np.float64)
    low = int(math.floor(60.0 * frame_rate / MAX_BPM))
    high = min(len(auto) - 2, int(math.ceil(60.0 * frame_rate / MIN_BPM)))
    if high <= low + 1:
        return PRIOR_BPM
    bpm = 60.0 * frame_rate / np.maximum(lags[low:high], 1e-6)
    prior = np.exp(-0.5 * (np.log2(bpm / PRIOR_BPM) / PRIOR_OCTAVES) ** 2)
    weighted = np.maximum(auto[low:high], 0.0) * prior
    best = int(np.argmax(weighted)) + low
    if 0 < best < len(auto) - 1:
        a, b, c = auto[best - 1], auto[best], auto[best + 1]
        denominator = a - 2 * b + c
        shift = 0.5 * (a - c) / denominator if abs(denominator) > 1e-12 else 0.0
        best = best + float(np.clip(shift, -0.5, 0.5))
    return float(60.0 * frame_rate / best)


def track_beats(envelope: np.ndarray, frame_rate: float, tempo: float) -> np.ndarray:
    """Beat frames by dynamic programming over the envelope at a fixed tempo.

    Args:
        envelope: From :func:`onset_envelope`.
        frame_rate: Envelope frames per second.
        tempo: Beats per minute.

    Returns:
        Envelope frame indices of the beats, rising.
    """
    count = len(envelope)
    if count == 0 or envelope.max() <= 0:
        return np.array([], dtype=np.int64)
    period = 60.0 * frame_rate / tempo
    score = envelope / (envelope.std() + 1e-8)
    width = max(1, int(round(period / 32)))
    kernel = np.exp(-0.5 * (np.arange(-2 * width, 2 * width + 1) / width) ** 2)
    local = np.convolve(score, kernel, mode="same")
    cumulative = local.copy()
    backlink = np.full(count, -1, dtype=np.int64)
    back = np.arange(-int(round(2 * period)), -int(round(period / 2)) + 1)
    cost = -TIGHTNESS * np.log(-back / period) ** 2
    for index in range(count):
        candidates = index + back
        valid = candidates >= 0
        if not valid.any():
            continue
        options = cumulative[candidates[valid]] + cost[valid]
        pick = int(np.argmax(options))
        cumulative[index] = local[index] + options[pick]
        backlink[index] = candidates[valid][pick]
    tail = cumulative[max(0, count - int(round(period))):]
    frame = int(np.argmax(tail)) + max(0, count - int(round(period)))
    beats = []
    while frame >= 0:
        beats.append(frame)
        frame = int(backlink[frame])
    beats = np.array(beats[::-1], dtype=np.int64)
    # Beats in stretches with no onset energy are trimmed from both ends.
    floor = 0.5 * np.median(local[beats]) if len(beats) else 0.0
    keep = np.nonzero(local[beats] >= floor)[0]
    return beats[keep[0]:keep[-1] + 1] if len(keep) else beats


def pick_downbeats(beat_frames: np.ndarray, bass: np.ndarray, beats_per_bar: int) -> np.ndarray:
    """The beats that open bars: the phase whose beats carry the most bass onset.

    Args:
        beat_frames: From :func:`track_beats`.
        bass: The bass band envelope.
        beats_per_bar: Beats in one bar.

    Returns:
        The downbeat frames.
    """
    if len(beat_frames) == 0:
        return beat_frames
    bar = max(1, int(beats_per_bar))
    strength = [bass[beat_frames[phase::bar]].mean() if len(beat_frames[phase::bar]) else 0.0
                for phase in range(bar)]
    return beat_frames[int(np.argmax(strength))::bar]


def per_frame(values: np.ndarray, source_rate: float, fps: float, frames: int,
              reduce=np.mean) -> list[float]:
    """A curve resampled to video frames and scaled so its 98th percentile is ``1``.

    Args:
        values: One value per source frame.
        source_rate: Source frames per second.
        fps: Video frames per second.
        frames: Video frames wanted.
        reduce: How the source frames inside one video frame combine.

    Returns:
        ``frames`` values clipped to ``[0, 1]``.
    """
    out = np.zeros(frames, dtype=np.float64)
    for frame in range(frames):
        first = int(frame / fps * source_rate)
        last = max(first + 1, int((frame + 1) / fps * source_rate))
        chunk = values[first:last]
        out[frame] = reduce(chunk) if len(chunk) else 0.0
    scale = np.percentile(out, 98) if frames else 1.0
    return np.clip(out / (scale + 1e-12), 0.0, 1.0).round(4).tolist()


def beat_numbers(beats: np.ndarray, downbeats: np.ndarray) -> list[int]:
    """Each beat's place in its bar, counting a pickup back from the first full bar.

    Args:
        beats: Beat times, downbeats included.
        downbeats: Downbeat times, each one of the beats.

    Returns:
        One number per beat, ``1`` on a downbeat.
    """
    if not len(beats):
        return []
    marks = np.zeros(len(beats), dtype=bool)
    for down in downbeats:
        marks[int(np.argmin(np.abs(beats - down)))] = True
    first = np.nonzero(marks)[0]
    if not len(first):
        return list(range(1, len(beats) + 1))
    span = max(1, int(first[1] - first[0]) if len(first) > 1 else 4)
    start = int(first[0])
    numbers = [((index - start) % span) + 1 for index in range(start)]
    counter = 0
    for index in range(start, len(beats)):
        counter = 1 if marks[index] else counter + 1
        numbers.append(counter)
    return numbers


def one_tempo(beats: np.ndarray, downbeats: np.ndarray) -> np.ndarray:
    """Beats with stretches heard at half or double the main tempo brought to it, every downbeat kept.

    Args:
        beats: Beat times.
        downbeats: Downbeat times.

    Returns:
        Beat times, rising.
    """
    if len(beats) < 4:
        return beats
    ibi = np.diff(beats)
    order = np.argsort(ibi)
    weight = np.cumsum(ibi[order])
    main = float(ibi[order][int(np.searchsorted(weight, weight[-1] / 2.0))])
    downs = set(np.round(downbeats, 4).tolist())
    out = [float(beats[0])]
    for beat in beats[1:]:
        gap = beat - out[-1]
        if gap < 0.7 * main and round(float(beat), 4) not in downs:
            continue
        steps = int(round(gap / main))
        if steps >= 2 and gap > 1.6 * main:
            out.extend(out[-1] + gap * np.arange(1, steps) / steps)
        out.append(float(beat))
    return np.asarray(out)


def meter(numbers: list[int]) -> int:
    """The most common bar length in a numbering from :func:`beat_numbers`."""
    lengths = [numbers[i - 1] for i in range(1, len(numbers)) if numbers[i] == 1 and numbers[i - 1] > 1]
    if not lengths:
        return 4
    values, counts = np.unique(lengths, return_counts=True)
    return int(values[int(np.argmax(counts))])


def tempo_curve(beats: np.ndarray) -> tuple[list[float], list[tuple[float, float]]]:
    """Local tempo at each beat, and the held tempos and where each starts.

    Args:
        beats: Beat times.

    Returns:
        ``(bpm per beat, [(start, bpm), ...])``.
    """
    if len(beats) < 3:
        return [], []
    ibi = np.diff(beats)
    padded = np.pad(ibi, 4, mode="edge")
    smooth = np.array([np.median(padded[i:i + 9]) for i in range(len(ibi))])
    local = np.concatenate([smooth[:1], smooth])
    bpm = 60.0 / np.maximum(local, 1e-6)
    segments = [(0, bpm[0])]
    start = 0
    for index in range(TEMPO_HOLD, len(bpm)):
        if index - start < TEMPO_HOLD:
            continue
        held = float(np.median(bpm[start:index]))
        if abs(bpm[index] - held) / held > TEMPO_CHANGE:
            ahead = bpm[index:index + TEMPO_HOLD]
            if len(ahead) >= TEMPO_HOLD and np.all(np.abs(ahead - held) / held > TEMPO_CHANGE):
                segments.append((index, float(np.median(ahead))))
                start = index
    tempo_map = []
    for n, (index, _) in enumerate(segments):
        stop = segments[n + 1][0] if n + 1 < len(segments) else len(bpm)
        tempo_map.append((round(float(beats[index]), 3), round(float(np.median(bpm[index:stop])), 2)))
    return bpm.round(2).tolist(), tempo_map


def _log_filterbank(n_fft: int, rate: int) -> tuple[torch.Tensor, np.ndarray]:
    """Triangular filters ``BANDS_PER_OCTAVE`` to the octave and each band's centre in hertz."""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / rate)
    centres = []
    f = DRUM_F_MIN
    while f <= DRUM_F_MAX:
        centres.append(f)
        f *= 2.0 ** (1.0 / BANDS_PER_OCTAVE)
    bins = np.unique(np.searchsorted(freqs, centres))
    bins = bins[bins < len(freqs)]
    filters = np.zeros((len(freqs), max(0, len(bins) - 2)), dtype=np.float32)
    for band in range(len(bins) - 2):
        low, mid, high = bins[band], bins[band + 1], bins[band + 2]
        if mid > low:
            filters[low:mid, band] = np.linspace(0.0, 1.0, mid - low, endpoint=False)
        filters[mid:high, band] = np.linspace(1.0, 0.0, high - mid, endpoint=False)
        if high == mid:
            filters[mid, band] = 1.0
    return torch.from_numpy(filters), freqs[bins[1:-1]]


def _median(values: torch.Tensor, span: int, dim: int, chunk: int = 4000) -> torch.Tensor:
    """A running median of odd ``span`` along ``dim`` of a ``[bands, frames]`` tensor, edges repeated."""
    pad = span // 2
    if dim == 1:
        out = torch.empty_like(values)
        for first in range(0, values.shape[1], chunk):
            last = min(values.shape[1], first + chunk)
            lo, hi = max(0, first - pad), min(values.shape[1], last + pad)
            piece = values[:, lo:hi]
            piece = torch.nn.functional.pad(piece[None], (pad - (first - lo), pad - (hi - last)), mode="replicate")[0]
            out[:, first:last] = piece.unfold(1, span, 1).median(dim=-1).values
        return out
    out = torch.empty_like(values)
    for first in range(0, values.shape[1], chunk):
        last = min(values.shape[1], first + chunk)
        piece = torch.nn.functional.pad(values[:, first:last].T[None], (pad, pad), mode="replicate")[0]
        out[:, first:last] = piece.unfold(1, span, 1).median(dim=-1).values.T
    return out


def _superflux(spec: torch.Tensor, rows: np.ndarray, lag: int) -> np.ndarray:
    """SuperFlux over the chosen bands: positive difference against a maximum-filtered earlier frame."""
    part = spec[torch.from_numpy(rows)]
    if part.shape[0] == 0:
        return np.zeros(spec.shape[1], dtype=np.float64)
    reference = torch.nn.functional.max_pool1d(part.T[None], 3, 1, 1)[0].T
    shifted = torch.nn.functional.pad(reference, (lag, 0), mode="replicate")[:, :part.shape[1]]
    return torch.clamp(part - shifted, min=0.0).sum(0).numpy().astype(np.float64)


def _pick(activation: np.ndarray, frame_rate: float, sensitivity: float, combine: float = COMBINE) -> np.ndarray:
    """Onset frames of an activation: local maxima above a moving average by a margin, at least ``combine`` apart."""
    if not len(activation) or activation.max() <= 0:
        return np.array([], dtype=np.int64)
    scaled = activation / (np.percentile(activation, 99.5) + 1e-12)
    pre_avg = max(1, int(round(PRE_AVG * frame_rate)))
    pre_max = max(1, int(round(PRE_MAX * frame_rate)))
    post_max = max(1, int(round(POST_MAX * frame_rate)))
    tensor = torch.from_numpy(scaled)[None, None]
    average = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(tensor, (pre_avg, 0), mode="replicate"),
                                             pre_avg + 1, 1)[0, 0].numpy()
    peak = torch.nn.functional.max_pool1d(torch.nn.functional.pad(tensor, (pre_max, post_max), mode="replicate"),
                                          pre_max + post_max + 1, 1)[0, 0].numpy()
    margin = 0.1 / max(sensitivity, 1e-3)
    frames = np.nonzero((scaled >= peak) & (scaled >= average + margin) & (scaled > margin))[0]
    gap = max(1, int(round(combine * frame_rate)))
    kept = []
    for frame in frames:
        if not kept or frame - kept[-1] >= gap:
            kept.append(int(frame))
    return np.asarray(kept, dtype=np.int64)


def around(values: np.ndarray, frame: int) -> float:
    """The highest value within two frames of one."""
    return float(values[max(0, frame - 2):frame + 3].max())


def _bands(centres: np.ndarray, low: float, high: float) -> np.ndarray:
    return np.nonzero((centres >= low) & (centres < high))[0]


def drum_analysis(samples: np.ndarray, rate: int, sensitivity: float = 1.0) -> dict:
    """Kick, snare, hi-hat, percussive and note onsets with their activations, at 100 frames a second.

    Args:
        samples: Mono float samples.
        rate: Their sample rate.
        sensitivity: ``1`` = default; higher finds quieter hits.

    Returns:
        ``{"rate": frames per second, "activations": {kind: array}, "frames": {kind: frame indices},
        "harmonic": [bands, frames] log harmonic spectrum, "centres": band centres in hertz}``.
    """
    from .beat_tracker import resample

    wave, _ = resample(samples, rate, DRUM_RATE)
    window = torch.hann_window(DRUM_WINDOW)
    magnitude = torch.stft(wave.float(), DRUM_WINDOW, DRUM_HOP, DRUM_WINDOW, window, center=True,
                           pad_mode="constant", onesided=True, return_complex=True).abs()
    filters, centres = _log_filterbank(DRUM_WINDOW, DRUM_RATE)
    spec = (magnitude.T @ filters).T
    harmonic = _median(spec, HARMONIC_SPAN, 1)
    percussive = _median(spec, PERCUSSIVE_SPAN, 0)
    total = harmonic.pow(2) + percussive.pow(2) + 1e-12
    perc = torch.log1p(spec * percussive.pow(2) / total)
    harm = torch.log1p(spec * harmonic.pow(2) / total)
    frame_rate = DRUM_RATE / DRUM_HOP
    # The lag reaches back to where the window falls under half its peak, one frame at this hop.
    lag = max(1, int(round((DRUM_WINDOW / 2 - DRUM_WINDOW / 4) / DRUM_HOP)))
    kick = _superflux(perc, _bands(centres, *KICK_BAND), lag)
    body = _superflux(perc, _bands(centres, *SNARE_BODY), lag)
    noise = _superflux(perc, _bands(centres, *SNARE_NOISE), lag)
    hat = _superflux(perc, _bands(centres, *HAT_BAND), lag)
    every = _superflux(perc, np.arange(len(centres)), lag)
    notes = _superflux(harm, _bands(centres, *NOTE_BAND), lag)

    def norm(a):
        return a / (np.percentile(a, 99.5) + 1e-12) if len(a) else a

    kick_n, body_n, noise_n, hat_n, every_n = norm(kick), norm(body), norm(noise), norm(hat), norm(every)
    snare_n = 0.65 * noise_n + 0.35 * body_n
    onsets = _pick(every_n, frame_rate, sensitivity / PERCUSSIVE_MARGIN)
    level = CLASS_LEVEL / max(sensitivity, 1e-3)

    # Each percussive hit is named by the bands its transient carries; one hit may be several drums.
    frames = {
        "kick": np.asarray([f for f in onsets if around(kick_n, f) >= level], dtype=np.int64),
        "snare": np.asarray([f for f in onsets if around(snare_n, f) >= level
                             and around(noise_n, f) >= 0.6 * around(kick_n, f)], dtype=np.int64),
        "hi-hat": np.asarray([f for f in onsets if around(hat_n, f) >= level
                              and around(hat_n, f) >= 1.1 * around(noise_n, f)], dtype=np.int64),
        "percussion": onsets,
        "notes": _pick(norm(notes), frame_rate, sensitivity / PERCUSSIVE_MARGIN, combine=0.08),
    }
    activations = {"kick": kick_n, "snare": snare_n, "hi-hat": hat_n, "percussion": every_n, "notes": norm(notes)}
    return {"rate": frame_rate, "activations": activations, "frames": frames, "harmonic": harm.numpy(),
            "centres": centres}


def _chroma(harmonic: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """``[12, frames]`` pitch-class energy folded from the harmonic bands between 80 and 5000 Hz."""
    rows = _bands(centres, *NOTE_BAND)
    pitch = np.mod(np.round(12.0 * np.log2(centres[rows] / 440.0)) + 9, 12).astype(int)
    out = np.zeros((12, harmonic.shape[1]))
    for row, cls in zip(rows, pitch):
        out[cls] += harmonic[row]
    return out


def beat_features(beats: np.ndarray, drums: dict, energy_db: np.ndarray, energy_rate: float,
                  duration: float) -> np.ndarray:
    """One unit vector per beat of timbre, pitch classes and loudness, centred over the song.

    Args:
        beats: Beat times.
        drums: From :func:`drum_analysis`.
        energy_db: Loudness in decibels per energy frame.
        energy_rate: Energy frames per second.
        duration: Seconds.

    Returns:
        ``[beats, features]``.
    """
    rate = drums["rate"]
    harmonic = drums["harmonic"]
    timbre = harmonic[np.linspace(0, harmonic.shape[0] - 1, 40).astype(int)]
    chroma = _chroma(harmonic, drums["centres"])
    features = []
    for a, b in zip(beats, np.append(beats[1:], duration)):
        f0, f1 = int(a * rate), max(int(a * rate) + 1, int(b * rate))
        t = timbre[:, f0:f1].mean(1)
        c = chroma[:, f0:f1].mean(1)
        e0, e1 = int(a * energy_rate), max(int(a * energy_rate) + 1, int(b * energy_rate))
        loud = energy_db[e0:e1].mean() if e0 < len(energy_db) else energy_db[-1]
        features.append(np.concatenate([t / (np.linalg.norm(t) + 1e-9), c / (np.linalg.norm(c) + 1e-9),
                                        [loud / 20.0]]))
    feats = np.asarray(features)
    feats = feats - feats.mean(0)
    return feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)


def find_sections(beats: np.ndarray, downbeats: np.ndarray, drums: dict, energy_db: np.ndarray,
                  energy_rate: float, duration: float, beats_per_bar: int) -> list[Section]:
    """Sections split at bar lines where the music changes most, lettered by likeness.

    Args:
        beats: Beat times.
        downbeats: Downbeat times.
        drums: From :func:`drum_analysis`.
        energy_db: Loudness in decibels per energy frame.
        energy_rate: Energy frames per second.
        duration: Seconds.
        beats_per_bar: Beats in a bar.

    Returns:
        The sections, covering the whole stretch.
    """
    if len(beats) < 2 * NOVELTY_BEATS:
        return [Section(0.0, round(duration, 3), "A", "steady")]
    unit = beat_features(beats, drums, energy_db, energy_rate, duration)
    ssm = unit @ unit.T
    half = NOVELTY_BEATS
    grid = np.arange(-half, half) + 0.5
    taper = np.exp(-0.5 * (grid / (half / 2.0)) ** 2)
    kernel = np.sign(grid)[:, None] * np.sign(grid)[None, :] * taper[:, None] * taper[None, :]
    padded = np.pad(ssm, half, mode="edge")
    novelty = np.array([np.sum(padded[i:i + 2 * half, i:i + 2 * half] * kernel) for i in range(len(beats))])
    novelty = np.maximum(novelty, 0.0)
    down_index = sorted({int(np.argmin(np.abs(beats - d))) for d in downbeats})
    if not down_index:
        down_index = list(range(0, len(beats), max(1, beats_per_bar)))
    least = MIN_SECTION_BARS * max(1, beats_per_bar)
    candidates = sorted(down_index, key=lambda i: -novelty[i])
    floor = np.percentile(novelty[down_index], 70) if len(down_index) > 3 else 0.0
    chosen = []
    for index in candidates:
        if novelty[index] < floor or index < least // 2 or len(beats) - index < least // 2:
            continue
        if all(abs(index - c) >= least for c in chosen):
            chosen.append(index)
    bounds = [0.0] + sorted(float(beats[i]) for i in chosen) + [duration]
    spans = list(zip(bounds, bounds[1:]))
    means, levels_db = [], []
    for a, b in spans:
        inside = (beats >= a) & (beats < b)
        means.append(unit[inside].mean(0) if inside.any() else np.zeros(unit.shape[1]))
        e0, e1 = int(a * energy_rate), max(int(a * energy_rate) + 1, int(b * energy_rate))
        levels_db.append(float(energy_db[e0:e1].mean()) if e0 < len(energy_db) else float(energy_db[-1]))
    labels, prototypes = [], []
    for mean in means:
        norm = mean / (np.linalg.norm(mean) + 1e-9)
        scores = [float(norm @ p) for p in prototypes]
        if scores and max(scores) >= SAME_SECTION:
            labels.append(chr(ord("A") + int(np.argmax(scores))))
        else:
            prototypes.append(norm)
            labels.append(chr(ord("A") + min(25, len(prototypes) - 1)))
    levels = np.asarray(levels_db)
    low, high = np.percentile(levels, 30), np.percentile(levels, 75)
    kicks = drums["frames"]["kick"] / drums["rate"]
    sections = []
    for n, ((a, b), label, level_db) in enumerate(zip(spans, labels, levels)):
        level = "quiet" if level_db < low - 0.5 else "loud" if level_db > high + 0.5 else "steady"
        sections.append(Section(round(a, 3), round(b, 3), label, level))
    for n in range(1, len(sections)):
        before, after = sections[n - 1], sections[n]
        rise = levels[n] - levels[n - 1]
        density_before = np.sum((kicks >= before.start) & (kicks < before.end)) / max(before.end - before.start, 1e-6)
        density_after = np.sum((kicks >= after.start) & (kicks < after.end)) / max(after.end - after.start, 1e-6)
        if rise >= 3.0 and after.level == "loud" and density_after >= 1.3 * max(density_before, 1e-6):
            after.drop = True
            before.build = before.level != "loud"
    return sections


def analyse(audio: dict, fps: float, beats_per_bar: int = 0, tracker: str = "spectral flux",
            sensitivity: float = 1.0, octave: str = "as tracked") -> Beats:
    """The beat map of a track.

    Args:
        audio: A ComfyUI audio.
        fps: Video frames per second.
        beats_per_bar: Beats in one bar, or ``0`` to count them from the downbeats found.
        tracker: An entry of :data:`TRACKERS`.
        sensitivity: ``1`` = default drum hit sensitivity; higher finds quieter hits.
        octave: An entry of :data:`OCTAVES`.

    Returns:
        The analysis.

    Raises:
        ModelUnavailable: A network tracker's checkpoint is absent and ``features.network`` is off.
    """
    samples, rate = mono(audio)
    duration = len(samples) / float(rate)
    log_mel, band_hz = _mel_frames(samples, rate)
    frame_rate = ANALYSIS_RATE / HOP
    envelope = onset_envelope(log_mel)
    curves = {}
    resampler = ""
    if tracker in ("beat this", "beat this small"):
        from .beat_tracker import track

        found = track(samples, rate, tracker)
        beat_times, down_times = found.beats, found.downbeats
        if octave == "one tempo":
            beat_times = one_tempo(beat_times, down_times)
        resampler = found.resampler
        frames = int(math.floor(duration * fps))
        curves["beat"] = per_frame(found.beat_activation, found.fps, fps, frames, reduce=np.max)
        curves["downbeat"] = per_frame(found.downbeat_activation, found.fps, fps, frames, reduce=np.max)
        numbers = beat_numbers(beat_times, down_times)
        bar = int(beats_per_bar) if int(beats_per_bar) > 0 else meter(numbers)
        tempo = 60.0 / float(np.median(np.diff(beat_times))) if len(beat_times) > 1 else PRIOR_BPM
    else:
        bar = int(beats_per_bar) if int(beats_per_bar) > 0 else 4
        bass = onset_envelope(log_mel, np.nonzero(band_hz <= BASS_HZ)[0])
        tempo = estimate_tempo(envelope, frame_rate)
        beat_frames = track_beats(envelope, frame_rate, tempo)
        down_frames = pick_downbeats(beat_frames, bass, bar)
        beat_times, down_times = beat_frames / frame_rate, down_frames / frame_rate
        numbers = beat_numbers(beat_times, down_times)
    power = np.mean(10.0 ** (log_mel / 10.0), axis=0)
    energy_db = 10.0 * np.log10(power + 1e-12)
    frames = int(math.floor(duration * fps))
    drums = drum_analysis(samples, rate, sensitivity)
    local, tempo_map = tempo_curve(np.asarray(beat_times))
    result = Beats(
        times=np.round(beat_times, 4).tolist(),
        downbeats=np.round(down_times, 4).tolist(),
        tempo=round(float(tempo), 2),
        duration=round(duration, 4),
        fps=float(fps),
        beats_per_bar=int(bar),
        energy=per_frame(np.sqrt(power), frame_rate, fps, frames),
        onset=per_frame(drums["activations"]["percussion"], drums["rate"], fps, frames, reduce=np.max),
        tracker=tracker,
        numbers=numbers,
        local_tempo=local,
        tempo_map=tempo_map,
        resampler=resampler,
    )
    for kind in HIT_KINDS:
        if kind != "percussion":
            curves[kind] = per_frame(drums["activations"][kind], drums["rate"], fps, frames, reduce=np.max)
    linear = 10.0 ** (log_mel / 10.0)
    for name, (low, high) in BANDS.items():
        rows = np.nonzero((band_hz >= low) & (band_hz < high))[0]
        if rows.size:
            curves[name] = per_frame(np.sqrt(np.mean(linear[rows], axis=0)), frame_rate, fps, frames)
    result.curves = curves
    hits = {}
    for kind in HIT_KINDS:
        activation = drums["activations"][kind]
        entries = []
        for frame in drums["frames"][kind]:
            seconds = frame / drums["rate"]
            _, divisor = result.snap(seconds)
            entries.append((round(float(seconds), 3), round(min(1.0, around(activation, frame)), 3), divisor))
        hits[kind] = entries
    result.hits = hits
    result.sections = find_sections(np.asarray(beat_times), np.asarray(down_times), drums, energy_db, frame_rate,
                                    duration, bar)
    return result


def _times(values: list[float], limit: int) -> str:
    shown = ", ".join(f"{t:.2f}" for t in values[:limit])
    return shown + (f" and {len(values) - limit} more" if len(values) > limit else "")


def sections(beats: Beats) -> list[tuple[float, float, str]]:
    """The track's sections as ``(start, end, level)``.

    Args:
        beats: The analysis.

    Returns:
        ``(start, end, level)`` in seconds, in order.
    """
    return [(round(s.start, 2), round(s.end, 2), s.level) for s in beats.sections]


def hits(beats: Beats, most: int = 8) -> list[float]:
    """The strongest percussive hits, at least a beat apart.

    Args:
        beats: The analysis.
        most: How many to keep.

    Returns:
        Times in seconds, rising.
    """
    found = sorted(beats.hits.get("percussion", []), key=lambda hit: -hit[1])
    gap = 60.0 / max(beats.tempo, 1e-6)
    kept: list[float] = []
    for seconds, strength, _ in found:
        if strength < 0.6 or len(kept) >= most:
            break
        if all(abs(seconds - k) >= gap for k in kept):
            kept.append(seconds)
    return sorted(round(k, 2) for k in kept)


def brief(beats: Beats) -> str:
    """The track as plain lines for a language model: tempo, bars, sections, drops and the strongest hits.

    Args:
        beats: The analysis.

    Returns:
        The text.
    """
    lines = [f"Music: {beats.duration:.1f} seconds at {beats.tempo:.0f} BPM, {beats.beats_per_bar} beats to a bar; "
             f"one beat is {60.0 / max(beats.tempo, 1e-6):.3f} seconds and one bar {beats.bar_seconds:.2f} seconds."]
    if len(beats.tempo_map) > 1:
        lines.append("Tempo changes: " + "; ".join(f"{bpm:.0f} BPM from {t:.2f} s" for t, bpm in beats.tempo_map) + ".")
    if beats.downbeats:
        lines.append(f"Bars start at {_times(beats.downbeats, 40)} seconds.")
    if beats.sections:
        lines.append("Sections: " + "; ".join(
            f"{s.start:.2f} to {s.end:.2f} s part {s.label}, {s.level}" + (", a drop" if s.drop else "")
            + (", building" if s.build else "") for s in beats.sections) + ".")
        drops = [s.start for s in beats.sections if s.drop]
        if drops:
            lines.append(f"The music drops at {_times(drops, 6)} seconds.")
    strong = hits(beats)
    if strong:
        lines.append(f"The strongest hits are at {_times(strong, 8)} seconds.")
    return "\n".join(lines)


#: Lane colours of each hit kind on the plot.
HIT_COLOURS = {"kick": (236, 120, 72), "snare": (236, 206, 92), "hi-hat": (120, 200, 236),
               "notes": (180, 140, 236)}

#: Fill of each section level on the plot.
LEVEL_FILLS = {"quiet": (24, 28, 38), "steady": (30, 36, 50), "loud": (44, 40, 62)}


def plot(beats: Beats, width: int = 1280, height: int = 300) -> torch.Tensor:
    """A strip showing sections, loudness, beats, bar lines and one lane per drum hit kind over time.

    Args:
        beats: The analysis.
        width: Picture width.
        height: Picture height.

    Returns:
        An IMAGE tensor ``[1, height, width, 3]``.
    """
    from PIL import Image, ImageDraw

    picture = Image.new("RGB", (width, height), (18, 20, 26))
    draw = ImageDraw.Draw(picture)
    span = max(beats.duration, 1e-6)
    lanes = [kind for kind in HIT_COLOURS if beats.hits.get(kind)]
    lane_h = 12
    base = height - 18 - lane_h * len(lanes)

    def x_of(seconds: float) -> int:
        return int(seconds / span * (width - 1))

    for section in beats.sections:
        draw.rectangle([x_of(section.start), 0, x_of(section.end), base], fill=LEVEL_FILLS.get(section.level))
        mark = section.label + (" drop" if section.drop else "")
        draw.text((x_of(section.start) + 3, 20), mark, fill=(200, 200, 215))
    count = len(beats.energy)
    for frame in range(count):
        x = int(frame / max(1, count) * (width - 1))
        top = base - int(beats.energy[frame] * (base - 34))
        draw.line([(x, base), (x, top)], fill=(52, 92, 140))
    for seconds in beats.times:
        draw.line([(x_of(seconds), base - 18), (x_of(seconds), base)], fill=(210, 210, 220))
    for seconds in beats.downbeats:
        draw.line([(x_of(seconds), 34), (x_of(seconds), base)], fill=(232, 88, 88), width=2)
    for lane, kind in enumerate(lanes):
        y = base + 2 + lane * lane_h
        for seconds, strength, _ in beats.hits[kind]:
            reach = max(1, int(strength * (lane_h - 3)))
            draw.line([(x_of(seconds), y + lane_h - 2 - reach), (x_of(seconds), y + lane_h - 2)],
                      fill=HIT_COLOURS[kind])
        draw.text((4, y), kind, fill=HIT_COLOURS[kind])
    step = 10 if span > 40 else 5 if span > 12 else 1
    for mark in range(0, int(span) + 1, step):
        draw.text((x_of(mark) + 2, height - 15), f"{mark}s", fill=(150, 150, 160))
    draw.text((8, 6), f"{beats.tempo:.1f} BPM, {len(beats.times)} beats, {beats.beats_per_bar} to a bar, "
                      f"{len(beats.sections)} sections", fill=(230, 230, 235))
    array = np.asarray(picture, dtype=np.float32) / 255.0
    return torch.from_numpy(array)[None]
