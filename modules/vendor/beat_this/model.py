"""The Beat This! network, its log mel front end, chunked inference and minimal peak picking.

Module names follow upstream so its state dict loads unchanged. Spectrograms are ``(frames, 128)``
at 50 frames a second; logits are one per frame.
"""

from __future__ import annotations

import math
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

#: Sample rate, hop and window of the spectrogram the network reads.
SAMPLE_RATE = 22050
HOP = 441
N_FFT = 1024
FPS = 50

#: Frames one forward pass reads, and frames trimmed from each side of its answer.
CHUNK = 1500
BORDER = 6

#: Base of the rotary position frequencies.
ROTARY_THETA = 10000.0


def rotary_frequencies(dim: int) -> torch.Tensor:
    """Rotary inverse frequencies for a head of ``dim`` channels."""
    return 1.0 / (ROTARY_THETA ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))


class RotaryEmbedding(nn.Module):
    """Interleaved rotary position embedding over the sequence axis of ``(..., seq, dim)``."""

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("inv_freq", rotary_frequencies(dim), persistent=False)

    def rotate(self, t: torch.Tensor) -> torch.Tensor:
        seq = t.shape[-2]
        positions = torch.arange(seq, device=t.device, dtype=self.inv_freq.dtype)
        freqs = positions[:, None] * self.inv_freq[None, :]
        freqs = freqs.repeat_interleave(2, dim=-1)
        pairs = t.unflatten(-1, (-1, 2))
        rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).flatten(-2)
        return (t * freqs.cos() + rotated * freqs.sin()).to(t.dtype)


class RMSNorm(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        self.scale = size ** 0.5
        self.gamma = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return F.normalize(x, dim=-1) * self.scale * self.gamma


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        inner = int(dim * mult)
        self.net = nn.Sequential(RMSNorm(dim), nn.Linear(dim, inner), nn.GELU(), nn.Dropout(0.0),
                                 nn.Linear(inner, dim), nn.Dropout(0.0))

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dim_head: int, rotary: RotaryEmbedding):
        super().__init__()
        self.heads = heads
        self.rotary = rotary
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, heads * dim_head * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads)
        self.to_out = nn.Sequential(nn.Linear(heads * dim_head, dim, bias=False), nn.Dropout(0.0))

    def forward(self, x):
        x = self.norm(x)
        batch, seq, _ = x.shape
        q, k, v = self.to_qkv(x).view(batch, seq, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        q, k = self.rotary.rotate(q), self.rotary.rotate(k)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out * self.to_gates(x).permute(0, 2, 1)[..., None].sigmoid()
        return self.to_out(out.permute(0, 2, 1, 3).reshape(batch, seq, -1))


class Transformer(nn.Module):
    def __init__(self, dim: int, depth: int, heads: int, dim_head: int, ff_mult: int, rotary: RotaryEmbedding):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.ModuleList([Attention(dim, heads, dim_head, rotary), FeedForward(dim, ff_mult)])
            for _ in range(depth))
        self.norm = RMSNorm(dim)

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class PartialFTTransformer(nn.Module):
    """Attention and feed-forward across frequencies, then across time, on ``(b, c, f, t)``."""

    def __init__(self, dim: int, dim_head: int, rotary: RotaryEmbedding):
        super().__init__()
        heads = dim // dim_head
        self.attnF = Attention(dim, heads, dim_head, rotary)
        self.ffF = FeedForward(dim)
        self.attnT = Attention(dim, heads, dim_head, rotary)
        self.ffT = FeedForward(dim)

    def forward(self, x):
        b, c, f, t = x.shape
        x = x.permute(0, 3, 2, 1).reshape(b * t, f, c)
        x = x + self.attnF(x)
        x = x + self.ffF(x)
        x = x.reshape(b, t, f, c).permute(0, 2, 1, 3).reshape(b * f, t, c)
        x = x + self.attnT(x)
        x = x + self.ffT(x)
        return x.reshape(b, f, t, c).permute(0, 3, 1, 2)


class _Transpose(nn.Module):
    def forward(self, x):
        return x.transpose(1, 2)


class _AddChannel(nn.Module):
    def forward(self, x):
        return x[:, None]


class _Concat(nn.Module):
    def forward(self, x):
        b, c, f, t = x.shape
        return x.permute(0, 3, 1, 2).reshape(b, t, c * f)


class SumHead(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.beat_downbeat_lin = nn.Linear(dim, 2)

    def forward(self, x):
        both = self.beat_downbeat_lin(x).float()
        beat, downbeat = both[..., 0], both[..., 1]
        return beat + downbeat, downbeat


class Head(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.beat_downbeat_lin = nn.Linear(dim, 2)

    def forward(self, x):
        both = self.beat_downbeat_lin(x).float()
        return both[..., 0], both[..., 1]


class BeatThis(nn.Module):
    """The Beat This! network: ``(b, frames, 128)`` log mel in, beat and downbeat logits out."""

    def __init__(self, spect_dim: int = 128, transformer_dim: int = 512, ff_mult: int = 4, n_layers: int = 6,
                 head_dim: int = 32, stem_dim: int = 32, sum_head: bool = True, partial_transformers: bool = True):
        super().__init__()
        rotary = RotaryEmbedding(head_dim)
        stem = nn.Sequential(OrderedDict(
            rearrange_tf=_Transpose(),
            bn1d=nn.BatchNorm1d(spect_dim),
            add_channel=_AddChannel(),
            conv2d=nn.Conv2d(1, stem_dim, kernel_size=(4, 3), stride=(4, 1), padding=(0, 1), bias=False),
            bn2d=nn.BatchNorm2d(stem_dim),
            activation=nn.GELU(),
        ))
        bands = spect_dim // 4
        dim = stem_dim
        blocks = []
        for _ in range(3):
            blocks.append(nn.Sequential(OrderedDict(
                partial=PartialFTTransformer(dim, head_dim, rotary) if partial_transformers else nn.Identity(),
                conv2d=nn.Conv2d(dim, dim * 2, kernel_size=(2, 3), stride=(2, 1), padding=(0, 1), bias=False),
                norm=nn.BatchNorm2d(dim * 2),
                activation=nn.GELU(),
            )))
            dim *= 2
            bands //= 2
        self.frontend = nn.Sequential(OrderedDict(
            stem=stem, blocks=nn.Sequential(*blocks), concat=_Concat(), linear=nn.Linear(dim * bands, transformer_dim)))
        self.transformer_blocks = Transformer(transformer_dim, n_layers, transformer_dim // head_dim, head_dim,
                                              ff_mult, rotary)
        self.task_heads = SumHead(transformer_dim) if sum_head else Head(transformer_dim)

    def forward(self, x):
        return self.task_heads(self.transformer_blocks(self.frontend(x)))


def _hz_to_mel(freq: float) -> float:
    """Slaney mel of a frequency in hertz."""
    if freq >= 1000.0:
        return 15.0 + math.log(freq / 1000.0) / (math.log(6.4) / 27.0)
    return freq / (200.0 / 3.0)


def mel_filters(n_freqs: int, f_min: float, f_max: float, n_mels: int, sample_rate: int) -> torch.Tensor:
    """``(n_freqs, n_mels)`` triangular Slaney mel filters, not area normalised."""
    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs)
    mels = torch.linspace(_hz_to_mel(f_min), _hz_to_mel(f_max), n_mels + 2)
    freqs = (200.0 / 3.0) * mels
    log_region = mels >= 15.0
    freqs[log_region] = 1000.0 * torch.exp((math.log(6.4) / 27.0) * (mels[log_region] - 15.0))
    diff = freqs[1:] - freqs[:-1]
    slopes = freqs[None, :] - all_freqs[:, None]
    return torch.minimum(-slopes[:, :-2] / diff[:-1], slopes[:, 2:] / diff[1:]).clamp_min(0.0)


def log_mel(samples: torch.Tensor) -> torch.Tensor:
    """The ``(frames, 128)`` log mel spectrogram of mono samples at :data:`SAMPLE_RATE`."""
    samples = samples.float()
    window = torch.hann_window(N_FFT, device=samples.device)
    spec = torch.stft(samples, N_FFT, HOP, N_FFT, window, center=True, pad_mode="reflect", normalized=True,
                      onesided=True, return_complex=True).abs()
    filters = mel_filters(N_FFT // 2 + 1, 30.0, 11000.0, 128, SAMPLE_RATE).to(samples.device)
    return torch.log1p(1000.0 * (spec.T @ filters))


def _chunks(spect: torch.Tensor):
    """Chunks of :data:`CHUNK` frames overlapping by :data:`BORDER`, the last aligned to the end."""
    total = spect.shape[0]
    starts = np.arange(-BORDER, total - BORDER, CHUNK - 2 * BORDER)
    if total > CHUNK - 2 * BORDER:
        starts[-1] = total - (CHUNK - BORDER)
    chunks = []
    for start in starts:
        piece = spect[max(start, 0):min(start + CHUNK, total)]
        left, right = max(0, -start), max(0, min(BORDER, start + CHUNK - total))
        chunks.append(F.pad(piece, (0, 0, left, right)) if left or right else piece)
    return chunks, starts


@torch.inference_mode()
def frame_logits(network: BeatThis, spect: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Beat and downbeat logits for every frame of a spectrogram, earlier chunks kept where chunks overlap.

    Args:
        network: The network, on the spectrogram's device.
        spect: ``(frames, 128)`` from :func:`log_mel`.

    Returns:
        ``(beat, downbeat)``, each ``(frames,)`` float32.
    """
    chunks, starts = _chunks(spect)
    total = spect.shape[0]
    beat = torch.full((total,), -1000.0, device=spect.device)
    downbeat = torch.full((total,), -1000.0, device=spect.device)
    for start, chunk in reversed(list(zip(starts, chunks))):
        b, d = network(chunk[None])
        b, d = b[0, BORDER:-BORDER], d[0, BORDER:-BORDER]
        first = start + BORDER
        last = min(first + b.shape[0], total)
        beat[first:last] = b[:last - first].float()
        downbeat[first:last] = d[:last - first].float()
    return beat, downbeat


def _deduplicate(peaks: np.ndarray, width: int = 1) -> np.ndarray:
    """Runs of peak frames no more than ``width`` apart replaced by their mean."""
    out = []
    it = iter(int(p) for p in peaks)
    try:
        p = next(it)
    except StopIteration:
        return np.array(out)
    count = 1
    for p2 in it:
        if p2 - p <= width:
            count += 1
            p += (p2 - p) / count
        else:
            out.append(p)
            p, count = p2, 1
    out.append(p)
    return np.array(out)


def minimal_peaks(beat: torch.Tensor, downbeat: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Beat and downbeat times in seconds: logit maxima within 70 ms above 0, downbeats moved onto beats.

    Args:
        beat: Beat logits per frame.
        downbeat: Downbeat logits per frame.

    Returns:
        ``(beats, downbeats)`` in seconds.
    """
    logits = torch.stack([beat, downbeat]).float()
    peaks = logits.masked_fill(logits != F.max_pool1d(logits[:, None], 7, 1, 3)[:, 0], -1000) > 0
    beat_frames = _deduplicate(torch.nonzero(peaks[0]).cpu().numpy()[:, 0])
    down_frames = _deduplicate(torch.nonzero(peaks[1]).cpu().numpy()[:, 0])
    beat_times = beat_frames / FPS
    down_times = down_frames / FPS
    if len(beat_times):
        for i, d in enumerate(down_times):
            down_times[i] = beat_times[int(np.argmin(np.abs(beat_times - d)))]
    return beat_times, np.unique(down_times)
