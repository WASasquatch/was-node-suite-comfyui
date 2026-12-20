"""Beats and downbeats of a song from the Beat This! network, with its per-frame beat and downbeat probabilities.

Audio is mono float samples; times are seconds; activations are 50 per second.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import torch

from .. import log
from ..model import managed_module, published_checkpoint

__all__ = ["CHECKPOINTS", "FEATURE", "FOLDER", "REPO_ID", "Tracked", "resample", "track"]

logger = log.get_logger("media.beat_tracker")

#: Config key of the feature group the beat nodes are gated on.
FEATURE = "features.audio"

#: ``folder_paths`` model folder searched for the checkpoints.
FOLDER = "beat_tracking"

#: Repository publishing the weights and the directory inside it.
REPO_ID = "WAS/was-node-suite-weights"
SUBFOLDER = "beat_tracking"

#: Checkpoint file of each tracker choice.
CHECKPOINTS = {
    "beat this": "beat_this_final0.safetensors",
    "beat this small": "beat_this_small0.safetensors",
}


@dataclass
class Tracked:
    """What the network found in one stretch of audio.

    Attributes:
        beats: Beat times, downbeats included.
        downbeats: Times of the beats that open a bar.
        beat_activation: Beat probability per network frame.
        downbeat_activation: Downbeat probability per network frame.
        fps: Network frames per second.
        resampler: ``soxr`` or ``sinc``, the route the audio took to the network's rate.
    """

    beats: np.ndarray
    downbeats: np.ndarray
    beat_activation: np.ndarray
    downbeat_activation: np.ndarray
    fps: float
    resampler: str


def resample(samples: np.ndarray, rate: int, target: int) -> tuple[torch.Tensor, str]:
    """Mono samples at ``target`` hertz, through soxr where it is installed, otherwise a Kaiser sinc.

    Args:
        samples: Mono float samples.
        rate: Their sample rate.
        target: The rate wanted.

    Returns:
        ``(samples, route)``, float32, with ``route`` ``soxr`` or ``sinc``.
    """
    if rate == target:
        return torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32)), "none"
    try:
        import soxr
    except ImportError:
        soxr = None
    if soxr is not None:
        out = soxr.resample(np.asarray(samples, dtype=np.float64), in_rate=rate, out_rate=target)
        return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32)), "soxr"
    import comfy.audio

    wave = torch.from_numpy(np.asarray(samples, dtype=np.float64))
    out = comfy.audio.resample(wave, int(rate), int(target), lowpass_filter_width=64, rolloff=0.95,
                               resampling_method="sinc_interp_kaiser", beta=14.769656459379492)
    return out.float(), "sinc"


def _build(filename: str):
    """Read a published checkpoint into a fresh network."""
    import comfy.utils
    from safetensors import safe_open

    from ..vendor.beat_this.model import BeatThis

    path = published_checkpoint(FOLDER, REPO_ID, filename, subfolder=SUBFOLDER, feature=FEATURE,
                                what="The Beat This! beat tracker")
    with safe_open(path, framework="pt") as handle:
        config = json.loads((handle.metadata() or {}).get("config") or "{}")
    state = comfy.utils.load_torch_file(path, safe_load=True)
    network = BeatThis(**config)
    missing, unexpected = network.load_state_dict(state, strict=False)
    missing = [key for key in missing if not key.endswith("num_batches_tracked")]
    if missing or unexpected:
        raise RuntimeError(
            f"{os.path.basename(path)} does not match the Beat This! network: {len(missing)} weights missing "
            f"({', '.join(missing[:3])}), {len(unexpected)} unexpected ({', '.join(unexpected[:3])}). Delete it from "
            f"models/{FOLDER} so the right file downloads again"
        )
    return network.float().eval()


def track(samples: np.ndarray, rate: int, tracker: str = "beat this") -> Tracked:
    """Run Beat This! over a whole song.

    Args:
        samples: Mono float samples.
        rate: Their sample rate.
        tracker: A key of :data:`CHECKPOINTS`.

    Returns:
        The beats, downbeats and activations.

    Raises:
        ModelUnavailable: The checkpoint is absent and ``features.network`` is off.
    """
    from ..vendor.beat_this import model as network_module

    filename = CHECKPOINTS[tracker]
    backend = managed_module(("beat_this", REPO_ID, filename), lambda: _build(filename), name="Beat This")
    device = backend.load()
    wave, route = resample(samples, rate, network_module.SAMPLE_RATE)
    spect = network_module.log_mel(wave.to(device))
    beat_logits, downbeat_logits = network_module.frame_logits(backend.model, spect)
    beats, downbeats = network_module.minimal_peaks(beat_logits, downbeat_logits)
    return Tracked(
        beats=np.asarray(beats, dtype=np.float64),
        downbeats=np.asarray(downbeats, dtype=np.float64),
        beat_activation=torch.sigmoid(beat_logits).cpu().numpy(),
        downbeat_activation=torch.sigmoid(downbeat_logits).cpu().numpy(),
        fps=float(network_module.FPS),
        resampler=route,
    )
