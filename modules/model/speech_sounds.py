"""The sounds of speech heard in a recording, each with its moment, by a wav2vec 2.0 network run through ComfyUI's own.

Sounds are written in the International Phonetic Alphabet, whatever the language.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

from .. import log
from . import NETWORK_FEATURE, ModelUnavailable, checkpoint_shapes, fetch_file, model_directories, model_file_path, model_files, network_enabled

__all__ = ["CHECKPOINTS", "FOLDER", "RATE", "heard", "offered", "resolve"]

logger = log.get_logger("speech_sounds")

#: ``folder_paths`` key, and the directory it names under ``models``.
FOLDER = "audio_encoders"

#: Checkpoints a run can fetch, by the filename each is kept under: its repository, its name there and the revision.
CHECKPOINTS = {
    "wav2vec2-lv-60-espeak-cv-ft.safetensors": ("facebook/wav2vec2-lv-60-espeak-cv-ft", "model.safetensors", "0c380a877907192512147c466ead03055f200cad"),
}

#: Samples a second it listens at, and samples from one answer to the next.
RATE, HOP = 16000, 320

#: Seconds listened to at once, and heard again on either side of them.
SPAN, OVERLAP = 30.0, 1.0

#: Recordings whose sounds are kept.
KEPT = 6

#: Ids that are no sound.
QUIET = 4

_kept: OrderedDict = OrderedDict()


@lru_cache(maxsize=1)
def _names() -> list[str]:
    return (Path(__file__).parent.parent / "data" / "speech" / "sounds.txt").read_text(encoding="utf-8").split("\n")[:-1]


def _fits(path) -> bool:
    """Whether a file is a network that answers with these sounds."""
    head = checkpoint_shapes(path).get("lm_head.weight")
    return bool(head) and tuple(head) == (len(_names()), 1024)


def offered() -> list[str]:
    """What the menu lists: what is on disk, then what a run could fetch."""
    found = []
    for name in model_files(FOLDER, suffixes=(".safetensors",)):
        path = model_file_path(FOLDER, name)
        if path is not None and _fits(path):
            found.append(name)
    held = {Path(name).name for name in found}
    return found + [name for name in CHECKPOINTS if name not in held]


def resolve(name: str) -> Path:
    """Find a checkpoint, fetching it where that is allowed.

    Raises:
        ModelUnavailable: It is not on disk and could not be fetched.
    """
    found = model_file_path(FOLDER, name)
    if found is not None:
        return found
    base, directories = Path(str(name)).name, model_directories(FOLDER)
    source = CHECKPOINTS.get(base)
    if source is None:
        raise ModelUnavailable(f"The speech model {name} was not found. Put it in ComfyUI/models/{FOLDER}.")
    by_hand = (f"Download {source[1]} from https://huggingface.co/{source[0]}/tree/{source[2]} and save it as ComfyUI/models/{FOLDER}/{base}.")
    if network_enabled() and directories:
        return fetch_file(source[0], source[1], directories[0], saved_as=base, revision=source[2], what=f"The speech model {base}", advice=by_hand)
    raise ModelUnavailable(f"The speech model {base} was not found. {by_hand} Setting {NETWORK_FEATURE}: true in config.yaml fetches its 1.3 GB from "
                           "Hugging Face on first use instead.")


def heard(waveform, rate: int, name: str, step=None) -> list[tuple[float, str, float]]:
    """The sounds in a recording.

    Args:
        waveform: ``(channels, samples)``.
        rate: Its samples a second.
        name: A name from :func:`offered`.
        step: Called between portions of work.

    Returns:
        ``(seconds, sound, sureness)`` of each, in order.

    Raises:
        ModelUnavailable: The network is not there.
    """
    import comfy.audio_encoders.audio_encoders as encoders
    import comfy.model_management
    import comfy.utils
    import torch
    import torchaudio

    path = resolve(name)
    wave = torchaudio.functional.resample(waveform.detach().float().cpu().mean(0, keepdim=True), int(rate), RATE)[0]
    if len(wave) < 400 or float(wave.abs().max()) < 1e-5:
        return []
    key = (str(path), hashlib.sha256(wave.numpy().tobytes()).hexdigest())
    if key in _kept:
        _kept.move_to_end(key)
        return list(_kept[key])
    held = comfy.utils.load_torch_file(str(path), safe_load=True)
    weight, bias = held.pop("lm_head.weight").float(), held.pop("lm_head.bias").float()
    encoder = encoders.load_audio_encoder_from_sd(held)
    del held
    # One loudness for the whole recording, however many portions it is heard in.
    wave = (wave - wave.mean()) / wave.std().clamp_min(1e-6)
    span, side = int(SPAN * RATE), int(OVERLAP * RATE)
    likely = []
    with torch.inference_mode():
        for begin in range(0, len(wave), span):
            first = max(0, begin - side)
            piece = wave[first:begin + span + side]
            if len(piece) < 400:
                break
            told = encoder.encode_audio(piece[None, None], RATE)["encoded_audio"][0].float()
            scores = torch.nn.functional.linear(told, weight.to(told.device), bias.to(told.device)).softmax(-1).cpu()
            skip = (begin - first) // HOP
            likely.append(scores[skip:skip + span // HOP])
            if step is not None:
                step()
    del encoder
    comfy.model_management.soft_empty_cache()
    likely = torch.cat(likely)
    sure, best = likely.max(-1)
    out, names, at = [], _names(), 0
    best_, sure_ = best.tolist(), sure.tolist()
    while at < len(best_):
        end = at
        while end < len(best_) and best_[end] == best_[at]:
            end += 1
        if best_[at] >= QUIET:
            share = sure_[at:end]
            middle = sum(index * each for index, each in zip(range(at, end), share)) / sum(share)
            out.append(((middle * HOP + 200) / RATE, names[best_[at]], max(share)))
        at = end
    _kept[key] = tuple(out)
    while len(_kept) > KEPT:
        _kept.popitem(last=False)
    logger.info("heard %d sounds in %.1f seconds", len(out), len(wave) / RATE)
    return out
