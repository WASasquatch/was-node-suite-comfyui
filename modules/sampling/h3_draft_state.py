"""MiniMax H3 draft states: a draft's starting noise and each step's clean estimate, saved and replayed.

Files hold ``noise`` (packed), ``sigmas`` and per step ``video.N`` and ``audio.N``, sound unscaled.
"""

from __future__ import annotations

import json
import math
import os
import re

from .. import log
from ..util import sandbox

__all__ = ["HOLDS", "SOUNDS", "Recorder", "Hold", "StoredNoise", "read", "state_files", "state_folder"]

logger = log.get_logger("sampling.h3_draft_state")

#: The name the wrappers are filed under on a model.
KEY = "was_h3_draft_state"

#: Folder under ComfyUI's output folder that state files are written to and listed from.
FOLDER = "h3_draft_states"

#: What the final run takes from the draft: everything, or broad shapes only.
HOLDS = ("full", "layout")

#: What the final run does with the sound while the hold lasts.
SOUNDS = ("hold", "free")

FORMAT = "was_h3_draft_state"
VERSION = 1


def state_folder() -> str:
    """The folder state files live in, created if missing."""
    import folder_paths

    folder = sandbox.resolve_write_file(folder_paths.get_output_directory(), FOLDER)
    os.makedirs(folder, exist_ok=True)
    return str(folder)


def state_files() -> list[str]:
    """State file names in :func:`state_folder`, newest first."""
    try:
        folder = state_folder()
        names = [n for n in os.listdir(folder) if n.endswith(".safetensors")]
    except OSError:
        return []
    return sorted(names, key=lambda n: os.path.getmtime(os.path.join(folder, n)), reverse=True)


def _audio_scale(model) -> float:
    """The scale a model's sampler carries sound at, ``1.0`` without sound."""
    scale = getattr(model, "audio_scale", None)
    return float(scale()) if callable(scale) else 1.0


def _sigma_of(sigma) -> float:
    """A call's noise level as a float."""
    return float(sigma.max()) if hasattr(sigma, "max") else float(sigma)


class Recorder:
    """Records a draft run's clean estimates and writes them when the run ends."""

    def __init__(self, prefix: str, node: str):
        self.prefix = prefix
        self.node = node
        self.steps: list[tuple] = []
        self.noise = None
        self.shapes = None
        self.written: str | None = None

    def wrapper(self, executor, guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask,
                disable_pbar):
        """Run a sampling pass with recording on, then write the state file."""
        self.steps = []
        self.noise = noise.detach().to("cpu", copy=True)
        self.shapes = [list(s) for s in (getattr(guider.inner_model, "latent_shapes", None) or [])]
        out = executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
        if self.steps:
            self.written = self._write()
        return out

    def hook(self, args):
        """Keep a step's clean estimate."""
        import comfy.utils

        denoised = args["denoised"]
        model = args["model"]
        shapes = getattr(model, "latent_shapes", None)
        parts = list(comfy.utils.unpack_latents(denoised, shapes)) if shapes and len(shapes) > 1 else [denoised]
        video = parts[0].detach().float().cpu()
        audio = parts[1].detach().float().cpu() / _audio_scale(model) if len(parts) > 1 else None
        self.steps.append((_sigma_of(args["sigma"]), video, audio))
        return denoised

    def _write(self) -> str:
        """Write the recorded steps to a numbered file and return its name."""
        import torch
        from safetensors.torch import save_file

        folder = state_folder()
        base = re.sub(r"[^A-Za-z0-9_-]", "_", self.prefix.strip())[:80] or "draft"
        number = 1
        while os.path.exists(os.path.join(folder, f"{base}_{number:05d}_.safetensors")):
            number += 1
        name = f"{base}_{number:05d}_.safetensors"
        tensors = {"noise": self.noise.float().contiguous(),
                   "sigmas": torch.tensor([s for s, _, _ in self.steps], dtype=torch.float32)}
        for index, (_, video, audio) in enumerate(self.steps):
            tensors[f"video.{index}"] = video.contiguous()
            if audio is not None:
                tensors[f"audio.{index}"] = audio.contiguous()
        meta = {"format": FORMAT, "version": str(VERSION), "shapes": json.dumps(self.shapes)}
        path = sandbox.resolve_write_file(folder, name)
        save_file(tensors, str(path), metadata=meta)
        logger.info("%s: saved %d draft steps to %s/%s.", self.node, len(self.steps), FOLDER, name)
        return name


def read(name: str) -> dict:
    """A state file's contents.

    Args:
        name: A file name from :func:`state_files`.

    Returns:
        ``noise``, ``sigmas`` (list), ``video`` and ``audio`` (lists per step) and ``shapes``.

    Raises:
        ValueError: The name is not a file in the state folder, or the file is not a draft state.
    """
    from safetensors import safe_open

    folder = state_folder()
    path = os.path.realpath(os.path.join(folder, os.path.basename(name)))
    if os.path.dirname(path) != os.path.realpath(folder) or not os.path.isfile(path):
        raise ValueError(f"No draft state named {os.path.basename(name)!r} in output/{FOLDER}. Run the draft with "
                         "H3 Save Draft State first, or pick a file from the menu.")
    with safe_open(path, framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
        if meta.get("format") != FORMAT:
            raise ValueError(f"{os.path.basename(name)} is not a draft state written by H3 Save Draft State.")
        sigmas = handle.get_tensor("sigmas").tolist()
        keys = set(handle.keys())
        video = [handle.get_tensor(f"video.{i}") for i in range(len(sigmas))]
        audio = [handle.get_tensor(f"audio.{i}") if f"audio.{i}" in keys else None for i in range(len(sigmas))]
        noise = handle.get_tensor("noise")
    return {"noise": noise, "sigmas": sigmas, "video": video, "audio": audio,
            "shapes": json.loads(meta.get("shapes", "[]"))}


def _factor(drafted, wanted, name: str, node: str) -> int:
    """The whole-number spatial scale from a drafted video shape to a run's, 1 when they match.

    Raises:
        ValueError: The shapes differ other than by one whole-number factor on height and width.
    """
    drafted, wanted = list(drafted), list(wanted)
    if drafted == wanted:
        return 1
    same = len(drafted) == len(wanted) == 5 and drafted[:3] == wanted[:3]
    k = wanted[-1] // drafted[-1] if same and drafted[-1] else 0
    if not same or k < 2 or wanted[-1] != drafted[-1] * k or wanted[-2] != drafted[-2] * k:
        raise ValueError(f"{node}: {name} was drafted at {drafted} and this run samples {wanted}. Use the draft's "
                         "length or less and its prompt node, at the draft's size or 2, 3 or 4 times its width "
                         "and height.")
    return k


def leading(part, shape):
    """A drafted stream's opening, cut to a shorter run's length; the stream itself for any other shape.

    Args:
        part: Drafted video ``(batch, channels, rows, height, width)`` or sound ``(batch, channels, 2, time)``.
        shape: The run's shape for that stream.
    """
    axis = 2 if part.ndim == 5 else part.ndim - 1
    if len(shape) != part.ndim or shape[axis] >= part.shape[axis]:
        return part
    return part.narrow(axis, 0, int(shape[axis]))


def upsampled_noise(noise, k: int, seed: int = 0):
    """White noise ``k`` times larger in height and width whose ``k`` x ``k`` block means are ``noise / k``.

    Args:
        noise: A video noise tensor shaped ``(batch, channels, frames, height, width)``.
        k: The whole-number scale.
        seed: Seed of the fresh detail noise.

    Returns:
        The larger noise, unit variance per element.
    """
    import torch
    import torch.nn.functional as F

    if k == 1:
        return noise
    big = noise.float().repeat_interleave(k, dim=-2).repeat_interleave(k, dim=-1) / k
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    fresh = torch.randn(big.shape, generator=generator, dtype=torch.float32)
    b, c, t, h, w = fresh.shape
    means = F.avg_pool2d(fresh.reshape(b * c * t, 1, h, w), k)
    means = means.repeat_interleave(k, dim=-2).repeat_interleave(k, dim=-1).reshape(fresh.shape)
    return big + fresh - means


def upscaled_estimate(video, k: int):
    """A held video estimate enlarged ``k`` times in height and width, bicubic per frame."""
    import torch.nn.functional as F

    if k == 1:
        return video
    b, c, t, h, w = video.shape
    flat = video.float().movedim(2, 1).reshape(b * t, c, h, w)
    big = F.interpolate(flat, scale_factor=k, mode="bicubic", align_corners=False)
    return big.reshape(b, t, c, h * k, w * k).movedim(1, 2)


def broad(video, cells: float):
    """A video latent's shapes broader than ``cells`` latent cells: a Gaussian low pass per frame.

    Args:
        video: A tensor shaped ``(batch, channels, frames, height, width)``.
        cells: The scale, in latent cells, the low pass keeps above; its Gaussian sigma is half of it.

    Returns:
        The low-passed latent in float32.
    """
    import torch
    import torch.nn.functional as F

    sigma = max(0.5, float(cells) / 2.0)
    radius = max(1, int(round(sigma * 3.0)))
    offsets = torch.arange(-radius, radius + 1, dtype=torch.float32, device=video.device)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = kernel / kernel.sum()
    b, c, t, h, w = video.shape
    flat = video.float().movedim(2, 1).reshape(b * t * c, 1, h, w)
    pad_h, pad_w = min(radius, h - 1), min(radius, w - 1)
    flat = F.pad(flat, (pad_w, pad_w, 0, 0), mode="reflect" if pad_w else "replicate")
    flat = F.conv2d(flat, kernel[radius - pad_w: radius + pad_w + 1].view(1, 1, 1, -1))
    flat = F.pad(flat, (0, 0, pad_h, pad_h), mode="reflect" if pad_h else "replicate")
    flat = F.conv2d(flat, kernel[radius - pad_h: radius + pad_h + 1].view(1, 1, -1, 1))
    return flat.reshape(b, t, c, h, w).movedim(1, 2)


def finished_latent(state: dict) -> dict:
    """The draft's finished latent: its last step's clean picture, with its sound."""
    import comfy.nested_tensor

    video, audio = state["video"][-1], state["audio"][-1]
    if audio is None:
        return {"samples": video}
    return {"samples": comfy.nested_tensor.NestedTensor([video, audio])}


class StoredNoise:
    """A noise source handing back a draft's starting noise, upsampled for a larger run."""

    def __init__(self, state: dict, name: str, node: str = "H3 Load Draft State"):
        self.state = state
        self.name = name
        self.node = node
        self.seed = 0

    def generate_noise(self, input_latent):
        """The draft's starting noise, shaped as the latent's streams."""
        import comfy.nested_tensor
        import comfy.utils

        samples = input_latent["samples"]
        shapes = self.state["shapes"]
        parts = comfy.utils.unpack_latents(self.state["noise"], shapes)
        streams = samples.unbind() if getattr(samples, "is_nested", False) else [samples]
        if len(streams) != len(parts):
            raise ValueError(f"{self.node}: {self.name} holds {len(parts)} streams and this latent {len(streams)}. "
                             "Use the draft's prompt node.")
        out = []
        for index, (part, stream) in enumerate(zip(parts, streams)):
            part = leading(part, stream.shape)
            k = _factor(part.shape, stream.shape, self.name, self.node) if index == 0 else 1
            if index and list(part.shape) != list(stream.shape):
                raise ValueError(f"{self.node}: {self.name} has sound shaped {list(part.shape)} and this latent "
                                 f"{list(stream.shape)}. Use the draft's length or less.")
            out.append(upsampled_noise(part, k).to(stream.dtype))
        return comfy.nested_tensor.NestedTensor(out) if len(out) > 1 else out[0]


class Hold:
    """Steers a full-schedule run to a draft's clean estimates on the draft's first steps."""

    def __init__(self, state: dict, name: str, steps: int, hold: str, cells: float, sound: str, node: str,
                 layout_steps: int = 0):
        self.state = state
        self.name = name
        self.levels = list(state["sigmas"])
        self.steps = max(0, min(int(steps), len(self.levels)))
        self.layout_steps = max(self.steps, min(int(layout_steps), len(self.levels)))
        self.release = self._level_after(self.steps)
        self.layout_release = self._level_after(self.layout_steps)
        self.hold = hold
        self.cells = float(cells)
        self.sound = sound
        self.node = node
        self.cache: dict = {}

    def _level_after(self, steps: int) -> float:
        """The noise level a hold over the first ``steps`` draft steps lets go at."""
        return self.levels[steps] if steps < len(self.levels) else 0.0

    def _step_for(self, sigma: float) -> int:
        """The draft step whose estimate covers ``sigma``."""
        index = 0
        for i, level in enumerate(self.levels):
            if sigma <= level + 1e-4:
                index = i
        return index

    def _target(self, index: int, kind: str, device, shape):
        """A recorded estimate in float32 on ``device``, enlarged to ``shape``; None where the file holds none."""
        import torch

        key = (index, kind, device, tuple(shape))
        if key not in self.cache:
            source = self.state[kind][index]
            if source is None:
                self.cache[key] = None
            else:
                source = leading(source, shape)
                k = _factor(source.shape, shape, self.name, self.node) if kind == "video" else 1
                self.cache[key] = upscaled_estimate(source, k).to(device=device, dtype=torch.float32)
        return self.cache[key]

    def hook(self, args):
        """Replace or blend a step's clean estimate with the draft's."""
        import comfy.utils

        denoised = args["denoised"]
        model = args["model"]
        shapes = getattr(model, "latent_shapes", None)
        multi = bool(shapes) and len(shapes) > 1
        parts = list(comfy.utils.unpack_latents(denoised, shapes)) if multi else [denoised]
        video = parts[0]
        sigma = _sigma_of(args["sigma"])
        if sigma <= self.layout_release + 1e-4:
            return denoised
        whole = sigma > self.release + 1e-4
        index = self._step_for(sigma)
        target = self._target(index, "video", video.device, video.shape)
        own = video.float()
        if whole and self.hold == "full":
            moved = target
        else:
            weight = 1.0
            if not whole and self.release > self.layout_release:
                # The layout hold eases from full at the first release to nothing at the second.
                share = (self.release - sigma) / (self.release - self.layout_release)
                weight = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, share))))
            moved = own + (broad(target, self.cells) - broad(own, self.cells)) * weight
        parts[0] = moved.to(video.dtype)
        if multi and whole and self.sound == "hold":
            audio = self._target(index, "audio", parts[1].device, parts[1].shape)
            if audio is not None and tuple(audio.shape) == tuple(parts[1].shape):
                parts[1] = (audio * _audio_scale(model)).to(parts[1].dtype)
        if not multi:
            return parts[0]
        return comfy.utils.pack_latents(parts)[0].to(denoised.dtype)

