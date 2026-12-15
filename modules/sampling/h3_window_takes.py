"""Takes of a MiniMax H3 clip sampled one context window at a time, kept as files.

A take is one folder in ``output/was_window_director/``: ``take.json`` holds its progress and
each window made is ``window_NNN.safetensors``, with ``.webp`` and ``.png`` previews.
"""

from __future__ import annotations

import contextlib
import json
import os
import re

from .. import log
from ..util import sandbox

__all__ = ["FOLDER", "Direction", "Take", "folder_for", "run_name"]

logger = log.get_logger("sampling.h3_window_takes")

#: The folder takes sit in, inside ComfyUI's output folder.
FOLDER = "was_window_director"

#: A take's progress file.
META = "take.json"

#: A window's file, numbered from 1.
WINDOW = re.compile(r"^window_(?P<number>\d{3})\.(?P<kind>safetensors|webp|png)$")

#: The longest take name kept, in characters.
LONGEST_NAME = 64

#: Width of a window's preview, in pixels.
PREVIEW_WIDTH = 256

#: Frames each video latent stands for after the first.
FRAMES_PER_LATENT = 4

#: Frames a second the previews play at.
FPS = 24


def run_name(text: str) -> str:
    """A take name as the one folder name it is kept under: letters, digits, ``-``, ``_`` and ``.``."""
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(text or "").strip())[:LONGEST_NAME].strip("._")
    return name or "take1"


def folder_for(name: str) -> str:
    """The folder a take is kept in, inside ComfyUI's output folder.

    Raises:
        PathNotAllowed: The output folder is outside every folder this pack may write to.
    """
    import folder_paths

    base = sandbox.resolve_write_file(folder_paths.get_output_directory(), FOLDER)
    return str(sandbox.resolve_write_file(base, run_name(name)))


class Direction:
    """What a directed run is asked to do, and what it reports back.

    Attributes:
        take: The :class:`Take` worked on.
        action: ``next``, ``approve``, ``reroll``, ``rewind``, ``replace``, ``blend`` or ``join``.
        window: The window, from 1, ``rewind`` and ``replace`` act on.
        new_seed: A re-made window draws fresh starting noise.
        keep_late: Keep every window's steps after the chained ones, for a later blend.
        preview: ``this window`` or ``all windows so far``: what a window's run hands on.
        status: Filled by the run: what the take holds now, for the node's panel.
        span: Filled by the run: ``(start, end)`` latents of each stream to hand on.
        dims: Filled by the run: the time axis of each stream.
        handled: Filled by the run: the chained sampler took the run.
    """

    def __init__(self, take, action: str, window: int = 1, new_seed: bool = False, keep_late: bool = False):
        self.take = take
        self.action = action
        self.window = int(window)
        self.new_seed = bool(new_seed)
        self.keep_late = bool(keep_late)
        self.preview = "this window"
        self.status: dict = {}
        self.span = None
        self.dims = None
        self.handled = False


class Take:
    """One take's folder.

    Args:
        folder: The folder, from :func:`folder_for`.
        name: The take's name, for messages.
    """

    def __init__(self, folder: str, name: str):
        self.folder = str(folder)
        self.name = name

    def _path(self, file_name: str) -> str:
        return str(sandbox.resolve_write_file(self.folder, file_name))

    def meta(self) -> dict | None:
        """The take's progress, or None for a take not started."""
        path = self._path(META)
        if not os.path.isfile(path):
            return None
        try:
            with open(path, encoding="utf-8") as handle:
                found = json.load(handle)
        except (OSError, ValueError) as error:
            logger.warning("take '%s': its progress file could not be read (%s), so it starts again", self.name,
                           type(error).__name__)
            return None
        return found if isinstance(found, dict) else None

    def write_meta(self, meta: dict) -> None:
        """Write the take's progress."""
        os.makedirs(self.folder, exist_ok=True)
        path = self._path(META)
        with open(path + ".tmp", "w", encoding="utf-8") as handle:
            json.dump(meta, handle)
        os.replace(path + ".tmp", path)

    def window_file(self, number: int, kind: str = "safetensors") -> str:
        """The path of window ``number``'s file of a kind."""
        return self._path(f"window_{int(number):03d}.{kind}")

    def has(self, number: int) -> bool:
        """Whether window ``number`` is made."""
        return os.path.isfile(self.window_file(number))

    def save_window(self, number: int, tensors: dict, info: dict) -> None:
        """Keep window ``number``'s latents and what they are."""
        from safetensors.torch import save_file

        os.makedirs(self.folder, exist_ok=True)
        path = self.window_file(number)
        flat = {key: value.detach().to("cpu").contiguous() for key, value in tensors.items()}
        save_file(flat, path + ".tmp", metadata={"info": json.dumps(info)})
        os.replace(path + ".tmp", path)

    def load_window(self, number: int) -> tuple[dict, dict]:
        """Window ``number``'s latents and info.

        Raises:
            ValueError: The window is not made, or its file is not one this pack wrote.
        """
        from safetensors import safe_open

        path = self.window_file(number)
        if not os.path.isfile(path):
            raise ValueError(f"window {number} of take '{self.name}' is missing. Rewind to window {number} to make "
                             f"it again.")
        try:
            with safe_open(path, framework="pt", device="cpu") as handle:
                info = json.loads((handle.metadata() or {}).get("info", "{}"))
                tensors = {key: handle.get_tensor(key) for key in handle.keys()}
        except Exception as error:
            raise ValueError(f"window {number} of take '{self.name}' could not be read ({type(error).__name__}). "
                             f"Rewind to window {number} to make it again.") from None
        return tensors, info if isinstance(info, dict) else {}

    def save_preview(self, number: int, video, factors, bias=None) -> None:
        """Write a window's previews from its video latents, ``[B, C, T, H, W]``, through ``factors``."""
        try:
            import torch
            from PIL import Image

            weights = torch.tensor(factors, dtype=torch.float32)
            shift = torch.tensor(bias, dtype=torch.float32) if bias else None
            frames = video[0, :weights.shape[0]].detach().to("cpu", torch.float32).permute(1, 2, 3, 0)
            rgb = torch.nn.functional.linear(frames, weights.t(), shift)
            rgb = ((rgb + 1.0) / 2.0).clamp(0, 1).permute(0, 3, 1, 2)
            height = max(8, round(PREVIEW_WIDTH * rgb.shape[2] / max(1, rgb.shape[3])))
            rgb = torch.nn.functional.interpolate(rgb, size=(height, PREVIEW_WIDTH), mode="bilinear",
                                                  align_corners=False)
            pictures = [Image.fromarray(each) for each in
                        (rgb * 255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()]
            still = self.window_file(number, "png")
            pictures[0].save(still + ".tmp", format="PNG")
            os.replace(still + ".tmp", still)
            moving = self.window_file(number, "webp")
            pictures[0].save(moving + ".tmp", format="WEBP", save_all=True, append_images=pictures[1:],
                             duration=max(20, round(1000 * FRAMES_PER_LATENT / FPS)), loop=0, quality=75)
            os.replace(moving + ".tmp", moving)
        except Exception as error:
            logger.warning("take '%s': window %d's preview was not drawn (%s)", self.name, number,
                           type(error).__name__)

    def previews(self) -> dict:
        """``{window: modified time}`` of every window preview kept."""
        found = {}
        with contextlib.suppress(OSError):
            for entry in os.listdir(self.folder):
                match = WINDOW.match(entry)
                if match and match.group("kind") == "webp":
                    with contextlib.suppress(OSError):
                        found[int(match.group("number"))] = int(os.path.getmtime(os.path.join(self.folder, entry)))
        return found

    def drop_from(self, number: int) -> None:
        """Delete windows ``number`` and later, by the names this pack gives them."""
        with contextlib.suppress(OSError):
            for entry in os.listdir(self.folder):
                match = WINDOW.match(entry)
                if match and int(match.group("number")) >= int(number):
                    with contextlib.suppress(OSError):
                        os.remove(self._path(entry))

    def clear(self) -> None:
        """Delete the take: its windows and progress file, then its folder once empty."""
        self.drop_from(1)
        with contextlib.suppress(OSError):
            os.remove(self._path(META))
        with contextlib.suppress(OSError):
            os.rmdir(self.folder)
