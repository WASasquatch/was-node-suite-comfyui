"""Bridge files in ``models/text_encoder_bridges``: the menu, loading, and saving.

Tensors are ``text.*`` and ``vision.*`` maps, ``special.*`` offsets, ``prefix.<i>.*`` exact rows,
``sink.row`` and ``tokenizer.*`` state. The header is JSON under :data:`META_KEY`.
"""

from __future__ import annotations

import json
import os
import threading

import torch
from collections import OrderedDict
from pathlib import Path

from ... import log
from . import FOLDER

__all__ = [
    "FORMAT",
    "META_KEY",
    "SUFFIX",
    "TOOL_KEY",
    "TOOL_NAME",
    "directories",
    "foreign",
    "load",
    "located",
    "names",
    "save",
    "target",
]

logger = log.get_logger("model.encoder_bridge")

SUFFIX = ".safetensors"
KEY_FOLDER = "clip_projections"
META_KEY = "was_text_encoder_bridge"
TOOL_KEY = "tool"
TOOL_NAME = "WAS Text Encoder Bridge"
FORMAT = 1

#: The largest header a bridge file may carry, in characters.
MAX_HEADER_CHARS = 1 << 20

#: The widest map a bridge file may hold: source features and target channels.
MAX_FEATURES = 1 << 17
MAX_CHANNELS = 1 << 15

_CACHE_SIZE = 3
_cache: "OrderedDict[tuple, object]" = OrderedDict()
_lock = threading.Lock()


def _own() -> list[Path]:
    """The ``models/text_encoder_bridges`` folders, registering them."""
    from .. import model_directories

    return model_directories(FOLDER)


def directories() -> list[Path]:
    """The folders bridges are read from: ``text_encoder_bridges``, then ``clip_projections`` for keys."""
    from .. import model_directories

    own = _own()
    extra = [path for path in model_directories(KEY_FOLDER) if path not in own]
    if extra:
        try:
            import folder_paths

            listed = {os.path.normcase(os.path.realpath(p)) for p in folder_paths.get_folder_paths(FOLDER)}
            for path in extra:
                if os.path.normcase(os.path.realpath(str(path))) not in listed:
                    folder_paths.add_model_folder_path(FOLDER, str(path), is_default=False)
        except Exception as error:
            logger.debug("the key folders could not be listed with the bridges: %s", error)
    return own + extra


def names() -> list[str]:
    """The bridge files the folders hold, as a menu lists them."""
    try:
        directories()
        import folder_paths

        found = folder_paths.get_filename_list(FOLDER)
    except Exception as error:
        logger.debug("the bridge folders could not be listed: %s", error)
        return []
    return sorted((name for name in found if name.lower().endswith(SUFFIX)), key=str.lower)


def located(value) -> tuple[str, str]:
    """``(name, path)`` of the bridge one menu entry or wired path names.

    Raises:
        PathNotAllowed: The value leaves the bridge folders or is not a ``.safetensors``.
        FileNotFoundError: No bridge folder holds a file of that name.
    """
    from ...io import picker
    from ...util import sandbox

    directories()
    written = picker.written_path(value)
    if written is not None and written.lower().endswith(SUFFIX):
        real = Path(os.path.realpath(written))
        inside = any(sandbox.contains(Path(os.path.realpath(root)), real) for root in directories())
        if not inside:
            real = sandbox.resolve_read(written)
            if not real.is_file():
                raise FileNotFoundError(f"No bridge is at `{sandbox._shown(written)}`. Wire the path of one that is there.")
            return real.name, str(real)
    name = picker.model_name(value, (FOLDER,))
    if not name:
        raise FileNotFoundError(
            "No bridge is picked. Put one in models/text_encoder_bridges, or make one with "
            "Text Encoder Bridge Calibrate."
        )
    if not name.lower().endswith(SUFFIX):
        raise sandbox.PathNotAllowed(f"`{sandbox._shown(name)}` is not a bridge. Pick a .safetensors file")
    reason = sandbox.leaves_folder(name)
    if reason is not None:
        raise sandbox.PathNotAllowed(f"`{sandbox._shown(name)}` is a bridge name that {reason}. Pick one from the menu")
    import folder_paths

    found = folder_paths.get_full_path(FOLDER, name)
    if not found:
        raise FileNotFoundError(
            f"No bridge named `{name}` is in models/text_encoder_bridges. Pick one from the menu, "
            "or make one with Text Encoder Bridge Calibrate."
        )
    real = Path(os.path.realpath(found))
    if not any(sandbox.contains(Path(os.path.realpath(root)), real) for root in directories()):
        raise sandbox.PathNotAllowed(f"`{sandbox._shown(name)}` leaves the bridge folders through a link")
    return name, str(real)


def places() -> list[tuple[str, Path, bool]]:
    """Where a bridge can be saved, as ``(label, folder, listed)``.

    Returns:
        Each bridge model folder, labelled by the end of its path and listed by the bridge
        menu, then the folders nodes write into, such as ``output``.
    """
    from ...io import rooted

    found = []
    for folder in _own():
        parts = [part for part in Path(folder).parts if part not in ("\\", "/")]
        found.append(("models: " + "/".join(parts[-3:]), Path(folder), True))
    try:
        found += [(label, Path(path), False) for label, path in rooted.roots()]
    except Exception:
        pass
    return found


def place_labels() -> list[str]:
    """The labels a save-to menu offers, the first bridge model folder first."""
    return [label for label, _, _ in places()] or ["models"]


def target(name: str, place: str = "") -> tuple[str, str]:
    """``(path, menu name)`` a bridge saved under ``name`` lands at.

    Args:
        name: The bridge's file name, with or without the suffix.
        place: A label from :func:`place_labels`, or empty for the first bridge model folder.
            A bridge saved outside the model folders is named by its full path.

    Raises:
        PathNotAllowed: The name leaves the folder.
        ValueError: The name is empty.
        RuntimeError: ComfyUI lists no bridge folder.
    """
    from ...util import sandbox

    folders = _own()
    if not folders:
        raise RuntimeError("This ComfyUI lists no folder for bridges. Add models/text_encoder_bridges")
    text = str(name or "").strip().replace("\\", "/").lstrip("/")
    if not text:
        raise ValueError("The bridge has no name. Type one, as `h3_from_qwen3vl_8b`")
    if not text.lower().endswith(SUFFIX):
        text += SUFFIX
    reason = sandbox.leaves_folder(text)
    if reason is not None:
        raise sandbox.PathNotAllowed(
            f"refusing to save the bridge `{sandbox._shown(text)}`: a bridge name is a name inside "
            f"models/text_encoder_bridges, and this one {reason}"
        )
    chosen = next((entry for entry in places() if entry[0] == str(place or "")), None)
    if chosen is not None and not chosen[2]:
        from ...io import rooted

        folder = Path(os.path.realpath(rooted.destination(chosen[0], FOLDER)))
        path = Path(os.path.realpath(os.path.join(str(folder), *text.split("/"))))
        if not sandbox.contains(folder, path):
            raise sandbox.PathNotAllowed(
                f"refusing to save the bridge `{sandbox._shown(text)}`: it leaves {chosen[0]} through a link")
        return str(path), str(path)
    folder = Path(os.path.realpath(str(chosen[1]) if chosen is not None else folders[0]))
    path = Path(os.path.realpath(os.path.join(str(folder), *text.split("/"))))
    if not sandbox.contains(folder, path):
        raise sandbox.PathNotAllowed(
            f"refusing to save the bridge `{sandbox._shown(text)}`: it leaves "
            "models/text_encoder_bridges through a link"
        )
    return str(path), text.replace("/", os.sep)


def _metadata(path: str) -> dict:
    """The string metadata of a safetensors file."""
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as handle:
        return dict(handle.metadata() or {})


def foreign(path: str) -> bool:
    """Whether a file already at ``path`` was written by something other than this pack."""
    if not os.path.exists(path):
        return False
    try:
        return _metadata(path).get(TOOL_KEY) != TOOL_NAME
    except Exception:
        return True


def save(path: str, header: dict, tensors: dict) -> str:
    """Write a bridge through a ``.part`` file beside ``path``.

    Returns:
        The path written.
    """
    from safetensors.torch import save_file

    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"
    stored = {key: value.detach().cpu().contiguous() for key, value in tensors.items()}
    try:
        save_file(stored, part, metadata={META_KEY: json.dumps(header), TOOL_KEY: TOOL_NAME})
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)
    with _lock:
        _cache.clear()
    return path


def _checked(header: dict, tensors: dict) -> None:
    """Refuse a header or tensors that disagree with each other or exceed the bridge limits."""
    source, goal = header.get("source") or {}, header.get("target") or {}
    taps = header.get("taps") or []
    width = int(source.get("width", 0))
    channels = int(goal.get("width", 0))
    features = width * len(taps)
    if not (0 < features <= MAX_FEATURES and 0 < channels <= MAX_CHANNELS):
        raise ValueError("the bridge header states widths outside what a bridge holds")
    if "text.weight" not in tensors:
        raise ValueError("the bridge holds no text map")
    for group in ("text", "vision"):
        if f"{group}.weight" not in tensors:
            continue
        wide = features
        if group == "vision" and tuple(tensors.get("vision.mean_x", torch.empty(0)).shape) == (width,):
            wide = width
        shapes = {
            "weight": (channels, wide), "mean_x": (wide,), "inv_std_x": (wide,),
            "mean_y": (channels,), "scale": (1,),
        }
        for key, shape in shapes.items():
            held = tensors.get(f"{group}.{key}")
            if held is None or tuple(held.shape) != shape:
                raise ValueError(f"the bridge's {group}.{key} does not match its header")
    for key, held in tensors.items():
        if key.endswith(".rows") or key in ("special.bias", "sink.row"):
            if held.shape[-1] != channels:
                raise ValueError(f"the bridge's {key} does not match its header")


def _key(name: str, path: str, metadata: dict):
    """The :class:`~.keys.Key` a Plato's Key file holds.

    Raises:
        ValueError: The file is neither a bridge nor a key.
    """
    from safetensors import safe_open
    from safetensors.torch import load_file

    from .keys import is_key

    with safe_open(path, framework="pt", device="cpu") as handle:
        found = set(handle.keys())
    if not is_key(found):
        raise ValueError(
            f"`{name}` is neither a Text Encoder Bridge nor a Plato's Key file. Make a bridge with "
            "Text Encoder Bridge Calibrate, or download one from the links in MODELS.md."
        )
    return built(name, metadata, load_file(path, device="cpu"))


def sink_row(width: int):
    """The quiet-first-row replacement for a ``width``-wide target, from a bridge that holds one, or ``None``."""
    from safetensors import safe_open

    for name in names():
        try:
            _, path = located(name)
            with safe_open(path, framework="pt", device="cpu") as handle:
                if handle.metadata() is None or META_KEY not in handle.metadata():
                    continue
                if "sink.row" not in set(handle.keys()):
                    continue
                row = handle.get_tensor("sink.row").float().reshape(-1)
        except Exception:
            continue
        if row.numel() == int(width):
            return row
    return None


def load(value):
    """The :class:`~.encoders.Bridge` or :class:`~.keys.Key` one menu entry names, kept while its file is unchanged.

    Raises:
        PathNotAllowed, FileNotFoundError: From :func:`located`.
        ValueError: The file is not a bridge this pack reads.
    """
    from safetensors.torch import load_file

    name, path = located(value)
    stat = os.stat(path)
    key = (os.path.normcase(path), stat.st_mtime_ns, stat.st_size)
    with _lock:
        held = _cache.get(key)
        if held is not None:
            _cache.move_to_end(key)
            return held
    try:
        metadata = _metadata(path)
    except Exception as error:
        raise ValueError(f"`{name}` is not a safetensors file: {type(error).__name__}") from None
    if metadata.get(META_KEY):
        held = built(name, metadata, load_file(path, device="cpu"))
    else:
        held = _key(name, path, metadata)
    with _lock:
        _cache[key] = held
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return held


def built(name: str, metadata: dict, tensors: dict):
    """The :class:`~.encoders.Bridge` or :class:`~.keys.Key` that file metadata and tensors make.

    Raises:
        ValueError: They are neither a bridge this pack reads nor a key.
    """
    from .encoders import Bridge
    from .keys import Key, is_key
    from .tokens import build_tokenizer

    text = metadata.get(META_KEY)
    if not text:
        if not is_key(tensors):
            raise ValueError(f"`{name}` is neither a Text Encoder Bridge nor a Plato's Key")
        key = Key(tensors, metadata, name)
        if key.d_target > MAX_CHANNELS or key.d_donor > MAX_FEATURES:
            raise ValueError(f"`{name}` states widths outside what a key holds")
        return key
    if len(text) > MAX_HEADER_CHARS:
        raise ValueError(f"`{name}` carries a header too large for a bridge")
    header = json.loads(text)
    if int(header.get("format", 0)) != FORMAT:
        raise ValueError(f"`{name}` is bridge format {header.get('format')}, and this pack reads format {FORMAT}")
    _checked(header, tensors)
    state = {key[len("tokenizer."):]: value for key, value in tensors.items() if key.startswith("tokenizer.")}
    bridge = Bridge(header, tensors, build_tokenizer(header["target"]["tokenizer"], state))
    bridge.name = name
    return bridge
