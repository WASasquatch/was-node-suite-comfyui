"""Encoded MiniMax H3 prompts kept on disk and read back while nothing they came from has changed.

One safetensors file per entry in ``<state>/prompt_cache``, named by a hash of the text encoder and the tokens.
"""

from __future__ import annotations

import enum
import hashlib
import json
import os
import re

from .. import log
from ..config import paths

logger = log.get_logger("latent.h3_prompt_cache")

#: The folder in the pack's state directory the entries are kept in.
FOLDER = "prompt_cache"

#: The entry layout and naming in use.
VERSION = 1

#: Bytes the folder is held under; the entry read longest ago is removed first.
MAX_BYTES = 16 * 1024 ** 3

#: An entry's file extension.
SUFFIX = ".safetensors"

#: Elements read from each end of a patch tensor for its fingerprint.
SAMPLE = 4096

#: A memory address in an object's text.
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


class Unkeyable(Exception):
    """A value the cache cannot hash or store."""


def folder() -> str:
    """The cache folder's path."""
    return os.path.join(str(paths.config_directory()), FOLDER)


def _comfy_version() -> str:
    try:
        import comfyui_version
    except ImportError:
        return ""
    return str(getattr(comfyui_version, "__version__", ""))


def _tensor_bytes(tensor, whole: bool = True) -> bytes:
    """A tensor's raw bytes, all of them or :data:`SAMPLE` elements from each end."""
    import torch

    flat = tensor.detach().reshape(-1)
    if not whole and flat.numel() > 2 * SAMPLE:
        flat = torch.cat([flat[:SAMPLE], flat[-SAMPLE:]])
    return flat.contiguous().cpu().view(torch.uint8).numpy().tobytes()


def _feed(digest, value, whole: bool = True) -> None:
    """Add a value to a hash.

    Args:
        digest: A ``hashlib`` hash.
        value: Numbers, text, tensors, arrays, and lists, tuples and dicts of them.
        whole: Hash every element of a tensor; ``False`` hashes :data:`SAMPLE` from each end.

    Raises:
        Unkeyable: The value holds something else.
    """
    import torch

    if value is None:
        digest.update(b"N")
    elif isinstance(value, bool):
        digest.update(b"B1" if value else b"B0")
    elif isinstance(value, int):
        digest.update(b"I" + str(value).encode())
    elif isinstance(value, float):
        digest.update(b"F" + repr(value).encode())
    elif isinstance(value, str):
        data = value.encode("utf-8")
        digest.update(b"S" + str(len(data)).encode() + b":" + data)
    elif isinstance(value, bytes):
        digest.update(b"Y" + str(len(value)).encode() + b":" + value)
    elif isinstance(value, enum.Enum):
        _feed(digest, f"{type(value).__name__}.{value.name}")
    elif isinstance(value, (torch.dtype, torch.device)):
        _feed(digest, str(value))
    elif isinstance(value, torch.Tensor):
        digest.update(b"T" + str(value.dtype).encode() + str(tuple(value.shape)).encode())
        digest.update(_tensor_bytes(value, whole))
    elif type(value).__module__ == "numpy" and hasattr(value, "tobytes"):
        digest.update(b"A" + str(getattr(value, "dtype", "")).encode() + str(getattr(value, "shape", "")).encode())
        digest.update(value.tobytes())
    elif isinstance(value, dict):
        digest.update(b"D" + str(len(value)).encode())
        for key in sorted(value, key=repr):
            _feed(digest, key, whole)
            _feed(digest, value[key], whole)
    elif isinstance(value, (list, tuple)):
        digest.update((b"L" if isinstance(value, list) else b"U") + str(len(value)).encode())
        for item in value:
            _feed(digest, item, whole)
    else:
        raise Unkeyable(type(value).__name__)


def _settings(value):
    """A loader argument as hashable values: a file by name, size and time, a folder by kind alone."""
    if isinstance(value, str):
        if os.path.isfile(value):
            info = os.stat(value)
            return ["file", os.path.basename(value), info.st_size, info.st_mtime_ns]
        if os.path.isdir(value):
            return ["folder"]
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [_settings(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _settings(item) for key, item in value.items()}
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    return _ADDRESS.sub("", f"{type(value).__name__}:{value}")


def _patch_parts(value):
    """A patch's strengths and tensors, the tensors to be sampled."""
    import torch

    if isinstance(value, torch.Tensor) or value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_patch_parts(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _patch_parts(item) for key, item in value.items()}
    weights = getattr(value, "weights", None)
    if weights is not None:
        return [type(value).__name__, _patch_parts(weights)]
    return type(value).__name__


def fingerprint(clip) -> tuple[str | None, str]:
    """What a text encoder's entries are named under.

    Args:
        clip: A loaded CLIP.

    Returns:
        ``(hash, "")``, or ``(None, reason)`` where this encoder's output cannot be told from another's.
    """
    patcher = getattr(clip, "patcher", None)
    init = getattr(patcher, "cached_patcher_init", None)
    if not init or len(init) < 2:
        return None, "the text encoder holds no record of the file it was loaded from"
    if getattr(clip, "apply_hooks_to_conds", None) is not None or getattr(patcher, "hook_patches", None):
        return None, "the text encoder carries hooks, which change its output step by step"
    digest = hashlib.blake2b(digest_size=20)
    try:
        _feed(digest, [VERSION, _comfy_version(), getattr(init[0], "__name__", str(init[0]))])
        _feed(digest, _settings(list(init[1])))
        _feed(digest, [getattr(clip, "layer_idx", None), type(getattr(clip, "cond_stage_model", None)).__name__])
        patches = getattr(patcher, "patches", None) or {}
        _feed(digest, {str(key): _patch_parts(patches[key]) for key in patches}, whole=False)
        objects = getattr(patcher, "object_patches", None) or {}
        _feed(digest, sorted(f"{key}={getattr(objects[key], 'cache_key', '')}" for key in objects))
    except (Unkeyable, OSError) as error:
        return None, f"the text encoder's settings could not be read ({type(error).__name__})"
    return digest.hexdigest(), ""


def entry_name(encoder: str, tokens, unprojected: bool, add_dict) -> str:
    """The name an encode is kept under.

    Raises:
        Unkeyable: The tokens hold something that cannot be hashed.
    """
    digest = hashlib.blake2b(digest_size=20)
    _feed(digest, [encoder, bool(unprojected)])
    _feed(digest, dict(add_dict or {}))
    _feed(digest, tokens)
    return digest.hexdigest()


def _flatten(value, tensors: dict):
    """A conditioning as JSON, each tensor replaced by its name in ``tensors``.

    Raises:
        Unkeyable: The conditioning holds something other than tensors, numbers, text and containers.
    """
    import torch

    if isinstance(value, torch.Tensor):
        name = f"t{len(tensors)}"
        tensors[name] = value.detach().to("cpu").clone().contiguous()
        return {"__t": name}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list):
        return [_flatten(item, tensors) for item in value]
    if isinstance(value, tuple):
        return {"__tuple": [_flatten(item, tensors) for item in value]}
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise Unkeyable("a dict with keys that are not text")
        return {"__dict": {key: _flatten(item, tensors) for key, item in value.items()}}
    raise Unkeyable(type(value).__name__)


def _rebuild(node, tensors: dict):
    """The conditioning :func:`_flatten` turned into JSON."""
    if isinstance(node, list):
        return [_rebuild(item, tensors) for item in node]
    if isinstance(node, dict):
        if "__t" in node:
            return tensors[node["__t"]]
        if "__tuple" in node:
            return tuple(_rebuild(item, tensors) for item in node["__tuple"])
        return {key: _rebuild(item, tensors) for key, item in node["__dict"].items()}
    return node


def _path(name: str) -> str:
    return os.path.join(folder(), name + SUFFIX)


def load(name: str):
    """An entry's conditioning, or None where there is none or it cannot be read."""
    path = _path(name)
    if not os.path.isfile(path):
        return None
    try:
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
            if meta.get("version") != str(VERSION):
                return None
            tensors = {key: handle.get_tensor(key) for key in handle.keys()}
        value = _rebuild(json.loads(meta["structure"]), tensors)
    except Exception as error:
        logger.warning("H3 prompt cache: entry %s could not be read (%s); it is encoded again",
                       name[:12], type(error).__name__)
        _remove(path)
        return None
    try:
        os.utime(path)
    except OSError:
        pass
    return value


def store(name: str, conditioning) -> int:
    """Keep a conditioning under a name.

    Returns:
        The entry's size in bytes.

    Raises:
        Unkeyable: The conditioning holds something that cannot be stored.
        OSError: The file could not be written.
    """
    from safetensors.torch import save_file

    tensors: dict = {}
    structure = _flatten(conditioning, tensors)
    os.makedirs(folder(), exist_ok=True)
    path = _path(name)
    partial = f"{path}.{os.getpid()}.part"
    try:
        save_file(tensors, partial, metadata={"version": str(VERSION), "structure": json.dumps(structure)})
        os.replace(partial, path)
    finally:
        _remove(partial)
    trim()
    return os.path.getsize(path)


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def trim(limit: int = MAX_BYTES) -> int:
    """Remove the entries read longest ago until the folder is under ``limit`` bytes.

    Returns:
        Entries removed.
    """
    root = folder()
    try:
        names = [name for name in os.listdir(root) if name.endswith(SUFFIX)]
    except OSError:
        return 0
    entries = []
    for name in names:
        path = os.path.join(root, name)
        try:
            info = os.stat(path, follow_symlinks=False)
        except OSError:
            continue
        entries.append((info.st_mtime_ns, info.st_size, path))
    total = sum(size for _, size, _ in entries)
    removed = 0
    for _, size, path in sorted(entries):
        if total <= limit:
            break
        _remove(path)
        total -= size
        removed += 1
    if removed:
        logger.info("H3 prompt cache: removed %d entries read longest ago to stay under %d GB",
                    removed, limit // 1024 ** 3)
    return removed


class CachedClip:
    """A text encoder whose scheduled encodes are read from and kept in the prompt cache."""

    def __init__(self, clip, encoder: str):
        self._clip = clip
        self._encoder = encoder
        self.read = 0
        self.encoded = 0
        self.unkept = 0

    def __getattr__(self, name):
        if name.startswith("__") or name in ("_clip", "_encoder"):
            raise AttributeError(name)
        return getattr(self._clip, name)

    def encode_from_tokens_scheduled(self, tokens, unprojected=False, add_dict={}, show_pbar=True):
        """The encoder's own method, answered from the cache where the same tokens were encoded before."""
        try:
            name = entry_name(self._encoder, tokens, unprojected, add_dict)
        except Unkeyable as error:
            logger.debug("H3 prompt cache: tokens not hashed (%s)", error)
            name = None
        if name is not None:
            found = load(name)
            if found is not None:
                self.read += 1
                return found
        made = self._clip.encode_from_tokens_scheduled(tokens, unprojected=unprojected, add_dict=add_dict,
                                                       show_pbar=show_pbar)
        self.encoded += 1
        if name is None:
            self.unkept += 1
            return made
        try:
            store(name, made)
        except Unkeyable as error:
            self.unkept += 1
            logger.debug("H3 prompt cache: encode not kept (%s)", error)
        except OSError as error:
            self.unkept += 1
            logger.warning("H3 prompt cache: an encode could not be kept (%s)", error.strerror)
        return made

    def summary(self) -> str:
        """The counts for a report, as ``prompt cache: 19 read, 1 encoded``."""
        line = f"prompt cache: {self.read} read, {self.encoded} encoded"
        return line + (f", {self.unkept} not kept" if self.unkept else "")


def wrap(clip):
    """A text encoder that uses the prompt cache.

    Returns:
        ``(clip, note)``: a :class:`CachedClip`, or the encoder as given with why it is not cached.
    """
    if isinstance(clip, CachedClip) or clip is None:
        return clip, ""
    encoder, reason = fingerprint(clip)
    if encoder is None:
        return clip, f"prompt cache off: {reason}"
    return CachedClip(clip, encoder), ""
