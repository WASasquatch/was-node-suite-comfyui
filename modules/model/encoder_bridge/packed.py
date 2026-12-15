"""Text encoders packed with a bridge or key: one ``.safetensors`` file holding both.

The encoder's tensors keep their names and bytes. The bridge's or key's tensors follow under
:data:`PREFIX`, its metadata as JSON under :data:`META`.
"""

from __future__ import annotations

import inspect
import json
import os
import shutil
import struct

import torch

__all__ = ["META", "PREFIX", "is_packed", "load_encoder", "packed_files", "packed_name", "read", "write"]

#: Tensor name prefix of the packed bridge or key.
PREFIX = "was_bridge."

#: Metadata key holding ``{"name": ..., "metadata": {...}}`` of the packed file.
META = "was_bridge"

#: Bytes copied per read while packing.
CHUNK = 64 << 20

#: The largest safetensors header read, in bytes.
MAX_HEADER = 1 << 28


def _header(path: str) -> tuple[int, dict]:
    """``(header length, header)`` of a safetensors file, read without its tensors.

    Raises:
        ValueError: The file is not a safetensors file.
    """
    with open(path, "rb") as handle:
        raw = handle.read(8)
        if len(raw) != 8:
            raise ValueError("the file is too short to be a safetensors file")
        length = struct.unpack("<Q", raw)[0]
        if not 0 < length <= MAX_HEADER:
            raise ValueError("the file does not start with a safetensors header")
        return length, json.loads(handle.read(length))


def packed_name(path: str) -> dict | None:
    """``{"name", "metadata"}`` of the bridge or key packed in an encoder file, or ``None``."""
    try:
        _, header = _header(path)
    except (OSError, ValueError):
        return None
    text = (header.get("__metadata__") or {}).get(META)
    if not text:
        return None
    try:
        found = json.loads(text)
    except ValueError:
        return None
    return found if isinstance(found, dict) else None


def is_packed(path: str) -> bool:
    """Whether an encoder file carries a packed bridge or key."""
    return packed_name(path) is not None


_seen: dict = {}


def packed_files() -> list[str]:
    """The ``text_encoders`` menu names of the files that carry a packed bridge or key."""
    import folder_paths

    found = []
    for name in folder_paths.get_filename_list("text_encoders"):
        if not name.lower().endswith(".safetensors"):
            continue
        path = folder_paths.get_full_path("text_encoders", name)
        try:
            stat = os.stat(path)
        except (OSError, TypeError):
            continue
        key = (os.path.normcase(path), stat.st_mtime_ns, stat.st_size)
        if key not in _seen:
            _seen[key] = is_packed(path)
        if _seen[key]:
            found.append(name)
    return found


def read(path: str):
    """The :class:`~.encoders.Bridge` or :class:`~.keys.Key` packed in an encoder file.

    Raises:
        ValueError: The file carries none.
    """
    from . import files

    found = packed_name(path)
    if found is None:
        raise ValueError(f"`{os.path.basename(path)}` has no bridge or key packed in it")
    return files.built(str(found.get("name") or os.path.basename(path)), dict(found.get("metadata") or {}),
                       _packed_tensors(path))


#: Safetensors dtype names and the torch dtypes they read as.
DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "I64": torch.int64, "I32": torch.int32, "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
    "BOOL": torch.bool, "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
}


def _packed_tensors(path: str) -> dict:
    """The tensors under :data:`PREFIX`, read by byte range with the file left unmapped.

    Raises:
        ValueError: A packed tensor's entry names an unknown dtype or lies outside the file.
    """
    length, header = _header(path)
    base = 8 + length
    size = os.path.getsize(path)
    tensors = {}
    with open(path, "rb") as handle:
        for name, entry in header.items():
            if not name.startswith(PREFIX) or not isinstance(entry, dict):
                continue
            dtype = DTYPES.get(entry.get("dtype"))
            shape = [int(dim) for dim in entry.get("shape") or []]
            start, end = (int(value) for value in entry.get("data_offsets") or (0, -1))
            count = 1
            for dim in shape:
                count *= dim
            if (dtype is None or min(shape, default=0) < 0 or not 0 <= start <= end
                    or base + end > size or (end - start) != count * torch.empty((), dtype=dtype).element_size()):
                raise ValueError(f"`{os.path.basename(path)}` has a damaged packed tensor `{name}`")
            handle.seek(base + start)
            data = bytearray(handle.read(end - start))
            tensor = torch.frombuffer(data, dtype=dtype) if data else torch.empty(0, dtype=dtype)
            tensors[name[len(PREFIX):]] = tensor.reshape(shape)
    return tensors


def write(encoder: str, bridge: str, out: str, extra: dict | None = None, progress=None) -> int:
    """Pack an encoder file and a bridge or key file into ``out``, through a ``.part`` file.

    Args:
        encoder: The encoder's ``.safetensors``.
        bridge: The bridge's or key's ``.safetensors``.
        out: Where the packed file goes.
        extra: More tensors to pack with the bridge, as ``{"token0_sink": row}``.
        progress: Called as ``progress(done, total)`` in bytes.

    Returns:
        Bytes written.

    Raises:
        ValueError: The encoder already carries a packed bridge.
        OSError: The disk holding ``out`` has too little room.
    """
    import comfy.utils
    from safetensors import safe_open
    from safetensors.torch import save

    length, header = _header(encoder)
    metadata = dict(header.pop("__metadata__", None) or {})
    if META in metadata or any(name.startswith(PREFIX) for name in header):
        raise ValueError(f"`{os.path.basename(encoder)}` already has a bridge packed in it")
    with safe_open(bridge, framework="pt", device="cpu") as handle:
        carried = dict(handle.metadata() or {})
    tensors = dict(comfy.utils.load_torch_file(bridge, safe_load=True))
    for name, value in (extra or {}).items():
        tensors.setdefault(name, value)
    blob = save({PREFIX + name: value.detach().cpu().contiguous() for name, value in tensors.items()})
    tail_length = struct.unpack("<Q", blob[:8])[0]
    tail = json.loads(blob[8:8 + tail_length])
    tail.pop("__metadata__", None)
    data = max((entry["data_offsets"][1] for entry in header.values()), default=0)
    for name, entry in tail.items():
        start, end = entry["data_offsets"]
        header[name] = {**entry, "data_offsets": [start + data, end + data]}
    metadata[META] = json.dumps({"name": os.path.basename(bridge), "metadata": carried})
    header["__metadata__"] = metadata
    text = json.dumps(header, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 8)
    body = blob[8 + tail_length:]
    total = 8 + len(text) + data + len(body)
    folder = os.path.dirname(os.path.abspath(out))
    os.makedirs(folder, exist_ok=True)
    room = shutil.disk_usage(folder).free
    if room < total + (256 << 20):
        raise OSError(f"the packed file needs {total / 2**30:.1f} GB and the disk has {room / 2**30:.1f} GB free")
    part = out + ".part"
    done = 0
    try:
        with open(encoder, "rb") as source, open(part, "wb") as target:
            target.write(struct.pack("<Q", len(text)))
            target.write(text)
            source.seek(8 + length)
            left = data
            while left > 0:
                chunk = source.read(min(CHUNK, left))
                if not chunk:
                    raise ValueError(f"`{os.path.basename(encoder)}` ends before its last tensor")
                target.write(chunk)
                left -= len(chunk)
                done += len(chunk)
                if progress is not None:
                    progress(done, total)
            target.write(body)
        os.replace(part, out)
    finally:
        if os.path.exists(part):
            os.remove(part)
    if progress is not None:
        progress(total, total)
    return total


def _model_options(device: str) -> dict:
    if device == "cpu":
        return {"load_device": torch.device("cpu"), "offload_device": torch.device("cpu")}
    return {}


def _packed_clip(path: str, embedding_directory, model_options: dict):
    """The encoder in a packed file, loaded by core with the packed tensors left out."""
    import comfy.sd
    import comfy.utils

    state, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
    state = {name: value for name, value in state.items() if not name.startswith(PREFIX)}
    metadata = {name: value for name, value in (metadata or {}).items() if name != META}
    if model_options.get("custom_operations", None) is None:
        state, metadata = comfy.utils.convert_old_quants(state, model_prefix="", metadata=metadata)
    options = {}
    if "tokenizer_data" in inspect.signature(comfy.sd.load_text_encoder_state_dicts).parameters:
        options["tokenizer_data"] = {
            name: value for name, value in (metadata or {}).items() if name.endswith("_tokenizer_json")
        }
    from .. import qwen4

    if qwen4.is_qwen4(state):
        clip = qwen4.load(state, embedding_directory, model_options, tokenizer_data=options.get("tokenizer_data"))
    else:
        clip = comfy.sd.load_text_encoder_state_dicts(
            [state], embedding_directory=embedding_directory, clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
            model_options=model_options, **options,
        )
    clip.patcher.cached_patcher_init = (_packed_patcher, (path, embedding_directory, model_options))
    return clip


def _packed_patcher(path: str, embedding_directory, model_options: dict):
    return _packed_clip(path, embedding_directory, model_options).patcher


def load_encoder(path: str, device: str = "default"):
    """A text encoder file loaded by core as Load CLIP loads it, packed or not.

    Args:
        path: The encoder's ``.safetensors``.
        device: ``default`` = ComfyUI's choice; ``cpu`` = loaded and run on the CPU.
    """
    import comfy.sd
    import folder_paths

    embeddings = folder_paths.get_folder_paths("embeddings")
    options = _model_options(device)
    if is_packed(path):
        return _packed_clip(path, embeddings, options)
    from .. import qwen4

    if qwen4.is_qwen4_file(path):
        return qwen4.load_file(path, device)
    return comfy.sd.load_clip(ckpt_paths=[path], embedding_directory=embeddings,
                              clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION, model_options=options)
