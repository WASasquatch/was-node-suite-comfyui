"""What a LoRA file in the LoRA folders holds, read from its safetensors header alone.

``GET /was/lora/info?name=<name>`` answers its format, ranks, layers, model family, trigger
words and text metadata, or an error.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from .. import log
from .channel import NO_STORE

__all__ = ["ROUTE", "describe", "register_routes"]

logger = log.get_logger("interface.lora_info")

#: The one route answering for LoRA files.
ROUTE = "/was/lora/info"

#: Most metadata entries answered, and most characters of one.
MOST_ENTRIES = 60
MOST_CHARACTERS = 400

#: Most trigger words answered.
MOST_WORDS = 12

#: Metadata keys holding trigger words written as text, comma separated.
WORD_KEYS = ("modelspec.trigger_phrase", "trigger_words", "ss_trigger_words", "activation_text")

#: Metadata keys naming the model a file was trained on, first found answered.
BASE_KEYS = ("modelspec.architecture", "ss_base_model_version", "ss_sd_model_name", "base_model")

#: Key patterns naming a model family, first match answered.
FAMILIES = (
    (re.compile(r"adaln_proj|blocks[._]\d+[._]attn[._]qkv_proj"), "MiniMax H3"),
    (re.compile(r"double_blocks|single_blocks"), "FLUX"),
    (re.compile(r"input_blocks|output_blocks|down_blocks|up_blocks"), "Stable Diffusion"),
    (re.compile(r"blocks[._]\d+[._](self_attn|cross_attn)"), "Wan"),
    (re.compile(r"transformer_blocks[._]\d+[._](attn|img_mod)"), "Qwen Image or DiT"),
    (re.compile(r"layers[._]\d+[._](attention|feed_forward)"), "Lumina or Z-Image"),
)

#: Key prefixes of a LoRA's text encoder layers, which block weights leave alone.
TEXT_PREFIXES = ("lora_te", "text_encoder", "te_", "text_model", "clip_l", "clip_g", "t5xxl")

#: Factor suffixes giving a LoRA's rank, the rank being the first dimension.
DOWN_SUFFIXES = (".lora_down.weight", ".lora_A.weight", ".lora_down", ".lora_A.default.weight")


def _header(path: Path) -> dict | None:
    """A safetensors header, or None where the file is not one."""
    from ..lora.output import HEADER_LIMIT

    try:
        with open(path, "rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                return None
            length = int.from_bytes(prefix, "little")
            if length < 2 or length > HEADER_LIMIT:
                return None
            body = handle.read(length)
        if len(body) != length:
            return None
        parsed = json.loads(body)
    except (OSError, ValueError, RecursionError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _words(metadata: dict) -> list[str]:
    """Trigger words from the metadata: written ones first, then the most frequent training tags."""
    words: list[str] = []
    for key in WORD_KEYS:
        value = metadata.get(key)
        if isinstance(value, str):
            words += [word.strip() for word in value.split(",") if word.strip()]
    frequency = metadata.get("ss_tag_frequency")
    if isinstance(frequency, str) and len(words) < MOST_WORDS:
        try:
            sets = json.loads(frequency)
        except ValueError:
            sets = {}
        counted: dict[str, int] = {}
        for tags in sets.values() if isinstance(sets, dict) else ():
            if isinstance(tags, dict):
                for tag, count in tags.items():
                    if isinstance(count, (int, float)):
                        counted[str(tag).strip()] = counted.get(str(tag).strip(), 0) + int(count)
        words += [tag for tag, _ in sorted(counted.items(), key=lambda item: -item[1]) if tag]
    seen, kept = set(), []
    for word in words:
        if word.lower() not in seen:
            seen.add(word.lower())
            kept.append(word[:MOST_CHARACTERS])
    return kept[:MOST_WORDS]


def describe(name: str) -> tuple[int, dict]:
    """What one LoRA file holds.

    Args:
        name: The file as a LoRA menu lists it, or a full path inside a LoRA folder.

    Returns:
        ``(status, body)``: 200 and the description, or 4xx and ``{"error": ...}``.
    """
    import folder_paths

    from ..io import picker
    from ..util import sandbox

    try:
        listed = picker.model_name(name, ("loras",))
    except sandbox.PathNotAllowed as refused:
        return 403, {"error": str(refused)}
    path = folder_paths.get_full_path("loras", listed) if listed else None
    if not path or not os.path.isfile(path):
        return 404, {"error": f"`{listed}` is not a file in the LoRA folders."}
    if not str(path).lower().endswith(".safetensors"):
        return 415, {"error": f"`{listed}` is not a safetensors file, so its header cannot be read."}
    header = _header(Path(path))
    if header is None:
        return 422, {"error": f"`{listed}` has no readable safetensors header."}
    metadata = header.pop("__metadata__", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    keys = [key for key in header if isinstance(header[key], dict)]

    ranks = []
    for key in keys:
        if key.endswith(DOWN_SUFFIXES):
            shape = header[key].get("shape") or []
            if shape:
                ranks.append(int(shape[0]))
    kinds = []
    if any("lokr_w1" in key or "lokr_w2" in key for key in keys):
        kinds.append("LoKr")
    if any("hada_w1" in key for key in keys):
        kinds.append("LoHa")
    if ranks:
        kinds.append("LoRA")
    if any(key.endswith((".diff", ".diff_b", ".set_weight")) for key in keys):
        kinds.append("full weights")
    layers = {
        re.sub(r"\.(lora_[A-Za-z]+(\.default)?|lokr_\w+|hada_\w+|alpha|dora_scale|diff|diff_b)(\.weight)?$", "", key)
        for key in keys
    }
    joined = " ".join(keys[:400])
    family = next((label for pattern, label in FAMILIES if pattern.search(joined)), "")
    trained = next((str(metadata[key])[:MOST_CHARACTERS] for key in BASE_KEYS if metadata.get(key)), "")
    shown = {}
    for key in sorted(metadata)[:MOST_ENTRIES]:
        value = metadata[key]
        text = value if isinstance(value, str) else json.dumps(value)
        shown[str(key)[:MOST_CHARACTERS]] = text[:MOST_CHARACTERS] + ("..." if len(text) > MOST_CHARACTERS else "")
    from ..lora import blocks as lora_blocks

    model_keys = [key for key in keys if not key.startswith(TEXT_PREFIXES) and not key.endswith(".alpha")]
    return 200, {
        "blocks": lora_blocks.groups_of(model_keys, h3=family == "MiniMax H3"),
        "name": listed,
        "file_size": os.path.getsize(path),
        "format": " + ".join(kinds) or "unknown",
        "ranks": [min(ranks), max(ranks)] if ranks else [],
        "layers": len(layers),
        "model": family,
        "trained_on": trained,
        "trigger_words": _words(metadata),
        "metadata": shown,
    }


_registered = False


def register_routes() -> bool:
    """Register the route describing LoRA files.

    Returns:
        True when the route was registered. False when it was registered already, or when the
        server could not be reached, in which case the LoRA info window shows nothing.
    """
    global _registered
    if _registered:
        return False
    try:
        import asyncio

        from aiohttp import web
        from server import PromptServer

        @PromptServer.instance.routes.get(ROUTE)
        async def get_lora_info(request):
            status, body = await asyncio.to_thread(describe, request.query.get("name", ""))
            return web.json_response(body, status=status, headers=NO_STORE)

    except Exception as error:
        logger.warning(
            "%s was not registered (%s: %s), so the LoRA info window shows nothing",
            ROUTE, type(error).__name__, error,
        )
        return False
    _registered = True
    return True
