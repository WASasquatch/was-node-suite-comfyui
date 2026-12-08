"""Which graphics card a node means, and readings of it and of ComfyUI's loaded models.

Indices are the driver's, as ``nvidia-smi`` numbers them; ``-1`` is ComfyUI's card. Bytes
and degrees Celsius.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .. import log
from . import nvml

__all__ = ["Card", "loaded_models", "resolve", "snapshot", "temperature"]

logger = log.get_logger("gpu")

#: The index that names the card ComfyUI computes on.
COMPUTE_CARD = -1


@dataclass(frozen=True)
class Card:
    """One graphics card as a node addressed it.

    Attributes:
        index: The driver's index, or None where the driver library cannot be read.
        device: The torch device ComfyUI reaches the card through, or None for a card ComfyUI
            does not compute on.
        label: How a report names it, as ``GPU 0``.
        name: The product name, or the torch device's name.
    """

    index: int | None
    device: object | None
    label: str
    name: str


def _compute_device():
    """ComfyUI's compute device, or None on a machine computing on the processor."""
    try:
        from ..model import compute_device

        device = compute_device()
    except Exception as error:
        logger.debug("the compute device could not be read: %s", error)
        return None
    return None if getattr(device, "type", "cpu") == "cpu" else device


def _driver_index(device) -> int | None:
    """The driver's index for a torch device, matched by identifier, then by visible order."""
    if getattr(device, "type", "") != "cuda":
        return None
    position = device.index if device.index is not None else 0
    total = nvml.count() or 0
    if total <= 0:
        return None
    try:
        import torch

        wanted = str(getattr(torch.cuda.get_device_properties(device), "uuid", "") or "").lower()
    except Exception:
        wanted = ""
    if wanted:
        for index in range(total):
            found = (nvml.uuid(index) or "").lower()
            if found.removeprefix("gpu-") == wanted.removeprefix("gpu-"):
                return index
    visible = [part.strip() for part in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if part.strip()]
    if position < len(visible) and visible[position].isdigit():
        return int(visible[position])
    return position if position < total else None


def resolve(gpu: int = COMPUTE_CARD) -> Card:
    """The card a node's ``gpu`` input names.

    Args:
        gpu: The driver's index, or ``-1`` for the card ComfyUI computes on.

    Returns:
        The card. Its ``index`` is None where no driver library answers.
    """
    compute = _compute_device()
    compute_index = _driver_index(compute) if compute is not None else None
    if int(gpu) < 0:
        index, device = compute_index, compute
    else:
        total = nvml.count() or 0
        index = int(gpu) if int(gpu) < total else None
        device = compute if index is not None and index == compute_index else None
    if index is not None:
        label = f"GPU {index}"
        name = nvml.name(index) or label
    elif device is not None:
        label = str(device)
        try:
            import torch

            name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
        except Exception:
            name = str(device)
    else:
        label, name = "no GPU", "no graphics card found"
    return Card(index=index, device=device, label=label, name=name)


def temperature(card: Card) -> int | None:
    """The card's die temperature in degrees Celsius.

    Args:
        card: What :func:`resolve` answered.

    Returns:
        Degrees, from the driver library, else from torch's own reader, else None.
    """
    if card.index is not None:
        reading = nvml.temperature(card.index)
        if reading is not None:
            return reading
    if card.device is not None and getattr(card.device, "type", "") == "cuda":
        try:
            import torch

            return int(torch.cuda.temperature(card.device))
        except Exception as error:
            logger.debug("torch could not read the temperature of %s: %s", card.label, error)
    return None


def _kind(model) -> str:
    """A short word for what a loaded model is."""
    try:
        import comfy.model_base

        if isinstance(model, comfy.model_base.BaseModel):
            return "diffusion"
    except Exception:
        pass
    where = f"{type(model).__module__}.{type(model).__name__}".lower()
    if "autoencoder" in where or "vae" in where:
        return "vae"
    if "clip" in where or "text_encoder" in where or "t5" in where or "llama" in where or "qwen" in where:
        return "text encoder"
    if "controlnet" in where or "cldm" in where:
        return "controlnet"
    if "upscale" in where or "esrgan" in where or "spandrel" in where:
        return "upscaler"
    return "model"


def loaded_models(device=None) -> list[dict]:
    """The models ComfyUI holds loaded, largest first.

    Args:
        device: Keep only models loading onto this torch device. Every model when None.

    Returns:
        One mapping per model: ``name`` (its class), ``kind``, ``device``, ``size`` and
        ``loaded`` bytes, the second being what sits on the device now.
    """
    try:
        import comfy.model_management as management
    except Exception:
        return []
    found = []
    for entry in list(getattr(management, "current_loaded_models", []) or []):
        patcher = getattr(entry, "model", None)
        if patcher is None:
            continue
        model = getattr(patcher, "model", None)
        where = getattr(entry, "device", None)
        if device is not None and where is not None and str(where) != str(device):
            continue
        try:
            size = int(entry.model_memory())
        except Exception:
            size = 0
        try:
            loaded = int(entry.model_loaded_memory())
        except Exception:
            loaded = size
        found.append({
            "name": type(model).__name__ if model is not None else type(patcher).__name__,
            "kind": _kind(model),
            "device": str(where) if where is not None else "",
            "size": size,
            "loaded": max(0, min(loaded, size) if size else loaded),
        })
    found.sort(key=lambda item: item["size"], reverse=True)
    return found


def snapshot(card: Card) -> dict:
    """Everything a probe reports about one card.

    Args:
        card: What :func:`resolve` answered.

    Returns:
        ``card`` (readings of the card itself), ``memory`` (card and torch bytes) and
        ``models`` (:func:`loaded_models`). ``memory`` adds ``weights``, the loaded models' bytes on
        the card, and ``held``, the larger of those and torch's allocation. A missing reading is None.
    """
    index = card.index
    reading = {
        "index": index,
        "label": card.label,
        "name": card.name,
        "device": str(card.device) if card.device is not None else "",
        "driver": nvml.driver_version() if index is not None else None,
        "temperature": temperature(card),
        "target": nvml.threshold(index, nvml.THRESHOLD_TARGET) if index is not None else None,
        "slowdown": nvml.threshold(index, nvml.THRESHOLD_SLOWDOWN) if index is not None else None,
        "shutdown": nvml.threshold(index, nvml.THRESHOLD_SHUTDOWN) if index is not None else None,
        "utilization": None,
        "memory_utilization": None,
        "power": nvml.power(index) if index is not None else None,
        "power_limit": nvml.power_limit(index) if index is not None else None,
        "fan": nvml.fan(index) if index is not None else None,
        "clock": nvml.clock(index, nvml.CLOCK_GRAPHICS) if index is not None else None,
        "memory_clock": nvml.clock(index, nvml.CLOCK_MEMORY) if index is not None else None,
        "pstate": nvml.performance_state(index) if index is not None else None,
        "throttle": nvml.throttle_reasons(index) if index is not None else None,
    }
    busy = nvml.utilization(index) if index is not None else None
    if busy is not None:
        reading["utilization"], reading["memory_utilization"] = busy

    memory = {
        "total": None, "used": None, "free": None, "allocated": None, "reserved": None,
        "weights": 0, "held": None,
    }
    card_memory = nvml.memory(index) if index is not None else None
    if card_memory is not None:
        memory["total"], memory["used"], memory["free"] = card_memory
    if card.device is not None:
        try:
            import torch

            if card.device.type == "cuda":
                memory["allocated"] = int(torch.cuda.memory_allocated(card.device))
                memory["reserved"] = int(torch.cuda.memory_reserved(card.device))
                if memory["total"] is None:
                    free, total = torch.cuda.mem_get_info(card.device)
                    memory["total"], memory["free"], memory["used"] = int(total), int(free), int(total - free)
        except Exception as error:
            logger.debug("torch could not read the memory of %s: %s", card.label, error)
    models = loaded_models(card.device) if card.device is not None else []
    memory["weights"] = sum(model["loaded"] for model in models)
    if memory["allocated"] is not None or models:
        memory["held"] = max(memory["allocated"] or 0, memory["weights"])
    return {"card": reading, "memory": memory, "models": models}
