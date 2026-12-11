"""MiniMax H3 LoRAs in any common naming, put into the names and forms core applies.

Covers Diffusers and PEFT names, query, key and value slices, metadata alphas, time modulation
across pruned and unpruned forms, and PDD head banks.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from .. import log

__all__ = ["basis", "convert", "is_h3"]

logger = log.get_logger("lora.h3")

#: Prefixes trainers put before the transformer's own names.
PREFIX = re.compile(r"^(?:model\.diffusion_model\.|diffusion_model\.|base_model\.model\.|transformer\.|model\.)")

#: A block of the transformer or of its text refiner, and the module inside it.
BLOCK = re.compile(r"^(transformer_blocks|blocks|token_refiner\.refiner_blocks|token_refiner\.blocks)\.(\d+)\.(.+)$")

#: ``(down, up)`` factor name endings, in the spellings H3 LoRAs are saved in.
FACTORS = (
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_down.weight", ".lora_up.weight"),
    (".lora_A.default.weight", ".lora_B.default.weight"),
    (".lora.down.weight", ".lora.up.weight"),
    (".lora_A", ".lora_B"),
    (".lora_down", ".lora_up"),
)

#: Diffusers module names inside a block, and the H3 module each lands on.
RENAMED = {"attn.to_out.0": "attn.out_proj", "ff.net.2": "mlp.fc2", "ff.net.0.proj": "mlp.fc1"}

#: Metadata keys holding one alpha for every module.
ALPHA_KEYS = ("lora_alpha", "alpha", "ss_network_alpha")

#: Largest share of the time curve a basis fit may miss before a port is refused.
FIT_LIMIT = 1e-3

#: Header key the byte where tensor data starts is kept under.
DATA_START = "__data_start__"

#: Largest tensor read from a checkpoint, in bytes.
TENSOR_LIMIT = 512 << 20

#: Safetensors dtype names the reader takes, and their torch types.
DTYPES = {"F32": "float32", "F16": "float16", "BF16": "bfloat16", "F64": "float64"}

#: Names a checkpoint file must contain to be read for a basis.
CHECKPOINT_WORDS = ("h3", "minimax")

_basis_cache: dict[Any, tuple] = {}


def is_h3(model) -> bool:
    """Whether a ``ModelPatcher`` holds a MiniMax H3 transformer."""
    from ..model import pika_h3

    try:
        return pika_h3.is_minimax_h3(model)
    except Exception:  # noqa: BLE001
        return False


def _split(key: str) -> tuple[str, str, str] | None:
    """``(module, down suffix, up suffix)`` of a factor key, or None for any other key."""
    for down, up in FACTORS:
        if key.endswith(down):
            return key[: -len(down)], down, up
    return None


def _metadata_alpha(metadata: dict | None) -> float | None:
    """One alpha for every module, from a file's metadata."""
    for key in ALPHA_KEYS:
        value = (metadata or {}).get(key)
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            continue
    return None


def _header(path: str) -> dict | None:
    """A safetensors header without its metadata, or None."""
    from .output import HEADER_LIMIT

    try:
        with open(path, "rb") as handle:
            length = int.from_bytes(handle.read(8), "little")
            if length < 2 or length > HEADER_LIMIT:
                return None
            parsed = json.loads(handle.read(length))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(parsed, dict):
        return None
    parsed.pop("__metadata__", None)
    parsed[DATA_START] = 8 + length
    return parsed


def _checkpoints() -> list[tuple[str, dict]]:
    """``(path, header)`` of every H3 transformer file in the diffusion model folders."""
    import folder_paths

    found = []
    for name in folder_paths.get_filename_list("diffusion_models"):
        lowered = name.lower()
        if not lowered.endswith(".safetensors") or not any(word in lowered for word in CHECKPOINT_WORDS):
            continue
        path = folder_paths.get_full_path("diffusion_models", name)
        header = _header(path) if path else None
        if header is not None:
            found.append((path, header))
    return found


def _tensor(path: str, header: dict, ending: str):
    """The one tensor of a file whose name ends with ``ending``, read by seeking to it, or None."""
    import torch

    key = next((name for name in header if name != DATA_START and (name == ending or name.endswith("." + ending))), None)
    if key is None:
        return None
    entry = header[key]
    dtype = getattr(torch, DTYPES.get(entry.get("dtype"), ""), None)
    start, end = (int(value) for value in entry.get("data_offsets", (0, 0)))
    shape = [int(size) for size in entry.get("shape", [])]
    if dtype is None or end <= start or end - start > TENSOR_LIMIT:
        return None
    with open(path, "rb") as handle:
        handle.seek(header[DATA_START] + start)
        body = bytearray(handle.read(end - start))
    if len(body) != end - start:
        return None
    return torch.frombuffer(body, dtype=dtype).reshape(shape).clone()


def _time_curve(embedder_tensors: dict, points: int):
    """``silu(time_embedder(t))`` at ``points`` evenly spaced times, through core's time embedder."""
    import torch
    from comfy.ldm.minimax.model import TimeEmbedder
    import comfy.ops

    proj_in, proj_out = embedder_tensors["proj_in.weight"], embedder_tensors["proj_out.weight"]
    embedder = TimeEmbedder(int(proj_in.shape[1]), int(proj_in.shape[0]), int(proj_out.shape[0]),
                            dtype=torch.float32, operations=comfy.ops.disable_weight_init)
    embedder.load_state_dict({key: value.float() for key, value in embedder_tensors.items()})
    with torch.no_grad():
        times = torch.linspace(0.0, 1.0, points, dtype=torch.float32)
        return torch.nn.functional.silu(embedder(times)).double()


def _fit(table, curve) -> tuple[Any, Any, float]:
    """``(c, V, miss)`` with ``curve ~ c + table @ V.T``, and the share of the curve's varying part missed."""
    import torch

    design = torch.cat([torch.ones(table.shape[0], 1, dtype=torch.float64), table.double()], dim=1)
    solution = torch.linalg.solve(design.t() @ design, design.t() @ curve)
    missed = float((design @ solution - curve).norm() / (curve - curve.mean(0)).norm())
    return solution[0], solution[1:].t().contiguous(), missed


def _embedder_from(path: str, header: dict) -> dict | None:
    """A file's time embedder tensors, or None where it has none."""
    tensors = {}
    for part in ("proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias"):
        value = _tensor(path, header, f"time_embedder.{part}")
        if value is None:
            return None
        tensors[part] = value
    return tensors


def basis(model) -> tuple[Any, Any, str]:
    """How the time curve an unpruned H3 reads maps onto the table a pruned one reads.

    Args:
        model: A ``ModelPatcher`` holding a MiniMax H3 transformer.

    Returns:
        ``(c, V, source)``: the unpruned input is ``c + V @ table(t)``, as float64 tensors of
        ``(width,)`` and ``(width, table width)``, and a line naming the file the other form
        was read from. ``(None, None, reason)`` where no file of the other form fits.
    """
    import torch

    diffusion = model.get_model_object("diffusion_model")
    curve_form = bool(getattr(diffusion, "use_adaln_curves", False))
    if curve_form:
        table = diffusion.adaln_t_table.detach().float().cpu()
        tag = ("curve", tuple(table.shape), float(table.sum()))
    else:
        embedder = diffusion.time_embedder
        own = {name: value.detach().float().cpu() for name, value in embedder.state_dict().items()}
        tag = ("dense", float(own["proj_in.weight"].sum()), float(own["proj_out.weight"].sum()))
    if tag in _basis_cache:
        return _basis_cache[tag]

    best = None
    checked = 0
    for path, header in _checkpoints():
        try:
            if curve_form:
                if not any(str(name).endswith("time_embedder.proj_in.weight") for name in header):
                    continue
                tensors = _embedder_from(path, header)
                if tensors is None:
                    continue
                curve = _time_curve(tensors, int(table.shape[0]))
                c, v, missed = _fit(table, curve)
            else:
                if not any(name.endswith("adaln_t_table") for name in header):
                    continue
                other = _tensor(path, header, "adaln_t_table")
                curve = _time_curve(own, int(other.shape[0]))
                c, v, missed = _fit(other.float(), curve)
        except Exception as error:  # noqa: BLE001
            logger.debug("H3 time curve could not be read from %s (%s)", os.path.basename(path), error)
            continue
        checked += 1
        if best is None or missed < best[2]:
            best = (c, v, missed, os.path.basename(path))
    if best is None or best[2] > FIT_LIMIT:
        wanted = "an unpruned" if curve_form else "a pruned (curve)"
        reason = (f"no {wanted} MiniMax H3 transformer in the diffusion model folders"
                  + (f" fits this one ({checked} checked)" if checked else ""))
        answer = (None, None, reason)
    else:
        answer = (best[0], best[1], f"{best[3]}, missing {best[2]:.1e} of the time curve")
    _basis_cache[tag] = answer
    return answer


def _bank(weights, bias, label: str, target: str, entries: dict, key_map: dict) -> None:
    """Lay a PDD head bank of full heads out as core reads one: head 0, then each head less head 0."""
    import torch

    heads = weights.float()
    rows = torch.cat([heads[:1], heads[1:] - heads[:1]], dim=0).reshape(-1, heads.shape[-1])
    entries[f"{label}.set_weight"] = rows
    key_map[label] = f"diffusion_model.final_layer.{target}.weight"
    if bias is not None:
        values = bias.float()
        entries[f"{label}_bias.set_weight"] = torch.cat([values[:1], values[1:] - values[:1]], dim=0).reshape(-1)
        key_map[f"{label}_bias"] = f"diffusion_model.final_layer.{target}.bias"


def convert(model, state: dict, metadata: dict | None, name: str) -> tuple[dict, dict, list[str]]:
    """A MiniMax H3 LoRA in the names and forms core applies to this transformer.

    Args:
        model: The ``ModelPatcher`` the LoRA is for.
        state: The LoRA's tensors.
        metadata: Its safetensors metadata, or None.
        name: Its file name, for messages.

    Returns:
        ``(state, key_map, notes)``: tensors to hand core's loader, the extra ``{label: weight
        key}`` it needs beside core's own key map, and lines saying what was changed.
    """
    import comfy.utils
    import torch

    diffusion = model.get_model_object("diffusion_model")
    out_state: dict = {}
    key_map: dict = {}
    notes: list[str] = []
    default_alpha = _metadata_alpha(metadata)
    renamed = ported = 0
    inner = int(diffusion.blocks[0].attn.out_proj.weight.shape[1])
    ffn = int(diffusion.blocks[0].mlp.fc2.weight.shape[1])
    port = None

    def target_weight(key: str):
        try:
            return comfy.utils.get_attr(model.model, key)
        except AttributeError:
            return None

    def add(label: str, down, up, alpha, target, bias=None) -> None:
        out_state[f"{label}.lora_A.weight"] = down
        out_state[f"{label}.lora_B.weight"] = up
        if alpha is not None:
            out_state[f"{label}.alpha"] = torch.tensor(float(alpha))
        if bias is not None:
            out_state[f"{label}.diff_b"] = bias
        key_map[label] = target

    used: set[str] = set()
    for key in list(state):
        split = _split(key)
        if split is None or key in used or key.startswith(("lora_unet_", "lycoris_")):
            continue
        module, down_suffix, up_suffix = split
        up_key = module + up_suffix
        if up_key not in state:
            continue
        down, up = state[key], state[up_key]
        alpha_key = module + ".alpha"
        alpha = float(state[alpha_key]) if alpha_key in state else default_alpha
        pending = {key, up_key, alpha_key}
        bare = PREFIX.sub("", module)
        match = BLOCK.match(bare)
        if match:
            kind, index, inside = match.groups()
            root = (f"diffusion_model.blocks.{index}" if kind in ("transformer_blocks", "blocks")
                    else f"diffusion_model.token_refiner.blocks.{index}")
        else:
            root, inside = "diffusion_model", bare
        label = f"was_h3.{root}.{inside}"
        if inside in ("attn.to_q", "attn.to_k", "attn.to_v"):
            third = "qkv".index(inside[-1])
            add(label, down, up, alpha, (f"{root}.attn.qkv_proj.weight", (0, third * inner, inner)))
            used.update(pending)
            renamed += 1
            continue
        if inside == "ff.net.0.proj":
            half = up.shape[0] // 2
            add(label + ".value", down, up[:half], alpha, (f"{root}.mlp.fc1.weight", (0, ffn, ffn)))
            add(label + ".gate", down, up[half:], alpha, (f"{root}.mlp.fc1.weight", (0, 0, ffn)))
            used.update(pending)
            renamed += 1
            continue
        inside = RENAMED.get(inside, inside)
        target = f"{root}.{inside}.weight"
        weight = target_weight(target)
        changed = (down_suffix != ".lora_A.weight" or module != f"diffusion_model.{bare}"
                   or (alpha_key not in state and default_alpha is not None))
        bias = None
        if inside.endswith("adaln_proj.linear") and weight is not None and getattr(weight, "ndim", 0) == 2 \
                and int(down.shape[1]) != int(weight.shape[1]):
            if port is None:
                port = basis(model)
            c, v, source = port
            if c is None:
                notes.append(f"{name}: its time modulation is for the other form of MiniMax H3 and is left "
                             f"out: {source}. Put one in models/diffusion_models to bring it across.")
                used.update(pending)
                continue
            rank = int(down.shape[0])
            scale = (alpha / rank) if alpha is not None else 1.0
            a = down.double()
            if int(down.shape[1]) == int(v.shape[0]) and int(weight.shape[1]) == int(v.shape[1]):
                moved = a @ v
                offset = a @ c
            elif int(down.shape[1]) == int(v.shape[1]) and int(weight.shape[1]) == int(v.shape[0]):
                inverse = torch.linalg.pinv(v)
                moved = a @ inverse
                offset = -(moved @ c)
            else:
                continue
            down = moved.to(down.dtype if down.is_floating_point() else torch.float32)
            bias = (up.double() @ offset * scale).float()
            ported += 1
            changed = True
        if not changed:
            continue
        add(label, down, up, alpha, target, bias)
        used.update(pending)
        renamed += 1

    banks = 0
    for source, target in (("proj_out", "video_out"), ("audio_proj_out", "audio_out")):
        for prefix in ("", "diffusion_model.", "transformer."):
            weights = state.get(f"{prefix}{source}.weight")
            if weights is not None and getattr(weights, "ndim", 0) == 3:
                used.add(f"{prefix}{source}.weight")
                bias = state.get(f"{prefix}{source}.bias")
                if bias is not None:
                    used.add(f"{prefix}{source}.bias")
                _bank(weights, bias, f"was_h3.{target}_bank", target, out_state, key_map)
                banks += 1
                break

    converted = {key: value for key, value in state.items() if key not in used}
    converted.update(out_state)
    if renamed or banks:
        notes.append(f"{name}: {renamed} module(s) renamed for MiniMax H3"
                     + (f", {ported} time modulation part(s) moved across its pruned and unpruned forms "
                        f"through {port[2]}" if ported else "")
                     + (f", {banks} PDD head bank(s) laid out for core" if banks else ""))
    return converted, key_map, notes
