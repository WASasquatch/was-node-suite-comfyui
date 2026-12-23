"""MiniMax H3 Ref2VA patches: Ref2VA's reference reading carried onto an fl2va transformer, after
DopeRef by Dopamine (CCP6), https://huggingface.co/CCP6/DopeRef.

Tensor names are ComfyUI's MiniMax H3 keys behind the prefixes below; metadata holds
``was_patch = h3_ref2va`` and the recipe JSON.
"""

from __future__ import annotations

import json

import torch

__all__ = ["FORMAT", "PatchInfo", "apply", "describe", "load"]

#: The metadata value naming the format.
FORMAT = "h3_ref2va"

#: ``set.<key>``: a tensor that replaces the model's own.
SET = "set."

#: ``delta.<key>.mask``: one bit per weight element, eight to a byte, first element in the lowest
#: bit. ``delta.<key>.values``: the amount added to each set element, in order.
DELTA = "delta."

#: ``base.adaln_t_table``: the fl2va AdaLN timebase the replaced AdaLN weights are written on.
BASE_TABLE = "base.adaln_t_table"

#: ``base.condition_proj.rows``: the leading rows of fl2va's ``condition_proj.weight``.
BASE_ROWS = "base.condition_proj.rows"

#: Grid points the AdaLN timebase is refitted over on a model without a table.
REFIT_POINTS = 8193

#: Relative error above which a refitted AdaLN timebase is reported as approximate.
REFIT_EXACT = 1e-4


class PatchInfo(dict):
    """What a patch file holds and what applying it did, as named strings and numbers."""


def load(path: str) -> tuple[dict, dict]:
    """Read a patch file.

    Args:
        path: A ``.safetensors`` patch file.

    Returns:
        ``(tensors, metadata)``.

    Raises:
        ValueError: The file is not a MiniMax H3 Ref2VA patch.
    """
    import comfy.utils
    from safetensors import safe_open

    with safe_open(path, framework="pt", device="cpu") as handle:
        meta = handle.metadata() or {}
    if meta.get("was_patch") != FORMAT:
        raise ValueError(
            "This file is not a MiniMax H3 Ref2VA patch: its metadata does not name one. "
            "Pick a Ref2VA patch from models/model_patches"
        )
    return comfy.utils.load_torch_file(path, safe_load=True), meta


def describe(meta: dict) -> str:
    """The recipe's name as the patch file records it, or ``patch``."""
    try:
        return str(json.loads(meta.get("recipe", "{}")).get("name") or "patch")
    except (TypeError, ValueError):
        return "patch"


def _plain(tensor) -> torch.Tensor:
    """A float32 CPU copy of a weight, dequantized when it is stored quantized."""
    dequantize = getattr(tensor, "dequantize", None)
    if callable(dequantize) and type(tensor) is not torch.Tensor:
        tensor = dequantize()
    return tensor.detach().to(device="cpu", dtype=torch.float32)


def _weight_adapter_base():
    import comfy.weight_adapter

    return comfy.weight_adapter.WeightAdapterBase


_ADAPTERS = {}


def _adapters():
    """The three adapter classes, built once on core's weight adapter base."""
    if _ADAPTERS:
        return _ADAPTERS
    import comfy.model_management

    base = _weight_adapter_base()

    def cast(tensor, like, dtype):
        return comfy.model_management.cast_to_device(tensor, like.device, dtype)

    class SetTo(base):
        """Moves a weight to a held tensor, all the way at strength 1."""

        name = "was_h3_set"

        def __init__(self, loaded_keys, weights):
            self.loaded_keys = loaded_keys
            self.weights = weights

        def calculate_weight(self, weight, key, strength, strength_model, offset, function,
                             intermediate_dtype=torch.float32, original_weight=None):
            target = cast(self.weights[0], weight, weight.dtype)
            if target.shape != weight.shape:
                return None
            if strength == 1.0:
                weight.copy_(target)
            else:
                weight.lerp_(target, float(strength))
            return weight

    class SetLowRank(base):
        """Moves a weight to the product of two held factors, all the way at strength 1."""

        name = "was_h3_set_lowrank"

        def __init__(self, loaded_keys, weights):
            self.loaded_keys = loaded_keys
            self.weights = weights

        def calculate_weight(self, weight, key, strength, strength_model, offset, function,
                             intermediate_dtype=torch.float32, original_weight=None):
            up = cast(self.weights[0], weight, intermediate_dtype)
            down = cast(self.weights[1], weight, intermediate_dtype)
            target = (up @ down).to(weight.dtype)
            if target.shape != weight.shape:
                return None
            if strength == 1.0:
                weight.copy_(target)
            else:
                weight.lerp_(target, float(strength))
            return weight

    class SparseDelta(base):
        """Adds a held amount to the elements a held bit mask selects."""

        name = "was_h3_sparse_delta"

        def __init__(self, loaded_keys, weights):
            self.loaded_keys = loaded_keys
            self.weights = weights

        def calculate_weight(self, weight, key, strength, strength_model, offset, function,
                             intermediate_dtype=torch.float32, original_weight=None):
            packed = self.weights[0].to(weight.device)
            values = cast(self.weights[1], weight, torch.float32)
            bits = torch.arange(8, device=weight.device, dtype=torch.uint8)
            mask = ((packed.unsqueeze(1) >> bits) & 1).bool().flatten()[:weight.numel()]
            if int(mask.numel()) != weight.numel():
                return None
            flat = weight.view(-1)
            picked = flat[mask].to(torch.float32)
            flat[mask] = (picked + values * float(strength)).to(weight.dtype)
            return weight

    _ADAPTERS.update(set=SetTo, lowrank=SetLowRank, sparse=SparseDelta)
    return _ADAPTERS


PATCH_ADAPTERS = ("was_h3_set", "was_h3_set_lowrank", "was_h3_sparse_delta")


def _drop_carried(patcher) -> bool:
    """Removes a Ref2VA patch an earlier node put on this clone.

    Args:
        patcher: A freshly cloned model patcher, whose patch lists are its own.

    Returns:
        ``True`` when an earlier patch was found and removed.
    """
    found = False
    for key in list(patcher.patches):
        entries = patcher.patches[key]
        kept = [entry for entry in entries if getattr(entry[1], "name", None) not in PATCH_ADAPTERS]
        if len(kept) != len(entries):
            found = True
            if kept:
                patcher.patches[key] = kept
            else:
                del patcher.patches[key]
    return found


def _which_base(diffusion, tensors) -> tuple[str, float, float]:
    """Whether the model's prompt projection is fl2va's, Ref2VA's, or near one of them.

    Returns:
        ``(kind, to_fl2va, to_ref2va)``: ``fl2va``, ``fl2va variant`` or ``ref2va``, and the
        relative distance of the model's leading rows to each.
    """
    rows = tensors[BASE_ROWS].float()
    target = tensors[SET + "condition_proj.weight"][: rows.shape[0]].float()
    own = _plain(diffusion.condition_proj.weight)[: rows.shape[0]]
    if own.shape != rows.shape:
        raise ValueError(
            f"This model's prompt projection is {tuple(own.shape)} and the patch's is "
            f"{tuple(rows.shape)}: the patch is for the MiniMax H3 video transformer"
        )
    to_fl = float((own - rows).norm() / rows.norm())
    to_ref = float((own - target).norm() / target.norm())
    if to_ref <= to_fl:
        return "ref2va", to_fl, to_ref
    return ("fl2va" if to_fl == 0.0 else "fl2va variant"), to_fl, to_ref


def _table_rebase(base_table: torch.Tensor, model_table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """The map taking a model's AdaLN table onto the patch's.

    Returns:
        ``(R, c, error)`` with ``base_table ~= model_table @ R.T + c`` and the relative error.
    """
    base = base_table.double()
    model = model_table.double()
    design = torch.cat([model, torch.ones(model.shape[0], 1, dtype=model.dtype)], dim=1)
    solution = torch.linalg.lstsq(design, base).solution
    fitted = design @ solution
    error = float((fitted - base).norm() / base.norm())
    return solution[:-1].T.float(), solution[-1].float(), error


def _embedding_rebase(diffusion, base_table: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """The map taking a model's SiLU time embedding onto the patch's AdaLN table.

    Returns:
        ``(M, c, error)`` with ``table(t) ~= silu(time_embedder(t)) @ M.T + c`` over a fine grid
        of t, the table read between its rows as the model reads it, and the relative error.
    """
    embedder = diffusion.time_embedder
    t = torch.linspace(0.0, 1.0, REFIT_POINTS, dtype=torch.float32)
    with torch.no_grad():
        half = embedder.freq_dim // 2
        freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half, dtype=torch.float32) / half)
        args = t[:, None] * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        hidden = torch.nn.functional.silu(
            emb @ _plain(embedder.proj_in.weight).T + _plain(embedder.proj_in.bias))
        out = hidden @ _plain(embedder.proj_out.weight).T + _plain(embedder.proj_out.bias)
        x = torch.nn.functional.silu(out).double()
    table = base_table.double()
    pos = t.double() * (table.shape[0] - 1)
    low = pos.floor().long().clamp(max=table.shape[0] - 2)
    target = torch.lerp(table[low], table[low + 1], (pos - low).unsqueeze(1))
    design = torch.cat([x, torch.ones(x.shape[0], 1, dtype=x.dtype)], dim=1)
    solution = torch.linalg.lstsq(design, target).solution
    error = float((design @ solution - target).norm() / target.norm())
    return solution[:-1].T.float(), solution[-1].float(), error


def apply(model, tensors: dict, meta: dict, strength: float):
    """A clone of a MiniMax H3 fl2va model carrying a Ref2VA patch.

    Args:
        model: A ``ModelPatcher`` of the MiniMax H3 video transformer, fl2va, pruned or not,
            in any precision.
        tensors: The patch file's tensors, from :func:`load`.
        meta: The patch file's metadata.
        strength: ``1`` for the patch as built, ``0`` for the model unchanged.

    Returns:
        ``(model, info)``: the patched clone and a :class:`PatchInfo`.

    Raises:
        ValueError: The model is not MiniMax H3's video transformer, or already reads
            references as Ref2VA does.
    """
    import comfy.model_base

    if not isinstance(getattr(model, "model", None), comfy.model_base.MiniMaxH3):
        raise ValueError(
            "H3 Ref2VA Patch takes the MiniMax H3 fl2va video transformer from Load Diffusion "
            f"Model, and this model is {type(getattr(model, 'model', None)).__name__}"
        )
    diffusion = model.get_model_object("diffusion_model")
    kind, to_fl, to_ref = _which_base(diffusion, tensors)
    if kind == "ref2va":
        raise ValueError(
            "This model already reads references the way Ref2VA does: its prompt projection is "
            f"{to_ref:.2%} from the patch's and {to_fl:.2%} from fl2va's. The patch turns an "
            "fl2va transformer into a Ref2VA one. Load minimax_h3_fl2va (any precision) and "
            "patch that"
        )

    adapters = _adapters()
    state = set(model.model.state_dict().keys())
    prefix = "diffusion_model."
    patches = {}
    info = PatchInfo(base=kind, recipe=describe(meta))

    def add(key, adapter):
        full = prefix + key
        if full not in state:
            raise ValueError(
                f"The model has no `{key}`, which the patch changes. The patch is for the "
                "MiniMax H3 video transformer with 50 blocks"
            )
        patches[full] = adapter

    base_table = tensors[BASE_TABLE].float()
    curves = bool(getattr(diffusion, "use_adaln_curves", False))
    adaln = {}
    for name, tensor in tensors.items():
        if name.startswith(SET) and ".adaln_proj." in name:
            adaln[name[len(SET):]] = tensor
    if curves:
        model_table = _plain(diffusion.adaln_t_table)
        if model_table.shape == base_table.shape and torch.equal(model_table, base_table):
            info["AdaLN"] = "fl2va timebase, as built"
            rebase = None
        else:
            rotation, offset, error = _table_rebase(base_table, model_table)
            info["AdaLN"] = f"refitted to this model's timebase, {error:.2e} error"
            rebase = (rotation, offset)
    else:
        mapping, offset, error = _embedding_rebase(diffusion, base_table)
        info["AdaLN"] = f"written on this model's time embedding, {error:.2e} error"
        info["AdaLN exact"] = error <= REFIT_EXACT
    for key, tensor in adaln.items():
        if not key.endswith(".weight"):
            continue
        bias_key = key[: -len(".weight")] + ".bias"
        weight = tensor.float()
        bias = adaln[bias_key].float()
        if curves:
            if rebase is not None:
                bias = bias + weight @ rebase[1]
                weight = weight @ rebase[0]
            add(key, adapters["set"](set(), (weight.to(tensor.dtype),)))
            add(bias_key, adapters["set"](set(), (bias.to(adaln[bias_key].dtype),)))
        else:
            add(key, adapters["lowrank"](set(), (weight, mapping)))
            add(bias_key, adapters["set"](set(), (bias + weight @ offset,)))

    replaced = changed = 0
    for name, tensor in tensors.items():
        if name.startswith(SET) and ".adaln_proj." not in name:
            add(name[len(SET):], adapters["set"](set(), (tensor,)))
            replaced += tensor.numel()
        elif name.startswith(DELTA) and name.endswith(".mask"):
            key = name[len(DELTA): -len(".mask")]
            values = tensors[f"{DELTA}{key}.values"]
            add(key, adapters["sparse"](set(), (tensor, values)))
            changed += values.numel()

    patched = model.clone()
    info["replaced earlier patch"] = _drop_carried(patched)
    applied = set(patched.add_patches(patches, float(strength)))
    missed = sorted(set(patches) - applied)
    if missed:
        raise ValueError(
            f"ComfyUI took {len(applied)} of the patch's {len(patches)} tensors and refused "
            f"`{missed[0][len(prefix):]}`. The model's layout differs from MiniMax H3 fl2va's"
        )
    info["tensors"] = len(patches)
    info["replaced"] = replaced
    info["sparse"] = changed
    info["to fl2va"] = to_fl
    return patched, info
