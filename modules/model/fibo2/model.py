"""Fibo 2.0 LoRA layer names, for ComfyUI's own Fibo 2.0 transformer."""

from __future__ import annotations

__all__ = ["CORE_IMAGE_MODEL", "diffusers_lora_keys", "is_fibo2", "lora_key_map", "raw_ffn_dim"]

#: The ``image_model`` ComfyUI's Fibo 2.0 support writes.
CORE_IMAGE_MODEL = "fibo2"


def raw_ffn_dim(dim: int) -> int:
    """The feed-forward width a Fibo 2.0 transformer of width ``dim`` was trained with."""
    return (dim * 8 // 3) // 64 * 64


def diffusers_lora_keys(unet_config: dict, output_prefix: str = "diffusion_model.") -> dict:
    """Diffusers layer names mapped to the native weights, as slices where layers are fused or padded.

    Args:
        unet_config: The model's unet config, this pack's or ComfyUI's own.
        output_prefix: Prefix the model's weights carry.

    Returns:
        Layer name -> weight key, or ``(weight key, (dim, offset, size))`` for part of one.
    """
    dim = unet_config["dim"]
    ffn_dim = unet_config["ffn_dim"]
    fused = unet_config.get("fused_ffn", True)
    raw = raw_ffn_dim(dim)
    blocks = [f"layers.{i}" for i in range(unet_config["n_layers"])]
    blocks += [f"noise_refiner.{i}" for i in range(unet_config["n_refiner_layers"])]
    perceiver = [f"perceiver.layers.{i}" for i in range(unet_config["perceiver_layers"])]
    texts = [f"layers.{i}.cross_attention" for i in unet_config["injection_layers"]]
    texts += [f"{layer}.{kind}" for layer in perceiver for kind in ("cross_attention", "self_attention")]
    ffns = [f"{block}.feed_forward" for block in blocks] + [f"{layer}.ffn" for layer in perceiver]

    out = {}
    for block in blocks:
        fused_qkv = f"{output_prefix}{block}.attention.qkv.weight"
        for index, name in enumerate("qkv"):
            out[f"{block}.attention.to_{name}"] = (fused_qkv, (0, index * dim, dim))
        out[f"{block}.attention.to_out.0"] = f"{output_prefix}{block}.attention.out.weight"
    for prefix in texts:
        out[f"{prefix}.to_q"] = f"{output_prefix}{prefix}.to_q.weight"
        out[f"{prefix}.to_k"] = (f"{output_prefix}{prefix}.to_kv.weight", (0, 0, dim))
        out[f"{prefix}.to_v"] = (f"{output_prefix}{prefix}.to_kv.weight", (0, dim, dim))
        out[f"{prefix}.to_out.0"] = f"{output_prefix}{prefix}.to_out.weight"
    if fused:
        for prefix in ffns:
            out[f"{prefix}.w1"] = (f"{output_prefix}{prefix}.w13.weight", (0, 0, raw))
            out[f"{prefix}.w3"] = (f"{output_prefix}{prefix}.w13.weight", (0, ffn_dim, raw))
            out[f"{prefix}.w2"] = (f"{output_prefix}{prefix}.w2.weight", (1, 0, raw))
    return out


def _config(model) -> dict:
    """The unet config of a ``ModelPatcher`` or a base model, or an empty dict."""
    inner = getattr(model, "model", model)
    return getattr(getattr(inner, "model_config", None), "unet_config", None) or {}


def is_fibo2(model) -> bool:
    """Whether a ``ModelPatcher`` holds ComfyUI's Fibo 2.0 transformer."""
    return _config(model).get("image_model") == CORE_IMAGE_MODEL


def lora_key_map(model) -> dict:
    """Diffusers and PEFT LoRA labels mapped to a Fibo 2.0 model's weights.

    Args:
        model: A ``ModelPatcher`` holding ComfyUI's Fibo 2.0 transformer.

    Returns:
        Label -> weight key or ``(weight key, slice)``, beside ComfyUI's own key map.
    """
    config = _config(model)
    inner = getattr(model, "model", model)
    key_map = {}
    for name, target in diffusers_lora_keys(config).items():
        for alias in (f"transformer.{name}", f"diffusion_model.{name}", name, f"lycoris_{name.replace('.', '_')}"):
            key_map[alias] = target
    for key in inner.state_dict():
        if key.startswith("diffusion_model.") and key.endswith(".weight"):
            key_map.setdefault(f"transformer.{key[len('diffusion_model.'):-len('.weight')]}", key)
    return key_map
