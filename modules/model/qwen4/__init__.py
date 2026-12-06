"""Qwen4 MoE as a ComfyUI text encoder: Load CLIP opens a Qwen4 file, its n-gram table read in place.

:func:`register` hooks core's text encoder loader. ``model`` holds the network, ``ngram`` the table.
"""

from __future__ import annotations

import functools
import numbers

import torch

from ... import log

__all__ = ["NAME", "is_qwen4", "register"]

logger = log.get_logger("model.qwen4")

#: The name the encoder and its token dicts use.
NAME = "qwen4"

_PREFIX = "model.language_model."
_TABLE = ".ple.ple_embedding.ngram_embedding.shard_"
_MARK = "_was_qwen4"


def is_qwen4(sd: dict) -> bool:
    """Whether a text encoder state dict holds a Qwen4 MoE language model."""
    for prefix in (_PREFIX, "model."):
        if f"{prefix}layers.0.attn_hyper_connection.hc_norm.weight" in sd and f"{prefix}layers.0.mlp.gate.weight" in sd:
            return True
    return False


def _split(sd: dict):
    """``(state dict for the model, table shards)``, with the language model under ``model.``."""
    from .ngram import HostTable

    prefix = _PREFIX if any(k.startswith(_PREFIX) for k in sd) else "model."
    shards: dict[int, list] = {}
    out = {}
    for key, value in sd.items():
        if _TABLE in key:
            index, _, rest = key.split(_TABLE, 1)[1].partition(".")
            entry = shards.setdefault(int(index), [None, None])
            if rest == "weight":
                entry[0] = value
            elif rest == "weight_scale":
                entry[1] = value
            continue
        if key.startswith(prefix):
            out["model." + key[len(prefix):]] = value
    table = HostTable([tuple(shards[i]) for i in sorted(shards)]) if shards else None
    return out, table


def _clip_model():
    import comfy.sd1_clip

    from .model import Qwen4Transformer

    class Qwen4ClipModel(comfy.sd1_clip.SDClipModel):
        """Qwen4 as one of ComfyUI's text encoders, handing the token ids on beside the embeddings."""

        def __init__(self, device="cpu", layer="hidden", layer_idx=-2, dtype=None, attention_mask=True, model_options={}):
            config = dict(model_options.get("qwen4_config", {}))
            super().__init__(device=device, layer=layer, layer_idx=layer_idx, textmodel_json_config=config, dtype=dtype,
                             special_tokens={"pad": 248044}, layer_norm_hidden_state=False, model_class=Qwen4Transformer,
                             enable_attention_masks=False, return_attention_masks=False, model_options=model_options)
            table = model_options.get("qwen4_table")
            if table is not None:
                self.transformer.set_table(table)

        def process_tokens(self, tokens, device):
            out = super().process_tokens(tokens, device)
            ids = torch.tensor([[int(t) for t in row if isinstance(t, numbers.Integral)] for row in tokens],
                               dtype=torch.long, device=device)
            if ids.shape[1] != out[0].shape[1]:
                raise ValueError("Pictures reached Qwen4's text encoder, which reads text only.")
            self.transformer.hold_ids(ids)
            return out

        def forward(self, tokens):
            device = self.execution_device
            if device is None:
                import comfy.model_management

                device = comfy.model_management.get_torch_device()
            embeds, _, num_tokens, info = self.process_tokens(tokens, device)
            ids = self.transformer.held_ids(embeds)
            if isinstance(self.layer, list):
                wanted = self.layer
            elif self.layer == "all":
                wanted = "all"
            else:
                wanted = self.layer_idx
            out, taps = self.transformer(None, None, embeds=embeds, num_tokens=num_tokens, intermediate_output=wanted,
                                         dtype=torch.float32, embeds_info=info, input_ids=ids)
            z = out if self.layer == "last" else taps
            return z.float(), None

    return Qwen4ClipModel


def _clip_target(config: dict, table, stored_dtype=None):
    import comfy.sd1_clip
    import comfy.text_encoders.qwen35

    clip_model = _clip_model()

    class Qwen4TEModel(comfy.sd1_clip.SD1ClipModel):
        def __init__(self, device="cpu", dtype=None, model_options={}):
            dtype = stored_dtype if stored_dtype is not None else dtype
            options = {**model_options, "quantization_metadata": {"mixed_ops": True}, "qwen4_config": config,
                       "qwen4_table": table}
            super().__init__(device=device, dtype=dtype, name=NAME, clip_model=clip_model, model_options=options)

        def memory_estimation_function(self, token_weight_pairs, device=None):
            """Bytes an encode works in beside the weights, for the tokens it is handed."""
            from .model import EXPERT_BLOCK

            chunks = token_weight_pairs.get(NAME, []) if isinstance(token_weight_pairs, dict) else []
            tokens = max([len(chunk) for chunk in chunks] or [1])
            hidden, streams = int(config.get("hidden_size", 2048)), int(config.get("hc_count", 4))
            experts = EXPERT_BLOCK * 3 * int(config.get("moe_intermediate_size", 512)) * hidden * 2 * 2
            activations = tokens * hidden * streams * 4 * 24
            return experts + activations + (256 << 20)

    class Target:
        params = {}
        clip = Qwen4TEModel
        tokenizer = comfy.text_encoders.qwen35.tokenizer(model_type=NAME)

    return Target


def load(sd: dict, embedding_directory=None, model_options=None, disable_dynamic=False, tokenizer_data=None):
    """A ComfyUI CLIP for a Qwen4 state dict, its n-gram table left where it lies."""
    import dataclasses

    import comfy.sd
    import comfy.utils

    from .model import config_from_state_dict

    weights, table = _split(sd)
    config = dataclasses.asdict(config_from_state_dict(weights))
    parameters = comfy.utils.calculate_parameters(weights)
    norm = weights.get("model.layers.0.attn_hyper_connection.hc_norm.weight")
    stored = norm.dtype if norm is not None and norm.dtype in (torch.bfloat16, torch.float16, torch.float32) else None
    return comfy.sd.CLIP(_clip_target(config, table, stored), embedding_directory=embedding_directory, parameters=parameters,
                         tokenizer_data=dict(tokenizer_data or {}), state_dict=[weights],
                         model_options=dict(model_options or {}), disable_dynamic=disable_dynamic)


def register() -> None:
    """Teach core's text encoder loader Qwen4 MoE, so Load CLIP opens a Qwen4 file."""
    import comfy.sd

    current = comfy.sd.load_text_encoder_state_dicts
    if getattr(current, _MARK, False):
        return

    @functools.wraps(current)
    def load_text_encoder_state_dicts(state_dicts=[], embedding_directory=None, clip_type=comfy.sd.CLIPType.STABLE_DIFFUSION,
                                      model_options={}, disable_dynamic=False, tokenizer_data={}):
        if len(state_dicts) == 1 and is_qwen4(state_dicts[0]):
            return load(state_dicts[0], embedding_directory, model_options, disable_dynamic, tokenizer_data)
        return current(state_dicts, embedding_directory, clip_type, model_options, disable_dynamic, tokenizer_data)

    setattr(load_text_encoder_state_dicts, _MARK, True)
    comfy.sd.load_text_encoder_state_dicts = load_text_encoder_state_dicts
