"""Qwen4 MoE as a ComfyUI text encoder: Load CLIP opens a Qwen4 file, its n-gram table read in place.

:func:`register` hooks core's text encoder loader. ``model`` holds the network, ``ngram`` the table.
"""

from __future__ import annotations

import functools
import inspect
import numbers

import torch

from ... import log

__all__ = ["NAME", "is_qwen4", "register"]

logger = log.get_logger("model.qwen4")

#: The name the encoder and its token dicts use.
NAME = "qwen4"

_PREFIX = "model.language_model."
_VISUAL = "model.visual."
_TABLE =".ple.ple_embedding.ngram_embedding.shard_"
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
        if key.startswith(_VISUAL):
            out["visual." + key[len(_VISUAL):]] = value
        elif key.startswith("lm_head."):
            out["model." + key] = value
        elif key.startswith(prefix):
            out["model." + key[len(prefix):]] = value
    table = HostTable([tuple(shards[i]) for i in sorted(shards)]) if shards else None
    return out, table


def _row_ids(row, info: list, config: dict) -> list[int]:
    """A token row as the ids the model reads, each picture or video span as its placeholder id repeated."""
    pads = {"image": int(config.get("image_token_id", 248056)), "video": int(config.get("video_token_id", 248057))}
    spans = iter(info)
    ids = []
    for token in row:
        if isinstance(token, numbers.Integral):
            ids.append(int(token))
            continue
        span = next(spans, None)
        if span is None or span.get("type") not in pads:
            raise ValueError("Qwen4 was handed an embedding it has no token for; only pictures and videos are read.")
        ids.extend([pads[span["type"]]] * int(span["size"]))
    return ids


def _clip_model():
    import comfy.sd1_clip
    import comfy.text_encoders.llama
    import comfy.text_encoders.qwen_vl

    from .model import Qwen4Transformer

    class Qwen4Generator(comfy.text_encoders.llama.BaseGenerate, Qwen4Transformer):
        """The Qwen4 network, writing text through ComfyUI's generation loop."""

    class Qwen4ClipModel(comfy.sd1_clip.SDClipModel):
        """Qwen4 as one of ComfyUI's text encoders, handing the token ids on beside the embeddings."""

        def __init__(self, device="cpu", layer="hidden", layer_idx=-2, dtype=None, attention_mask=True, model_options={}):
            config = dict(model_options.get("qwen4_config", {}))
            super().__init__(device=device, layer=layer, layer_idx=layer_idx, textmodel_json_config=config, dtype=dtype,
                             special_tokens={"pad": 248044}, layer_norm_hidden_state=False, model_class=Qwen4Generator,
                             enable_attention_masks=False, return_attention_masks=False, model_options=model_options)
            self.qwen4_config = config
            table = model_options.get("qwen4_table")
            if table is not None:
                self.transformer.set_table(table)

        def process_tokens(self, tokens, device):
            out = super().process_tokens(tokens, device)
            info = out[3] if len(out) > 3 else []
            ids = torch.tensor([_row_ids(row, info, self.qwen4_config) for row in tokens], dtype=torch.long, device=device)
            if ids.shape[1] != out[0].shape[1]:
                raise ValueError("Qwen4 could not place the token ids beside these embeddings.")
            self.transformer.hold_ids(ids)
            return out

        def generate(self, tokens, do_sample, max_length, temperature, top_k, top_p, min_p, repetition_penalty, seed,
                     presence_penalty=0.0, mtp=True):
            """Token ids written after ``tokens``, pictures and videos placed by their grid positions."""
            if isinstance(tokens, dict):
                tokens = next(iter(tokens.values()))
            rows = [[t[0] for t in row] for row in tokens]
            embeds, _, _, info = self.process_tokens(rows, self.execution_device)
            ids = self.transformer.held_ids(embeds)
            positions = comfy.text_encoders.qwen_vl.qwen2vl_mrope_position_ids(info, embeds.shape[1], embeds.device)
            return self.transformer.generate(embeds, do_sample, max_length, temperature, top_k, top_p, min_p,
                                             repetition_penalty, seed, presence_penalty=presence_penalty,
                                             position_ids=positions, initial_input_ids=ids)

        def forward(self, tokens):
            device = self.execution_device
            if device is None:
                import comfy.model_management

                device = comfy.model_management.get_torch_device()
            embeds, _, num_tokens, info = self.process_tokens(tokens, device)
            if any(span.get("type") in ("image", "video") for span in info):
                raise ValueError("Pictures reached Qwen4's text encoder, which encodes text only.")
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
        tokenizer = _tokenizer(comfy.text_encoders.qwen35.tokenizer(model_type=NAME))

    return Target


#: The block one picture takes in a Qwen4 user turn.
VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"


def chat_text(text: str, pictures: int = 0, thinking: bool = False, system_prompt: str = "") -> str:
    """One user turn in Qwen4's chat format, ending where the assistant's answer starts.

    Args:
        text: The user's words.
        pictures: Picture blocks placed before the words.
        thinking: True leaves the thinking block open; False closes it empty.
        system_prompt: System text, empty for none.
    """
    effort = "high" if thinking else "off"
    parts = [f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"]
    if system_prompt:
        parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{VISION_BLOCK * pictures}{text}<|im_end|>\n<|im_start|>assistant\n<think>")
    if not thinking:
        parts.append("</think>")
    return "".join(parts)


def _tokenizer(base):
    """``base`` writing Qwen4's chat format when a caller asks for a thinking setting, unchanged otherwise."""

    class Qwen4Tokenizer(base):
        def tokenize_with_weights(self, text, return_word_ids=False, llama_template=None, images=[], videos=[],
                                  prevent_empty_text=False, thinking=None, system_prompt="", **kwargs):
            chat = (thinking is not None and llama_template is None and not kwargs.get("skip_template", False)
                    and not str(text).startswith("<|im_start|>") and not videos and kwargs.get("video") is None)
            if chat:
                image = kwargs.pop("image", None)
                if image is not None and len(images) == 0:
                    images = [image[i:i + 1] for i in range(image.shape[0])]
                if prevent_empty_text and text == "":
                    text = " "
                text = chat_text(text, len(images), bool(thinking), system_prompt)
                system_prompt = ""
            return super().tokenize_with_weights(text, return_word_ids=return_word_ids, llama_template=llama_template,
                                                 images=images, videos=videos, prevent_empty_text=prevent_empty_text,
                                                 thinking=bool(thinking), system_prompt=system_prompt, **kwargs)

    return Qwen4Tokenizer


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
    signature = inspect.signature(current)

    @functools.wraps(current)
    def load_text_encoder_state_dicts(*args, **kwargs):
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            return current(*args, **kwargs)
        bound.apply_defaults()
        given = bound.arguments
        state_dicts = given.get("state_dicts") or []
        if len(state_dicts) == 1 and is_qwen4(state_dicts[0]):
            return load(state_dicts[0], given.get("embedding_directory"), given.get("model_options"),
                        bool(given.get("disable_dynamic", False)), given.get("tokenizer_data"))
        return current(*args, **kwargs)

    setattr(load_text_encoder_state_dicts, _MARK, True)
    comfy.sd.load_text_encoder_state_dicts = load_text_encoder_state_dicts
