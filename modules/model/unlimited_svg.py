"""Unlimited-SVG: a picture redrawn as SVG markup by a vision encoder and a mixture of experts decoder.

The encoder is in ``modules/vendor/unlimited_svg``. The decoder keeps a preallocated cache, stacked
experts, and one CUDA graph per cache length bucket.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import os
import time
from pathlib import Path

from .. import log
from . import (
    NETWORK_FEATURE,
    ModelUnavailable,
    checkpoint_shapes,
    fetch_file,
    managed_module,
    model_directories,
    model_file_path,
    model_files,
    network_enabled,
)

__all__ = [
    "DTYPES",
    "FILE",
    "FOLDER",
    "Generated",
    "LoadedSVGModel",
    "REPOSITORY",
    "REVISION",
    "Settings",
    "UnlimitedSVGConfig",
    "describe",
    "generate",
    "load",
    "offered",
    "preprocess",
]

logger = log.get_logger("model.unlimited_svg")

#: ``folder_paths`` key, and the directory it names under ``models``.
FOLDER = "svg"

#: The local name of the released checkpoint.
FILE = "unlimited_svg_bf16.safetensors"

#: Where the checkpoint and its tokenizer are published, the commit they are fetched at, and the
#: checkpoint's own name there.
REPOSITORY = "baidu/Unlimited-SVG"
REVISION = "b639846504cd82058351bd2db65da17c4a848b6c"
REMOTE_FILE = "model-00001-of-000001.safetensors"
TOKENIZER = "tokenizer.json"

#: Weight types the loader offers; ``auto`` is bfloat16 where the device supports it.
DTYPES = ("auto", "bfloat16", "float16", "float32")

#: Extensions a checkpoint carries.
SUFFIXES = (".safetensors",)

#: The text after the picture in the prompt.
PROMPT_TEXT = " SVG:"

#: Tokens generated between two looks at the stop token, the progress bar and the cancel button.
CHECK_EVERY = 16

#: Cache length a decode graph is captured for is a multiple of this.
GRAPH_BUCKET = 1024

#: Working memory set aside for encoding the picture, beside the weights and the cache.
VISION_BYTES = 3 * 1024**3

#: A key every Unlimited-SVG checkpoint holds, and the shape it holds it at.
SIGNATURE = ("model.sam_model.pos_embed", [1, 64, 64, 768])


@dataclasses.dataclass(frozen=True)
class UnlimitedSVGConfig:
    """The released network's dimensions.

    Attributes:
        vocab_size: Rows of the token embedding and the output head.
        hidden_size: Width of the decoder.
        num_layers: Decoder layers.
        num_heads: Attention heads, each holding its own keys and values.
        head_dim: Width of one head.
        intermediate_size: Hidden width of the dense layers' MLP.
        moe_intermediate_size: Hidden width of one routed expert.
        n_routed_experts: Experts per mixture of experts layer.
        n_shared_experts: Experts' worth of width in the shared MLP every token passes through.
        experts_per_token: Routed experts a token is sent to.
        first_k_dense: Layers before the first mixture of experts layer.
        routed_scaling_factor: Multiplier on the routing weights.
        rope_theta: Base of the rotary position frequencies.
        rms_norm_eps: Epsilon of every RMS norm.
        bos_id: Token opening every prompt.
        eos_id: Token ending a generation.
        image_token_id: Placeholder token the picture's vectors replace.
        image_size: Side of the square the picture is padded to, in pixels.
        patch_size: Pixels per side of one encoder patch.
        downsample: Factor the encoder reduces its patch grid by.
        max_positions: Longest sequence the decoder was trained for.
    """

    vocab_size: int = 129280
    hidden_size: int = 1280
    num_layers: int = 12
    num_heads: int = 10
    head_dim: int = 128
    intermediate_size: int = 6848
    moe_intermediate_size: int = 896
    n_routed_experts: int = 64
    n_shared_experts: int = 2
    experts_per_token: int = 6
    first_k_dense: int = 1
    routed_scaling_factor: float = 1.0
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    bos_id: int = 0
    eos_id: int = 1
    image_token_id: int = 128815
    image_size: int = 2048
    patch_size: int = 16
    downsample: int = 4
    max_positions: int = 32768

    @property
    def grid(self) -> int:
        """Side of the picture's vector grid."""
        return math.ceil((self.image_size // self.patch_size) / self.downsample)

    @property
    def image_tokens(self) -> int:
        """Prompt positions the picture fills: each grid row and its row end, then a separator."""
        return self.grid * (self.grid + 1) + 1


@dataclasses.dataclass(frozen=True)
class Settings:
    """How one picture is turned into markup.

    Attributes:
        max_tokens: Most tokens generated, the stop token included.
        temperature: 0 picks the likeliest token every time; above 0 samples.
        top_p: Share of probability mass sampled from when sampling.
        seed: Seed of the sampler.
        graphs: Replay the decode step as a CUDA graph where the device allows it.
    """

    max_tokens: int = 16384
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    graphs: bool = True


@dataclasses.dataclass
class Generated:
    """What one generation produced.

    Attributes:
        text: The decoded tokens, the stop token left out.
        tokens: Tokens generated, the stop token included.
        finished: True when the model ended the markup itself rather than reaching the limit.
        seconds: Wall time from loading the weights to the last token.
        prompt_seconds: Encoding the picture and reading the prompt, up to the first token.
        path: ``graph decode`` or ``eager decode``.
        note: Why graphs were not used, empty when they were or were not asked for.
    """

    text: str = ""
    tokens: int = 0
    finished: bool = False
    seconds: float = 0.0
    prompt_seconds: float = 0.0
    path: str = "eager decode"
    note: str = ""

    @property
    def tokens_per_second(self) -> float:
        """Generated tokens per second after the first."""
        decode = self.seconds - self.prompt_seconds
        return (self.tokens - 1) / decode if decode > 0 and self.tokens > 1 else 0.0


@dataclasses.dataclass(frozen=True)
class LoadedSVGModel:
    """A checkpoint ready to run.

    Attributes:
        backend: The pack's model backend holding the network and its model patcher.
        tokenizer: The ``tokenizers`` tokenizer.
        name: The file name it was loaded from.
        config: The network's dimensions.
    """

    backend: object
    tokenizer: object
    name: str
    config: UnlimitedSVGConfig


def _score_bias(mask, dtype):
    """The additive score bias of a boolean mask: 0 where True, a quarter of the dtype's lowest value elsewhere."""
    import torch

    bias = torch.zeros(mask.shape, dtype=dtype, device=mask.device)
    return bias.masked_fill_(~mask, torch.finfo(dtype).min / 4)


def _attend(q, k, v, bias=None):
    """ComfyUI's language model attention over ``[1, heads, tokens, dim]`` tensors.

    Args:
        q, k, v: Queries, keys and values.
        bias: Additive ``[..., tokens, keys]`` score bias from :func:`_score_bias`, or None.

    Returns:
        ``[1, heads, tokens, dim]``.
    """
    import comfy.ldm.modules.attention as attention

    attend = attention.optimized_attention_for_device(q.device, mask=bias is not None, small_input=True)
    return attend(q, k, v, q.shape[1], mask=bias, skip_reshape=True, skip_output_reshape=True)


def _torch_modules():
    """Build the decoder's module classes, importing torch on first use."""
    import torch
    import torch.nn.functional as F
    from torch import nn

    from ..vendor.unlimited_svg.deepencoder import MlpProjector, build_clip_l, build_sam_vit_b

    class RMSNorm(nn.Module):
        """Root mean square norm computed in float32."""

        def __init__(self, size: int, eps: float):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(size))
            self.eps = eps

        def forward(self, x):
            """Normalise the last axis."""
            dtype = x.dtype
            x = x.float()
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
            return self.weight * x.to(dtype)

    class GatedMLP(nn.Module):
        """SiLU gated MLP with its gate and up projections in one matrix."""

        def __init__(self, hidden: int, inner: int):
            super().__init__()
            self.gate_up = nn.Linear(hidden, 2 * inner, bias=False)
            self.down = nn.Linear(inner, hidden, bias=False)

        def forward(self, x):
            """Run the MLP."""
            gate, up = self.gate_up(x).chunk(2, dim=-1)
            return self.down(F.silu(gate) * up)

    class MixtureOfExperts(nn.Module):
        """Softmax routed experts stacked as ``[experts, out, in]``, plus a shared MLP."""

        def __init__(self, c: UnlimitedSVGConfig):
            super().__init__()
            self.top_k = c.experts_per_token
            self.scale = c.routed_scaling_factor
            self.gate = nn.Linear(c.hidden_size, c.n_routed_experts, bias=False)
            self.w13 = nn.Parameter(torch.empty(c.n_routed_experts, 2 * c.moe_intermediate_size, c.hidden_size))
            self.w2 = nn.Parameter(torch.empty(c.n_routed_experts, c.hidden_size, c.moe_intermediate_size))
            self.shared = GatedMLP(c.hidden_size, c.moe_intermediate_size * c.n_shared_experts)

        def forward(self, x):
            """Route each token of ``[tokens, hidden]`` to its experts and add the shared MLP."""
            scores = self.gate(x).float().softmax(dim=-1)
            weight, index = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
            weight = weight * self.scale
            routed = self._one(x, weight, index) if x.shape[0] == 1 else self._many(x, weight, index)
            return routed + self.shared(x)

        def _one(self, x, weight, index):
            """One token: its experts gathered from the stacks and run as batched matrix products."""
            chosen = index[0]
            up = torch.bmm(self.w13.index_select(0, chosen), x.view(1, -1, 1).expand(self.top_k, -1, 1))
            gate, value = up.chunk(2, dim=1)
            out = torch.bmm(self.w2.index_select(0, chosen), F.silu(gate) * value)
            return (out.squeeze(-1).float() * weight[0, :, None]).sum(0, keepdim=True).to(x.dtype)

        def _many(self, x, weight, index):
            """Many tokens: sorted by expert, each expert run once over its tokens."""
            flat = index.view(-1)
            order = flat.argsort()
            counts = torch.bincount(flat, minlength=self.w13.shape[0]).tolist()
            tokens = x[order // self.top_k]
            outs = torch.empty_like(tokens)
            start = 0
            for expert, count in enumerate(counts):
                if not count:
                    continue
                part = tokens[start:start + count]
                gate, value = F.linear(part, self.w13[expert]).chunk(2, dim=-1)
                outs[start:start + count] = F.linear(F.silu(gate) * value, self.w2[expert])
                start += count
            placed = torch.empty_like(outs)
            placed[order] = outs
            mixed = (placed.view(*index.shape, -1).float() * weight.unsqueeze(-1)).sum(dim=1)
            return mixed.to(x.dtype)

    class Attention(nn.Module):
        """Multi-head attention with rotary positions and its projections fused into one."""

        def __init__(self, c: UnlimitedSVGConfig):
            super().__init__()
            self.heads = c.num_heads
            self.head_dim = c.head_dim
            width = c.num_heads * c.head_dim
            self.qkv = nn.Linear(c.hidden_size, 3 * width, bias=False)
            self.o = nn.Linear(width, c.hidden_size, bias=False)

        def project(self, x, cos, sin):
            """Queries, keys and values of ``[1, tokens, hidden]``, rotated, as ``[1, heads, tokens, dim]``."""
            tokens = x.shape[1]
            q, k, v = self.qkv(x).view(1, tokens, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
            return _rotate(q, cos, sin), _rotate(k, cos, sin), v

        def out(self, attended):
            """The output projection of ``[1, heads, tokens, dim]``."""
            tokens = attended.shape[2]
            return self.o(attended.transpose(1, 2).reshape(1, tokens, -1))

    def _rotate(x, cos, sin):
        """Apply rotary positions, the two halves of each head rotated against each other."""
        half = x.shape[-1] // 2
        turned = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * cos + turned * sin

    class Layer(nn.Module):
        """One decoder layer."""

        def __init__(self, c: UnlimitedSVGConfig, index: int):
            super().__init__()
            self.input_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
            self.attn = Attention(c)
            self.post_attention_layernorm = RMSNorm(c.hidden_size, c.rms_norm_eps)
            self.mlp = (GatedMLP(c.hidden_size, c.intermediate_size) if index < c.first_k_dense
                        else MixtureOfExperts(c))

        def feed(self, x):
            """The MLP half of the layer on ``[1, tokens, hidden]``."""
            h = self.post_attention_layernorm(x)
            if isinstance(self.mlp, MixtureOfExperts):
                return x + self.mlp(h.view(-1, h.shape[-1])).view_as(x)
            return x + self.mlp(h)

    class UnlimitedSVG(nn.Module):
        """The whole network: encoder, projector and decoder, named as the checkpoint names them."""

        def __init__(self, c: UnlimitedSVGConfig):
            super().__init__()
            self.config = c
            self.sam_model = build_sam_vit_b()
            self.vision_model = build_clip_l()
            self.projector = MlpProjector(input_dim=2048, n_embed=c.hidden_size)
            self.image_newline = nn.Parameter(torch.zeros(c.hidden_size))
            self.view_seperator = nn.Parameter(torch.zeros(c.hidden_size))
            self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
            self.layers = nn.ModuleList(Layer(c, index) for index in range(c.num_layers))
            self.norm = RMSNorm(c.hidden_size, c.rms_norm_eps)
            self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
            self._rope = None

        def encode_image(self, pixels):
            """The picture's vectors in prompt order.

            Args:
                pixels: ``[1, 3, size, size]`` normalised to ``[-1, 1]``.

            Returns:
                ``[image_tokens, hidden]``: each grid row followed by the row end vector, then the
                separator.
            """
            sam = self.sam_model(pixels)
            clip = self.vision_model(pixels, sam)
            features = torch.cat((clip[:, 1:], sam.flatten(2).permute(0, 2, 1)), dim=-1)
            features = self.projector(features)
            _, count, width = features.shape
            side = math.isqrt(count)
            grid = features.view(side, side, width)
            rows = torch.cat([grid, self.image_newline[None, None, :].to(grid.dtype).expand(side, 1, width)], dim=1)
            return torch.cat([rows.view(-1, width), self.view_seperator[None, :].to(grid.dtype)], dim=0)

        def rope(self, length: int, device, dtype):
            """Cosine and sine tables for ``length`` positions, kept until a longer one is asked for."""
            held = self._rope
            if held is not None and held[0].shape[0] >= length and held[0].device == device and held[0].dtype == dtype:
                return held
            c = self.config
            inv_freq = 1.0 / (c.rope_theta ** (torch.arange(0, c.head_dim, 2, device=device, dtype=torch.float32)
                                              / c.head_dim))
            freqs = torch.outer(torch.arange(length, device=device, dtype=torch.float32), inv_freq)
            angles = torch.cat((freqs, freqs), dim=-1)
            self._rope = (angles.cos().to(dtype), angles.sin().to(dtype))
            return self._rope

        def prefill(self, embeds, cache):
            """Read the whole prompt into the cache.

            Args:
                embeds: ``[1, tokens, hidden]``.
                cache: A :class:`KVCache` at least ``tokens`` long.

            Returns:
                ``[1, vocab]`` float32 logits for the token after the prompt.
            """
            tokens = embeds.shape[1]
            cos, sin = self.rope(cache.length, embeds.device, embeds.dtype)
            cos, sin = cos[:tokens], sin[:tokens]
            x = embeds
            for index, layer in enumerate(self.layers):
                q, k, v = layer.attn.project(layer.input_layernorm(x), cos, sin)
                cache.keys[index][:, :, :tokens] = k
                cache.values[index][:, :, :tokens] = v
                x = x + layer.attn.out(F.scaled_dot_product_attention(q, k, v, is_causal=True))
                x = layer.feed(x)
            return self.lm_head(self.norm(x[:, -1:]))[:, -1].float()

        def decode(self, token, position, cache, span: int, masked: bool):
            """One token through every layer.

            Args:
                token: ``[1]`` token id.
                position: ``[1]`` position of that token.
                cache: The :class:`KVCache` the prompt was read into.
                span: Cache positions attended over, from the first.
                masked: Hide cache positions after ``position``, for a ``span`` past it.

            Returns:
                ``[1, vocab]`` float32 logits for the next token.
            """
            x = self.embed_tokens(token)[None]
            cos, sin = self.rope(cache.length, x.device, x.dtype)
            cos, sin = cos.index_select(0, position), sin.index_select(0, position)
            mask = _score_bias((cache.positions[:span] <= position).view(1, 1, 1, span), x.dtype) if masked else None
            for index, layer in enumerate(self.layers):
                q, k, v = layer.attn.project(layer.input_layernorm(x), cos, sin)
                cache.keys[index].index_copy_(2, position, k)
                cache.values[index].index_copy_(2, position, v)
                attended = _attend(q, cache.keys[index][:, :, :span], cache.values[index][:, :, :span], mask)
                x = layer.feed(x + layer.attn.out(attended))
            return self.lm_head(self.norm(x))[:, -1].float()

    return UnlimitedSVG


class KVCache:
    """Keys and values for every layer, allocated once for the longest sequence a run can reach.

    Attributes:
        keys: One ``[1, heads, length, head_dim]`` tensor per layer.
        values: The same for values.
        positions: ``arange(length)`` on the cache's device.
        length: Positions the cache holds.
    """

    def __init__(self, config: UnlimitedSVGConfig, length: int, device, dtype):
        import torch

        shape = (1, config.num_heads, length, config.head_dim)
        self.keys = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.num_layers)]
        self.values = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(config.num_layers)]
        self.positions = torch.arange(length, device=device)
        self.length = length

    @staticmethod
    def bytes(config: UnlimitedSVGConfig, length: int, element: int) -> int:
        """Bytes a cache of ``length`` positions takes at ``element`` bytes per value."""
        return 2 * config.num_layers * config.num_heads * config.head_dim * length * element


def available() -> list[str]:
    """Checkpoints on disk, the released name first.

    Returns:
        Names relative to whichever model directory holds them.
    """
    found = model_files(FOLDER, suffixes=SUFFIXES)
    return sorted(found, key=lambda name: (Path(name).name != FILE, name))


def offered() -> list[str]:
    """What the loader's menu lists: the checkpoints on disk, and the released name when it is not there.

    Returns:
        Never empty.
    """
    found = available()
    if any(Path(name).name == FILE for name in found):
        return found
    return found + [FILE]


def _by_hand() -> str:
    """Where the released files can be downloaded by hand, as a sentence."""
    return (
        f"Download {REMOTE_FILE} from https://huggingface.co/{REPOSITORY}, save it in ComfyUI/models/{FOLDER} "
        f"as {FILE}, and put {TOKENIZER} from the same page beside it."
    )


def resolve(name: str) -> Path:
    """Locate a checkpoint, fetching the released one when that is allowed.

    Args:
        name: A name from :func:`offered`.

    Returns:
        The path to the file.

    Raises:
        ModelUnavailable: The file is not on disk and could not be fetched.
    """
    found = model_file_path(FOLDER, name)
    if found is not None:
        return found
    directories = model_directories(FOLDER)
    if Path(str(name)).name == FILE and network_enabled() and directories:
        return _fetch(REMOTE_FILE, directories[0], FILE)
    searched = ", ".join(str(directory) for directory in directories) or "no directory at all"
    where = (
        f"{_by_hand()} Setting {NETWORK_FEATURE}: true in config.yaml fetches both on first use instead."
        if Path(str(name)).name == FILE
        else f"Put it in ComfyUI/models/{FOLDER}."
    )
    raise ModelUnavailable(f"The Unlimited-SVG checkpoint {name} was not found. {where} Searched: {searched}.")


def tokenizer_path(checkpoint: Path) -> Path:
    """Locate ``tokenizer.json``: beside the checkpoint, in any svg folder, or fetched.

    Args:
        checkpoint: The checkpoint being loaded.

    Returns:
        The path to the tokenizer.

    Raises:
        ModelUnavailable: No tokenizer is on disk and fetching is off or failed.
    """
    beside = checkpoint.parent / TOKENIZER
    if beside.is_file():
        return beside
    found = model_file_path(FOLDER, TOKENIZER)
    if found is not None:
        return found
    if network_enabled():
        return _fetch(TOKENIZER, checkpoint.parent, TOKENIZER)
    raise ModelUnavailable(
        f"Unlimited-SVG needs {TOKENIZER} beside {checkpoint.name}. Download it from "
        f"https://huggingface.co/{REPOSITORY} into the folder holding the checkpoint, or set "
        f"{NETWORK_FEATURE}: true in config.yaml to fetch it on first use."
    )


def _fetch(remote: str, target: Path, local: str) -> Path:
    """Download one file of the release into ``target`` under the name ``local``.

    Raises:
        ModelUnavailable: The download did not complete.
    """
    return fetch_file(
        REPOSITORY, remote, target, saved_as=local, revision=REVISION, what=remote,
        advice=f"{_by_hand()} Then press R on the canvas.",
    )


def _dtype(name: str, device=None):
    """The torch dtype a :data:`DTYPES` name stands for on the compute device."""
    import torch

    if name in ("bfloat16", "float16", "float32"):
        return getattr(torch, name)
    try:
        import comfy.model_management

        device = device if device is not None else comfy.model_management.get_torch_device()
        bf16 = comfy.model_management.should_use_bf16(device)
    except Exception:
        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    return torch.bfloat16 if bf16 else torch.float32


def _converted(state: dict, config: UnlimitedSVGConfig, dtype) -> dict:
    """The checkpoint's tensors under this module's names, experts stacked and projections fused.

    Args:
        state: The checkpoint, emptied as it is read.
        config: The network's dimensions.
        dtype: The weight type every tensor is cast to.

    Returns:
        A state dict for the network.

    Raises:
        ValueError: A tensor the network needs is missing.
    """
    import torch

    def take(key):
        try:
            return state.pop(key).to(dtype)
        except KeyError:
            raise ValueError(f"the checkpoint has no {key}, so it is not an Unlimited-SVG checkpoint") from None

    out = {}
    for key in [key for key in state if key.startswith(("model.sam_model.", "model.vision_model.",
                                                          "model.projector."))]:
        if key.endswith(".position_ids"):
            continue
        out[key.removeprefix("model.")] = take(key)
    for name in ("image_newline", "view_seperator", "norm.weight", "embed_tokens.weight"):
        out[name] = take(f"model.{name}")
    out["lm_head.weight"] = take("lm_head.weight")
    for index in range(config.num_layers):
        source, target = f"model.layers.{index}.", f"layers.{index}."
        for norm in ("input_layernorm", "post_attention_layernorm"):
            out[f"{target}{norm}.weight"] = take(f"{source}{norm}.weight")
        out[f"{target}attn.qkv.weight"] = torch.cat(
            [take(f"{source}self_attn.{part}_proj.weight") for part in ("q", "k", "v")], dim=0)
        out[f"{target}attn.o.weight"] = take(f"{source}self_attn.o_proj.weight")
        if index < config.first_k_dense:
            out[f"{target}mlp.gate_up.weight"] = torch.cat(
                [take(f"{source}mlp.gate_proj.weight"), take(f"{source}mlp.up_proj.weight")], dim=0)
            out[f"{target}mlp.down.weight"] = take(f"{source}mlp.down_proj.weight")
            continue
        out[f"{target}mlp.gate.weight"] = take(f"{source}mlp.gate.weight")
        out[f"{target}mlp.shared.gate_up.weight"] = torch.cat(
            [take(f"{source}mlp.shared_experts.gate_proj.weight"), take(f"{source}mlp.shared_experts.up_proj.weight")],
            dim=0)
        out[f"{target}mlp.shared.down.weight"] = take(f"{source}mlp.shared_experts.down_proj.weight")
        experts = f"{source}mlp.experts."
        out[f"{target}mlp.w13"] = torch.stack([
            torch.cat([take(f"{experts}{expert}.gate_proj.weight"), take(f"{experts}{expert}.up_proj.weight")], dim=0)
            for expert in range(config.n_routed_experts)
        ])
        out[f"{target}mlp.w2"] = torch.stack([
            take(f"{experts}{expert}.down_proj.weight") for expert in range(config.n_routed_experts)
        ])
    if state:
        logger.debug("%d checkpoint tensor(s) the network does not read were left out", len(state))
    return out


def build(state: dict, dtype, config: UnlimitedSVGConfig | None = None):
    """The network built from a checkpoint's tensors.

    Args:
        state: The checkpoint as ``{name: tensor}``, emptied as it is read.
        dtype: The weight type.
        config: The network's dimensions, the released ones when left out.

    Returns:
        The network in eval mode on the CPU.

    Raises:
        ValueError: A tensor is missing or has the wrong shape.
    """
    import torch

    config = config or UnlimitedSVGConfig()
    network = _torch_modules()
    with torch.device("meta"):
        model = network(config)
    weights = _converted(state, config, dtype)
    try:
        model.load_state_dict(weights, strict=True, assign=True)
    except RuntimeError as error:
        raise ValueError(f"the checkpoint does not fit the Unlimited-SVG network: {error}") from error
    embeddings = model.vision_model.embeddings
    embeddings.position_ids = torch.arange(embeddings.num_positions).expand((1, -1))
    return model.eval().requires_grad_(False)


def _read(path: Path) -> dict:
    """Every tensor of a safetensors checkpoint, on the CPU."""
    try:
        import comfy.utils

        return comfy.utils.load_torch_file(str(path), safe_load=True)
    except ImportError:
        from safetensors.torch import load_file

        return load_file(str(path))


def load(name: str, dtype: str = "auto", device: str | None = None) -> LoadedSVGModel:
    """The checkpoint in one file, built once and registered with ComfyUI's model management.

    Args:
        name: A name from :func:`offered`, or one a wired path resolved to.
        dtype: One of :data:`DTYPES`.
        device: Device name for inference, or ``None`` for ComfyUI's compute device.

    Returns:
        The loaded model.

    Raises:
        ModelUnavailable: The checkpoint or its tokenizer is not on disk and could not be fetched.
        ValueError: The file is not an Unlimited-SVG checkpoint.
    """
    from .. import deps

    path = resolve(name)
    shapes = checkpoint_shapes(path)
    key, shape = SIGNATURE
    if shapes.get(key) != shape:
        raise ValueError(
            f"{path.name} is not an Unlimited-SVG checkpoint (it holds no {key} of shape {shape}). "
            f"Pick {FILE}, from https://huggingface.co/{REPOSITORY}."
        )
    tokenizers = deps.require("tokenizers")
    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_path(path)))
    weights = _dtype(dtype)
    stamp = ("unlimited_svg", str(path), path.stat().st_mtime_ns, str(weights))
    backend = managed_module(stamp, lambda: build(_read(path), weights), device=device, name="Unlimited-SVG")
    return LoadedSVGModel(backend, tokenizer, path.name, UnlimitedSVGConfig())


def describe(loaded: LoadedSVGModel) -> dict:
    """What a loaded checkpoint is, as named strings.

    Args:
        loaded: A :class:`LoadedSVGModel`.

    Returns:
        ``file``, ``parameters``, ``experts``, ``dtype``, ``runs on`` and ``rests on``.
    """
    model = loaded.backend.model
    c = loaded.config
    total = sum(parameter.numel() for parameter in model.parameters())
    return {
        "file": loaded.name,
        "parameters": f"{total / 1e9:.2f} B",
        "experts": f"{c.experts_per_token} of {c.n_routed_experts} per token",
        "dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
        "runs on": str(loaded.backend.load_device),
        "rests on": str(loaded.backend.offload_device),
    }


def preprocess(frame, config: UnlimitedSVGConfig | None = None):
    """One IMAGE frame as the encoder reads it: alpha on white, padded grey to a square, normalised.

    Args:
        frame: ``[height, width, channels]`` in ``[0, 1]``, with 1, 3 or 4 channels.
        config: The network's dimensions.

    Returns:
        ``[1, 3, size, size]`` float32 in ``[-1, 1]`` on the CPU.
    """
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    config = config or UnlimitedSVGConfig()
    pixels = frame.detach().float().cpu().clamp(0, 1)
    if pixels.shape[-1] == 1:
        pixels = pixels.expand(-1, -1, 3)
    if pixels.shape[-1] == 4:
        alpha = pixels[..., 3:]
        pixels = pixels[..., :3] * alpha + (1.0 - alpha)
    array = (pixels[..., :3].numpy() * 255.0).round().astype(np.uint8)
    side = config.image_size
    padded = ImageOps.pad(Image.fromarray(array, "RGB"), (side, side), method=Image.Resampling.BICUBIC,
                          color=(127, 127, 127))
    tensor = torch.from_numpy(np.asarray(padded, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
    return (tensor - 0.5) / 0.5


def prompt_ids(loaded: LoadedSVGModel) -> list[int]:
    """The prompt: the opening token, the picture's placeholders, then the instruction text."""
    c = loaded.config
    text = loaded.tokenizer.encode(PROMPT_TEXT, add_special_tokens=False).ids
    return [c.bos_id] + [c.image_token_id] * c.image_tokens + list(text)


def memory_required(config: UnlimitedSVGConfig, prompt: int, max_tokens: int, element: int) -> int:
    """Bytes of working memory one generation needs beside the weights."""
    logits = 64 * config.vocab_size * 4
    return KVCache.bytes(config, prompt + max_tokens, element) + VISION_BYTES + logits


def _graph_refusal(device, settings: Settings) -> str:
    """Why the decode step runs eagerly, or an empty string when graphs apply."""
    if not settings.graphs:
        return "graphs turned off"
    if device.type != "cuda":
        return f"graphs need CUDA, and this runs on {device.type}"
    try:
        import comfy.model_management

        if getattr(comfy.model_management.args, "disable_cuda_graphs", False):
            return "ComfyUI was started with --disable-cuda-graphs"
    except Exception:
        pass
    return ""


def _span(cache, at: int) -> int:
    """Cache positions a step at position ``at`` attends over: the next multiple of the bucket."""
    return min(cache.length, (at // GRAPH_BUCKET + 1) * GRAPH_BUCKET)


class _GraphedDecode:
    """The decode step captured as one CUDA graph per cache length bucket."""

    def __init__(self, model, cache, token, position):
        self.model, self.cache, self.token, self.position = model, cache, token, position
        self.graph = None
        self.output = None
        self.span = 0

    def __call__(self, at: int):
        """Logits for the token held in ``token`` at position ``at``."""
        span = _span(self.cache, at)
        if span != self.span:
            self._capture(span)
        self.graph.replay()
        return self.output

    def _capture(self, span: int) -> None:
        """Capture the step for ``span`` cache positions, dropping the previous graph."""
        import torch

        self.graph = self.output = None
        self.span = 0
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.model.decode(self.token, self.position, self.cache, span, True)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            output = self.model.decode(self.token, self.position, self.cache, span, True)
        self.graph, self.output, self.span = graph, output, span


def _sampler(settings: Settings, device):
    """A function choosing the next token from ``[1, vocab]`` float32 logits, as ``[1]``."""
    import torch

    if settings.temperature <= 0:
        return lambda logits: logits.argmax(dim=-1)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(settings.seed) & 0xFFFFFFFFFFFFFFFF)
    temperature = float(settings.temperature)
    top_p = float(settings.top_p)

    def sample(logits):
        probs = (logits / temperature).softmax(dim=-1)
        if top_p < 1.0:
            ordered, order = probs.sort(dim=-1, descending=True)
            dropped = (ordered.cumsum(dim=-1) - ordered) > top_p
            ordered = ordered.masked_fill(dropped, 0.0)
            probs = torch.zeros_like(probs).scatter_(-1, order, ordered)
        return torch.multinomial(probs, 1, generator=generator)[:, 0]

    return sample


def generate(loaded: LoadedSVGModel, pixels, settings: Settings, on_tokens=None) -> Generated:
    """Turn one preprocessed picture into markup.

    Args:
        loaded: The model.
        pixels: ``[1, 3, size, size]`` from :func:`preprocess`.
        settings: How to generate.
        on_tokens: Called as ``on_tokens(count, ids)`` every :data:`CHECK_EVERY` tokens with the ids so
            far; it may raise to stop the run.

    Returns:
        What was generated.
    """
    import torch

    started = time.perf_counter()
    model = loaded.backend.model
    config = loaded.config
    dtype = next(model.parameters()).dtype
    ids = prompt_ids(loaded)
    limit = max(1, min(int(settings.max_tokens), config.max_positions - len(ids)))
    element = torch.finfo(dtype).bits // 8
    device = loaded.backend.load(memory_required(config, len(ids), limit, element))
    result = Generated()
    with torch.inference_mode():
        autocast = device.type == "cuda" and dtype in (torch.bfloat16, torch.float16)
        with torch.autocast("cuda", dtype=dtype) if autocast else contextlib.nullcontext():
            vectors = model.encode_image(pixels.to(device=device, dtype=dtype)).to(dtype)
        prompt = torch.tensor(ids, device=device)
        embeds = model.embed_tokens(prompt)
        placeholders = (prompt == config.image_token_id).nonzero().view(-1)
        embeds[placeholders] = vectors
        cache = KVCache(config, len(ids) + limit, device, dtype)
        logits = model.prefill(embeds[None], cache)
        del vectors, embeds

        sample = _sampler(settings, device)
        produced = torch.empty(limit, dtype=torch.long, device=device)
        token = sample(logits)
        produced[0:1] = token
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        result.prompt_seconds = time.perf_counter() - started
        static_token = token.clone()
        static_position = torch.tensor([len(ids)], device=device)
        step = None
        result.note = _graph_refusal(device, settings)
        if not result.note:
            step = _GraphedDecode(model, cache, static_token, static_position)
            result.path = "graph decode"

        def eager(at: int):
            return model.decode(static_token, static_position, cache, _span(cache, at), True)

        held: list[int] = []
        count = 1
        while count < limit:
            if count % CHECK_EVERY == 0:
                fresh = produced[len(held):count].tolist()
                held.extend(fresh)
                if config.eos_id in fresh:
                    break
                if on_tokens is not None:
                    on_tokens(count, held)
            at = len(ids) + count - 1
            if step is not None:
                try:
                    logits = step(at)
                except Exception as error:
                    logger.warning("the decode graph could not be captured (%s); decoding step by step", error)
                    result.note, result.path, step = f"graph capture failed: {error}", "eager decode", None
                    torch.cuda.synchronize(device)
                    logits = eager(at)
            else:
                logits = eager(at)
            token = sample(logits)
            produced[count:count + 1] = token
            static_token.copy_(token)
            static_position.add_(1)
            count += 1
        held.extend(produced[len(held):count].tolist())
        step = None
        del cache

    if config.eos_id in held:
        held = held[:held.index(config.eos_id) + 1]
        result.finished = True
    result.tokens = len(held)
    text_ids = held[:-1] if result.finished else held
    result.text = loaded.tokenizer.decode(text_ids, skip_special_tokens=False).strip()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    result.seconds = time.perf_counter() - started
    return result
