"""Qwen4 MoE language model on ComfyUI's quantized ops, for encoding prompts.

Hidden states run as ``hc_count`` side-by-side streams of ``hidden_size``. Tap ``i`` is the input to
layer ``i`` averaged over the streams; tap ``num_layers`` is the final mixed output.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from .ngram import HostTable, NGramHasher

__all__ = ["EXPERT_BLOCK", "Qwen4Config", "Qwen4Transformer", "SPARSE_EXPERTS", "config_from_state_dict"]

#: Experts dequantized together as one contiguous block of a bank.
EXPERT_BLOCK = 32

#: A block with this many routed experts or fewer dequantizes them one at a time instead.
SPARSE_EXPERTS = 4


@dataclass
class Qwen4Config:
    """Sizes of a Qwen4 MoE text model, defaulting to Qwen4-35B-A3B's.

    Attributes:
        layer_types: ``linear_attention`` or ``full_attention`` per layer.
        ple_layers: Zero-based layers that add the n-gram features first.
    """

    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    rms_norm_eps: float = 1e-6
    full_attention_interval: int = 4
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    linear_value_head_dim: int = 128
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    hc_count: int = 4
    hc_lowrank: int = 256
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ple_embed_dim: int = 2048
    ple_conv_kernel_size: int = 4
    ngram_vocab_size_base: int = 10_000_000
    seed: int = 1234
    eos_token_id: int = 248044
    indexer_budget: int = 2048
    indexer_n_heads: int = 4
    indexer_head_dim: int = 128
    indexer_compress_ratio: int = 4
    layer_types: list = field(default_factory=list)
    ple_layers: list = field(default_factory=lambda: [1])

    def __post_init__(self) -> None:
        if not self.layer_types:
            self.layer_types = ["full_attention" if (i + 1) % self.full_attention_interval == 0 else "linear_attention"
                                for i in range(self.num_hidden_layers)]


def config_from_state_dict(sd: dict, prefix: str = "model.") -> Qwen4Config:
    """A :class:`Qwen4Config` read off the shapes of a state dict whose layers sit under ``prefix``."""
    layers = {int(k[len(prefix) + 7:].split(".", 1)[0]) for k in sd if k.startswith(prefix + "layers.")}
    count = max(layers) + 1 if layers else 40
    embed = sd.get(prefix + "embed_tokens.weight")
    hidden = int(embed.shape[1]) if embed is not None else 2048
    kw = {"num_hidden_layers": count, "hidden_size": hidden}
    if embed is not None:
        kw["vocab_size"] = int(embed.shape[0])
    gate = sd.get(f"{prefix}layers.0.mlp.gate.weight")
    if gate is not None:
        kw["num_experts"] = int(gate.shape[0])
    down = sd.get(f"{prefix}layers.0.attn_hyper_connection.input_mix_weight_down.weight")
    if down is not None:
        kw["hc_lowrank"] = int(down.shape[0])
        kw["hc_count"] = int(down.shape[1]) // hidden
    types = ["full_attention" if f"{prefix}layers.{i}.self_attn.o_proj.weight" in sd else "linear_attention"
             for i in range(count)]
    kw["layer_types"] = types
    full = next((i for i, kind in enumerate(types) if kind == "full_attention"), None)
    index = sd.get(f"{prefix}layers.{full}.self_attn.indexer.index_qk_proj.weight") if full is not None else None
    norm = sd.get(f"{prefix}layers.{full}.self_attn.indexer.q_layernorm.weight") if full is not None else None
    if index is not None and norm is not None:
        kw["indexer_head_dim"] = int(norm.shape[0])
        kw["indexer_n_heads"] = int(index.shape[0]) // int(norm.shape[0]) - 1
    kw["ple_layers"] = sorted({i for i in range(count) if f"{prefix}layers.{i}.ple.key_proj.weight" in sd})
    return Qwen4Config(**kw)


def _cast(weight, like: torch.Tensor, dtype=None):
    import comfy.model_management

    return comfy.model_management.cast_to_device(weight, like.device, dtype or like.dtype)


class RMSNorm(nn.Module):
    """RMS norm scaled by ``1 + weight``, over groups of ``group`` values when given."""

    def __init__(self, size: int, group: int | None = None, eps: float = 1e-6, device=None, dtype=None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(size, device=device, dtype=dtype), requires_grad=False)
        self.group = group
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        if self.group is not None:
            y = y.unflatten(-1, (-1, self.group))
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.group is not None:
            y = y.flatten(-2)
        return (y * (1.0 + _cast(self.weight, y, torch.float32))).to(x.dtype)


class GatedNorm(nn.Module):
    """RMS norm scaled by ``weight`` and gated by ``sigmoid(gate)``."""

    def __init__(self, size: int, eps: float = 1e-6, device=None, dtype=None) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, device=device, dtype=dtype), requires_grad=False)
        self.eps = eps

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        y = x.float()
        y = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)
        y = _cast(self.weight, y) * y
        return (y.float() * torch.sigmoid(gate.float())).to(x.dtype)


def _l2(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 1e-6)


def chunk_delta_rule(q, k, v, g, beta, chunk: int = 64):
    """Gated delta rule over a whole sequence. ``q``, ``k`` ``[B, T, H, Dk]``, ``v`` ``[B, T, H, Dv]``, ``g``, ``beta`` ``[B, T, H]``."""
    dtype = q.dtype
    b, t, h, dk = k.shape
    dv = v.shape[-1]
    q, k, v, beta, g = [x.transpose(1, 2).float().contiguous() for x in (q, k, v, beta, g)]
    q, k = _l2(q) * dk ** -0.5, _l2(k)
    pad = (chunk - t % chunk) % chunk
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    n = (t + pad) // chunk
    v_beta, k_beta = v * beta.unsqueeze(-1), k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = [x.reshape(b, h, n, chunk, x.shape[-1]) for x in (q, k, k_beta, v_beta)]
    g = g.reshape(b, h, n, chunk).cumsum(-1)
    upper = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device).triu(1)
    decay = (g.unsqueeze(-1) - g.unsqueeze(-2)).masked_fill(upper, float("-inf")).exp()
    system = (k_beta @ k.transpose(-1, -2)) * decay
    inner = (q @ k.transpose(-1, -2)) * decay
    values = torch.linalg.solve_triangular(system, v_beta, upper=False, unitriangular=True)
    k_decay = torch.linalg.solve_triangular(system, k_beta * g.exp().unsqueeze(-1), upper=False, unitriangular=True)
    state = q.new_zeros(b, h, dk, dv)
    out = torch.empty_like(values)
    q = q * g.exp().unsqueeze(-1)
    k = k * (g[..., -1:] - g).exp().unsqueeze(-1)
    step = g[..., -1].exp()[..., None, None]
    for i in range(n):
        v_new = values[:, :, i] - k_decay[:, :, i] @ state
        out[:, :, i] = q[:, :, i] @ state + inner[:, :, i] @ v_new
        state = state * step[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new
    out = out.reshape(b, h, -1, dv)[:, :, :t]
    return out.transpose(1, 2).to(dtype)


class GatedDeltaNet(nn.Module):
    """Linear attention by the gated delta rule, with a causal depthwise convolution on q, k and v."""

    def __init__(self, c: Qwen4Config, device=None, dtype=None, ops=None) -> None:
        super().__init__()
        self.nk, self.nv = c.linear_num_key_heads, c.linear_num_value_heads
        self.dk, self.dv = c.linear_key_head_dim, c.linear_value_head_dim
        key_dim, value_dim = self.nk * self.dk, self.nv * self.dv
        self.conv_dim = 2 * key_dim + value_dim
        self.split = [key_dim, key_dim, value_dim]
        kw = {"device": device, "dtype": dtype}
        self.in_proj_qkv = ops.Linear(c.hidden_size, self.conv_dim, bias=False, **kw)
        self.in_proj_z = ops.Linear(c.hidden_size, value_dim, bias=False, **kw)
        self.in_proj_b = ops.Linear(c.hidden_size, self.nv, bias=False, **kw)
        self.in_proj_a = ops.Linear(c.hidden_size, self.nv, bias=False, **kw)
        self.conv1d = ops.Conv1d(self.conv_dim, self.conv_dim, c.linear_conv_kernel_dim, groups=self.conv_dim,
                                 padding=c.linear_conv_kernel_dim - 1, bias=False, **kw)
        self.dt_bias = nn.Parameter(torch.ones(self.nv, **kw), requires_grad=False)
        self.A_log = nn.Parameter(torch.zeros(self.nv, **kw), requires_grad=False)
        self.norm = GatedNorm(self.dv, eps=c.rms_norm_eps, **kw)
        self.out_proj = ops.Linear(value_dim, c.hidden_size, bias=False, **kw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        mixed = self.in_proj_qkv(x).transpose(1, 2)
        mixed = F.silu(self.conv1d(mixed)[:, :, :t]).transpose(1, 2)
        q, k, v = torch.split(mixed, self.split, dim=-1)
        q, k = q.reshape(b, t, self.nk, self.dk), k.reshape(b, t, self.nk, self.dk)
        v = v.reshape(b, t, self.nv, self.dv)
        z = self.in_proj_z(x).reshape(b, t, self.nv, self.dv)
        beta = self.in_proj_b(x).sigmoid()
        g = -_cast(self.A_log, x, torch.float32).exp() * F.softplus(self.in_proj_a(x).float() + _cast(self.dt_bias, x, torch.float32))
        if self.nk != self.nv:
            q = q.repeat_interleave(self.nv // self.nk, dim=2)
            k = k.repeat_interleave(self.nv // self.nk, dim=2)
        out = chunk_delta_rule(q, k, v, g, beta)
        out = self.norm(out.reshape(-1, self.dv), z.reshape(-1, self.dv)).reshape(b, t, -1)
        return self.out_proj(out)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rot = cos.shape[-1]
    head, rest = x[..., :rot], x[..., rot:]
    half = rot // 2
    turned = torch.cat((-head[..., half:], head[..., :half]), dim=-1)
    return torch.cat((head * cos + turned * sin, rest), dim=-1)


#: Query rows whose attention mask is built at once on a prompt past the indexer budget.
INDEXED_ROWS = 1024


class Indexer(nn.Module):
    """Qwen4's QSA token indexer: the earlier tokens each query attends to, past the budget."""

    def __init__(self, c: Qwen4Config, device=None, dtype=None, ops=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.heads, self.dim = c.indexer_n_heads, c.indexer_head_dim
        self.ratio = c.indexer_compress_ratio
        self.blocks = c.indexer_budget // c.indexer_compress_ratio
        self.index_qk_proj = ops.Linear(c.hidden_size, (self.heads + 1) * self.dim, bias=False, **kw)
        self.q_layernorm = RMSNorm(self.dim, eps=c.rms_norm_eps, **kw)
        self.k_layernorm = RMSNorm(self.dim, eps=c.rms_norm_eps, **kw)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        """Yields ``(rows, mask)`` per chunk of query rows, ``mask`` bool ``(b, 1, rows, t)`` with causality applied.

        Args:
            x: ``(b, t, hidden)`` layer input.
            cos: ``(1, 1, t, rotary)`` rotary cosines.
            sin: ``(1, 1, t, rotary)`` rotary sines.
        """
        b, t, _ = x.shape
        q, keys = self.index_qk_proj(x).split([self.heads * self.dim, self.dim], dim=-1)
        q = _rope(self.q_layernorm(q.reshape(b, t, self.heads, self.dim)).transpose(1, 2), cos, sin)
        count = t // self.ratio
        starts = torch.arange(count, device=x.device) * self.ratio
        pooled = keys[:, :count * self.ratio].reshape(b, count, self.ratio, self.dim).float().mean(2).to(keys.dtype)
        pooled = _rope(self.k_layernorm(pooled)[:, None], cos[:, :, starts], sin[:, :, starts])[:, 0]
        positions = torch.arange(t, device=x.device)
        block_of = positions // self.ratio
        for first in range(0, t, INDEXED_ROWS):
            rows = positions[first:first + INDEXED_ROWS]
            scores = F.relu(torch.einsum("bhrd,bnd->bhrn", q[:, :, rows].float(), pooled.float()))
            scores = scores.sum(1) / math.sqrt(self.dim)
            complete = (rows + 1) // self.ratio
            visible = torch.arange(count, device=x.device)[None] < complete[:, None]
            scores = scores.masked_fill(~visible[None], float("-inf"))
            picked = scores.topk(min(self.blocks, count), dim=-1).indices
            chosen = torch.zeros(b, rows.numel(), count, dtype=torch.bool, device=x.device)
            chosen.scatter_(-1, picked, visible[None].expand(b, -1, -1).gather(-1, picked))
            mask = chosen[..., block_of.clamp(max=count - 1)] & (block_of < count)[None, None]
            tail = (positions[None] >= (complete * self.ratio)[:, None]) & (positions[None] <= rows[:, None])
            yield rows, (mask | tail[None]).unsqueeze(1)


class Attention(nn.Module):
    """Gated grouped-query attention with partial rotary positions and a token indexer."""

    def __init__(self, c: Qwen4Config, device=None, dtype=None, ops=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.heads, self.kv_heads, self.head_dim = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.budget = c.indexer_budget
        self.indexer = Indexer(c, device=device, dtype=dtype, ops=ops)
        self.q_proj = ops.Linear(c.hidden_size, self.heads * self.head_dim * 2, bias=False, **kw)
        self.k_proj = ops.Linear(c.hidden_size, self.kv_heads * self.head_dim, bias=False, **kw)
        self.v_proj = ops.Linear(c.hidden_size, self.kv_heads * self.head_dim, bias=False, **kw)
        self.o_proj = ops.Linear(self.heads * self.head_dim, c.hidden_size, bias=False, **kw)
        self.q_norm = RMSNorm(self.head_dim, eps=c.rms_norm_eps, **kw)
        self.k_norm = RMSNorm(self.head_dim, eps=c.rms_norm_eps, **kw)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        q, gate = self.q_proj(x).view(b, t, self.heads, 2 * self.head_dim).chunk(2, dim=-1)
        gate = gate.reshape(b, t, -1)
        q = _rope(self.q_norm(q).transpose(1, 2), cos, sin)
        k = _rope(self.k_norm(self.k_proj(x).view(b, t, self.kv_heads, self.head_dim)).transpose(1, 2), cos, sin)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        repeat = self.heads // self.kv_heads
        k, v = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)
        if t > self.budget:
            out = torch.empty_like(q)
            for rows, mask in self.indexer(x, cos, sin):
                out[:, :, rows] = F.scaled_dot_product_attention(q[:, :, rows], k, v, attn_mask=mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
        return self.o_proj(out)


class SharedExpert(nn.Module):
    """The always-on SwiGLU expert."""

    def __init__(self, hidden: int, inner: int, device=None, dtype=None, ops=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.gate_proj = ops.Linear(hidden, inner, bias=False, **kw)
        self.up_proj = ops.Linear(hidden, inner, bias=False, **kw)
        self.down_proj = ops.Linear(inner, hidden, bias=False, **kw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Experts(nn.Module):
    """A bank of SwiGLU experts, each run on the tokens routed to it alone."""

    def __init__(self, c: Qwen4Config, device=None, dtype=None, ops=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.num_experts = c.num_experts
        self.gate_up_proj = ops.MoEExperts(num_experts=c.num_experts, in_features=c.hidden_size,
                                           out_features=2 * c.moe_intermediate_size, bias=False, **kw)
        self.down_proj = ops.MoEExperts(num_experts=c.num_experts, in_features=c.moe_intermediate_size,
                                        out_features=c.hidden_size, bias=False, **kw)

    @staticmethod
    def _matrices(bank, weight, first: int, last: int, picked: list[int], like: torch.Tensor) -> dict:
        """``{expert: [out, in]}`` for ``picked`` experts in ``[first, last)``, in ``like``'s dtype."""
        import comfy.quant_ops

        if not isinstance(weight, comfy.quant_ops.QuantizedTensor):
            return {e: weight[e].to(device=like.device, dtype=like.dtype) for e in picked}
        if weight._qdata.ndim != 2 or len(picked) <= SPARSE_EXPERTS:
            return {e: bank._expert_qt_from(weight, e).dequantize().to(like.dtype) for e in picked}
        block = bank._bank_rows(weight, first, last).dequantize().to(like.dtype)
        block = block.view(last - first, bank.out_features, bank.in_features)
        return {e: block[e - first] for e in picked}

    def forward(self, x: torch.Tensor, top_idx: torch.Tensor, top_w: torch.Tensor) -> torch.Tensor:
        tokens, top_k = top_idx.shape
        order = torch.argsort(top_idx.reshape(-1))
        counts = torch.bincount(top_idx.reshape(-1), minlength=self.num_experts).tolist()
        rows = x[order // top_k]
        weights = top_w.reshape(-1)[order].unsqueeze(1).to(x.dtype)
        out = torch.empty_like(rows)
        used = [e for e, n in enumerate(counts) if n]
        starts = {}
        start = 0
        for e, n in enumerate(counts):
            starts[e] = start
            start += n
        with self.gate_up_proj._cast_bank(x) as (up_bank, _), self.down_proj._cast_bank(x) as (down_bank, _):
            for first in range(0, self.num_experts, EXPERT_BLOCK):
                last = min(first + EXPERT_BLOCK, self.num_experts)
                picked = [e for e in used if first <= e < last]
                if not picked:
                    continue
                ups = self._matrices(self.gate_up_proj, up_bank, first, last, picked, x)
                downs = self._matrices(self.down_proj, down_bank, first, last, picked, x)
                for expert in picked:
                    a, n = starts[expert], counts[expert]
                    gate, up = F.linear(rows[a:a + n], ups[expert]).chunk(2, dim=-1)
                    out[a:a + n] = F.linear(F.silu(gate) * up, downs[expert]) * weights[a:a + n]
                del ups, downs
        merged = torch.empty_like(out)
        merged[order] = out
        return merged.view(tokens, top_k, -1).sum(dim=1)


class SparseMoe(nn.Module):
    """Top-k routed experts plus a gated shared expert."""

    def __init__(self, c: Qwen4Config, device=None, dtype=None, ops=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.top_k = c.num_experts_per_tok
        self.gate = ops.Linear(c.hidden_size, c.num_experts, bias=False, **kw)
        self.experts = Experts(c, ops=ops, **kw)
        self.shared_expert = SharedExpert(c.hidden_size, c.shared_expert_intermediate_size, ops=ops, **kw)
        self.shared_expert_gate = ops.Linear(c.hidden_size, 1, bias=False, **kw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, h = x.shape
        flat = x.reshape(-1, h)
        probs = F.softmax(self.gate(flat).float(), dim=-1)
        top_w, top_idx = torch.topk(probs, self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)
        routed = self.experts(flat, top_idx, top_w)
        shared = torch.sigmoid(self.shared_expert_gate(flat)) * self.shared_expert(flat)
        return (routed + shared).reshape(b, t, h)


class GatedResidual(nn.Module):
    """Mixes the streams into one block input, and weighs the block's output back into each stream."""

    def __init__(self, c: Qwen4Config, combine: bool = True, device=None, dtype=None, ops=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.count, self.hidden = c.hc_count, c.hidden_size
        wide = c.hc_count * c.hidden_size
        self.hc_norm = RMSNorm(wide, group=c.hidden_size, eps=c.rms_norm_eps, **kw)
        self.input_mix_weight_down = ops.Linear(wide, c.hc_lowrank, bias=False, **kw)
        self.input_mix_weight_up = ops.Linear(c.hc_lowrank, wide, bias=False, **kw)
        self.block_inject_weight = ops.Linear(wide, c.hc_count, bias=False, **kw) if combine else None

    def forward(self, streams: torch.Tensor):
        normed = self.hc_norm(streams)
        mix = F.silu(self.input_mix_weight_down(normed) / self.count)
        mix = torch.sigmoid(self.input_mix_weight_up(mix)).unflatten(-1, (self.count, self.hidden))
        mixed = (mix * normed.unflatten(-1, (self.count, self.hidden))).mean(dim=-2)
        if self.block_inject_weight is None:
            return mixed
        inject = 2 * torch.sigmoid(self.block_inject_weight(normed) / self.count)
        return mixed, inject


def _inject(streams: torch.Tensor, out: torch.Tensor, inject: torch.Tensor) -> torch.Tensor:
    return streams + (out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)


class PLE(nn.Module):
    """Adds each token's hashed n-gram features to every stream, gated per stream, then a dilated convolution."""

    def __init__(self, c: Qwen4Config, ple_index: int, device=None, dtype=None, ops=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype}
        self.count, self.hidden = c.hc_count, c.hidden_size
        wide = c.hc_count * c.hidden_size
        self.hasher = NGramHasher(c.vocab_size, c.ngram_size, c.heads_per_ngram, c.ngram_vocab_size_base, c.seed,
                                  c.eos_token_id, ple_index)
        self.table: HostTable | None = None
        self.key_proj = ops.Linear(c.ple_embed_dim, wide, bias=False, **kw)
        self.value_proj = ops.Linear(c.ple_embed_dim, c.hidden_size, bias=False, **kw)
        self.norm_key = RMSNorm(wide, group=c.hidden_size, eps=c.rms_norm_eps, **kw)
        self.norm_query = RMSNorm(wide, group=c.hidden_size, eps=c.rms_norm_eps, **kw)
        self.norm_conv = RMSNorm(wide, group=c.hidden_size, eps=c.rms_norm_eps, **kw)
        self.dilation = c.ngram_size
        self.conv1d = ops.Conv1d(wide, wide, c.ple_conv_kernel_size, groups=wide, dilation=self.dilation,
                                 padding=(c.ple_conv_kernel_size - 1) * self.dilation, bias=False, **kw)

    def forward(self, streams: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        if self.table is None:
            raise ValueError("Qwen4's n-gram table was not loaded with the model.")
        b, t, _ = streams.shape
        rows = self.hasher(token_ids.to(streams.device))
        emb = self.table.rows(rows, streams.device, streams.dtype).flatten(-2)
        key = self.norm_key(self.key_proj(emb)).unflatten(-1, (self.count, self.hidden))
        value = self.value_proj(emb)
        query = self.norm_query(streams).unflatten(-1, (self.count, self.hidden))
        gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated = (torch.sigmoid(gate) * value.unsqueeze(-2)).flatten(-2)
        conv = self.conv1d(self.norm_conv(gated).transpose(1, 2))[:, :, :t]
        return gated + F.silu(conv).transpose(1, 2)


class DecoderLayer(nn.Module):
    """One Qwen4 layer: optional n-gram features, then attention and MoE each between two gated residuals."""

    def __init__(self, c: Qwen4Config, index: int, device=None, dtype=None, ops=None) -> None:
        super().__init__()
        kw = {"device": device, "dtype": dtype, "ops": ops}
        self.linear = c.layer_types[index] == "linear_attention"
        if self.linear:
            self.linear_attn = GatedDeltaNet(c, **kw)
        else:
            self.self_attn = Attention(c, **kw)
        self.mlp = SparseMoe(c, **kw)
        self.ple = PLE(c, c.ple_layers.index(index), **kw) if index in c.ple_layers else None
        self.attn_hyper_connection = GatedResidual(c, **kw)
        self.mlp_hyper_connection = GatedResidual(c, **kw)

    def forward(self, streams, cos, sin, token_ids):
        if self.ple is not None:
            streams = streams + self.ple(streams, token_ids)
        x, inject = self.attn_hyper_connection(streams)
        x = self.linear_attn(x) if self.linear else self.self_attn(x, cos, sin)
        streams = _inject(streams, x, inject)
        x, inject = self.mlp_hyper_connection(streams)
        return _inject(streams, self.mlp(x), inject)


class Qwen4Model(nn.Module):
    """The layers, token embedding and final stream mixer."""

    def __init__(self, c: Qwen4Config, device=None, dtype=None, ops=None) -> None:
        super().__init__()
        self.config = c
        self.embed_tokens = ops.Embedding(c.vocab_size, c.hidden_size, device=device, dtype=dtype)
        self.layers = nn.ModuleList([DecoderLayer(c, i, device=device, dtype=dtype, ops=ops) for i in range(c.num_hidden_layers)])
        self.hyper_connection_mixer = GatedResidual(c, combine=False, device=device, dtype=dtype, ops=ops)
        rot = int(c.head_dim * c.partial_rotary_factor)
        self.register_buffer("inv_freq", 1.0 / (c.rope_theta ** (torch.arange(0, rot, 2, dtype=torch.float32) / rot)),
                             persistent=False)


class Qwen4Transformer(nn.Module):
    """The text model as ComfyUI's text encoder classes call it."""

    def __init__(self, config_dict: dict, dtype, device, operations) -> None:
        super().__init__()
        c = Qwen4Config(**{k: v for k, v in (config_dict or {}).items() if k in Qwen4Config.__dataclass_fields__})
        self.config = c
        self.num_layers = c.num_hidden_layers
        self.dtype = dtype
        self.model = Qwen4Model(c, device=device, dtype=dtype, ops=operations)

    def set_table(self, table: HostTable) -> None:
        """Hand the n-gram table to the layers that read it."""
        for layer in self.model.layers:
            if layer.ple is not None:
                layer.ple.table = table

    def hold_ids(self, ids: torch.Tensor) -> None:
        """Keep the token ids of the embeddings about to be passed in, for a caller that passes embeddings alone."""
        self._held = ids

    def held_ids(self, embeds: torch.Tensor):
        """The held token ids when they match ``embeds`` ``[B, T, H]``, else ``None``; they are used once."""
        ids, self._held = getattr(self, "_held", None), None
        if ids is not None and tuple(ids.shape) == tuple(embeds.shape[:2]):
            return ids.to(embeds.device)
        return None

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_dynamic_vram__units(self):
        return list(self.model.layers), []

    def forward(self, x, attention_mask=None, embeds=None, num_tokens=None, intermediate_output=None,
                final_layer_norm_intermediate=True, dtype=None, embeds_info=None, input_ids=None, **kwargs):
        """``(output, taps)``: the mixed final output ``[B, T, H]`` and requested taps ``[B, K, T, H]`` or one layer."""
        if embeds is None:
            embeds = self.model.embed_tokens(x, out_dtype=dtype)
            input_ids = x if input_ids is None else input_ids
        if input_ids is None:
            input_ids = self.held_ids(embeds)
        if input_ids is None:
            raise ValueError("Qwen4 needs the token ids beside the embeddings for its n-gram features.")
        compute = self.model.layers[0].mlp_hyper_connection.hc_norm.weight.dtype
        compute = compute if compute in (torch.float16, torch.bfloat16, torch.float32) else torch.bfloat16
        h = embeds.to(compute)
        b, t, _ = h.shape
        c = self.config
        pos = torch.arange(t, device=h.device, dtype=torch.float32)
        freqs = pos[:, None] * self.model.inv_freq.to(h.device)[None]
        cos = torch.cat((freqs, freqs), dim=-1).cos().to(compute)[None, None]
        sin = torch.cat((freqs, freqs), dim=-1).sin().to(compute)[None, None]
        streams = h.repeat(1, 1, c.hc_count)

        wanted, single, taps = None, None, []
        if isinstance(intermediate_output, (list, tuple)):
            wanted = {int(i) if int(i) >= 0 else c.num_hidden_layers + 1 + int(i) for i in intermediate_output}
        elif intermediate_output == "all":
            wanted = set(range(c.num_hidden_layers + 1))
        elif intermediate_output is not None:
            single = int(intermediate_output) if int(intermediate_output) >= 0 else c.num_hidden_layers + int(intermediate_output)

        def merged(s):
            return s.unflatten(-1, (c.hc_count, c.hidden_size)).float().mean(-2)

        import comfy.model_prefetch

        queue = comfy.model_prefetch.make_prefetch_queue(list(self.model.layers), h.device, {})
        single_out = None
        for i, layer in enumerate(self.model.layers):
            if wanted is not None and i in wanted:
                taps.append(merged(streams).unsqueeze(1))
            result = []

            def core(layer=layer):
                result.append(layer(streams, cos, sin, input_ids))

            comfy.model_prefetch.prefetch_queue_pop(queue, h.device, layer, h.dtype, core=core, enable_graph=False,
                                                    malloc_scope="block")
            streams = result[0]
            if single is not None and i == single:
                single_out = merged(streams)
        comfy.model_prefetch.prefetch_queue_pop(queue, h.device, None, malloc_scope="block")
        out = self.model.hyper_connection_mixer(streams).float()
        if wanted is not None:
            if c.num_hidden_layers in wanted:
                taps.append(out.unsqueeze(1))
            return out, torch.cat(taps, dim=1)
        return out, single_out
