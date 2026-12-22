"""What LiteCa reads from each diffusion transformer it caches: block hooks, gated module outputs,
a run's gate trajectories, and the output layer its correction is fitted on.

Hidden states are ``[batch, tokens, channels]``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from . import correction

__all__ = ["BINDINGS", "Layout", "Readout", "Tap", "find", "supported"]


@dataclass
class Tap:
    """One gated module output inside a block.

    Attributes:
        block: Index of the block, in the order the model runs them.
        module: The module a forward hook reads, or None where the block hands its attention over.
        select: Picks the cached tokens out of the module's output.
        packed: Whether the output still carries the tokens packed ahead of the cached ones.
        gated: Whether a modulation gate scales the output; an ungated one joins only the
            capture check, with a gate of 1.
    """

    block: int
    module: Any = None
    select: Callable | None = None
    packed: bool = False
    gated: bool = True


@dataclass
class Layout:
    """How one sequence of tokens is gated.

    Attributes:
        classes: ``(stream, timeline, tag)`` for each gate class.
        ranges: ``(start, stop, class)`` over the token axis, ``class`` an index or a long tensor
            of per-token indices.
        streams: ``(name, spans)`` for each stream, ``spans`` its token ranges.
        tokens: Tokens in the sequence.
    """

    classes: list
    ranges: list
    streams: list
    tokens: int


@dataclass
class Readout:
    """The output layer a stream's correction is fitted on.

    Attributes:
        index: Token indices the fit reads, a long tensor.
        head: Applies the model's own output layer to ``[batch, rows, channels]`` float32 rows and
            answers a list of tensors whose leading axes match the rows.
        kind: ``layer`` or ``rms``, the norm the output layer opens with.
        eps: That norm's epsilon.
    """

    index: torch.Tensor
    head: Callable
    kind: str
    eps: float
    counts: list = field(default_factory=list)

    def take(self, hidden: torch.Tensor) -> torch.Tensor:
        """The readout rows of a hidden state, as float32."""
        return hidden.index_select(1, self.index.to(hidden.device)).to(self.index.device).float()

    def evaluate(self, rows: torch.Tensor) -> torch.Tensor:
        """The output layer's answer for rows, flat."""
        return torch.cat([part.float().flatten() for part in self.head(rows)])

    def jvp(self, full: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
        """The output layer's change for a change of its input rows, flat."""
        unit, size = correction.tangent(self.kind, self.eps, full, direction)
        moved = self.head(unit)
        rest = self.head(torch.zeros_like(unit))
        flat = []
        start = 0
        for part, base in zip(moved, rest):
            rows = part.shape[-2]
            scale = size[..., start:start + rows, :]
            flat.append(((part.float() - base.float()) * scale).flatten())
            start += rows
        return torch.cat(flat)


def _evenly(start: int, stop: int, count: int) -> torch.Tensor:
    size = stop - start
    return torch.linspace(0, size - 1, min(size, count)).long() + start


class Binding:
    """What every binding answers the same way unless its model differs."""

    #: The polynomial the TeaCache schedule was fitted with for this model, or None.
    teacache = None

    def prefix(self, args) -> int:
        """Tokens packed ahead of the cached ones in a block's hidden state."""
        return 0

    def control(self, context) -> bool:
        """Whether something adds to the hidden state between blocks."""
        return context["kwargs"].get("control") is not None

    def signal(self, schedule: str, args, context, region: torch.Tensor) -> torch.Tensor:
        """The tensor a host schedule reading the first block's input watches."""
        return region

    def grid(self, args, context):
        """``(rows, columns)`` of the token grid where the sequence is one picture, else None."""
        return None


class MiniMaxH3(Binding):
    """MiniMax H3: the packed video, text and sound sequence of its transformer blocks."""

    name = "MiniMax H3"
    inplace = True
    preset = {"forecast": "taylor", "warmup_steps": 8, "refresh_interval": 5, "max_order": 0,
              "gate_rank": 3, "rank_scope": "global", "correction": "ttc"}
    stream_names = ("video", "text", "audio")
    readout_rows = 256
    table_rows = 96

    STREAM = {"text": "text", "video": "video", "cond": "video", "ref_img": "video",
              "audio": "audio", "cond_audio": "audio", "ref_audio": "audio"}
    TIMELINE = {"text": "video", "video": "video", "cond": "video_cond", "ref_img": "video_cond",
                "audio": "audio", "cond_audio": "audio_cond", "ref_audio": "audio_cond"}

    def __init__(self, diffusion):
        self.model = diffusion
        self.blocks = list(diffusion.blocks)
        self.keys = [("double_block", index) for index in range(len(self.blocks))]
        self.sound = getattr(diffusion, "audio_latents_dim", None) is not None

    @staticmethod
    def matches(diffusion) -> bool:
        return any(cls.__name__ == "MiniMaxH3Model" for cls in type(diffusion).__mro__)

    def taps(self) -> list[Tap]:
        taps = []
        for index, block in enumerate(self.blocks):
            taps.append(Tap(index, block.attn.out_proj, lambda out: out.unsqueeze(0)))
            taps.append(Tap(index, block.mlp, lambda out: out.unsqueeze(0)))
        return taps

    def region(self, args, prefix: int = 0) -> torch.Tensor:
        return args["img"].unsqueeze(0)

    def _kind_of(self, layout, start: int) -> str:
        for a, b, kind in layout.segments:
            if a <= start < b:
                return kind
        raise RuntimeError("LiteCa: a MiniMax H3 modulation segment lies outside the packed sequence.")

    def _mask_levels(self, kind: str, layout, context):
        """Per-row mask values of a masked target stream, or None where every row fully generates."""
        if not self.sound:
            return None
        import comfy.ldm.minimax.model as core

        kwargs = context["kwargs"]
        if kind == "video" and kwargs.get("denoise_mask") is not None:
            _, latent_t, lat_h, lat_w, _ = layout.signature
            return core.mask_row_values(kwargs["denoise_mask"][0, 0].to(torch.float32), latent_t, lat_h, lat_w)
        if kind == "audio" and kwargs.get("audio_denoise_mask") is not None:
            values = kwargs["audio_denoise_mask"][0, 0].to(torch.float32).reshape(-1)
            return None if bool((values >= 1.0 - 1e-3).all()) else values
        return None

    def layout(self, args, context) -> Layout:
        import comfy.ldm.minimax.model as core

        packed = args["layout"]
        classes: list = []
        ranges = []
        spans: dict[str, list] = {}

        def index_of(key) -> int:
            if key not in classes:
                classes.append(key)
            return classes.index(key)

        for start, stop, row in args["mod_segments"]:
            kind = self._kind_of(packed, start)
            stream = self.STREAM[kind]
            spans.setdefault(stream, []).append((start, stop))
            levels = self._mask_levels(kind, packed, context) if kind in ("video", "audio") else None
            if levels is None:
                tag = int(row) % 3 if kind == "text" else core.SEG_TAG[kind]
                ranges.append((start, stop, index_of((stream, self.TIMELINE[kind], tag))))
                continue
            tag = core.SEG_TAG[kind]
            unique = levels.unique()
            ids = [index_of((stream, (kind + "_mask", round(float(value), 6)), tag)) for value in unique.tolist()]
            if len(ids) == 1:
                ranges.append((start, stop, ids[0]))
            else:
                table = torch.tensor(ids, dtype=torch.long, device=levels.device)
                ranges.append((start, stop, table[torch.searchsorted(unique, levels)]))
        streams = [(name, spans[name]) for name in self.stream_names if name in spans]
        return Layout(classes, ranges, streams, packed.seq_len)

    def _shifts(self, context) -> tuple[float, float]:
        options = context["options"]
        return (float(options.get("minimax_h3_sigma_shift_video", self.model.sigma_shift_video)),
                float(options.get("minimax_h3_sigma_shift_audio", self.model.sigma_shift_audio)))

    def _time(self, timeline, sigma: float, context) -> float:
        """The timestep label a timeline carries at a video noise level."""
        import comfy.ldm.minimax.model as core

        payload = context["kwargs"].get("minimax_payload") or {}
        level = torch.tensor(float(sigma), dtype=torch.float32)
        if self.sound:
            level = level.clamp(min=1e-6)
        t_video = float(1.0 - level)
        if not self.sound:
            return max(t_video, core.VISUAL_COND_TIMESTEP) if timeline == "video_cond" else t_video
        shift_video, shift_audio = self._shifts(context)
        t_audio = float(1.0 - core.time_shift_sigma(level, shift_video, shift_audio))
        if timeline == "video":
            return t_video
        if timeline == "audio":
            return t_audio
        if timeline == "video_cond":
            return max(t_video, float(payload.get("visual_cond_noise_aug", core.VISUAL_COND_TIMESTEP)))
        if timeline == "audio_cond":
            return max(t_audio, float(payload.get("audio_cond_noise_aug", core.AUDIO_COND_TIMESTEP)))
        kind, value = timeline
        if kind == "video_mask":
            return min(float(1.0 - value * level), max(t_video, core.VISUAL_COND_TIMESTEP))
        return min(float(1.0 - value * (1.0 - t_audio)), max(t_audio, core.AUDIO_COND_TIMESTEP))

    def gates(self, layout: Layout, sigmas, args, context) -> list[torch.Tensor]:
        embedding = args["t_emb"]
        timelines = list(dict.fromkeys(key[1] for key in layout.classes))
        steps = len(sigmas)
        modules = 2 * len(self.blocks)
        tables = [torch.zeros((steps, modules, self.model.hidden_size), dtype=torch.float32, device=embedding.device)
                  for _ in layout.classes]
        for first in range(0, steps, self.table_rows):
            part = list(sigmas[first:first + self.table_rows])
            times = [self._time(timeline, sigma, context) for timeline in timelines for sigma in part]
            vectors = self.model._time_embedding(times, embedding.device, embedding.dtype)
            for index, block in enumerate(self.blocks):
                chunks = block.adaln_proj(vectors)
                for table, (_, timeline, tag) in zip(tables, layout.classes):
                    base = timelines.index(timeline) * len(part)
                    rows = torch.arange(base, base + len(part), device=embedding.device) * 3 + tag
                    table[first:first + len(part), 2 * index] = chunks[2][rows].float()
                    table[first:first + len(part), 2 * index + 1] = chunks[5][rows].float()
        return tables

    def readout(self, stream: str, layout: Layout, args, context):
        import comfy.ldm.minimax.model as core

        if stream == "text":
            return None
        packed = args["layout"]
        device = args["img"].device
        targets = []
        for kind in (("video",) if stream == "video" else ("audio",) if stream == "audio" else ("video", "audio")):
            found = [(a, b) for a, b, name in packed.segments if name == kind]
            if found:
                targets.append((kind, *found[-1]))
        if not targets:
            return None
        index = torch.cat([_evenly(a, b, self.readout_rows) for _, a, b in targets]).to(device)
        rows_of = {}
        for start, stop, row in args["mod_segments"]:
            rows_of[start] = row
        embedding = args["t_emb"]
        final = self.model.final_layer
        options = context["options"]
        sigma = float(context["timestep"].flatten()[0]) / 1000.0
        kinds = [kind for kind, _, _ in targets]
        counts = [min(b - a, self.readout_rows) for _, a, b in targets]

        def label(kind, a, b):
            row = rows_of[a]
            if torch.is_tensor(row):
                return row.to(device)[_evenly(0, b - a, self.readout_rows).to(device)] // 3
            return int(row) // 3

        labels = {kind: label(kind, a, b) for kind, a, b in targets}

        def head(rows):
            flat = rows[0]
            if not self.sound:
                seg = (0, counts[0], labels["video"])
                return [part.unsqueeze(0) for part in
                        final(flat, embedding, seg, None, sigma, options.get("sample_sigmas"), (self.model.pdd_sigmas,))]
            shift_video, shift_audio = self._shifts(context)
            steps = final.pdd_steps
            grids = (core.pdd_grid(steps, shift_video), core.pdd_grid(steps, shift_audio))
            if kinds == ["video"]:
                out = final(flat, embedding, (0, counts[0], labels["video"]), None, sigma,
                            options.get("sample_sigmas"), grids[:1])
                return [out[0].unsqueeze(0)]
            if kinds == ["audio"]:
                # The video head reads one spare row, whose answer is dropped.
                padded = torch.cat((flat[:1], flat))
                spare = labels["audio"][:1] if torch.is_tensor(labels["audio"]) else labels["audio"]
                out = final(padded, embedding, (0, 1, spare), (1, 1 + counts[0], labels["audio"]), sigma,
                            options.get("sample_sigmas"), grids)
                return [out[1].unsqueeze(0)]
            out = final(flat, embedding, (0, counts[0], labels["video"]),
                        (counts[0], counts[0] + counts[1], labels["audio"]), sigma,
                        options.get("sample_sigmas"), grids)
            return [part.unsqueeze(0) for part in out]

        return Readout(index, head, "rms", float(final.norm.eps), counts)


class QwenImage(Binding):
    """Qwen-Image: the image tokens of its transformer blocks."""

    name = "Qwen-Image"
    inplace = False
    preset = {"forecast": "taylor", "warmup_steps": 5, "refresh_interval": 6, "max_order": 2,
              "gate_rank": 1, "rank_scope": "global", "correction": "ttc"}
    stream_names = ("image",)

    def __init__(self, diffusion):
        self.model = diffusion
        self.blocks = list(diffusion.transformer_blocks)
        self.keys = [("double_block", index) for index in range(len(self.blocks))]

    @staticmethod
    def matches(diffusion) -> bool:
        return any(cls.__name__ == "QwenImageTransformer2DModel" for cls in type(diffusion).__mro__)

    def taps(self) -> list[Tap]:
        taps = []
        for index, block in enumerate(self.blocks):
            taps.append(Tap(index, block.attn, lambda out: out[0]))
            taps.append(Tap(index, block.img_mlp, lambda out: out))
        return taps

    def region(self, args, prefix: int = 0) -> torch.Tensor:
        return args["img"]

    def _targets(self, args) -> tuple[int, bool]:
        """Tokens that are the picture being made, and whether the rest carry a zero timestep."""
        image = args["img"]
        references = sum((args.get("transformer_options") or {}).get("reference_image_num_tokens") or [])
        return image.shape[1] - references, args["vec"].shape[0] == 2 * image.shape[0]

    def layout(self, args, context) -> Layout:
        tokens = args["img"].shape[1]
        own, zero = self._targets(args)
        if zero and own < tokens:
            classes = [("image", "time", 0), ("image", "zero", 0)]
            ranges = [(0, own, 0), (own, tokens, 1)]
        else:
            classes = [("image", "time", 0)]
            ranges = [(0, tokens, 0)]
        return Layout(classes, ranges, [("image", [(0, tokens)])], tokens)

    def gates(self, layout: Layout, sigmas, args, context) -> list[torch.Tensor]:
        image = args["img"]
        sampling = context["model_sampling"]
        levels = torch.tensor([float(sigma) for sigma in sigmas], dtype=torch.float32)
        timesteps = sampling.timestep(levels).float().to(image.device)
        extra = context["args"][5] if len(context["args"]) > 5 else context["kwargs"].get("additional_t_cond")
        if torch.is_tensor(extra):
            extra = extra.flatten()[:1].expand(len(sigmas))
        tables = []
        for _, timeline, _ in layout.classes:
            steps = timesteps if timeline == "time" else torch.zeros_like(timesteps)
            vectors = self.model.time_text_embed(steps, image, extra)
            table = torch.zeros((len(sigmas), 2 * len(self.blocks), image.shape[-1]), dtype=torch.float32, device=image.device)
            for index, block in enumerate(self.blocks):
                first, second = block.img_mod(vectors).chunk(2, dim=-1)
                table[:, 2 * index] = first.chunk(3, dim=-1)[2].float()
                table[:, 2 * index + 1] = second.chunk(3, dim=-1)[2].float()
            tables.append(table)
        return tables

    def readout(self, stream: str, layout: Layout, args, context):
        image = args["img"]
        own, _ = self._targets(args)
        embedding = args["vec"][:image.shape[0]].float()
        model = self.model

        def head(rows):
            return [model.proj_out(model.norm_out(rows, embedding))]

        index = torch.arange(own, device=image.device)
        return Readout(index, head, "layer", float(model.norm_out.norm.eps), [own])

    def grid(self, args, context):
        latent = context["args"][0]
        rows, columns = latent.shape[-2] // 2, latent.shape[-1] // 2
        return (rows, columns) if rows * columns == args["img"].shape[1] else None


class FluxFamily(Binding):
    """FLUX.1, FLUX.2 and HunyuanVideo: the image tokens of their double and single blocks."""

    inplace = True
    stream_names = ("image",)
    flux_teacache = (4.98651651e02, -2.83781631e02, 5.58554382e01, -3.82021401e00, 2.64230861e-01)

    def __init__(self, diffusion):
        self.model = diffusion
        self.video = type(diffusion).__name__ == "HunyuanVideo"
        self.double = list(diffusion.double_blocks)
        self.single = list(diffusion.single_blocks)
        self.keys = ([("double_block", index) for index in range(len(self.double))]
                     + [("single_block", index) for index in range(len(self.single))])
        self.shared = bool(getattr(diffusion.params, "global_modulation", False))
        if self.video:
            self.name = "HunyuanVideo"
            self.preset = {"forecast": "taylor", "warmup_steps": 5, "refresh_interval": 5, "max_order": 1,
                           "gate_rank": 1, "rank_scope": "global", "correction": "ttc"}
        else:
            self.name = "FLUX.2" if self.shared else "FLUX.1"
            self.preset = {"forecast": "taylor", "warmup_steps": 3, "refresh_interval": 6, "max_order": 2,
                           "gate_rank": 1, "rank_scope": "global", "correction": "ttc"}
            self.teacache = None if self.shared else self.flux_teacache

    @staticmethod
    def matches(diffusion) -> bool:
        return type(diffusion).__name__ in ("Flux", "HunyuanVideo")

    def taps(self) -> list[Tap]:
        taps = []
        for index, block in enumerate(self.double):
            taps.append(Tap(index, block.img_attn.proj, lambda out: out))
            taps.append(Tap(index, block.img_mlp, lambda out: out))
        for index, block in enumerate(self.single):
            taps.append(Tap(len(self.double) + index, block.linear2, lambda out: out, packed=True))
        return taps

    def prefix(self, args) -> int:
        if "txt" in args:
            return 0
        return int(((args.get("transformer_options") or {}).get("img_slice") or (0,))[0])

    def region(self, args, prefix: int = 0) -> torch.Tensor:
        image = args["img"]
        return image if "txt" in args else image[:, prefix:]

    def control(self, context) -> bool:
        position = 11 if self.video else 6
        values = context["args"]
        return (len(values) > position and values[position] is not None) or context["kwargs"].get("control") is not None

    def _inputs(self, context):
        """The pooled text vector and the guidance value of a call, either of them None."""
        values = context["args"]
        pooled = values[3] if len(values) > 3 else None
        position = 6 if self.video else 4
        guidance = values[position] if len(values) > position else None
        return pooled, guidance

    def _refuse(self, context) -> None:
        if not self.video:
            return
        values = context["args"]
        if (len(values) > 8 and values[8] is not None) or (len(values) > 9 and values[9] is not None):
            raise RuntimeError(
                "LiteCa caches HunyuanVideo text to video. This run replaces frame tokens or carries a "
                "reference latent, which gives some tokens their own timestep."
            )
        if getattr(self.model, "time_r_in", None) is not None and not (len(values) > 10 and values[10]):
            raise RuntimeError(
                "LiteCa has no gate layout for a mean-flow HunyuanVideo, whose modulation reads two "
                "noise levels per step."
            )

    def _embed(self, timesteps, pooled, guidance, dtype) -> torch.Tensor:
        """The modulation vector core builds for each timestep."""
        from comfy.ldm.flux.layers import timestep_embedding

        model = self.model
        count = timesteps.shape[0]
        if self.video:
            vec = model.time_in(timestep_embedding(timesteps, 256, time_factor=1.0).to(dtype))
        else:
            vec = model.time_in(timestep_embedding(timesteps, 256).to(dtype))
        if model.vector_in is not None:
            if pooled is None:
                pooled = torch.zeros((1, model.params.vec_in_dim), device=timesteps.device)
            vec = vec + model.vector_in(pooled[:, :model.params.vec_in_dim].to(dtype).expand(count, -1))
        if model.params.guidance_embed and guidance is not None:
            vec = vec + model.guidance_in(timestep_embedding(guidance.reshape(-1).expand(count), 256).to(dtype))
        return vec

    def _own(self, args) -> tuple[int, bool]:
        """Tokens that are the picture being made, and whether the rest carry a zero timestep."""
        options = args.get("transformer_options") or {}
        tokens = self.region(args, self.prefix(args)).shape[1]
        references = sum(options.get("reference_image_num_tokens") or [])
        return tokens - references, bool(references)

    def layout(self, args, context) -> Layout:
        self._refuse(context)
        image = self.region(args, self.prefix(args))
        batch, tokens = image.shape[0], image.shape[1]
        own, references = self._own(args)
        method = context["kwargs"].get("ref_latents_method", getattr(self.model.params, "default_ref_method", None))
        zero = references and not self.video and method == "index_timestep_zero"
        pooled, guidance = self._inputs(context)
        alike = all(value is None or value.shape[0] < 2 or bool((value == value[:1]).all()) for value in (pooled, guidance))
        if zero:
            if not alike:
                raise RuntimeError(
                    "LiteCa: this run mixes zero-timestep references with conditionings whose guidance "
                    "or pooled text differ inside one batch. Sample the conditionings one at a time."
                )
            return Layout([("image", "time", 0), ("image", "zero", 0)], [(0, own, 0), (own, tokens, 1)],
                          [("image", [(0, tokens)])], tokens)
        if alike:
            return Layout([("image", "time", 0)], [(0, tokens, 0)], [("image", [(0, tokens)])], tokens)
        return Layout([("image", "time", row) for row in range(batch)], [(0, tokens, list(range(batch)))],
                      [("image", [(0, tokens)])], tokens)

    def gates(self, layout: Layout, sigmas, args, context) -> list[torch.Tensor]:
        image = args["img"]
        levels = torch.tensor([float(sigma) for sigma in sigmas], dtype=torch.float32)
        timesteps = context["model_sampling"].timestep(levels).float().to(image.device)
        pooled, guidance = self._inputs(context)
        tables = []
        for _, timeline, row in layout.classes:
            steps = timesteps if timeline == "time" else torch.zeros_like(timesteps)
            vec = self._embed(steps, None if pooled is None else pooled[row:row + 1],
                              None if guidance is None else guidance[row:row + 1], image.dtype)
            table = torch.zeros((len(sigmas), 2 * len(self.double) + len(self.single), image.shape[-1]),
                                dtype=torch.float32, device=image.device)
            if self.shared:
                first, second = self.model.double_stream_modulation_img(vec)
                lone, _ = self.model.single_stream_modulation(vec)
            slot = 0
            for block in self.double:
                if not self.shared:
                    first, second = block.img_mod(vec)
                table[:, slot] = first.gate[:, 0].float()
                table[:, slot + 1] = second.gate[:, 0].float()
                slot += 2
            for block in self.single:
                if not self.shared:
                    lone, _ = block.modulation(vec)
                table[:, slot] = lone.gate[:, 0].float()
                slot += 1
            tables.append(table)
        return tables

    def readout(self, stream: str, layout: Layout, args, context):
        region = self.region(args, self.prefix(args))
        own, _ = self._own(args)
        timesteps = context["timestep"].float().to(region.device).reshape(-1)
        pooled, guidance = self._inputs(context)
        count = region.shape[0]
        rows = []
        for row in range(count):
            rows.append(self._embed(timesteps[row:row + 1] if timesteps.shape[0] > 1 else timesteps[:1],
                                    None if pooled is None else pooled[min(row, pooled.shape[0] - 1)][None],
                                    None if guidance is None else guidance.reshape(-1)[min(row, guidance.numel() - 1)][None],
                                    torch.float32))
        vec = torch.cat(rows)
        final = self.model.final_layer

        def head(hidden):
            return [final(hidden, vec)]

        index = torch.arange(own, device=region.device)
        return Readout(index, head, "layer", float(final.norm_final.eps), [own])

    def signal(self, schedule: str, args, context, region: torch.Tensor) -> torch.Tensor:
        if schedule != "teacache" or self.shared or "txt" not in args:
            return region
        from comfy.ldm.flux.layers import modulated_norm

        block = self.double[0]
        first, _ = block.img_mod(args["vec"])
        return modulated_norm(args["img"], block.img_norm1, first.scale, first.shift)

    def grid(self, args, context):
        latent = context["args"][0]
        patch = self.model.patch_size
        if self.video:
            size = tuple(-(-latent.shape[axis] // patch[axis - 2]) for axis in (2, 3, 4))
        else:
            size = (-(-latent.shape[-2] // patch), -(-latent.shape[-1] // patch))
        count = math.prod(size)
        return size if count == self._own(args)[0] == self.region(args, self.prefix(args)).shape[1] else None


class Wan(Binding):
    """Wan: the video tokens of its transformer blocks."""

    name = "Wan"
    inplace = False
    preset = {"forecast": "taylor", "warmup_steps": 8, "refresh_interval": 5, "max_order": 1,
              "gate_rank": 1, "rank_scope": "global", "correction": "ttc"}
    stream_names = ("video",)

    def __init__(self, diffusion):
        self.model = diffusion
        self.blocks = list(diffusion.blocks)
        self.keys = [("double_block", index) for index in range(len(self.blocks))]

    @staticmethod
    def matches(diffusion) -> bool:
        return type(diffusion).__name__ == "WanModel"

    def taps(self) -> list[Tap]:
        taps = []
        for index, block in enumerate(self.blocks):
            taps.append(Tap(index, block.self_attn, lambda out: out))
            taps.append(Tap(index, block.cross_attn, lambda out: out, gated=False))
            taps.append(Tap(index, block.ffn, lambda out: out))
        return taps

    def region(self, args, prefix: int = 0) -> torch.Tensor:
        return args["img"]

    def _embedding(self, timesteps, dtype) -> torch.Tensor:
        from comfy.ldm.wan.model import sinusoidal_embedding_1d

        return self.model.time_embedding(sinusoidal_embedding_1d(self.model.freq_dim, timesteps.flatten()).to(dtype=dtype))

    def layout(self, args, context) -> Layout:
        timestep = context["timestep"]
        if timestep.ndim > 1 and timestep.shape[1] > 1:
            raise RuntimeError(
                "LiteCa caches Wan runs whose frames share one timestep. This model gives each frame "
                "its own, as the image to video form of Wan 2.2 5B does."
            )
        tokens = args["img"].shape[1]
        return Layout([("video", "time", 0)], [(0, tokens, 0)], [("video", [(0, tokens)])], tokens)

    def gates(self, layout: Layout, sigmas, args, context) -> list[torch.Tensor]:
        import comfy.model_management

        image = args["img"]
        levels = torch.tensor([float(sigma) for sigma in sigmas], dtype=torch.float32)
        timesteps = context["model_sampling"].timestep(levels).float().to(image.device)
        width = image.shape[-1]
        projected = self.model.time_projection(self._embedding(timesteps, image.dtype)).unflatten(1, (6, width))
        table = torch.ones((len(sigmas), 3 * len(self.blocks), width), dtype=torch.float32, device=image.device)
        for index, block in enumerate(self.blocks):
            own = comfy.model_management.cast_to(block.modulation, dtype=projected.dtype, device=projected.device)
            table[:, 3 * index] = (own[0, 2] + projected[:, 2]).float()
            table[:, 3 * index + 2] = (own[0, 5] + projected[:, 5]).float()
        return [table]

    def readout(self, stream: str, layout: Layout, args, context):
        image = args["img"]
        timesteps = context["timestep"].float().to(image.device).reshape(-1)
        embedding = self._embedding(timesteps, torch.float32).reshape(timesteps.shape[0], 1, -1)
        head_layer = self.model.head

        def head(hidden):
            return [head_layer(hidden, embedding)]

        index = torch.arange(image.shape[1], device=image.device)
        return Readout(index, head, "layer", float(head_layer.norm.eps), [image.shape[1]])

    def grid(self, args, context):
        size = tuple(int(value) for value in (args.get("transformer_options") or {}).get("grid_sizes") or ())
        return size if len(size) == 3 and math.prod(size) == args["img"].shape[1] else None


#: The transformers LiteCa caches.
BINDINGS = (MiniMaxH3, QwenImage, FluxFamily, Wan)

#: The model names a message lists.
NAMES = ("MiniMax H3", "Qwen-Image", "FLUX.1", "FLUX.2", "HunyuanVideo", "Wan")


def supported() -> str:
    """The models LiteCa caches, as a phrase for a message."""
    return ", ".join(NAMES)


def find(diffusion):
    """The binding of a diffusion model.

    Args:
        diffusion: The diffusion model.

    Returns:
        The binding, or None for a model LiteCa has none for.
    """
    for binding in BINDINGS:
        if binding.matches(diffusion):
            return binding(diffusion)
    return None
