"""Plato's Key files made by other packs, and the CLIP a key hands on.

A key maps a donor encoder's layers into a target's space: ``R`` ``[D, C]``, ``donor_mean``,
``target_mean`` and ``scale``, with optional ``te_lora.*``, ``vis_lora.*`` and ``vision_*`` tensors.
"""

from __future__ import annotations

import json
import math
import numbers
import os
from functools import lru_cache

import torch

from .encoders import TAGS, describe, signature, single_encoder

__all__ = [
    "FORCED",
    "Key",
    "KeyTokenizer",
    "KeyedEncoder",
    "OVERLAP",
    "REQUIRED",
    "adapters",
    "is_key",
    "keyed_clip",
]

#: The tensors every key holds.
REQUIRED = ("R", "donor_mean", "target_mean", "scale")

#: A key's ``alignment`` metadata: one donor run per target token, and target rows resampled by text.
FORCED = "forced_qwen_seg"
OVERLAP = "char_overlap_qwen"

#: The token dict entry a keyed tokenizer files its run under.
RUN = "was_platos_key"

#: Module name parts of a picture or sound tower.
TOWERS = ("visual", "vision_model", "vision_tower", "audio_model", "audio_tower", "multi_modal_projector")

#: A first row quieter than this RMS is replaced by the sink row.
SINK_RMS = 50.0

#: Picture markers of the two donor families with picture towers.
QWEN_MARKER = "<|vision_start|><|image_pad|><|vision_end|>"
GEMMA_MARKER = "<|image><|image|><image|>"

#: Seconds between the frames of a reference video read as pictures.
FRAME_SECONDS = 0.5

#: The donor widths of known encoders, for naming the one a key wants.
DONORS = {
    1024: "Qwen3.5-0.8B",
    1536: "Gemma 4 E2B",
    2048: "Qwen3.5-2B",
    2560: "Qwen3.5-4B or Gemma 4 E4B",
    3840: "Gemma 4 12B",
    4096: "Qwen3.5-9B",
    5120: "Qwen3.8-27B or Gemma 4 31B",
}


def is_key(names) -> bool:
    """Whether a file's tensor names are a Plato's Key's."""
    names = set(names)
    return all(name in names for name in REQUIRED)


def _flag(metadata: dict, name: str) -> bool:
    return str(metadata.get(name, "")).strip().lower() == "true"


def _offload_device():
    """Where ComfyUI rests weights between uses: the CPU unless started with ``--highvram``."""
    try:
        import comfy.model_management as model_management
    except ImportError:
        return torch.device("cpu")
    return model_management.unet_offload_device()


def _pairs(tensors: dict, prefix: str, metadata: dict, flag: str, rank_key: str, alpha_key: str, rank: int):
    """``({module: (down, up)}, alpha)`` of one adapter group, empty when the key holds none."""
    if not _flag(metadata, flag):
        return {}, 0.0
    downs, ups = {}, {}
    for name, value in tensors.items():
        if not name.startswith(prefix):
            continue
        body = name[len(prefix):]
        if body.endswith(".lora_A"):
            downs[body[:-len(".lora_A")]] = value
        elif body.endswith(".lora_B"):
            ups[body[:-len(".lora_B")]] = value
    pairs = {module: (down, ups[module]) for module, down in downs.items() if module in ups}
    rank = float(metadata.get(rank_key, rank))
    return pairs, float(metadata.get(alpha_key, rank))


class Key:
    """A loaded Plato's Key: its map, the layers it reads, its adapters and its picture map.

    Attributes:
        name: The menu entry it was loaded from.
        metadata: The file's string metadata.
        layers: Donor layers read, as the file numbers them.
        joined: Whether ``layers`` came from ``donor_layers``.
        alignment: The ``alignment`` metadata, empty for rows kept on the donor's tokens.
        text_lora: ``({module: (down, up)}, alpha)`` adapters on the donor's language layers.
        vision_lora: The same for its picture tower.
        vision: ``(R, donor_mean, target_mean)`` for picture rows, or ``None``.
        vision_start: The row written at each picture's opening bracket, or ``None``.
        sink: The row written over a quiet first row, or ``None``.
    """

    def __init__(self, tensors: dict, metadata: dict, name: str = "") -> None:
        self.name = name
        self.metadata = dict(metadata)
        self.R = tensors["R"]
        self.scale = float(tensors["scale"].float().reshape(-1)[0])
        self.donor_mean = tensors["donor_mean"]
        self.target_mean = tensors["target_mean"]
        self.d_donor, self.d_target = int(self.R.shape[0]), int(self.R.shape[1])
        listed = metadata.get("donor_layers")
        if listed:
            self.layers = [int(value) for value in json.loads(listed)]
            self.joined = True
        else:
            self.layers = [int(metadata.get("donor_layer") or metadata.get("tap_layer") or -1)]
            self.joined = False
        self.alignment = str(metadata.get("alignment", ""))
        self.text_lora = _pairs(tensors, "te_lora.", metadata, "has_te_lora", "lora_rank", "lora_alpha", 32)
        self.vision_lora = _pairs(tensors, "vis_lora.", metadata, "has_vis_lora", "vis_lora_rank", "vis_lora_alpha", 16)
        names = ("vision_R", "vision_donor_mean", "vision_target_mean")
        self.vision = tuple(tensors[name] for name in names) if all(name in tensors for name in names) else None
        start = tensors.get("vision_start_sink")
        self.vision_start = start.float().reshape(-1) if start is not None else None
        sink = tensors.get("token0_sink", tensors.get("sink.row"))
        self.sink = sink.float().reshape(-1) if sink is not None else None
        self.gemma_vision = str(metadata.get("vision_arch", "")).lower() == "gemma4"
        self._placed: dict = {}

    @property
    def donor(self) -> str:
        """The donor encoder the key names, or the one its width points to."""
        width = self.d_donor // max(1, len(self.layers))
        return str(self.metadata.get("donor_model") or self.metadata.get("comfy_source")
                   or DONORS.get(width, f"a {width}-wide encoder"))

    def taps(self, count: int) -> list[int]:
        """The donor's taps in the key's order, tap ``i`` being the input to layer ``i``.

        Args:
            count: Layers the donor has.

        Raises:
            ValueError: A layer the key reads is past the donor's last.
        """
        taps = []
        for layer in self.layers:
            if layer < 0:
                tap = count + 1 + layer
            else:
                tap = layer if self.joined else layer + 1
            if not 0 <= tap <= count:
                raise ValueError(
                    f"This key reads layer {layer}, and the CLIP wired in has {count} layers. "
                    f"Load {self.donor}, the encoder the key was made for."
                )
            taps.append(tap)
        return taps

    def _held(self, group: str, device):
        """``(map, donor mean, target mean)`` of a group in float32 on ``device``, kept between calls on the offload device."""
        placed = self._placed.get(group)
        if placed is None:
            weight, mean_x, mean_y = (self.R, self.donor_mean, self.target_mean) if group == "text" else self.vision
            resting = _offload_device()
            placed = tuple(t.to(device=resting, dtype=torch.float32) for t in (weight, mean_x, mean_y))
            self._placed[group] = placed
        return tuple(t.to(device=device, non_blocking=True) for t in placed)

    def project(self, rows, strength: float = 1.0):
        """Donor rows ``[n, D]`` mapped into the target's space, ``[n, C]`` float32."""
        weight, mean_x, mean_y = self._held("text", rows.device)
        projected = ((rows.float() - mean_x) @ weight) * self.scale
        if self.d_donor == self.d_target:
            return rows.float() * (1.0 - strength) + (projected + mean_y) * strength
        return mean_y + projected * strength

    def project_pictures(self, rows, strength: float = 1.0):
        """Donor picture rows ``[n, D]`` mapped by the picture map, ``[n, C]`` float32."""
        weight, mean_x, mean_y = self._held("vision", rows.device)
        return ((rows.float() - mean_x) @ weight) * strength + mean_y


@lru_cache(maxsize=1)
def _target_tokenizer():
    """MiniMax H3's Qwen tokenizer, from the copy core ships."""
    from transformers import AutoTokenizer
    import comfy.text_encoders.llama

    folder = os.path.join(os.path.dirname(comfy.text_encoders.llama.__file__), "qwen25_tokenizer")
    return AutoTokenizer.from_pretrained(folder, use_fast=True, local_files_only=True, token=False)


def _inner(tokenizer):
    """The single-encoder tokenizer inside one of core's tokenizers."""
    name = getattr(tokenizer, "clip", None)
    return getattr(tokenizer, name, tokenizer) if isinstance(name, str) else tokenizer


def _raw(tokenizer):
    """The tokenizer object at the bottom of a core tokenizer, the one that encodes text."""
    found = _inner(tokenizer)
    while hasattr(found, "tokenizer"):
        found = found.tokenizer
    return found


def _piece(raw, text: str) -> list[int]:
    try:
        out = raw.encode(text, add_special_tokens=False)
    except TypeError:
        out = raw.encode(text)
    return list(out.ids) if hasattr(out, "ids") else list(out)


def _forced(text: str, raw):
    """``(donor ids, last donor index of each target token)``, the donor reading each target token alone."""
    target = _target_tokenizer()
    ids = target(text, add_special_tokens=False)["input_ids"]
    if not ids:
        return None
    space = _piece(raw, " ") or [0]
    donor, last = [], []
    for token in ids:
        donor.extend(_piece(raw, target.decode([token])) or space)
        last.append(len(donor) - 1)
    return donor, last


def _offsets(tokenizer, text: str):
    """Character spans of the donor's tokens of ``text``, without special tokens, or ``None``."""
    for candidate in (_inner(tokenizer), tokenizer):
        inner = getattr(candidate, "tokenizer", candidate)
        engine = getattr(inner, "tokenizer", None)
        if engine is not None and hasattr(engine, "encode"):
            try:
                found = engine.encode(text, add_special_tokens=False)
                if getattr(found, "offsets", None):
                    return [(int(a), int(b)) for a, b in found.offsets]
            except Exception:
                pass
        try:
            found = inner(text, return_offsets_mapping=True, add_special_tokens=False)
            if "offset_mapping" in found and found["offset_mapping"]:
                return [(int(a), int(b)) for a, b in found["offset_mapping"]]
        except Exception:
            pass
    return _byte_offsets(tokenizer, text)


def _byte_offsets(tokenizer, text: str):
    """Character spans of the donor's tokens from the bytes each token spells, or ``None``."""
    from .tokens import Vocabulary, hf_tokenizer

    hf = hf_tokenizer(tokenizer)
    if hf is None:
        return None
    try:
        vocab = Vocabulary(hf)
        ids = vocab.encode(text)
    except Exception:
        return None
    char_at, position = [], 0
    for char in text:
        char_at.extend([position] * len(char.encode("utf-8")))
        position += 1
    char_at.append(len(text))
    spans, start = [], 0
    for token in ids:
        end = start + len(vocab.piece(token))
        spans.append((char_at[min(start, len(char_at) - 1)], char_at[min(end, len(char_at) - 1)]))
        start = end
    return spans if start == len(text.encode("utf-8")) else None


def _overlap(target, donor):
    """``[T_target, T_donor]`` row-stochastic weights by the characters each pair of tokens shares."""
    rows, cols = len(target), len(donor)
    weights = torch.zeros((rows, cols), dtype=torch.float32)
    first = 0
    for i, (start, end) in enumerate(target):
        if end <= start:
            weights[i, min(cols - 1, max(0, round(i * (cols - 1) / max(1, rows - 1))))] = 1.0
            continue
        while first < cols and donor[first][1] <= start:
            first += 1
        total, j = 0.0, first
        while j < cols and donor[j][0] < end:
            a, b = donor[j]
            shared = min(end, b) - max(start, a) if b > a else 0
            if shared > 0:
                weights[i, j] = float(shared)
                total += float(shared)
            j += 1
        if total > 0:
            weights[i] /= total
        else:
            weights[i, min(cols - 1, first)] = 1.0
    return weights


def _frames(item) -> list:
    """A reference video as single frames, one per :data:`FRAME_SECONDS`."""
    data = item.get("data")
    if isinstance(data, torch.Tensor) and data.ndim == 4:
        fps = float(item.get("fps", 2.0) or 2.0)
        stride = max(1, int(round(fps / 2.0))) if fps > 2.5 else 1
        return [data[i:i + 1] for i in range(0, data.shape[0], stride)]
    if isinstance(data, (list, tuple)):
        return [frame for frame in data if frame is not None]
    return [data]


def _picture_template(items, images, label: str, marker: str):
    """``(template, pictures)``: labels and markers in front of ``{}``, and the pictures in order."""
    parts, pictures = [], []
    if items:
        counts = {"image": 0, "video": 0, "audio": 0}
        for item in items:
            kind = item.get("type") if isinstance(item, dict) else None
            if kind not in counts or (kind != "audio" and item.get("data") is None):
                continue
            counts[kind] += 1
            if kind == "image":
                parts.append(f"<Picture {counts['image']}>: {marker}")
                pictures.append(item["data"])
            elif kind == "video":
                parts.append(f"<Video {counts['video']}>: ")
                stamps = item.get("timestamps")
                for i, frame in enumerate(_frames(item)):
                    at = float(stamps[i]) if isinstance(stamps, (list, tuple)) and i < len(stamps) else i * FRAME_SECONDS
                    parts.append(f"<{at:.1f} seconds>{marker}")
                    pictures.append(frame)
            else:
                parts.append(f"<Audio {counts['audio']}>: ")
    else:
        for i, picture in enumerate(images or (), 1):
            if picture is None:
                continue
            parts.append(f"{label % i if '%d' in label else f'<Picture {i}>: '}{marker}")
            pictures.append(picture)
    return "".join(parts) + "{}", pictures


def _size(picture) -> tuple[int, int]:
    if isinstance(picture, torch.Tensor) and picture.ndim >= 3:
        return (int(picture.shape[1]), int(picture.shape[2])) if picture.ndim == 4 else (int(picture.shape[0]), int(picture.shape[1]))
    return 512, 512


class KeyTokenizer:
    """The donor's tokenizer reading a prompt as the key was calibrated: the plain text, pictures in front."""

    def __init__(self, source, key: Key, gemma: bool) -> None:
        self.source = source
        self.key = key
        self.gemma = gemma or key.gemma_vision

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        source = self.__dict__.get("source")
        if source is None:
            raise AttributeError(name)
        return getattr(source, name)

    def _plain(self, text: str, **extra):
        """Core's own tokens for ``text`` with no chat template, and whether a start token leads them."""
        inner = _inner(self.source)
        held = []
        for holder in {id(self.source): self.source, id(inner): inner}.values():
            if isinstance(getattr(holder, "min_length", None), int) and holder.min_length > 1:
                held.append((holder, holder.min_length))
                holder.min_length = 1
        extra.setdefault("llama_template", "{}")
        try:
            out = None
            for dropped in ((), ("llama_template",)):
                try:
                    out = self.source.tokenize_with_weights(
                        text, False, **{k: v for k, v in extra.items() if k not in dropped})
                    break
                except TypeError:
                    continue
            if out is None:
                out = self.source.tokenize_with_weights(text, False)
        finally:
            for holder, value in held:
                holder.min_length = value
        stream = [entry for chunk in next(iter(out.values())) for entry in chunk]
        start = getattr(inner, "start_token", None)
        first = stream[0][0] if stream else None
        bos = start is not None and isinstance(first, numbers.Integral) and int(first) == int(start)
        return [(entry[0], 1.0) for entry in stream], bos

    def _out(self, tokens, run: dict, word_ids: bool):
        name = getattr(self.source, "clip", None) or "donor"
        entries = [(token, 1.0, 0) if word_ids else (token, 1.0) for token, _ in tokens]
        return {name: [entries], RUN: run}

    def tokenize_with_weights(self, text, return_word_ids=False, images=(), minimax_ref_items=None,
                              picture_label="<Picture %d>: ", **kwargs):
        """The donor's token dict for a prompt, with what the encoder needs to line its rows up."""
        text = str(text or "")
        run = {"bos": False, "forced": None, "overlap": None, "pictures": None, "text_from": None}
        raw = _raw(self.source)
        if self.key.vision is not None and (minimax_ref_items or any(p is not None for p in images or ())):
            marker = GEMMA_MARKER if self.gemma else QWEN_MARKER
            template, pictures = _picture_template(minimax_ref_items, images, str(picture_label), marker)
            if pictures:
                extra = {"llama_template": template, "images": pictures}
                if self.gemma:
                    extra["skip_template"] = False
                forced = _forced(text, raw) if self.key.alignment == FORCED and text else None
                if forced is not None:
                    tokens, bos = self._plain("", **extra)
                    run["text_from"] = (len(tokens) - (1 if bos else 0), forced[1])
                    tokens = tokens + [(int(token), 1.0) for token in forced[0]]
                else:
                    tokens, bos = self._plain(text, **extra)
                run.update(bos=bos, pictures={"gemma": self.gemma, "sizes": [_size(p) for p in pictures]})
                return self._out(tokens, run, return_word_ids)
        if self.key.alignment == FORCED and text:
            forced = _forced(text, raw)
            if forced is not None:
                start = getattr(_inner(self.source), "start_token", None)
                tokens = [(int(token), 1.0) for token in forced[0]]
                if start is not None:
                    tokens.insert(0, (int(start), 1.0))
                run.update(bos=start is not None, forced=forced[1])
                return self._out(tokens, run, return_word_ids)
        if self.key.alignment == OVERLAP and text:
            run["overlap"] = (text, _offsets(self.source, text))
        tokens, bos = self._plain(text)
        run["bos"] = bos
        return self._out(tokens, run, return_word_ids)


def _gemma_grid(mapped, tags, images, sizes, offset: int):
    """Gemma picture blocks resampled to the 32 pixel grid MiniMax H3 reads, rows and tags."""
    pieces, labels, at, changed = [], [], 0, False
    for i, info in enumerate(images):
        start, size = int(info["index"]) - offset, int(info["size"])
        if start < at or start + size > mapped.shape[0]:
            continue
        height, width = sizes[i] if i < len(sizes) else (512, 512)
        rows = max(1, int(round(math.sqrt(size * height / max(width, 1)))))
        while size % rows and rows > 1:
            rows -= 1
        cols = size // rows
        shrink = min(1.0, math.sqrt((512 * 512) / max(height * width, 1))) if height * width > 768 * 768 else 1.0
        out_rows = max(1, int(round(height * shrink / 32.0)))
        out_cols = max(1, int(round(width * shrink / 32.0)))
        if (rows, cols) == (out_rows, out_cols) or rows * cols != size:
            continue
        if start > at:
            pieces.append(mapped[at:start])
            labels.append(tags[at:start])
        grid = mapped[start:start + size].float().reshape(rows, cols, -1).permute(2, 0, 1).unsqueeze(0)
        grid = torch.nn.functional.interpolate(grid, size=(out_rows, out_cols), mode="bilinear", align_corners=False)
        pieces.append(grid[0].permute(1, 2, 0).reshape(out_rows * out_cols, -1).to(mapped.dtype))
        labels.append(torch.zeros(out_rows * out_cols, dtype=torch.long))
        at, changed = start + size, True
    if not changed:
        return mapped, tags
    pieces.append(mapped[at:])
    labels.append(tags[at:])
    return torch.cat(pieces), torch.cat(labels)


class KeyedEncoder:
    """The text model of a keyed CLIP: runs the donor and answers in the key's target space."""

    def __init__(self, source, key: Key, model, source_name: str, strength: float, sink=None) -> None:
        self.source = source
        self.key = key
        self.model = model
        self.source_name = source_name
        self.strength = float(strength)
        self.sink = sink
        self.execution_device = None

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        source = self.__dict__.get("source")
        if source is None:
            raise AttributeError(name)
        return getattr(source, name)

    def set_clip_options(self, options) -> None:
        """Hand the run's options to the donor, all but a layer choice."""
        self.execution_device = options.get("execution_device", self.execution_device)
        self.source.set_clip_options({k: v for k, v in options.items() if k != "layer"})

    def reset_clip_options(self) -> None:
        """Return the donor to its own options."""
        self.execution_device = None
        self.source.reset_clip_options()

    def memory_estimation_function(self, tokens, device=None):
        """The donor's own memory estimate for the run, or ``0`` where it gives none."""
        estimate = getattr(self.source, "memory_estimation_function", None)
        if estimate is None or not tokens:
            return 0
        try:
            return estimate({k: v for k, v in tokens.items() if k != RUN}, device=device)
        except Exception:
            return 0

    def _hidden(self, pairs):
        """``(rows [T, taps * D], embeds_info)`` of the donor at the key's taps, in the key's order."""
        model = self.model
        taps = self.key.taps(int(model.num_layers))
        wanted = sorted(set(taps))
        seen = []
        hook = model.transformer.register_forward_pre_hook(
            lambda _m, _a, kwargs: seen.append(list(kwargs.get("embeds_info") or [])), with_kwargs=True)
        held = (model.layer, model.layer_idx, model.layer_norm_hidden_state)
        try:
            model.layer, model.layer_idx, model.layer_norm_hidden_state = list(wanted), None, False
            out = self.source.encode_token_weights(pairs)
        finally:
            hook.remove()
            model.layer, model.layer_idx, model.layer_norm_hidden_state = held
        hidden = out[0]
        if hidden.ndim == 3:
            hidden = hidden.unsqueeze(1)
        hidden = hidden[0]
        rows = torch.cat([hidden[wanted.index(tap)] for tap in taps], dim=-1)
        return rows, (seen[-1] if seen else [])

    def encode_token_weights(self, token_weight_pairs):
        """The key's target rows for a keyed tokenizer's token dict, ``(cond, None, extras)``."""
        import comfy.model_management as model_management

        pairs = dict(token_weight_pairs)
        run = pairs.pop(RUN, None) or {}
        rows, info = self._hidden(pairs)
        device = self.execution_device or model_management.get_torch_device()
        rows = rows.to(device)
        offset = 1 if run.get("bos") and rows.shape[0] > 1 else 0
        rows = rows[offset:]
        key, strength = self.key, self.strength
        mapped = key.project(rows, strength)
        tags = torch.ones(mapped.shape[0], dtype=torch.long)
        pictures = run.get("pictures")
        images = [entry for entry in info if entry.get("type") == "image"]
        if pictures and key.vision is not None and images:
            for entry in images:
                start = int(entry["index"]) - offset
                tags[max(0, start - 1):start + int(entry["size"]) + 1] = 0
            seen = (tags == 0).to(device)
            if bool(seen.any()) and rows.shape[-1] == key.vision[0].shape[0]:
                mapped[seen] = key.project_pictures(rows[seen], strength)
                if key.vision_start is not None and key.vision_start.numel() == mapped.shape[-1]:
                    for entry in images:
                        at = int(entry["index"]) - offset - 1
                        if 0 <= at < mapped.shape[0]:
                            mapped[at] = key.vision_start.to(mapped)
            text_from = run.get("text_from")
            if text_from:
                start, last = text_from
                start += sum(max(0, int(entry.get("size", 1)) - 1) for entry in images)
                if last and start < mapped.shape[0] and mapped.shape[0] - start > max(last):
                    pick = torch.tensor(last, dtype=torch.long, device=mapped.device) + start
                    mapped = torch.cat([mapped[:start], mapped[pick]])
                    tags = torch.cat([tags[:start], torch.ones(len(last), dtype=torch.long)])
            if pictures.get("gemma"):
                mapped, tags = _gemma_grid(mapped, tags, images, pictures.get("sizes") or [], offset)
        elif run.get("forced"):
            last = run["forced"]
            if mapped.shape[0] > max(last):
                mapped = mapped[torch.tensor(last, dtype=torch.long, device=mapped.device)]
                tags = torch.ones(mapped.shape[0], dtype=torch.long)
        elif run.get("overlap"):
            text, donor = run["overlap"]
            if donor and len(donor) == mapped.shape[0]:
                target = _target_tokenizer()(text, return_offsets_mapping=True, add_special_tokens=False)
                spans = [(int(a), int(b)) for a, b in target["offset_mapping"]]
                if spans:
                    mapped = _overlap(spans, donor).to(mapped) @ mapped
                    tags = torch.ones(mapped.shape[0], dtype=torch.long)
        sink = self.sink
        if sink is not None and strength > 0 and mapped.shape[0] >= 2 and sink.numel() == mapped.shape[-1]:
            if float(mapped[0].pow(2).mean().sqrt()) < SINK_RMS:
                mapped[0] = sink.to(mapped)
        cond = mapped.unsqueeze(0).to(model_management.intermediate_device())
        return cond, None, {TAGS: tags}


def adapters(clip, key: Key, text_strength: float = 1.0, vision_strength: float = 1.0):
    """The CLIP with the key's adapters added in core's bypass mode, and modules no layer matched.

    Returns:
        ``(clip, missed)``: a clone carrying the adapters, and ``{"text": n, "vision": n}``.
    """
    import comfy.sd

    names = [name for name in clip.cond_stage_model.state_dict().keys() if name.endswith(".weight")]
    missed, lora = {}, {}
    for group, (pairs, alpha), strength, tower in (
        ("text", key.text_lora, text_strength, False),
        ("vision", key.vision_lora, vision_strength, True),
    ):
        if not pairs or not strength:
            continue
        missed[group] = 0
        for module, (down, up) in pairs.items():
            ending = "." + module + ".weight"
            hits = [name for name in names
                    if (name.endswith(ending) or name == module + ".weight")
                    and any(part in name for part in TOWERS) == tower]
            if not hits:
                missed[group] += 1
                continue
            for name in hits:
                base = "text_encoders." + name[:-len(".weight")]
                lora[base + ".lora_down.weight"] = down
                lora[base + ".lora_up.weight"] = up
                lora[base + ".alpha"] = torch.tensor(float(alpha) * float(strength))
    if lora:
        clip = comfy.sd.load_bypass_lora_for_models(None, clip, lora, 0.0, 1.0)[1]
    return clip, missed


def keyed_clip(clip, key: Key, strength: float = 1.0, text_lora: float = 1.0, vision_lora: float = 1.0,
               sink=None):
    """A CLIP that reads prompts with the donor and encodes them into the key's target space.

    Args:
        clip: The donor encoder, loaded alone.
        key: The key.
        strength: ``1`` = the key's map as calibrated; lower draws rows toward the target's mean.
        text_lora: Strength of the key's adapters on the donor's language layers.
        vision_lora: Strength of its adapters on the donor's picture tower.
        sink: The row written over a quiet first row, or ``None`` to leave it.

    Returns:
        ``(clip, missed)``: the keyed CLIP and the adapter modules no layer matched.

    Raises:
        ValueError: The CLIP is not the encoder the key was made for.
    """
    name, model = single_encoder(clip, "donor")
    found = signature(model)
    taps = key.taps(found["layers"])
    width = int(found["width"]) * len(taps)
    if width != key.d_donor:
        raise ValueError(
            f"This key reads {key.d_donor} features from its encoder, and the CLIP wired in gives "
            f"{width} ({describe(found)}). Load {key.donor}, the encoder the key was made for."
        )
    patched, missed = adapters(clip, key, text_lora, vision_lora)
    _, model = single_encoder(patched, "donor")
    out = patched.clone()
    out.cond_stage_model = KeyedEncoder(patched.cond_stage_model, key, model, name, strength, sink)
    out.tokenizer = KeyTokenizer(patched.tokenizer, key, hasattr(model.transformer, "vision_model"))
    out.layer_idx = None
    out.tokenizer_options = {}
    return out, missed
