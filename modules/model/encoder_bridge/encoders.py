"""Running an encoder for a bridge, the loaded bridge, and the CLIP it hands on.

Hidden states are ``[tokens, taps * width]`` float32 rows. Tap ``i`` is the input to layer ``i``;
the layer count is the final normed output.
"""

from __future__ import annotations

import numbers
from collections import namedtuple
from contextlib import nullcontext

import torch

from .tokens import Vocabulary, forced_alignment, hf_tokenizer, text_alignment

__all__ = [
    "Bridge",
    "BridgedEncoder",
    "MASK",
    "SUPPORTED_EXTRAS",
    "SourceText",
    "TAGS",
    "TEXT",
    "VISION",
    "bridged_clip",
    "default_taps",
    "describe",
    "expanded",
    "hidden_states",
    "signature",
    "single_encoder",
    "video_blocks",
]

TEXT = "text"
VISION = "vision"

#: MiniMax H3's row tags: 0 for picture rows and their brackets, 1 for text.
TAGS = "minimax_token_tags"
MASK = "attention_mask"

#: Conditioning extras a bridge rebuilds.
SUPPORTED_EXTRAS = (TAGS, MASK)

#: The source tokenizer a bridge reads text through when the two tokenizers differ.
SourceText = namedtuple("SourceText", "vocab start fallback")


def single_encoder(clip, role: str):
    """``(name, model)``: the key a token dict files a stream under, and the one language model.

    Raises:
        ValueError: The CLIP is already bridged, or is not one language-model text encoder.
    """
    cond = getattr(clip, "cond_stage_model", None)
    if isinstance(cond, BridgedEncoder):
        raise ValueError(
            f"The {role} CLIP is already bridged. Wire the CLIP straight from Load CLIP."
        )
    attr = getattr(cond, "clip", None)
    model = getattr(cond, attr, None) if isinstance(attr, str) else None
    transformer = getattr(model, "transformer", None)
    stack = getattr(getattr(transformer, "model", None), "layers", None)
    if stack is None:
        stack = getattr(transformer, "layers", None)
    if model is None or stack is None or not hasattr(model, "process_tokens"):
        raise ValueError(
            f"The {role} CLIP is not a single language-model text encoder. A bridge joins encoders "
            "such as Qwen3-VL, Qwen 3.5, Gemma or MiniMax H3's, each loaded alone with Load CLIP."
        )
    return str(cond.clip_name), model


def signature(model) -> dict:
    """What identifies a source encoder: its class, layer count, width and vocabulary size."""
    weight = model.transformer.get_input_embeddings().weight
    return {
        "class": type(model.transformer).__name__,
        "layers": int(model.num_layers),
        "width": int(weight.shape[1]),
        "vocab": int(weight.shape[0]),
    }


def describe(found: dict) -> str:
    """A signature as one phrase, as ``Qwen3VL, 36 layers, 4096 wide``."""
    name = str(found.get("class", "?")).strip("_")
    return f"{name}, {found.get('layers', '?')} layers, {found.get('width', '?')} wide"


def default_taps(layers: int, count: int, lexical: bool = False) -> list[int]:
    """``count`` taps over the upper half of ``layers``, ending on the final output.

    Args:
        layers: Layers the encoder has.
        count: Taps to place.
        lexical: With two taps or more, one of them is tap 0, the token embeddings.
    """
    layers = int(layers)
    count = max(1, min(int(count), layers))
    upper = count - 1 if lexical and count > 1 else count
    if upper == 1:
        taps = {layers}
    else:
        taps = {round(layers * (0.5 + 0.5 * i / (upper - 1))) for i in range(upper)}
    if lexical and count > 1:
        taps.add(0)
    return sorted(taps)


def video_blocks(streams) -> bool:
    """Whether any stream carries one of MiniMax H3's two-frame video blocks."""
    return any(
        isinstance(entry, dict) and entry.get("minimax_video_block", False)
        for stream in streams for entry in stream
    )


class _VideoBlocks:
    """For one call, a Qwen3-VL source reads MiniMax H3 video blocks as H3's own encoder does."""

    def __init__(self, transformer) -> None:
        self.transformer = transformer
        self.placed = False

    def __enter__(self):
        transformer = self.transformer
        if not hasattr(transformer, "visual") or "preprocess_embed" in vars(transformer):
            return self
        from comfy.text_encoders import minimax

        if isinstance(transformer, minimax.MiniMaxQwen3VL):
            return self
        original = transformer.preprocess_embed

        def preprocess(embed, device):
            if embed.get("type") == "image" and embed.get("minimax_video_block", False):
                flatten, grid = minimax.process_video_block(embed["data"])
                merged, deepstack = transformer.visual(flatten.to(device, dtype=torch.float32), grid)
                return merged, {"grid": grid, "deepstack": deepstack}
            return original(embed, device)

        transformer.preprocess_embed = preprocess
        self.placed = True
        return self

    def __exit__(self, *exc) -> None:
        if self.placed:
            del self.transformer.preprocess_embed
            self.placed = False


def hidden_states(model, streams, taps, device):
    """Hidden states of equal-length streams at ``taps``.

    Returns:
        ``(rows, embeds_info)``: rows ``[B, T, len(taps) * width]`` float32 on ``device``.
    """
    guard = _VideoBlocks(model.transformer) if video_blocks(streams) else nullcontext()
    with guard, torch.inference_mode():
        embeds, _, num_tokens, info = model.process_tokens(streams, device)
        outputs = model.transformer(
            None, None, embeds=embeds, num_tokens=num_tokens, intermediate_output=list(taps),
            final_layer_norm_intermediate=False, dtype=torch.float32, embeds_info=info,
        )
    hidden = outputs[1].float()
    return hidden.permute(0, 2, 1, 3).flatten(2), info


def expanded(stream, info, length: int):
    """Token ids of a stream after pictures are expanded, ``-1`` on picture rows, and the picture mask."""
    ids, spans = [], iter(info)
    for entry in stream:
        if isinstance(entry, numbers.Integral):
            ids.append(int(entry))
        else:
            span = next(spans, None)
            if span is not None:
                ids.extend([-1] * int(span["size"]))
    ids = (ids + [-1] * length)[:length]
    vision = torch.zeros(length, dtype=torch.bool)
    for span in info:
        if span.get("type") == "image":
            vision[int(span["index"]):int(span["index"]) + int(span["size"])] = True
    return ids, vision


class Bridge:
    """A loaded bridge: its maps, the rows it holds exactly, and the tokenizer of its target.

    Attributes:
        header: The JSON header the file carries.
        tokenizer: The target's tokenizer, rebuilt.
        shared: Whether the two encoders share token ids.
    """

    def __init__(self, header: dict, tensors: dict, tokenizer) -> None:
        self.header = header
        self.tokenizer = tokenizer
        self.shared = header.get("alignment") == "shared"
        self.forced = header.get("alignment") == "forced"
        self.taps = [int(tap) for tap in header["taps"]]
        target = header["target"]
        self.target_name = str(target["name"])
        self.extras = tuple(target.get("extras", ()))
        self.pad = int(target.get("pad", 0))
        self.drop_head = int(target.get("drop_head", 0))
        self.maps = {}
        for group in (TEXT, VISION):
            if f"{group}.weight" in tensors:
                self.maps[group] = {
                    key: tensors[f"{group}.{key}"]
                    for key in ("weight", "mean_x", "inv_std_x", "mean_y", "scale")
                }
        self.special = {}
        if "special.ids" in tensors:
            for token, row in zip(tensors["special.ids"].tolist(), tensors["special.bias"]):
                self.special[int(token)] = row.float()
        self.prefixes = []
        index = 0
        while f"prefix.{index}.ids" in tensors:
            self.prefixes.append(
                ([int(t) for t in tensors[f"prefix.{index}.ids"].tolist()], tensors[f"prefix.{index}.rows"].float())
            )
            index += 1
        self.prefixes.sort(key=lambda item: -len(item[0]))
        self.sink = tensors["sink.row"].float() if "sink.row" in tensors else None
        self._placed: dict = {}
        self._target_vocab = None

    @property
    def target_vocab(self) -> Vocabulary:
        """The target tokenizer's vocabulary."""
        if self._target_vocab is None:
            self._target_vocab = Vocabulary(hf_tokenizer(self.tokenizer))
        return self._target_vocab

    def _map(self, group: str, device):
        """``(mean_x, inv_std_x, map, mean_y)`` of a group in float32 on ``device``, kept between calls on the offload device."""
        placed = self._placed.get(group)
        if placed is None:
            from .keys import _offload_device

            held = self.maps[group]
            resting = _offload_device()
            weight = held["weight"].to(device=resting, dtype=torch.float32)
            scale = float(held["scale"].reshape(-1)[0])
            placed = (
                held["mean_x"].to(device=resting, dtype=torch.float32),
                held["inv_std_x"].to(device=resting, dtype=torch.float32),
                (weight.T * scale).contiguous(),
                held["mean_y"].to(device=resting, dtype=torch.float32),
            )
            self._placed[group] = placed
        return tuple(t.to(device=device, non_blocking=True) for t in placed)

    def project(self, group: str, rows, strength: float = 1.0):
        """Source rows ``[n, D]`` mapped into the target's space, ``[n, C]`` float32, from its last taps.

        Args:
            group: ``text`` or ``vision``.
            rows: Source rows.
            strength: Scales each row's distance from the target's mean.
        """
        mean_x, inv_std, weight_t, mean_y = self._map(group, rows.device)
        rows = rows[:, -mean_x.shape[0]:]
        return torch.addmm(mean_y, (rows - mean_x) * inv_std, weight_t, alpha=float(strength))

    def encode(self, model, stream, device, source_text=None, strength: float = 1.0):
        """Target rows for one target token stream.

        Args:
            model: The source language model.
            stream: The target tokenizer's entries: ids, and picture entries for a shared bridge.
            device: Where the source runs.
            source_text: The source tokenizer, for a bridge whose encoders differ in tokens.
            strength: ``1`` = the maps as fitted; lower draws rows toward the target's mean.

        Returns:
            ``(rows, tags)``: rows ``[T, C]`` float32 and MiniMax H3 row tags ``[T]``.

        Raises:
            ValueError: Pictures reached a bridge whose encoders differ in tokens.
        """
        stream = list(stream)
        if self.shared:
            rows, info = hidden_states(model, [stream], self.taps, device)
            rows = rows[0]
            ids, vision = expanded(stream, info, rows.shape[0])
        else:
            if any(not isinstance(entry, numbers.Integral) for entry in stream):
                raise ValueError(
                    "This bridge joins encoders with different tokenizers, so it carries text only. "
                    "A bridge for pictures is calibrated from an encoder sharing the target's "
                    "tokenizer, such as Qwen3-VL-8B for MiniMax H3."
                )
            ids = [int(entry) for entry in stream]
            align = forced_alignment if self.forced else text_alignment
            source_ids, index = align(
                ids, self.target_vocab, source_text.vocab, source_text.start, source_text.fallback,
            )
            rows, info = hidden_states(model, [source_ids], self.taps, device)
            rows = rows[0][torch.tensor(index, device=rows.device, dtype=torch.long)]
            vision = torch.zeros(rows.shape[0], dtype=torch.bool)
        out = self.project(TEXT, rows, strength)
        if bool(vision.any()):
            vision = vision.to(out.device)
            out[vision] = self.project(VISION if VISION in self.maps else TEXT, rows[vision], strength)
        self._fixed(ids, out)
        if TAGS in self.extras and self.shared:
            from comfy.text_encoders.minimax import token_tags_from_embeds_info

            tags = token_tags_from_embeds_info(out.shape[0], info)
        else:
            tags = torch.ones(out.shape[0], dtype=torch.long)
        if self.drop_head:
            out, tags = out[self.drop_head:], tags[self.drop_head:]
        return out, tags

    def _fixed(self, ids, out) -> None:
        """Special-token offsets, then the rows held exactly: a known opening, or the first row."""
        if self.special:
            places = [(at, self.special[token]) for at, token in enumerate(ids) if token in self.special]
            if places:
                at = torch.tensor([place for place, _ in places], device=out.device)
                out[at] += torch.stack([row for _, row in places]).to(out)
        covered = 0
        for prefix, rows in self.prefixes:
            if len(prefix) <= len(ids) and ids[:len(prefix)] == prefix:
                out[:len(prefix)] = rows.to(out)
                covered = len(prefix)
                break
        if not covered and self.sink is not None and ids and ids[0] >= 0:
            out[0] = self.sink.to(out)


class BridgedEncoder:
    """The text model of a bridged CLIP: runs the source and answers in the target's space."""

    def __init__(self, source, bridge: Bridge, model, source_name: str, source_text=None, strength: float = 1.0) -> None:
        self.source = source
        self.bridge = bridge
        self.model = model
        self.source_name = source_name
        self.source_text = source_text
        self.strength = float(strength)
        self.execution_device = None

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        source = self.__dict__.get("source")
        if source is None:
            raise AttributeError(name)
        return getattr(source, name)

    def set_clip_options(self, options) -> None:
        """Keep the device a run happens on. Layer choices do not apply to a bridge."""
        self.execution_device = options.get("execution_device", self.execution_device)

    def reset_clip_options(self) -> None:
        """Forget the run's device."""
        self.execution_device = None

    def memory_estimation_function(self, tokens, device=None):
        """The source's own memory estimate for the run, or ``0`` where it gives none."""
        estimate = getattr(self.source, "memory_estimation_function", None)
        if estimate is None or not tokens:
            return 0
        try:
            return estimate({self.source_name: next(iter(tokens.values()))}, device=device)
        except Exception:
            return 0

    def encode_token_weights(self, token_weight_pairs):
        """The target tokenizer's token dict encoded as the target would, ``(cond, None[, extras])``."""
        import comfy.model_management as model_management

        chunks = token_weight_pairs.get(self.bridge.target_name)
        if chunks is None:
            chunks = next(iter(token_weight_pairs.values()), [])
        device = self.execution_device or self.model.transformer.get_input_embeddings().weight.device
        rows, tags = [], []
        for chunk in chunks:
            stream = [entry[0] for entry in chunk]
            out, tag = self.bridge.encode(self.model, stream, device, self.source_text, self.strength)
            weights = [float(entry[1]) for entry in chunk][self.bridge.drop_head:]
            plain = all(isinstance(entry, numbers.Integral) for entry in stream)
            if plain and len(weights) == out.shape[0] and any(weight != 1.0 for weight in weights):
                empty, _ = self.bridge.encode(self.model, [self.bridge.pad] * len(stream), device, self.source_text,
                                              self.strength)
                scale = torch.tensor(weights, device=out.device, dtype=out.dtype)[:, None]
                out = (out - empty) * scale + empty
            rows.append(out)
            tags.append(tag)
        if not rows:
            raise ValueError("The bridged CLIP was handed no tokens to encode.")
        where = model_management.intermediate_device()
        cond = torch.cat(rows).unsqueeze(0).to(where)
        extras = {}
        if TAGS in self.bridge.extras:
            extras[TAGS] = torch.cat(tags)
        if MASK in self.bridge.extras:
            extras[MASK] = torch.ones((1, cond.shape[1]), dtype=torch.long, device=where)
        return (cond, None, extras) if extras else (cond, None)


def bridged_clip(clip, bridge: Bridge, strength: float = 1.0):
    """A CLIP that tokenizes as the bridge's target and encodes through ``clip``.

    Args:
        clip: The source encoder, loaded alone.
        bridge: The bridge.
        strength: ``1`` = the maps as fitted; lower draws rows toward the target's mean.

    Raises:
        ValueError: ``clip`` is not the encoder the bridge was calibrated from.
    """
    name, model = single_encoder(clip, "source")
    found = signature(model)
    expected = bridge.header["source"]
    keys = ("class", "layers", "width", "vocab") if bridge.shared else ("class", "layers", "width")
    if any(expected.get(key) != found.get(key) for key in keys):
        raise ValueError(
            f"This bridge was calibrated from {describe(expected)}, and the CLIP wired in is "
            f"{describe(found)}. Load the encoder it was calibrated from, at any precision."
        )
    source_text = None
    if not bridge.shared:
        hf = hf_tokenizer(clip.tokenizer)
        if hf is None:
            raise ValueError("The source CLIP carries no tokenizer the bridge can read text through.")
        pad = model.special_tokens.get("pad", 0) if isinstance(model.special_tokens, dict) else 0
        source_text = SourceText(Vocabulary(hf), expected.get("start"), int(pad if pad is not None else 0))
    out = clip.clone()
    out.cond_stage_model = BridgedEncoder(clip.cond_stage_model, bridge, model, name, source_text, strength)
    out.tokenizer = bridge.tokenizer
    out.layer_idx = None
    out.tokenizer_options = {}
    return out
