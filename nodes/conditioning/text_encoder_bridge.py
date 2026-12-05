"""Text encoder bridges: run a small encoder where a model expects a large one, and calibrate one."""

from __future__ import annotations

import os
import re
from pathlib import Path

from comfy_api.latest import io

from ...modules import log
from ...modules.archive import picks
from ...modules.interface import run_result
from ...modules.io import picker
from ...modules.model.encoder_bridge import files

logger = log.get_logger("nodes.text_encoder_bridge")

BRIDGE_NAME = "Text Encoder Bridge"
CALIBRATE_NAME = "Text Encoder Bridge Calibrate"
LOADER_NAME = "Load Packed Text Encoder"
PACK_NAME = "Save Packed Text Encoder"
ALIASES = ["Plato's Key", "Platos Key", "PlatoKeys", "encoder swap", "text encoder swap", "small text encoder"]

#: Prompts calibrated with a picture: an eighth of the prompts, within these bounds.
PICTURE_PROMPTS = (64, 256)


def _report(header: dict, name: str, notes=None) -> None:
    """Publish what a bridge joins and how closely it matched, for the node's panel."""
    metrics = header.get("metrics") or {}
    text = metrics.get("text") or {}
    fit = header.get("fit") or {}
    shared = header.get("alignment") == "shared"
    counts = {}
    if text:
        counts = {
            "match": round(float(text["cosine"]), 3),
            "centered": round(float(text["centered"]), 3),
            "R2": round(float(text["r2"]), 3),
            "norm": round(float(text["norm"]), 3),
        }
    pictures = "own map" if "vision" in fit else ("text map" if shared else "not carried")
    if "vision" in metrics:
        pictures += f", centered {float(metrics['vision']['centered']):.3f}"
    facts = {
        "source": str(header["source"].get("label", "")),
        "target": f"{header['target'].get('label', '')}, {header['target'].get('width', '')} wide",
        "layers": ", ".join(str(tap) for tap in header.get("taps", [])),
        "tokens": ("shared ids" if shared else "one target token at a time"
                   if header.get("alignment") == "forced" else "lined up by text"),
        "pictures": pictures,
        "calibrated": f"{header.get('prompts', 0)} prompts, {fit.get('text', {}).get('rows', 0):,} rows",
    }
    if text and "speech_centered" in text:
        facts["speech"] = (
            f"centered {float(text['speech_centered']):.3f} on {int(text.get('speech_rows', 0)):,} spoken rows, "
            f"counted {float(header.get('speech_weight', 1)):g} times"
        )
    if header.get("outliers"):
        facts["left out"] = f"{int(header['outliers']):,} oversized picture rows"
    if text and text.get("shuffled") == text.get("shuffled"):
        facts["control"] = f"centered {float(text['shuffled']):.3f} against another prompt"
    if header.get("prefixes") or header.get("sink"):
        held = []
        if header.get("prefixes"):
            held.append(f"{header['prefixes']} openings")
        if header.get("sink"):
            held.append("the first row")
        facts["exact"] = ", ".join(held)
    for key, note in (notes or {}).items():
        facts[key] = str(note)
    source = str(header["source"].get("class", "")).strip("_")
    summary = f"{os.path.splitext(name)[0]}: {header['target'].get('label', '')} from {source}"
    if text:
        summary += f", held-out rows match at {float(text['cosine']):.3f}"
    run_result.publish(status=run_result.WARNING if notes else run_result.OK, summary=summary, counts=counts, facts=facts)


def _key_report(key, missed: dict, sink: str) -> None:
    """Publish what a Plato's Key joins, what it carries and how closely its maker measured it."""
    meta = key.metadata
    counts = {}
    for label, names in (("match", ("val_cosine_mean", "val_cosine")), ("R2", ("val_h3_r2", "val_r2")),
                         ("pictures R2", ("val_vision_r2",))):
        value = next((meta[name] for name in names if meta.get(name)), None)
        if value is not None:
            try:
                counts[label] = round(float(value), 3)
            except ValueError:
                pass
    tokens = {"forced_qwen_seg": "one target token at a time", "char_overlap_qwen": "lined up by text"}
    adapters = []
    for label, (pairs, _) in (("text", key.text_lora), ("pictures", key.vision_lora)):
        if pairs:
            left = missed.get("text" if label == "text" else "vision", 0)
            adapters.append(f"{label} {len(pairs) - left} of {len(pairs)} modules")
    target = str(meta.get("target_model") or ("MiniMax H3" if key.d_target == 5120 else ""))
    facts = {
        "donor": key.donor,
        "target": f"{target.split(' (')[0]}, {key.d_target} wide".lstrip(", "),
        "layers": ", ".join(str(layer) for layer in key.layers),
        "tokens": tokens.get(key.alignment, "the donor's own"),
        "adapters": ", ".join(adapters) or "none",
        "pictures": "own map" if key.vision is not None else "not carried",
        "first row": sink,
    }
    warn = any(missed.values()) or sink.startswith("left")
    run_result.publish(
        status=run_result.WARNING if warn else run_result.OK,
        summary=f"{os.path.splitext(key.name)[0]}: {facts['target']} from {key.donor}",
        counts=counts, facts=facts,
    )




def _apply(clip, loaded, strength=1.0, text_lora_strength=1.0, vision_lora_strength=1.0, first_row_sink=True):
    """The CLIP a bridge or key hands on, its panel published."""
    from ...modules.model.encoder_bridge import encoders, keys

    if isinstance(loaded, keys.Key):
        sink, note = None, "left as mapped"
        if first_row_sink:
            sink = loaded.sink if loaded.sink is not None else files.sink_row(loaded.d_target)
            note = ("replaced by the target's own" if sink is not None else
                    "left as mapped: no H3 bridge with a first row is installed")
        out, missed = keys.keyed_clip(clip, loaded, strength, text_lora_strength, vision_lora_strength, sink)
        _key_report(loaded, missed, note)
        return out
    out = encoders.bridged_clip(clip, loaded, strength)
    _report(loaded.header, loaded.name)
    return out


class TextEncoderBridge(io.ComfyNode):
    """Run a small text encoder in place of the large one a bridge was calibrated for."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASTextEncoderBridge",
            display_name=BRIDGE_NAME,
            search_aliases=["WASTextEncoderBridge", BRIDGE_NAME, *ALIASES],
            category="WAS Suite/Conditioning",
            description=(
                "Run a small text encoder in place of a large one. A bridge or a Plato's Key maps the "
                "small encoder's output into the large encoder's space, so the CLIP it hands on works "
                "wherever the large one does, such as the MiniMax H3 encode nodes."
            ),
            inputs=[
                io.Clip.Input(
                    "clip",
                    tooltip=(
                        "The encoder the bridge or key was made from, loaded alone with Load CLIP, as "
                        "qwen3vl_8b_fp8_scaled.safetensors for an H3 bridge from Qwen3-VL-8B. Any "
                        "precision of that model works."
                    ),
                ),
                picker.path_input(io.Combo.Input(
                    "bridge", options=files.names(),
                    tooltip=(
                        "Which bridge or Plato's Key to apply, from models/text_encoder_bridges or "
                        "models/clip_projections. The panel shows the pair it joins and how closely it matched."
                    ),
                ), model=True),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=2.0, step=0.05, advanced=True,
                    tooltip="`1` = default, the map as calibrated; lower draws every row toward the target's average, higher away.",
                ),
                io.Float.Input(
                    "text_lora_strength", default=1.0, min=0.0, max=2.0, step=0.05, advanced=True,
                    tooltip="Strength of a Plato's Key's adapter on the encoder's language layers: `1` = default; `0` = off. Bridges carry none.",
                ),
                io.Float.Input(
                    "vision_lora_strength", default=1.0, min=0.0, max=2.0, step=0.05, advanced=True,
                    tooltip="Strength of a Plato's Key's adapter on the encoder's picture tower: `1` = default; `0` = off. Used when a prompt carries pictures.",
                ),
                io.Boolean.Input(
                    "first_row_sink", default=True, advanced=True,
                    tooltip=(
                        "For a Plato's Key into MiniMax H3: `true` = default, a quiet first row is replaced by H3's own, "
                        "read from an installed H3 bridge or the packed file; `false` = left as mapped."
                    ),
                ),
            ],
            outputs=[
                io.Clip.Output(
                    tooltip=(
                        "Tokenizes and encodes as the bridge's target encoder. Wire it wherever "
                        "that encoder's CLIP goes."
                    ),
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, clip=None, bridge="", **_):
        """Read the bridge again once its file has changed on disk."""
        try:
            return picks.fingerprint(files.located(bridge)[1])
        except Exception:
            return float("nan")

    @classmethod
    def execute(cls, clip, bridge, strength=1.0, text_lora_strength=1.0, vision_lora_strength=1.0,
                first_row_sink=True) -> io.NodeOutput:
        """Apply the bridge or key to the CLIP.

        Raises:
            ValueError: The file is neither a bridge nor a key, or the CLIP is not its encoder.
        """
        loaded = files.load(bridge)
        return io.NodeOutput(_apply(clip, loaded, strength, text_lora_strength, vision_lora_strength, first_row_sink))


def _encoders() -> list[str]:
    """The text encoder menu, as Load CLIP lists it."""
    try:
        import folder_paths

        return folder_paths.get_filename_list("text_encoders")
    except Exception:
        return []


def _encoder_path(value) -> str:
    """The full path of a text encoder picked from the menu or wired in.

    Raises:
        FileNotFoundError: No text encoder folder holds it.
    """
    import folder_paths

    name = picker.model_name(value, ("text_encoders",))
    found = folder_paths.get_full_path("text_encoders", name) if name else None
    if not found:
        raise FileNotFoundError(
            f"No text encoder named `{name}` is in models/text_encoders. Pick one from the menu."
        )
    return found


def _packed() -> list[str]:
    """The packed text encoders the text_encoders folders hold."""
    try:
        from ...modules.model.encoder_bridge import packed

        return packed.packed_files()
    except Exception:
        return []


class LoadPackedTextEncoder(io.ComfyNode):
    """Load a packed text encoder: one file holding a small encoder and the bridge or key it runs through."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASLoadPackedTextEncoder",
            display_name=LOADER_NAME,
            search_aliases=["WASLoadPackedTextEncoder", LOADER_NAME, *ALIASES, "packed clip", "load packed clip"],
            category="WAS Suite/Loaders",
            description=(
                "Load a packed text encoder: one file holding a small encoder and the bridge or Plato's Key "
                "that makes it answer as a large one, such as MiniMax H3's. ComfyUI manages its memory as for "
                "Load CLIP, so it runs on smaller cards."
            ),
            inputs=[
                picker.path_input(io.Combo.Input(
                    "text_encoder", options=_packed(),
                    tooltip=(
                        "A packed text encoder from models/text_encoders: one downloaded packed, or made with "
                        "Save Packed Text Encoder. Only packed files are listed."
                    ),
                ), model=True),
                io.Combo.Input(
                    "device", options=["default", "cpu"], default="default",
                    tooltip="`default` = ComfyUI moves layers to the GPU as they run; `cpu` = held and run in system memory.",
                ),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=2.0, step=0.05, advanced=True,
                    tooltip="`1` = default, the map as calibrated; lower draws every row toward the target's average, higher away.",
                ),
                io.Float.Input(
                    "text_lora_strength", default=1.0, min=0.0, max=2.0, step=0.05, advanced=True,
                    tooltip="Strength of a Plato's Key's adapter on the encoder's language layers: `1` = default; `0` = off. Bridges carry none.",
                ),
                io.Float.Input(
                    "vision_lora_strength", default=1.0, min=0.0, max=2.0, step=0.05, advanced=True,
                    tooltip="Strength of a Plato's Key's adapter on the encoder's picture tower: `1` = default; `0` = off. Used when a prompt carries pictures.",
                ),
                io.Boolean.Input(
                    "first_row_sink", default=True, advanced=True,
                    tooltip=(
                        "For a Plato's Key into MiniMax H3: `true` = default, a quiet first row is replaced by H3's own, "
                        "read from an installed H3 bridge or the packed file; `false` = left as mapped."
                    ),
                ),
            ],
            outputs=[
                io.Clip.Output(
                    tooltip="Tokenizes and encodes as the target encoder. Wire it wherever that encoder's CLIP goes.",
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, text_encoder="", **_):
        """Load again once the file has changed on disk."""
        try:
            return picks.fingerprint(_encoder_path(text_encoder))
        except Exception:
            return float("nan")

    @classmethod
    def execute(cls, text_encoder, device="default", strength=1.0, text_lora_strength=1.0,
                vision_lora_strength=1.0, first_row_sink=True) -> io.NodeOutput:
        """Load the packed encoder and apply the bridge or key it carries.

        Raises:
            FileNotFoundError: The file is not on disk.
            ValueError: The file carries no bridge or key.
        """
        from ...modules.model.encoder_bridge import packed

        path = _encoder_path(text_encoder)
        if not packed.is_packed(path):
            raise ValueError(
                f"`{os.path.basename(path)}` is a plain text encoder with nothing packed in it. Load it with "
                "Load CLIP, or pack it with its bridge or key using Save Packed Text Encoder."
            )
        loaded = packed.read(path)
        clip = packed.load_encoder(path, device)
        return io.NodeOutput(_apply(clip, loaded, strength, text_lora_strength, vision_lora_strength, first_row_sink))


class SavePackedTextEncoder(io.ComfyNode):
    """Pack a text encoder and a bridge or Plato's Key into one file."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSavePackedTextEncoder",
            display_name=PACK_NAME,
            search_aliases=["WASSavePackedTextEncoder", PACK_NAME, *ALIASES, "pack text encoder", "save bridged text encoder"],
            category="WAS Suite/Conditioning",
            description=(
                "Save a text encoder and a bridge or Plato's Key as one file in models/text_encoders. "
                "Load Packed Text Encoder opens it with the map applied; everywhere else, such as Load CLIP or "
                "text generation, it is the plain encoder."
            ),
            is_output_node=True,
            inputs=[
                picker.path_input(io.Combo.Input(
                    "text_encoder", options=_encoders(),
                    tooltip="The encoder file the bridge or key was made from, from models/text_encoders. Copied byte for byte.",
                ), model=True),
                picker.path_input(io.Combo.Input(
                    "bridge", options=files.names(),
                    tooltip="The bridge or Plato's Key to pack, from models/text_encoder_bridges or models/clip_projections.",
                ), model=True),
                io.String.Input(
                    "name", default="",
                    tooltip=(
                        "File name in models/text_encoders, as qwen3.5_9b_h3. Empty = the encoder's and the "
                        "bridge's names joined. A file this node saved before is replaced."
                    ),
                ),
            ],
            outputs=[
                io.String.Output(
                    display_name="text_encoder",
                    tooltip="The packed file's name in models/text_encoders, for Load Packed Text Encoder.",
                ),
            ],
        )

    @classmethod
    def execute(cls, text_encoder, bridge, name="") -> io.NodeOutput:
        """Write the packed file.

        Raises:
            ValueError: The name leaves the folder, the file there was not packed here, or the pair do not fit.
            OSError: The disk has too little room.
        """
        import comfy.utils
        import folder_paths

        from ...modules.model.encoder_bridge import keys, packed
        from ...modules.util import sandbox

        source = _encoder_path(text_encoder)
        menu, bridge_path = files.located(bridge)
        loaded = files.load(bridge)
        stem = str(name or "").strip().replace("\\", "/").lstrip("/")
        if not stem:
            stem = f"{os.path.splitext(os.path.basename(source))[0]}_{os.path.splitext(os.path.basename(menu))[0]}"
        stem = re.sub(r"[^A-Za-z0-9_.\-/]+", "_", stem)
        if not stem.lower().endswith(files.SUFFIX):
            stem += files.SUFFIX
        reason = sandbox.leaves_folder(stem)
        if reason is not None:
            raise sandbox.PathNotAllowed(f"`{sandbox._shown(stem)}` is a file name that {reason}. Type a plain name")
        folder = folder_paths.get_folder_paths("text_encoders")[0]
        out = os.path.realpath(os.path.join(folder, *stem.split("/")))
        if not sandbox.contains(Path(os.path.realpath(folder)), Path(out)):
            raise sandbox.PathNotAllowed(f"`{sandbox._shown(stem)}` leaves models/text_encoders through a link")
        if os.path.realpath(out) == os.path.realpath(source):
            raise ValueError("The packed file would replace the encoder it is made from. Type another name.")
        if os.path.exists(out) and not packed.is_packed(out):
            raise ValueError(f"`{stem}` is already in models/text_encoders and was not packed here. Type another name.")
        extra = {}
        if isinstance(loaded, keys.Key) and loaded.sink is None:
            row = files.sink_row(loaded.d_target)
            if row is not None:
                extra["token0_sink"] = row
        bar = comfy.utils.ProgressBar(1000)
        written = packed.write(source, bridge_path, out, extra,
                               lambda done, total: bar.update_absolute(int(1000 * done / max(total, 1)), 1000))
        logger.info("packed %s with %s into %s", os.path.basename(source), menu, stem)
        run_result.publish(
            summary=f"{stem}: {os.path.basename(source)} with {os.path.basename(menu)}",
            facts={
                "size": f"{written / 2**30:.2f} GB",
                "carries": "a Plato's Key" if isinstance(loaded, keys.Key) else "a bridge",
                "first row": "packed" if extra or getattr(loaded, "sink", None) is not None else "not carried",
            },
        )
        return io.NodeOutput(stem)


def _default_name(source_clip, target_clip) -> str:
    """A file name from the two encoders, as ``minimaxh3_from_qwen3vl_36l``."""
    from ...modules.model.encoder_bridge import encoders, tokens

    _, model = encoders.single_encoder(source_clip, "source")
    found = encoders.signature(model)
    spec = tokens.tokenizer_spec(target_clip.tokenizer)
    target = spec.rsplit(".", 1)[-1].removesuffix("Tokenizer") if spec else "target"
    text = f"{target}_from_{found['class'].strip('_')}_{found['layers']}l".lower()
    return re.sub(r"_+", "_", re.sub(r"[^a-z0-9_]+", "_", text))


class TextEncoderBridgeCalibrate(io.ComfyNode):
    """Fit a text encoder bridge from two encoders and save it."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASTextEncoderBridgeCalibrate",
            display_name=CALIBRATE_NAME,
            search_aliases=["WASTextEncoderBridgeCalibrate", CALIBRATE_NAME, *ALIASES, "calibrate bridge"],
            category="WAS Suite/Conditioning",
            description=(
                "Fit a bridge from one text encoder into another by running both over a set of "
                "prompts, and save it to models/text_encoder_bridges. Both encoders are needed only "
                "here; afterwards Text Encoder Bridge runs the small one alone."
            ),
            is_output_node=True,
            is_input_list=True,
            inputs=[
                io.Clip.Input(
                    "source_clip",
                    tooltip=(
                        "The small encoder the bridge will run, loaded alone with Load CLIP. One "
                        "sharing the target's tokenizer, such as Qwen3-VL-8B for MiniMax H3, also "
                        "carries pictures."
                    ),
                ),
                io.Clip.Input(
                    "target_clip",
                    tooltip=(
                        "The encoder the bridge answers as, loaded alone with Load CLIP, as "
                        "qwen3vl_32b_minimax_h3_int8_convrot.safetensors for MiniMax H3."
                    ),
                ),
                io.String.Input(
                    "name", default="",
                    tooltip=(
                        "File name in models/text_encoder_bridges, as h3_from_qwen3vl_8b. Empty = "
                        "named after the two encoders. A name this node saved before is replaced."
                    ),
                ),
                io.Combo.Input(
                    "save_to", options=files.place_labels(),
                    tooltip=(
                        "Folder the bridge is saved in: a `models: ...` entry is one of ComfyUI's "
                        "bridge model folders, listed by Text Encoder Bridge; `output` saves under "
                        "text_encoder_bridges there, loaded by a wired path."
                    ),
                ),
                io.Int.Input(
                    "prompts", default=2000, min=64, max=8000, step=64,
                    tooltip=(
                        "Prompts both encoders read: own_prompts first, then 600 shipped ones, then "
                        "more mixed from their sentences. 2000 = a few minutes on a 24 GB GPU; more "
                        "fits finer."
                    ),
                ),
                io.Int.Input(
                    "layers", default=4, min=1, max=6, advanced=True,
                    tooltip=(
                        "Source layers read and joined, spread over its upper half: 1 = the final "
                        "layer alone, smallest file; 4 = closest match. Each adds the source's width "
                        "to the map."
                    ),
                ),
                io.Boolean.Input(
                    "lexical_layer", default=True, advanced=True,
                    tooltip=(
                        "`true` = default, one of the layers read is the source's token "
                        "embeddings, which carry each word's identity; `false` = upper layers only."
                    ),
                ),
                io.Float.Input(
                    "speech_weight", default=5.0, min=1.0, max=20.0, step=0.5, advanced=True,
                    tooltip=(
                        "How many times a token inside `<d>...</d>` or double quotes counts in the "
                        "fit: `1` = as any token; `5` = default, spoken lines and visible text "
                        "match closer."
                    ),
                ),
                io.Boolean.Input(
                    "token_by_token", default=True, advanced=True,
                    tooltip=(
                        "For encoders with different tokenizers: `true` = default, the source "
                        "reads each of the target's tokens on its own, so rows line up exactly; "
                        "`false` = lined up by the text they cover."
                    ),
                ),
                io.Image.Input(
                    "pictures", optional=True,
                    tooltip=(
                        "Pictures of the kind used as references, 8 or more, for a separate picture "
                        "map: a batch, or image_list from Load Image Batch on all_images, sizes kept. "
                        "Without them pictures use the text map."
                    ),
                ),
                io.String.Input(
                    "own_prompts", optional=True, multiline=True, force_input=True,
                    tooltip=(
                        "Prompts written for the target, one per line, or blocks between lines "
                        "holding ===, as `a fox at dawn` then `===` then the next. Read first, so "
                        "the bridge fits the way they are written."
                    ),
                ),
            ],
            outputs=[
                io.Clip.Output(
                    tooltip=(
                        "The source bridged into the target, ready to compare beside the target's "
                        "own CLIP. Text Encoder Bridge loads the saved file later."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(cls, source_clip, target_clip, name=None, save_to=None, prompts=None, layers=None, lexical_layer=None,
                speech_weight=None, token_by_token=None, pictures=None, own_prompts=None) -> io.NodeOutput:
        import comfy.utils

        from ...modules.model.encoder_bridge import calibrate, encoders

        source_clip, target_clip = source_clip[0], target_clip[0]
        name = name[0] if name else ""
        prompts = int(prompts[0]) if prompts else 2000
        layers = int(layers[0]) if layers else 4
        lexical = bool(lexical_layer[0]) if lexical_layer else True
        weight = float(speech_weight[0]) if speech_weight else 5.0
        forced = bool(token_by_token[0]) if token_by_token else True
        if pictures:
            pictures = [frame for batch in pictures for frame in batch]
        own_prompts = "\n===\n".join(str(text) for text in own_prompts or [] if str(text).strip())
        stem = str(name or "").strip() or _default_name(source_clip, target_clip)
        path, menu = files.target(stem, save_to[0] if save_to else "")
        if files.foreign(path):
            raise ValueError(
                f"`{os.path.basename(menu)}` is already in that folder and was not saved by "
                f"{CALIBRATE_NAME}. Type another name."
            )
        texts = calibrate.assemble(int(prompts), calibrate.own_prompts(own_prompts))
        picture_count = 0
        if pictures:
            low, high = PICTURE_PROMPTS
            picture_count = min(high, max(low, int(prompts) // 8))
        bar = comfy.utils.ProgressBar(1000)

        def progress(done, total):
            bar.update_absolute(int(1000 * done / max(total, 1)), 1000)

        header, tensors, notes = calibrate.calibrate(
            source_clip, target_clip, texts, pictures or None, layers, picture_count, progress,
            lexical, weight, forced,
        )
        files.save(path, header, tensors)
        logger.info("saved a text encoder bridge as %s from %d prompts", menu, header["prompts"])
        loaded = files.load(menu)
        _report(loaded.header, loaded.name, notes)
        return io.NodeOutput(encoders.bridged_clip(source_clip, loaded))


NODES = [TextEncoderBridge, TextEncoderBridgeCalibrate, LoadPackedTextEncoder, SavePackedTextEncoder]
