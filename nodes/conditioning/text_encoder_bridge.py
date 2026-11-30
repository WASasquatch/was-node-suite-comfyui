"""Text encoder bridges: run a small encoder where a model expects a large one, and calibrate one."""

from __future__ import annotations

import os
import re

from comfy_api.latest import io

from ...modules import log
from ...modules.archive import picks
from ...modules.interface import run_result
from ...modules.io import picker
from ...modules.model.encoder_bridge import files

logger = log.get_logger("nodes.text_encoder_bridge")

BRIDGE_NAME = "Text Encoder Bridge"
CALIBRATE_NAME = "Text Encoder Bridge Calibrate"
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
                "Run a small text encoder in place of a large one. The bridge maps the small "
                "encoder's output into the large encoder's space, so the CLIP it hands on works "
                "wherever the large one does, such as the MiniMax H3 encode nodes."
            ),
            inputs=[
                io.Clip.Input(
                    "clip",
                    tooltip=(
                        "The encoder the bridge was calibrated from, loaded alone with Load CLIP, as "
                        "qwen3vl_8b_fp8_scaled.safetensors for an H3 bridge from Qwen3-VL-8B. Any "
                        "precision of that model works."
                    ),
                ),
                picker.path_input(io.Combo.Input(
                    "bridge", options=files.names(),
                    tooltip=(
                        "Which bridge to apply, from models/text_encoder_bridges. The panel shows "
                        "the pair it joins and how closely it matched prompts it was not fitted on."
                    ),
                ), model=True),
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
    def fingerprint_inputs(cls, clip=None, bridge=""):
        """Read the bridge again once its file has changed on disk."""
        try:
            return picks.fingerprint(files.located(bridge)[1])
        except Exception:
            return float("nan")

    @classmethod
    def execute(cls, clip, bridge) -> io.NodeOutput:
        from ...modules.model.encoder_bridge import encoders

        loaded = files.load(bridge)
        out = encoders.bridged_clip(clip, loaded)
        _report(loaded.header, loaded.name)
        return io.NodeOutput(out)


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


NODES = [TextEncoderBridge, TextEncoderBridgeCalibrate]
