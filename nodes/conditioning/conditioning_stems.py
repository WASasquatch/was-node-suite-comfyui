"""Save, load, encode and build prompts from conditioning stems."""

from __future__ import annotations

import os

from comfy_api.latest import io

from ...modules import log
from ...modules.archive import picks
from ...modules.compat.types import BEAT_KEYS, H3_ASSETS
from ...modules.interface import preview, run_result
from ...modules.io import picker
from ...modules.latent import conditioning_stems as stems
from ...modules.latent import h3_assets, h3_conditioning, h3_extend, h3_parts, h3_references
from ..latent import h3_asset

logger = log.get_logger("nodes.conditioning_stems")

CATEGORY = "WAS Suite/Conditioning/Stems"

ENCODE_NAME = "Encode Conditioning Stem"

#: Sizes a stem's reference pictures are encoded at, by longest edge.
REFERENCE_SIZES = [size for size in h3_references.IMAGE_SIZES if size != "match"]

#: The size they are encoded at unless another is picked.
REFERENCE_SIZE = "768"

#: The clip size a reference is measured against where its own size does not decide.
CANVAS = (1344, 768)

SIZE_HINT = (
    "Longest edge reference pictures are encoded at: `768` = default; `256` to `2048` = "
    "that edge; `max` = 2048 on the short edge. Smaller pictures add fewer tokens."
)

VAE_HINT = "The H3 video VAE, needed once a stem is given a reference picture or clip."

AUDIO_VAE_HINT = "The H3 audio VAE, needed once a stem is given a reference sound or a clip with sound."


def file_assets(files) -> list:
    """Reference files as assets, each in the role its content fits.

    Args:
        files: File labels, as ``cast/ann.png [input]``.

    Returns:
        One asset a file: a picture, a clip of five frames or more, or a sound.

    Raises:
        ValueError: A label names no file the pack may read, or the file cannot be decoded.
        PathNotAllowed: A file resolved outside every permitted read root.
    """
    assets = []
    for label in files:
        path = h3_asset.chosen_path(label)
        if path is None:
            raise ValueError(
                f"the reference `{label}` was not found. Pick it again in the builder window, "
                "or take it off the block.")
        frames, sound, rate = h3_asset.read_file(path, 0.0, 0.0)
        frames = h3_asset.at_model_rate(frames, rate)
        if frames is None:
            role = h3_assets.REFERENCE_AUDIO
        elif int(frames.shape[0]) >= h3_extend.CLIP_LEAD:
            role = h3_assets.REFERENCE_CLIP
        else:
            role, frames, sound = h3_assets.REFERENCE_PICTURE, frames[:1], None
        assets.append(h3_assets.Asset(role, 1, 0, frames, sound, os.path.basename(path)))
    return assets


def encode_section(clip, text: str, assets, vae, audio_vae, size: str, named: str):
    """One prompt section encoded with the references it names.

    Args:
        clip: The MiniMax H3 text encoder.
        text: The section, naming its references ``<Picture 1>``, ``<Video 1>``, ``<Audio 1>``.
        assets: Its reference assets, in order.
        vae: The H3 video VAE, or None.
        audio_vae: The H3 audio VAE, or None.
        size: An entry of :data:`REFERENCE_SIZES`.
        named: What the section is called in an error.

    Returns:
        ``(conditioning, picture, tags)``: the section, its first reference picture as
        ``[1, H, W, C]`` or None, and one line a reference as the prompt names it.

    Raises:
        ValueError: There are references and no VAE to encode them with, or more of one kind
            than a prompt carries.
    """
    used = [asset for asset in assets if asset.role in h3_assets.REFERENCING and not asset.moment]
    references = None
    if used:
        if vae is None:
            raise ValueError(
                f"{named} has references and no vae to encode them with. Wire the H3 video VAE "
                "into vae.")
        parts = h3_assets.reference_parts(
            vae, audio_vae, used, CANVAS[0], CANVAS[1], h3_assets.LONGEST_CLIP, size, {})
        if any(parts):
            references = h3_references.assemble(*parts, named=named)
    conditioning = h3_conditioning.encode(clip, text, [], references)
    picture = next((asset.frames[:1] for asset in used if asset.frames is not None), None)
    return conditioning, picture, list(references.tags) if references is not None else []


def prompt_stamps(prompt: str) -> str:
    """Text that changes when a stem a prompt names, or a file one of its saved blocks lists, changes."""
    stamps = []
    for piece in stems.split(prompt):
        for key in (piece.stem, piece.blend):
            if key:
                entry = stems.find(key)
                stamps.append(f"{key}:{entry.stamp if entry else ''}")
        for label in piece.files:
            try:
                path = h3_asset.chosen_path(label)
            except Exception:
                path = None
            stamps.append(f"{label}:{picks.fingerprint(path) if path else ''}")
    return "|".join(stamps)


def referencer(clip, vae, audio_vae, size: str) -> stems.Referencer:
    """How a builder reads the reference files its saved blocks list."""
    def stamp(files) -> str:
        marks = []
        for label in files:
            path = h3_asset.chosen_path(label)
            marks.append(f"{label}={picks.fingerprint(path) if path else 'missing'}")
        return f"{size}|" + "|".join(marks)

    def encode(text: str, files):
        conditioning, picture, _ = encode_section(
            clip, text.lstrip("\n"), file_assets(files), vae, audio_vae, size, "a saved block")
        return conditioning, picture

    return stems.Referencer(stamp, encode)


class SaveConditioningStem(io.ComfyNode):
    """Keep one encoded prompt section as a stem."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSaveConditioningStem",
            display_name="Save Conditioning Stem",
            search_aliases=[
                "WASSaveConditioningStem", "Save Conditioning Stem", "stem", "conditioning stem",
                "save conditioning", "prompt part", "prompt block", "minimax h3",
            ],
            category=CATEGORY,
            is_output_node=True,
            description=(
                "Save an encoded prompt section, such as a character with its reference pictures, a "
                "look or a soundscape, as a stem in the stem library. Conditioning Stem Builder "
                "puts stems together into new prompts without encoding them again. A stem can be "
                "shared without its prompt text."
            ),
            inputs=[
                io.Conditioning.Input(
                    "conditioning",
                    tooltip=(
                        "The section to keep, from a text encode node: one subject with its "
                        "references, or one block of text such as `overall_soundscape: ...`."
                    ),
                ),
                io.String.Input(
                    "name",
                    default="",
                    tooltip="What the stem is called, and its file name, such as `Jason Duvall` or `Rain and jazz`.",
                ),
                io.String.Input(
                    "folder",
                    default="",
                    tooltip=(
                        "Folder inside the stem library, such as `minimax-h3-video/subjects` or `moss-image/looks`. "
                        "Empty = the top of ComfyUI/models/conditioning_stems."
                    ),
                ),
                io.Combo.Input(
                    "kind",
                    options=stems.KINDS,
                    default=stems.KINDS[0],
                    tooltip=(
                        "What it holds, for sorting and colour in the builder: `subject`, "
                        "`scene`, `look`, `motion`, `sound`, `music` or `other`."
                    ),
                ),
                io.String.Input(
                    "description",
                    default="",
                    multiline=True,
                    tooltip="A line shown in the builder, such as `Photoreal 35mm night grade, teal and amber`.",
                ),
                io.Boolean.Input(
                    "overwrite",
                    default=False,
                    tooltip="`false` = a stem of the same name and folder stops the run; `true` = it is replaced.",
                ),
                io.String.Input(
                    "text",
                    optional=True,
                    force_input=True,
                    tooltip=(
                        "The prompt text the section was encoded from, such as "
                        "`overall_soundscape: Heavy rain`, to keep inside the file. Unwired = the "
                        "stem carries no text."
                    ),
                ),
                io.Image.Input(
                    "image",
                    optional=True,
                    tooltip="A picture shown beside the stem in the builder, such as the character's reference. Kept at 256 pixels.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(
                    display_name="conditioning",
                    tooltip="The conditioning as it came in, to keep building the prompt.",
                ),
                io.String.Output(
                    display_name="stem",
                    tooltip="The stem's tag, such as `<stem:minimax-h3-video/subjects/Jason Duvall>`, to type into Conditioning Stem Builder.",
                ),
            ],
        )

    @classmethod
    def execute(cls, conditioning, name, folder="", kind=stems.KINDS[0], description="",
                overwrite=False, text=None, image=None) -> io.NodeOutput:
        """Write the stem.

        Raises:
            ValueError: The name is unusable, the conditioning is empty, or the stem exists.
            PathNotAllowed: The folder leaves the stem library.
        """
        entry = stems.save(conditioning, name, folder, kind, description, text or "", image, overwrite)
        logger.info("Save Conditioning Stem wrote %s: %d tokens, %d reference(s)",
                    entry.key, entry.tokens, entry.references)
        return io.NodeOutput(conditioning, f"<stem:{entry.key}>")


def _chosen(key) -> stems.Entry:
    """The stem a menu value names.

    Raises:
        ValueError: The library is empty or lacks that stem.
    """
    wanted = str(key or "").strip()
    if not wanted or wanted == stems.NO_STEMS:
        raise ValueError(
            "the stem library is empty. Save a section with Save Conditioning Stem, or put stem "
            f"files in {stems.library_label()} and press R to refresh the menu.")
    entry = stems.find(wanted, fresh=True)
    if entry is None:
        raise ValueError(
            f"`{wanted}` is not in the stem library, {stems.library_label()}. Pick another stem, "
            "or press R to refresh the menu.")
    return entry


class LoadConditioningStem(io.ComfyNode):
    """Hand one stem on as a conditioning."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASLoadConditioningStem",
            display_name="Load Conditioning Stem",
            search_aliases=[
                "WASLoadConditioningStem", "Load Conditioning Stem", "stem", "conditioning stem",
                "load conditioning", "prompt part", "minimax h3",
            ],
            category=CATEGORY,
            description=(
                "Load one saved stem as a conditioning, with the reference pictures, clips and "
                "sounds it carries, for Conditioning Stem Join or a sampler. Use Conditioning Stem "
                "Builder to put several together with typed text."
            ),
            inputs=[
                picker.path_input(io.Combo.Input(
                    "stem",
                    options=stems.labels(),
                    tooltip=(
                        "Which stem to load, by its place in the stem library, such as "
                        "`minimax-h3-video/subjects/Jason Duvall`."
                    ),
                )),
            ],
            outputs=[
                io.Conditioning.Output(
                    display_name="conditioning",
                    tooltip="The stem's encoded section and its references.",
                ),
                io.String.Output(
                    display_name="text",
                    tooltip="The prompt text the stem carries, or empty when its author left it out.",
                ),
                io.String.Output(
                    display_name="report",
                    tooltip="The stem's name, kind, tokens and references, as `Rain and jazz, sound, 96 tokens`.",
                ),
            ],
        )

    @classmethod
    def validate_inputs(cls, stem=None) -> bool | str:
        """Accept any key, so a stem saved earlier in the same run is found."""
        return True

    @classmethod
    def fingerprint_inputs(cls, stem) -> str:
        entry = stems.find(str(stem or ""))
        return f"{stem}:{entry.stamp if entry else ''}"

    @classmethod
    def execute(cls, stem) -> io.NodeOutput:
        """Read the stem.

        Raises:
            ValueError: The library lacks the stem, or the file is not a usable stem.
        """
        entry = _chosen(stem)
        conditioning, text, _ = stems.load(entry)
        report = f"{entry.name}, {entry.kind}, {entry.tokens} tokens"
        if entry.references:
            report += f", {entry.references} reference{'' if entry.references == 1 else 's'}"
        return io.NodeOutput(conditioning, text, report)


class ConditioningStemBuilder(io.ComfyNode):
    """Build one prompt from stems and typed text."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASConditioningStemBuilder",
            display_name="Conditioning Stem Builder",
            search_aliases=[
                "WASConditioningStemBuilder", "Conditioning Stem Builder", "stem", "stems",
                "prompt builder", "prompt blocks", "conditioning stem", "minimax h3",
            ],
            category=CATEGORY,
            description=(
                "Build a prompt from saved stems and typed text, in the order written. "
                "`<stem:name>` adds a saved section without encoding it again, and "
                "`<save:name>text</save>` encodes its text once, with any reference pictures, "
                "clips and sounds given to it in the builder window, and keeps it as a new stem."
            ),
            inputs=[
                io.Clip.Input(
                    "clip",
                    tooltip="The text encoder the stems were made with, such as the MiniMax H3 one, to encode the typed text.",
                ),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    placeholder="<stem:minimax-h3-video/subjects/Jason Duvall>\n\ndetailed_description: ...\n\n<stem:minimax-h3-video/sound/Rain and jazz>",
                    tooltip=(
                        "The prompt in order: typed text, `<stem:minimax-h3-video/sound/Rain and jazz>` wherever a "
                        "saved stem goes, `<stem:looks/Film noir:2>` at weight 2 (0 to 32), "
                        "`<blend:looks/Film noir|looks/Anime:0.3>` for two mixed, and "
                        "`<save:looks/Night grade>text</save>` to keep text as a new stem."
                    ),
                ),
                io.Boolean.Input(
                    "keep_text",
                    default=False,
                    tooltip=(
                        "For `<save:...>` blocks: `false` = default, the stem holds no prompt "
                        "text; `true` = it keeps its text and a one-line description, for stems "
                        "meant to be read and learned from."
                    ),
                ),
                io.Conditioning.Input(
                    "conditioning",
                    optional=True,
                    tooltip=(
                        "A conditioning the prompt follows, such as the MiniMax H3 encode node's "
                        "output carrying this run's own references."
                    ),
                ),
                io.Vae.Input("vae", optional=True, tooltip=VAE_HINT),
                io.Vae.Input("audio_vae", optional=True, tooltip=AUDIO_VAE_HINT),
                io.Combo.Input(
                    "ref_image_size", options=REFERENCE_SIZES, default=REFERENCE_SIZE, optional=True,
                    advanced=True, tooltip=SIZE_HINT,
                ),
                io.Model.Input(
                    "model",
                    optional=True,
                    tooltip=(
                        "The MiniMax H3 model the prompt is sampled with. Needed when a stem has a weight, "
                        "such as `<stem:looks/Film noir:2>`: the model output carries the weights."
                    ),
                ),
                BEAT_KEYS.Input(
                    "keys",
                    optional=True,
                    tooltip=(
                        "Beat keys from Beat Keys or Beat Curve, for stems tagged `keys`, as "
                        "`<stem:motion/Speed:8:2:keys>`: their weight and boost rise and fall with the envelope."
                    ),
                ),
            ],
            outputs=[
                io.Conditioning.Output(
                    display_name="conditioning",
                    tooltip="The built prompt, for a guider or a sampler.",
                ),
                io.String.Output(
                    display_name="report",
                    tooltip="Each block in order with its tokens, as `stem minimax-h3-video/sound/Rain and jazz: 96 tokens`, and the total.",
                ),
                io.Model.Output(
                    display_name="model",
                    tooltip="The wired model, carrying the prompt's stem weights, for the guider or sampler.",
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, clip=None, prompt="", keep_text=False, conditioning=None, vae=None,
                           audio_vae=None, ref_image_size=REFERENCE_SIZE, model=None, keys=None) -> str:
        return f"{prompt}|{keep_text}|{ref_image_size}|{prompt_stamps(prompt)}"

    @classmethod
    def execute(cls, clip, prompt, keep_text=False, conditioning=None, vae=None, audio_vae=None,
                ref_image_size=REFERENCE_SIZE, model=None, keys=None) -> io.NodeOutput:
        """Encode the typed text and join everything in order.

        Raises:
            ValueError: The prompt is empty, names a stem the library lacks, mixes stems from
                another text encoder, a saved block has references and no VAE is wired, or a
                stem is weighted in a MiniMax H3 prompt and no model is wired, or a stem follows
                ``keys`` and none are wired.
        """
        from ...modules.sampling import h3_stem_weight

        def encode(text):
            return clip.encode_from_tokens_scheduled(clip.tokenize(text))

        size = ref_image_size if ref_image_size in REFERENCE_SIZES else REFERENCE_SIZE
        joined, rows = stems.build(prompt, encode, conditioning, bool(keep_text),
                                   referencer(clip, vae, audio_vae, size))
        if keys is not None:
            from ...modules.sampling import h3_dials

            joined = h3_stem_weight.with_keys(joined, h3_dials.drive_curve(keys=keys))
        else:
            joined = h3_stem_weight.with_keys(joined, None)
        weights = joined[0][1].get(h3_stem_weight.COND_KEY)
        if weights and model is None:
            raise ValueError(
                "this prompt places a stem at a weight other than 1, which MiniMax H3 applies in the model's "
                "attention. Wire the H3 model into model, and the model output into the guider or sampler"
            )
        lines = [f"{what} {name}: {count} tokens" for what, name, count in rows]
        lines.append(f"{h3_parts.tokens(joined)} tokens in all")
        return io.NodeOutput(joined, "\n".join(lines), h3_stem_weight.apply(model) if weights else model)


class ConditioningStemEncode(io.ComfyNode):
    """Encode one section with its references, and keep it as a stem."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASConditioningStemEncode",
            display_name=ENCODE_NAME,
            search_aliases=[
                "WASConditioningStemEncode", ENCODE_NAME, "stem", "conditioning stem",
                "subject stem", "character stem", "reference stem", "minimax h3", "ref2va",
            ],
            category=CATEGORY,
            is_output_node=True,
            description=(
                "Encode one prompt section, such as a character, with reference pictures, clips "
                "and sounds from MiniMax H3 Asset, and save it as a stem. The stem is then placed "
                "in any prompt with Conditioning Stem Builder, without its references being "
                "encoded again."
            ),
            inputs=[
                io.Clip.Input("clip", tooltip="The MiniMax H3 text encoder, from Load CLIP with type `minimax`."),
                io.String.Input(
                    "text",
                    default="",
                    multiline=True,
                    placeholder="subject_definitions: <Subject 1> is the woman in <Picture 1>, ...",
                    tooltip=(
                        "The section, such as `subject_definitions: <Subject 1> is the man in "
                        "<Picture 1>, ...`. References are named `<Picture 1>`, `<Video 1>`, "
                        "`<Audio 1>` in the order they are chained."
                    ),
                ),
                io.String.Input(
                    "name",
                    default="",
                    tooltip="What the stem is called, and its file name, such as `Jason Duvall`.",
                ),
                io.String.Input(
                    "folder",
                    default="subjects",
                    tooltip=(
                        "Folder inside the stem library, such as `minimax-h3-video/subjects`. Empty = the top "
                        "of ComfyUI/models/conditioning_stems."
                    ),
                ),
                io.Combo.Input(
                    "kind",
                    options=stems.KINDS,
                    default=stems.KINDS[0],
                    tooltip=(
                        "What it holds, for sorting and colour in the builder: `subject`, "
                        "`scene`, `look`, `motion`, `sound`, `music` or `other`."
                    ),
                ),
                io.String.Input(
                    "description",
                    default="",
                    multiline=True,
                    tooltip="A line shown in the builder, such as `Field archaeologist, tan hat, olive jacket`.",
                ),
                io.Boolean.Input(
                    "save",
                    default=True,
                    tooltip="`true` = default, the stem is written to the library; `false` = it is only encoded.",
                ),
                io.Boolean.Input(
                    "overwrite",
                    default=False,
                    tooltip="`false` = a stem of the same name and folder stops the run; `true` = it is replaced.",
                ),
                io.Boolean.Input(
                    "keep_text",
                    default=False,
                    tooltip="`false` = default, the stem holds no prompt text; `true` = it keeps the text inside the file.",
                ),
                io.Combo.Input(
                    "ref_image_size", options=REFERENCE_SIZES, default=REFERENCE_SIZE, advanced=True,
                    tooltip=SIZE_HINT,
                ),
                io.Vae.Input("vae", optional=True, tooltip=VAE_HINT),
                io.Vae.Input("audio_vae", optional=True, tooltip=AUDIO_VAE_HINT),
                H3_ASSETS.Input(
                    "assets", optional=True,
                    tooltip=(
                        "Reference pictures, clips and sounds from MiniMax H3 Asset, each set to a "
                        "reference role. Their segment is not read."
                    ),
                ),
            ],
            outputs=[
                io.Conditioning.Output(
                    display_name="conditioning",
                    tooltip="The encoded section with its references, for Conditioning Stem Join or a sampler.",
                ),
                io.String.Output(
                    display_name="stem",
                    tooltip="The stem's tag, such as `<stem:minimax-h3-video/subjects/Jason Duvall>`, or empty when save is off.",
                ),
                io.String.Output(
                    display_name="report",
                    tooltip="Tokens encoded and each reference as the text names it, one a line.",
                ),
            ],
        )

    @classmethod
    def execute(cls, clip, text, name="", folder="subjects", kind=stems.KINDS[0], description="",
                save=True, overwrite=False, keep_text=False, ref_image_size=REFERENCE_SIZE, vae=None,
                audio_vae=None, assets=None) -> io.NodeOutput:
        """Encode the section and write the stem.

        Raises:
            ValueError: The text is empty, a reference needs a VAE that is not wired, the name is
                unusable, or the stem exists and overwrite is off.
            PathNotAllowed: The folder leaves the stem library.
        """
        if not str(text or "").strip():
            raise ValueError(
                f"{ENCODE_NAME} has no text. Type the section, such as `subject_definitions: "
                "<Subject 1> is the woman in <Picture 1>, ...`.")
        if save and not str(name or "").strip():
            raise ValueError(f"{ENCODE_NAME} has no name to save under. Type one, or turn save off.")
        chain = h3_assets.collect(assets, f"assets on {ENCODE_NAME}") if assets is not None else []
        size = ref_image_size if ref_image_size in REFERENCE_SIZES else REFERENCE_SIZE
        conditioning, picture, tags = encode_section(
            clip, str(text).strip(), chain, vae, audio_vae, size, ENCODE_NAME)
        unused = [asset for asset in chain if asset.role not in h3_assets.REFERENCING or asset.moment]
        tag = ""
        if save:
            entry = stems.save(conditioning, name, folder, kind, description,
                               str(text).strip() if keep_text else "", picture, overwrite)
            tag = f"<stem:{entry.key}>"
        count = h3_parts.tokens(conditioning)
        summary = (f"saved {tag[6:-1]}: " if tag else "encoded, not saved: ") + f"{count} tokens"
        if tags:
            summary += f", {len(tags)} reference{'' if len(tags) == 1 else 's'}"
        lines = [summary, *tags]
        if unused:
            lines.append(
                f"{len(unused)} asset{'' if len(unused) == 1 else 's'} not used, not set to a reference role: "
                + ", ".join(asset.name for asset in unused[:6]))
        logger.info("%s: %s", ENCODE_NAME, summary)
        if picture is not None:
            preview.publish_output(picture, slot="reference")
        run_result.publish(
            summary=summary, counts={"tokens": count, "references": len(tags)},
            facts={"stem": tag or "not saved", "kind": kind, **{f"ref {index}": line for index, line in enumerate(tags, 1)}})
        return io.NodeOutput(conditioning, tag, "\n".join(lines))
