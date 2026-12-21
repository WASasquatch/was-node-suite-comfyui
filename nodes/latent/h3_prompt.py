"""One MiniMax H3 prompt encoded with its references and conditioning stems."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log
from ...modules.compat.types import BEAT_KEYS, H3_ASSETS
from ...modules.latent import h3_assets, h3_conditioning, h3_parts, h3_references
from ..conditioning import conditioning_stems as stem_nodes

logger = log.get_logger("nodes.h3_prompt")

NODE_NAME = "MiniMax H3 Prompt"


class MiniMaxH3Prompt(io.ComfyNode):
    """Encode a single H3 prompt, its reference assets and the stems it names."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMiniMaxH3Prompt",
            display_name=NODE_NAME,
            search_aliases=[
                "WASMiniMaxH3Prompt", NODE_NAME,
                "minimax h3",
                "h3 text encode",
                "h3 conditioning",
                "reference to video",
                "ref2va",
                "conditioning stem",
                "stem",
            ],
            category="WAS Suite/Latent/Video",
            description=(
                "Encode one MiniMax H3 prompt for a single clip, with reference pictures, clips "
                "and sounds from MiniMax H3 Asset. A `<stem:name>` in the prompt adds a saved "
                "conditioning stem, and `<save:name>text</save>` keeps its text as one. Hands on "
                "the conditioning and an empty latent of the clip's size."
            ),
            inputs=[
                io.Clip.Input("clip", tooltip="The MiniMax H3 text encoder, from Load CLIP with type `minimax`."),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    placeholder="<stem:looks/Film noir>\n\nintegrated_multimodal_description: [Shot 1] ...",
                    tooltip=(
                        "The prompt in H3's sections. `<stem:looks/Film noir>` places a saved "
                        "stem, `<stem:looks/Film noir:2>` at weight 2 (0 to 8; 2 = counted twice, 0 = ignored), "
                        "and `<save:sound/Rain>text</save>` keeps its text as a new one. "
                        "References are named `<Picture 1>`, `<Video 1>`, `<Audio 1>`."
                    ),
                ),
                io.Int.Input(
                    "width", default=1344, min=256, max=2048, step=h3_conditioning.CANVAS_MULTIPLE,
                    tooltip="Clip width in pixels, a multiple of 32: `1344` = default, wide; `768` = tall.",
                ),
                io.Int.Input(
                    "height", default=768, min=256, max=2048, step=h3_conditioning.CANVAS_MULTIPLE,
                    tooltip="Clip height in pixels, a multiple of 32: `768` = default, wide; `1344` = tall.",
                ),
                io.Int.Input(
                    "frames", default=124, min=5, max=h3_assets.LONGEST_CLIP, step=1,
                    tooltip="Frames at 24 fps, snapped onto the model's grid: `124` = default, about 5 seconds.",
                ),
                io.Combo.Input(
                    "ref_image_size",
                    options=list(h3_references.IMAGE_SIZES),
                    default=h3_references.IMAGE_SIZES[0],
                    advanced=True,
                    tooltip=(
                        "Size reference pictures are encoded at: `match` = default, the clip's "
                        "area; `512` to `2048` = that short edge; `max` = 2048."
                    ),
                ),
                io.Vae.Input(
                    "vae", optional=True,
                    tooltip="The H3 video VAE, needed once a reference picture or clip is on the asset chain.",
                ),
                io.Vae.Input(
                    "audio_vae", optional=True,
                    tooltip="The H3 audio VAE, needed once a reference sound or a clip with sound is on the chain.",
                ),
                H3_ASSETS.Input(
                    "assets", optional=True,
                    tooltip=(
                        "Reference pictures, clips and sounds from MiniMax H3 Asset, set to segment "
                        "1 or 0. First frames, last frames and keyframes are placed by MiniMax H3 "
                        "Conditioning, not here."
                    ),
                ),
                io.Model.Input(
                    "model", optional=True,
                    tooltip=(
                        "The MiniMax H3 model the prompt is sampled with. Needed when a stem has a weight, "
                        "such as `<stem:looks/Film noir:2>`: the model output carries the weights."
                    ),
                ),
                BEAT_KEYS.Input(
                    "keys", optional=True,
                    tooltip=(
                        "Beat keys from Beat Keys or Beat Curve, for stems tagged `keys`, as "
                        "`<stem:motion/Speed:8:2:keys>`: their weight and boost rise and fall with the envelope."
                    ),
                ),
            ],
            outputs=[
                io.Conditioning.Output(
                    display_name="positive",
                    tooltip="The encoded prompt with its references and stems, for a guider or a sampler.",
                ),
                io.Latent.Output(
                    display_name="latent",
                    tooltip="An empty H3 video and sound latent of the clip's size, for the sampler.",
                ),
                io.Int.Output(
                    display_name="frames",
                    tooltip="Frames the clip will hold after snapping, as `124`.",
                ),
                io.String.Output(
                    display_name="report",
                    tooltip="Tokens encoded, references carried and any asset left unused, one a line.",
                ),
                io.Model.Output(
                    display_name="model",
                    tooltip="The wired model, carrying the prompt's stem weights, for the guider or sampler.",
                ),
            ],
        )

    @classmethod
    def execute(cls, clip, prompt, width=1344, height=768, frames=124,
                ref_image_size=h3_references.IMAGE_SIZES[0], vae=None, audio_vae=None,
                assets=None, model=None, keys=None) -> io.NodeOutput:
        """Encode the prompt.

        Raises:
            ValueError: The prompt is empty, names a stem the library lacks, an asset needs a VAE
                that is not wired, the size is off the model's grid, or a stem is weighted and no
                model is wired.
        """
        if not str(prompt or "").strip():
            raise ValueError(f"{NODE_NAME} has an empty prompt. Type one, or name a stem as `<stem:folder/name>`.")
        latent, count = h3_conditioning.empty_latent(int(width), int(height), int(frames))
        chain = h3_assets.collect(assets, f"assets on {NODE_NAME}") if assets is not None else []
        own = h3_assets.for_segment(chain, 0)
        used = [asset for asset in own if asset.role in h3_assets.REFERENCING and not asset.moment]
        unused = [asset for asset in chain if all(asset is not each for each in used)]
        references = None
        if used:
            if vae is None:
                raise ValueError(
                    f"{NODE_NAME} has reference assets and no vae to encode them with. Wire the H3 "
                    "video VAE into vae.")
            parts = h3_assets.reference_parts(
                vae, audio_vae, used, int(width), int(height), count, ref_image_size, {})
            if any(parts):
                references = h3_references.assemble(*parts, named="the prompt")
        positive = h3_conditioning.encode(
            clip, str(prompt), [], references,
            referencer=stem_nodes.referencer(clip, vae, audio_vae, stem_nodes.REFERENCE_SIZE))
        from ...modules.sampling import h3_dials, h3_stem_weight

        positive = h3_stem_weight.with_keys(positive, h3_dials.drive_curve(keys=keys) if keys is not None else None)
        weighted = bool(positive and positive[0][1].get(h3_stem_weight.COND_KEY))
        if weighted and model is None:
            raise ValueError(
                f"the prompt on {NODE_NAME} places a stem at a weight or boost other than 1, which MiniMax H3 "
                "applies in the model's attention. Wire the H3 model into model, and the model output into the "
                "guider or sampler")
        lines = [f"{h3_parts.tokens(positive)} tokens, {count} frames at {int(width)}x{int(height)}"]
        carried = (positive[0][1].get("minimax_refs") or []) if positive else []
        if carried:
            lines.append(f"{len(carried)} reference{'' if len(carried) == 1 else 's'} carried")
        if unused:
            lines.append(
                f"{len(unused)} asset{'' if len(unused) == 1 else 's'} not used here: "
                + ", ".join(f"{asset.name} ({asset.role}, segment {asset.segment})" for asset in unused[:6]))
        logger.info("%s: %s", NODE_NAME, lines[0])
        return io.NodeOutput(positive, latent, count, "\n".join(lines),
                             h3_stem_weight.apply(model) if weighted else model)
