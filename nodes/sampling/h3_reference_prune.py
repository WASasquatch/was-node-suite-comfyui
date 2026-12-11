"""Drop the repeated reference tokens of a MiniMax H3 prompt."""

from __future__ import annotations

import torch
from comfy_api.latest import io, ui

from ...modules import log
from ...modules.sampling import h3_reference_prune as prune

logger = log.get_logger("nodes.h3_reference_prune")

NODE_NAME = "H3 Reference Token Prune"


class H3ReferenceTokenPrune(io.ComfyNode):
    """Sample MiniMax H3 without the reference tokens that repeat."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3ReferenceTokenPrune",
            display_name=NODE_NAME,
            search_aliases=[
                "WASH3ReferenceTokenPrune", NODE_NAME,
                "token prune",
                "token merging",
                "reference tokens",
                "static background",
                "minimax h3",
                "ref2va",
                "speed",
                "low vram",
            ],
            category="WAS Suite/Sampling",
            description=(
                "Make MiniMax H3 skip the parts of its reference videos and pictures that repeat, "
                "such as a still background or letterbox bars, and optionally reuse the rest "
                "between steps. Steps run faster the more of a reference holds still. The map "
                "shows each reference's first frame and the frames 25% and 75% in, dropped "
                "patches darkened."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The MiniMax H3 model, after any LoRA or patch."),
                io.Conditioning.Input(
                    "conditioning",
                    optional=True,
                    tooltip=(
                        "The positive prompt carrying the references, to draw the map and count "
                        "the tokens before sampling. Unwired = no map; pruning is the same."
                    ),
                ),
                io.Float.Input(
                    "motion_threshold",
                    default=0.3,
                    min=0.0,
                    max=2.0,
                    step=0.01,
                    tooltip=(
                        "How alike a patch and the last kept one at its place must be to count "
                        "as unchanged: `0` = keep every frame; `0.3` = default, a still "
                        "background in filmed footage; `0.5` = slow drift dropped too."
                    ),
                ),
                io.Float.Input(
                    "flat_threshold",
                    default=0.1,
                    min=0.0,
                    max=2.0,
                    step=0.01,
                    tooltip=(
                        "How alike a patch's pixels and all its neighbours' must be to count as "
                        "flat: `0` = keep flat areas whole; `0.1` = default, plain backdrops even "
                        "with grain; `0.3` = soft gradients and blur too. Needs taeh3.safetensors "
                        "in models/vae_approx."
                    ),
                ),
                io.Combo.Input(
                    "references",
                    options=prune.KINDS,
                    default=prune.KINDS[0],
                    tooltip=(
                        "`videos and pictures` = default, both pruned; `videos` or `pictures` = "
                        "that kind alone. A picture loses only flat areas. First and last frame "
                        "keyframes are never pruned."
                    ),
                ),
                io.Int.Input(
                    "anchor_spacing",
                    default=prune.ANCHOR,
                    min=1,
                    max=16,
                    advanced=True,
                    tooltip=(
                        "Flat areas keep one patch in this many each way: `4` = default, 1 in "
                        "16; `1` = all of them; `8` = 1 in 64."
                    ),
                ),
                io.Boolean.Input(
                    "cache_references",
                    default=True,
                    tooltip=(
                        "`true` = default, kept reference tokens are worked out on the first step and "
                        "reused after, about 1.4 GB of system memory per 1000 tokens; `false` = every "
                        "step. Ignored with H3 Sparse Attention, Scene Attention or Spectrum "
                        "Forecast."
                    ),
                ),
                io.Int.Input(
                    "refresh_steps",
                    default=0,
                    min=0,
                    max=100,
                    advanced=True,
                    tooltip=(
                        "With cache_references on, steps between the ones that work the reference "
                        "tokens out again: `0` = default, the first step only; `4` = every fourth "
                        "step, closer to uncached and slower."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(
                    display_name="model",
                    tooltip=(
                        "The model sampling without the dropped reference tokens, and with the "
                        "kept ones reused when cache_references is on, for a guider or sampler."
                    ),
                ),
                io.String.Output(
                    display_name="report",
                    tooltip=(
                        "Reference tokens kept and dropped, per reference, and the system memory "
                        "the cache takes, or the settings when no conditioning is wired."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(cls, model, conditioning=None, motion_threshold=0.3, flat_threshold=0.1,
                references=prune.KINDS[0], anchor_spacing=prune.ANCHOR, cache_references=True,
                refresh_steps=0) -> io.NodeOutput:
        """Patch the model and draw the map.

        Raises:
            ValueError: The model is not MiniMax H3.
        """
        settings = prune.Settings(float(motion_threshold), float(flat_threshold),
                                  int(anchor_spacing), references, bool(cache_references), int(refresh_steps))
        patched = prune.apply(model, settings)
        found = prune.reference_latents(conditioning)
        if settings.cache:
            every = ("the first step" if settings.refresh < 1
                     else f"the first step and every {settings.refresh} steps after")
            cached = f"Cache on: reference tokens are worked out on {every} and reused between."
        else:
            cached = "Cache off."
        if not settings.active:
            report = "Off: both thresholds are 0 and the cache is off, every reference token runs every step."
            return io.NodeOutput(patched, report)
        if not found:
            report = (
                f"motion {settings.motion:g}, flat {settings.flat:g}, {references}. {cached} "
                + ("The conditioning carries no reference pictures or videos."
                   if conditioning is not None else "Wire conditioning to see the map."))
            return io.NodeOutput(patched, report)
        lines, sheets, total, left = [], [], 0, 0
        decoder = prune.preview_decoder() if any(settings.covers(video) for video, _ in found) else None
        for index, (video, latent) in enumerate(found, start=1):
            named = f"{'video' if video else 'picture'} {index}"
            tokens = latent.shape[2] * (latent.shape[3] // 2) * (latent.shape[4] // 2)
            total += tokens
            if not settings.covers(video):
                left += tokens
                lines.append(f"{named}: {tokens} tokens, not pruned")
                continue
            looks, pictures = None, None
            if decoder is not None and settings.flat > 0.0:
                shown = [i for i, _ in prune.sheet_frames(latent.shape[2])]
                pixels, contrast, pictures = prune.pixel_tokens(latent, decoder, shown=shown)
                looks = (pixels, contrast)
            classes, keep = prune.classify(latent, settings, looks)
            kept = int(keep.sum())
            left += kept
            lines.append(f"{named}: {kept} of {tokens} tokens kept ({100.0 * kept / tokens:.0f}%)")
            sheets.append(prune.sheet(latent, classes, keep, f"{named}, {kept} of {tokens} tokens kept",
                                      decoder, pictures))
        summary = f"{left} of {total} reference tokens kept, {total - left} dropped ({100.0 * (total - left) / max(1, total):.0f}%)"
        if settings.cache:
            size = prune.cache_bytes(patched.get_model_object("diffusion_model"), left)
            cached += f" About {size / 1024 ** 3:.1f} GB of system memory per prompt, more with reference sound."
        if sheets and decoder is None:
            lines.append("Map frames are rough colour previews, and flat areas are judged on the latent, "
                         "where grain keeps a plain background from counting as flat: the MiniMax H3 "
                         "preview decoder taeh3.safetensors is not in models/vae_approx.")
        report = "\n".join([summary, cached] + lines)
        logger.info("%s: %s", NODE_NAME, summary)
        if not sheets:
            return io.NodeOutput(patched, report)
        high = max(s.shape[0] for s in sheets)
        wide = max(s.shape[1] for s in sheets)
        batch = torch.zeros(len(sheets), high, wide, 3)
        for slot, drawn in enumerate(sheets):
            batch[slot, :drawn.shape[0], :drawn.shape[1]] = drawn
        return io.NodeOutput(patched, report, ui=ui.PreviewImage(batch))
