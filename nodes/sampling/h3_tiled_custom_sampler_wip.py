"""Sampler Custom Advanced for MiniMax H3 latents, run over overlapping tiles: the work-in-progress plan."""

from __future__ import annotations

import copy

from comfy_api.latest import io

from ...modules.latent import h3_extend, h3_references
from ...modules.model import h3_tiles_wip as h3_tiles
from .h3_tiled_sampler_wip import ANCHOR_MODES, _publish, _tiling_options, _video_shape

NODE_NAME = "H3 Tiled Custom Sampler [WIP]"


def _keyframes(conds: dict) -> bool:
    """Whether any of a guider's conditionings carries MiniMax H3 guides."""
    return any(cond.get("minimax_keyframes") for held in conds.values() for cond in held or ())


def _anchored(conds: dict, video, rows: int) -> dict:
    """A guider's conditionings with each chunk's first frame of ``video`` pinned on the positive one."""
    held = []
    for cond in conds.get("positive") or ():
        pinned = h3_tiles.anchored([[None, {"minimax_keyframes": cond.get("minimax_keyframes", [])}]], video, rows)
        held.append({**cond, "minimax_keyframes": pinned[0][1]["minimax_keyframes"]})
    return {**conds, "positive": held}


class H3TiledCustomSamplerWIP(io.ComfyNode):
    """Sample a MiniMax H3 latent from a noise, guider, sampler and sigmas, every model call over tiles."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3TiledCustomSamplerWIP",
            display_name=NODE_NAME,
            search_aliases=["WASH3TiledCustomSamplerWIP", NODE_NAME, "H3 Tiled Custom Sampler", "tiled sampler custom",
                            "sampler custom advanced tiled", "tiled diffusion", "minimax h3"],
            category="WAS Suite/Sampling",
            description=(
                "Work in progress. Sampler Custom Advanced for MiniMax H3 at sizes one pass cannot hold: every step "
                "runs in overlapping tiles that each fit the card, blended into one clip. Takes any noise, guider, "
                "sampler and sigmas, and the panel shows the tiles."
            ),
            inputs=[
                io.Noise.Input("noise", tooltip="The starting noise, such as RandomNoise or H3 Load Draft State's."),
                io.Guider.Input("guider", tooltip="The guider, such as Basic Guider or CFG Guider, on a MiniMax H3 "
                                                  "model. Its guide frames are cropped to each tile."),
                io.Sampler.Input("sampler", tooltip="The solver, such as KSampler Select's euler."),
                io.Sigmas.Input("sigmas", tooltip="The noise levels to run. From pure noise in tiles, give the "
                                                  "guider guide frames, or a subject can repeat across tiles."),
                io.Latent.Input("latent_image", tooltip="The H3 latent: empty to generate, or a clip to refine. A "
                                                        "video-only latent has its sound held."),
                io.DynamicCombo.Input(
                    "tiling", options=_tiling_options(), display_name="tiling",
                    tooltip="`auto` = the fewest tiles under max_tokens, splitting the frame, or the time when H3 Draft "
                            "Guide pins the clip; `manual` = set tile and window sizes. Added windows never cross a "
                            "recorded cut.",
                ),
                io.Combo.Input(
                    "anchor", options=list(ANCHOR_MODES), default="auto",
                    tooltip="Pins latent_image's first frame of every 17 in each tile: `auto` = when tiles split a "
                            "clip being refined and the guider has no guides; `on` = always; `off` = never.",
                ),
                io.MultiType.Input(
                    "audio", [io.Latent, io.Audio], optional=True,
                    tooltip="Sound held beside a video-only latent_image: an H3 audio latent, or a sound with "
                            "audio_vae wired. Empty holds silence.",
                ),
                io.Vae.Input("audio_vae", optional=True, tooltip="The H3 audio VAE, for a sound wired into audio."),
            ],
            outputs=[
                io.Latent.Output(display_name="output", tooltip="The sampled latent, at the last noise level run."),
                io.Latent.Output(display_name="denoised_output", tooltip="The last step's clean estimate."),
            ],
        )

    @classmethod
    def execute(cls, noise, guider, sampler, sigmas, latent_image, tiling, anchor="auto", audio=None,
                audio_vae=None) -> io.NodeOutput:
        """Point the guider at the tiled model and sample with ComfyUI's own node."""
        import torch

        import nodes

        shape = _video_shape(latent_image["samples"])
        if shape is None:
            raise ValueError(f"{NODE_NAME} needs a MiniMax H3 video latent, from MiniMax H3 Image to Video, an H3 "
                             "sampler or VAE Encode with the H3 video VAE.")
        rows, height, width = shape
        settings = h3_tiles.tiling_settings(tiling)
        starts = h3_extend.scene_starts(latent_image)
        video = (getattr(latent_image["samples"], "tensors", None) or [latent_image["samples"]])[0]
        video_only = getattr(latent_image["samples"], "tensors", None) is None
        latent = latent_image
        if video_only:
            latent = h3_extend.with_held_audio(latent, h3_references.sound_latent(audio, audio_vae, NODE_NAME))

        tiled = h3_tiles.tiled_model(guider.model_patcher, settings, starts)
        running = copy.copy(guider)
        running.model_patcher = tiled
        running.model_options = tiled.model_options
        conds = dict(getattr(guider, "original_conds", {}) or {})
        even_h, even_w = height + height % 2, width + width % 2
        if settings[0] == "manual":
            planned = h3_tiles.manual_tiling(rows, even_h, even_w, *settings[1:])
        else:
            planned = h3_tiles.auto_tiling(rows, even_h, even_w, 0, max_tokens=settings[1])
        split = len(planned.heights) * len(planned.widths) > 1
        pinned = anchor == "on" or (anchor == "auto" and split and bool(torch.count_nonzero(video))
                                    and not _keyframes(conds))
        if pinned:
            conds = _anchored(conds, video, rows)
        running.original_conds = conds

        result = nodes.NODE_CLASS_MAPPINGS["SamplerCustomAdvanced"].execute(noise, running, sampler, sigmas, latent)
        outputs = list(result.result)
        if video_only:
            outputs = [h3_extend.video_half(out, latent_image) for out in outputs]
        plan, start = h3_tiles.last_run(tiled)
        _publish(plan or planned, rows, even_h, even_w, start, pinned or _keyframes(conds), starts)
        return io.NodeOutput(*outputs)
