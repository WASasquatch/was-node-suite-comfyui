"""Upscale a latent 2x in size, frame rate or both with a Steppe upscaler."""

from __future__ import annotations

import time

from comfy_api.latest import io

from ...modules.compat.types import STEPPE_UPSCALER
from ...modules.interface import run_result
from ...modules.model import steppe_models

NODE_NAME = "Steppe Upscale Latent"


def _optional(value: float):
    """``None`` for a negative value, the value otherwise."""
    return None if value < 0 else value


def _positive(value):
    """``None`` for zero or less, the value otherwise."""
    return None if value <= 0 else value


class SteppeUpscaleLatent(io.ComfyNode):
    """Upscale a Wan 2.1 or FLUX.2 latent with a Steppe upscaler."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSteppeUpscaleLatent",
            display_name=NODE_NAME,
            search_aliases=["WASSteppeUpscaleLatent", NODE_NAME, "SteppeUpscaleLatent",
                            "SteppeUpscaleLatentAdvanced", "Steppe Upscale Latent (Advanced)", "latent upscale 2x",
                            "frame rate upscale"],
            category="WAS Suite/Latent/Transform",
            description=(
                "Doubles a Wan 2.1 or FLUX.2 latent's width and height, and a Wan 2.1 video's frame rate, with a "
                "Steppe upscaler. The result decodes straight away with the same VAE, with no sampling pass after "
                "it."
            ),
            inputs=[
                STEPPE_UPSCALER.Input("upscaler", tooltip="An upscaler from Load Steppe Upscaler, for this latent's VAE."),
                io.Latent.Input("latent", tooltip="A Wan 2.1 or FLUX.2 latent, a picture or a video."),
                io.Boolean.Input("spatial", default=True, tooltip="On = 2x width and height."),
                io.Boolean.Input("temporal", default=False,
                                 tooltip="On = 2x frame rate of a video: T latent frames become 2T - 1. Wan 2.1 "
                                         "upscalers only; pictures and FLUX.2 ignore it."),
                io.Float.Input("hff", default=0.9, min=-1.0, max=1.0, step=0.01,
                               tooltip="Target sharpness, 0 to 1: `0.9` = default, crisp; lower = softer; `-1` = "
                                       "the model decides. Steppe Measure HFF reads it off a reference picture."),
                io.Float.Input("guidance", default=1.0, min=1.0, max=30.0, step=0.1,
                               tooltip="`1` = off, default. One-step files: distilled guidance, `2` also works. "
                                       "Multi-step files: guidance between hff and negative_hff, twice as slow; "
                                       "Wan 2.1 needs 4 to 8 to show."),
                io.Int.Input("steps", default=0, min=0, max=200,
                             tooltip="Multi-step files only: `0` = recommended, 20 for Wan 2.1 and 30 for FLUX.2."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True,
                             tooltip="Seed of the upscaler's noise: `0` = the first; the same seed gives the same result."),
                io.Float.Input("negative_hff", default=-1.0, min=-1.0, max=1.0, step=0.01, advanced=True,
                               tooltip="Multi-step files: hff of the guidance's negative side; `-1` = none."),
                io.Float.Input("shift", default=0.0, min=0.0, max=20.0, step=0.1, advanced=True,
                               tooltip="Multi-step files: sigma shift of the schedule; `0` = recommended, 4 for "
                                       "Wan 2.1 and 2 for FLUX.2."),
                io.Float.Input("noise_scale", default=-1.0, min=-1.0, max=2.0, step=0.01, advanced=True,
                               tooltip="Starting noise strength; `-1` = trained default, 1.0 with spatial on and "
                                       "0.8 for frame rate alone."),
                io.Int.Input("temporal_window", default=0, min=0, max=1024, advanced=True,
                             tooltip="Source latent frames per window on long videos; `0` = the whole clip at once. "
                                     "Up to 17 stays nearest the training length."),
                io.Int.Input("temporal_context", default=2, min=1, max=16, advanced=True,
                             tooltip="Frames each window after the first shares with the one before it: `2` = default."),
            ],
            outputs=[io.Latent.Output(display_name="LATENT", tooltip="The upscaled latent, for the same VAE.")],
        )

    @classmethod
    def execute(cls, upscaler, latent, spatial=True, temporal=False, hff=0.9, guidance=1.0, steps=0, seed=0,
                negative_hff=-1.0, shift=0.0, noise_scale=-1.0, temporal_window=0,
                temporal_context=2) -> io.NodeOutput:
        """Upscale the latent and report its shapes.

        Raises:
            ValueError: The latent is not of the upscaler's VAE.
        """
        from ...modules.vendor.steppe.sampling import UpscaleSettings

        settings = UpscaleSettings(
            spatial=bool(spatial), temporal=bool(temporal), hff=_optional(hff), guidance=float(guidance),
            negative_hff=_optional(negative_hff), steps=_positive(int(steps)), shift=_positive(shift),
            noise_scale=None if noise_scale < 0 else float(noise_scale), seed=int(seed),
            temporal_window=int(temporal_window), temporal_context=int(temporal_context),
        )
        started = time.perf_counter()
        output, facts = steppe_models.upscale(upscaler, latent, settings)
        seconds = time.perf_counter() - started
        run_result.publish(summary=f"{facts['input']} to {facts['output']}, {facts['done']}",
                           counts={"seconds": round(seconds, 2)}, facts=facts)
        return io.NodeOutput(output)
