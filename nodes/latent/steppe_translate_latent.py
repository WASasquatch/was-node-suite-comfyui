"""Translate a latent into another VAE's latent space with a Steppe translator."""

from __future__ import annotations

import time

from comfy_api.latest import io

from ...modules.compat.types import STEPPE_TRANSLATOR
from ...modules.interface import run_result
from ...modules.model import steppe_models

NODE_NAME = "Steppe Translate Latent"


def _optional(value: float):
    """``None`` for a negative value, the value otherwise."""
    return None if value < 0 else value


def _positive(value):
    """``None`` for zero or less, the value otherwise."""
    return None if value <= 0 else value


class SteppeTranslateLatent(io.ComfyNode):
    """Translate a MiniMax H3 Image latent into a FLUX.2 latent."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSteppeTranslateLatent",
            display_name=NODE_NAME,
            search_aliases=["WASSteppeTranslateLatent", NODE_NAME, "SteppeTranslateLatent",
                            "SteppeTranslateLatentAdvanced", "Steppe Translate Latent (Advanced)",
                            "h3 to flux2 latent"],
            category="WAS Suite/Latent/Transform",
            description=(
                "Turns a MiniMax H3 Image latent into the FLUX.2 latent of the same picture with a Steppe "
                "translator, at the same size. Decode the result with a FLUX.2 VAE, or upscale it with a FLUX.2 "
                "Steppe upscaler first."
            ),
            inputs=[
                STEPPE_TRANSLATOR.Input("translator", tooltip="A translator from Load Steppe Translator."),
                io.Latent.Input("latent", tooltip="A MiniMax H3 Image latent: one picture, or a batch of them."),
                io.Float.Input("hff", default=-1.0, min=-1.0, max=1.0, step=0.01,
                               tooltip="Target sharpness, 0 to 1: `-1` = default, the latent decides the detail."),
                io.Float.Input("guidance", default=1.0, min=1.0, max=30.0, step=0.1,
                               tooltip="`1` = off, default. One-step files: distilled guidance, acting only with "
                                       "hff 0 or more. Multi-step files: guidance between hff and negative_hff, "
                                       "twice as slow."),
                io.Int.Input("steps", default=0, min=0, max=200,
                             tooltip="Multi-step files only: `0` = recommended, 30."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True,
                             tooltip="Seed of the translator's noise: `0` = the first; the same seed gives the same result."),
                io.Float.Input("negative_hff", default=-1.0, min=-1.0, max=1.0, step=0.01, advanced=True,
                               tooltip="Multi-step files: hff of the guidance's negative side; `-1` = none."),
                io.Float.Input("shift", default=0.0, min=0.0, max=20.0, step=0.1, advanced=True,
                               tooltip="Multi-step files: sigma shift of the schedule; `0` = recommended, 2."),
                io.Float.Input("noise_scale", default=-1.0, min=-1.0, max=2.0, step=0.01, advanced=True,
                               tooltip="Starting noise strength; `-1` = trained default, 1.0."),
            ],
            outputs=[io.Latent.Output(display_name="LATENT", tooltip="The FLUX.2 latent of the same picture.")],
        )

    @classmethod
    def execute(cls, translator, latent, hff=-1.0, guidance=1.0, steps=0, seed=0, negative_hff=-1.0, shift=0.0,
                noise_scale=-1.0) -> io.NodeOutput:
        """Translate the latent and report its shapes.

        Raises:
            ValueError: The latent is not of the translator's source VAE.
        """
        from ...modules.vendor.steppe.translation import TranslateSettings

        settings = TranslateSettings(
            hff=_optional(hff), guidance=float(guidance), negative_hff=_optional(negative_hff),
            steps=_positive(int(steps)), shift=_positive(shift),
            noise_scale=None if noise_scale < 0 else float(noise_scale), seed=int(seed),
        )
        started = time.perf_counter()
        output, facts = steppe_models.translate(translator, latent, settings)
        seconds = time.perf_counter() - started
        run_result.publish(summary=f"{facts['input']} to {facts['output']}, {facts['done']}",
                           counts={"seconds": round(seconds, 2)}, facts=facts)
        return io.NodeOutput(output)
