"""Load a Steppe latent translator for Steppe Translate Latent and H3 Steppe VAE."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import STEPPE_TRANSLATOR
from ...modules.interface import run_result
from ...modules.io import picker
from ...modules.model import model_directories, steppe_models

NODE_NAME = "Load Steppe Translator"


def _translators() -> list[str]:
    """The translator menu: files on disk, then fetchable ones, or the released names alone."""
    model_directories(steppe_models.FOLDER)
    return steppe_models.offered(steppe_models.TRANSLATOR) or list(steppe_models.TRANSLATORS)


class LoadSteppeTranslator(io.ComfyNode):
    """Load a Steppe latent translator."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASLoadSteppeTranslator",
            display_name=NODE_NAME,
            search_aliases=["WASLoadSteppeTranslator", NODE_NAME, "SteppeLoadTranslator", "steppe translator",
                            "h3 to flux2"],
            category="WAS Suite/Loaders",
            description=(
                "Loads a Steppe latent translator for Steppe Translate Latent and H3 Steppe VAE. "
                "steppe_h3_to_flux_2 files turn MiniMax H3 Image latents into the FLUX.2 latents of the same "
                "picture. Released files download on first use."
            ),
            inputs=[
                picker.path_input(io.Combo.Input(
                    "model_name",
                    options=_translators(),
                    tooltip=(
                        "The translator, from ComfyUI/models/latent_upscale_models: `200M_1step` = default, one "
                        "step; `200M_base` = multi step, best quality, slower. Fetched on first use with "
                        "features.network on."
                    ),
                ), model=True),
                io.Combo.Input("dtype", options=list(steppe_models.DTYPES), default="auto",
                               tooltip="Weight type: `auto` = bfloat16 where the GPU supports it, float32 otherwise."),
            ],
            outputs=[STEPPE_TRANSLATOR.Output(display_name="translator", tooltip="The loaded translator.")],
        )

    @classmethod
    def execute(cls, model_name, dtype="auto") -> io.NodeOutput:
        """Load the translator and report what it is.

        Raises:
            ModelUnavailable: The file is not on disk and could not be fetched.
            ValueError: The file is not a Steppe translator.
        """
        model_directories(steppe_models.FOLDER)
        loaded = steppe_models.load_translator(picker.model_name(model_name, (steppe_models.FOLDER,)), dtype)
        facts = steppe_models.describe(loaded)
        run_result.publish(summary=f"{facts['latent']} translator, {facts['kind']}", facts=facts)
        return io.NodeOutput(loaded)
