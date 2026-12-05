"""Load a Steppe latent upscaler for Steppe Upscale Latent."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import STEPPE_UPSCALER
from ...modules.interface import run_result
from ...modules.io import picker
from ...modules.model import model_directories, steppe_models

NODE_NAME = "Load Steppe Upscaler"


def _upscalers() -> list[str]:
    """The upscaler menu: files on disk, then fetchable ones, or the released names alone."""
    model_directories(steppe_models.FOLDER)
    return steppe_models.offered(steppe_models.UPSCALER) or list(steppe_models.UPSCALERS)


class LoadSteppeUpscaler(io.ComfyNode):
    """Load a Steppe latent upscaler."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASLoadSteppeUpscaler",
            display_name=NODE_NAME,
            search_aliases=["WASLoadSteppeUpscaler", NODE_NAME, "SteppeLoadUpscaler", "steppe upscaler",
                            "latent upscale model"],
            category="WAS Suite/Loaders",
            description=(
                "Loads a Steppe latent upscaler for Steppe Upscale Latent. steppe_wan_2_1 files suit the Wan 2.1 VAE "
                "(Wan 2.1, Wan 2.2 14B, Qwen-Image, Krea 2); steppe_flux_2 files suit the FLUX.2 VAE (FLUX.2, "
                "MOSS Image). Released files download on first use."
            ),
            inputs=[
                picker.path_input(io.Combo.Input(
                    "model_name",
                    options=_upscalers(),
                    tooltip=(
                        "From ComfyUI/models/latent_upscale_models: `200M_1step` = default, one step; `200M_base` = "
                        "multi step; `20M_1step` = a tenth the size, for huge outputs. Fetched with features.network on."
                    ),
                ), model=True),
                io.Combo.Input("dtype", options=list(steppe_models.DTYPES), default="auto",
                               tooltip="Weight type: `auto` = bfloat16 where the GPU supports it, float32 otherwise."),
            ],
            outputs=[STEPPE_UPSCALER.Output(display_name="upscaler", tooltip="The loaded upscaler.")],
        )

    @classmethod
    def execute(cls, model_name, dtype="auto") -> io.NodeOutput:
        """Load the upscaler and report what it is.

        Raises:
            ModelUnavailable: The file is not on disk and could not be fetched.
            ValueError: The file is not a Steppe upscaler.
        """
        model_directories(steppe_models.FOLDER)
        loaded = steppe_models.load_upscaler(picker.model_name(model_name, (steppe_models.FOLDER,)), dtype)
        facts = steppe_models.describe(loaded)
        run_result.publish(summary=f"{facts['latent']} upscaler, {facts['kind']}", facts=facts)
        return io.NodeOutput(loaded)
