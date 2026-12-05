"""A MiniMax H3 Image VAE that decodes through Steppe's FLUX.2 latent translator."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import STEPPE_TRANSLATOR
from ...modules.io import picker
from ...modules.model import model_directories, steppe_decode, steppe_models

NODE_NAME = "H3 Steppe VAE"


def _translators() -> list[str]:
    """The translator menu: files on disk, then fetchable ones, or the released name alone."""
    model_directories(steppe_models.FOLDER)
    return steppe_models.offered(steppe_models.TRANSLATOR) or [next(iter(steppe_models.TRANSLATORS))]


class H3SteppeVAE(io.ComfyNode):
    """The H3 Image VAE, decoding through a Steppe translator and a FLUX.2 VAE."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3SteppeVAE",
            display_name=NODE_NAME,
            search_aliases=["WASH3SteppeVAE", NODE_NAME, "steppe vae", "h3 flux2 decode", "h3 image decode"],
            category="WAS Suite/Loaders",
            description=(
                "A MiniMax H3 Image VAE that encodes as usual and decodes through a Steppe translator and a FLUX.2 "
                "VAE for finer detail, keeping the H3 decode's colour, in tiles on large pictures. Wire it wherever "
                "an H3 Image VAE decodes, the tiled samplers included."
            ),
            inputs=[
                io.Vae.Input("vae", tooltip="The MiniMax H3 Image VAE, which still encodes."),
                picker.path_input(io.Combo.Input(
                    "translator_name",
                    options=_translators(),
                    tooltip=(
                        "The H3 Image to FLUX.2 translator, from ComfyUI/models/latent_upscale_models: "
                        "`steppe_h3_to_flux_2_200M_1step.safetensors` = default, one step; fetched on "
                        "first use with features.network on. A wired translator replaces it."
                    ),
                ), model=True),
                io.Vae.Input("flux_vae", tooltip="The FLUX.2 VAE the translated latent decodes with, such as flux2-vae_small."),
                io.Int.Input("tile", default=steppe_decode.TILE, min=32, max=1024, step=8, advanced=True,
                             tooltip="Latent cells one translated tile spans, grown by up to a tenth to need fewer: `128` = 2048 pixels; larger = fewer seams, more memory."),
                io.Int.Input("overlap", default=steppe_decode.OVERLAP, min=0, max=256, step=4, advanced=True,
                             tooltip="Latent cells neighbouring tiles share and blend over: `16` = 256 pixels; `0` = hard joins."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, advanced=True, control_after_generate=False,
                             tooltip="Seed of the translator's noise: `0` = the first; the same seed gives the same decode."),
                io.Combo.Input("colour_from", options=list(steppe_decode.COLOUR_SOURCES), default=steppe_decode.COLOUR_SOURCES[0],
                               tooltip="Where colour and tone come from: `H3` = the H3 decode, with FLUX.2's detail finer "
                               "than 16 pixels; `FLUX.2` = FLUX.2 alone, which can drift between tiles on large pictures."),
                STEPPE_TRANSLATOR.Input("translator", optional=True,
                                        tooltip="A translator from Load Steppe Translator, used instead of translator_name."),
            ],
            outputs=[io.Vae.Output(display_name="vae", tooltip="The H3 Image VAE, decoding through FLUX.2.")],
        )

    @classmethod
    def execute(cls, vae, translator_name, flux_vae, tile=steppe_decode.TILE, overlap=steppe_decode.OVERLAP,
                seed=0, colour_from=steppe_decode.COLOUR_SOURCES[0], translator=None) -> io.NodeOutput:
        """Load the translator, or take the wired one, and wrap the H3 VAE.

        Raises:
            ModelUnavailable: The translator is not on disk and could not be fetched.
            ValueError: The translator does not turn H3 Image latents into FLUX.2 latents.
        """
        if translator is None:
            model_directories(steppe_models.FOLDER)
            name = picker.model_name(translator_name, (steppe_models.FOLDER,))
            translator = steppe_models.load_translator(name)
        info = translator.translator.info
        if info.source_latent_space != "h3_image" or info.latent_space != "flux_2":
            raise ValueError(
                f"{info.name} does not translate MiniMax H3 Image latents to FLUX.2. Pick "
                "steppe_h3_to_flux_2_200M_1step.safetensors."
            )
        return io.NodeOutput(steppe_decode.SteppeDecodedVAE(vae, translator, flux_vae, seed, tile, overlap, colour_from))
