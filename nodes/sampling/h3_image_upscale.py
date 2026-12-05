"""Upscale pictures with two low-noise MiniMax H3 Image steps on a lightened model."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.interface import run_result
from ...modules.model import steppe_decode, steppe_models
from ...modules.sampling import h3_image_upscale

NODE_NAME = "H3 Image Upscale"


class H3ImageUpscale(io.ComfyNode):
    """Upscale pictures with MiniMax H3 Image's last two steps."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3ImageUpscale",
            display_name=NODE_NAME,
            search_aliases=["WASH3ImageUpscale", NODE_NAME, "h3 upscale", "h3 image refine", "supersample"],
            category="WAS Suite/Sampling",
            description=(
                "Upscales photographs and photoreal renders with MiniMax H3 Image's last two steps, which redraw fine "
                "detail such as skin, grain and lettering, in 2x passes with large renders tiled. Flat art and anime "
                "come out blocky; upscale those with an anime upscale model."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The MiniMax H3 Image model."),
                io.Vae.Input("vae", tooltip="The MiniMax H3 Image VAE."),
                io.Image.Input("image", tooltip="The pictures to upscale."),
                io.Conditioning.Input("positive", tooltip="A description of the picture, encoded for H3 Image."),
                io.Float.Input("scale_by", default=2.0, min=1.0, max=8.0, step=0.25,
                               tooltip="Output size over input size: `2` = default; `4` = four times as wide."),
                io.Boolean.Input("supersample", default=False,
                                 tooltip="Off = default, one 2x pass at a time. On = render at twice the output size "
                                         "and shrink back; shows 32 pixel token blocks on outside pictures."),
                io.Combo.Input("skip_blocks", options=list(h3_image_upscale.SKIPS), default="none",
                               tooltip="Blocks left out of the two steps: `none` = default, the whole model; "
                                       "`14 blocks` = faster, fine on H3 renders, blotches grainy photos; "
                                       "`22 blocks` = faster still."),
                io.Combo.Input("attention", options=list(h3_image_upscale.ATTENTION), default="dense",
                               tooltip="`dense` = default, exact; `sol-attn` = sparse, about twice as fast at 64 "
                                       "megapixels, fine on H3 renders, blotches grainy photos."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=False,
                             tooltip="Seed of the fresh noise: `0` = the first; the same seed gives the same result."),
                io.Vae.Input("flux_vae", optional=True,
                             tooltip="A FLUX.2 VAE; wired = decode through the Steppe translator and FLUX.2, as "
                                     "H3 Steppe VAE does, for finer edges without the 16 pixel grid."),
                io.Float.Input("noise_scale", default=1.0, min=0.5, max=1.5, step=0.01, advanced=True,
                               tooltip="Strength of the fresh noise before the last step: `1.0` = default; `0.9` "
                                       "softer; `1.1` crisper."),
                io.Float.Input("tile_megapixels", default=80.0, min=4.0, max=96.0, step=1.0, advanced=True,
                               tooltip="Largest render done in one piece, in megapixels: `80` = default; larger "
                                       "renders run in even tiles sharing 512 pixels."),
                io.Boolean.Input("low_vram", default=True, advanced=True,
                                 tooltip="On = default, blocks run in slices so 64 megapixels fits 24 GB; off = "
                                         "faster where memory allows."),
                io.Combo.Input("enlarge", options=list(h3_image_upscale.ENLARGE), default="bilinear", advanced=True,
                               tooltip="How each pass enlarges before H3 redraws: `bilinear` = default, calm grain "
                                       "and no halos; `lanczos` = sharper, carries grain and JPEG blocks into the pass."),
            ],
            outputs=[
                io.Image.Output(display_name="IMAGE", tooltip="The upscaled pictures."),
                io.Latent.Output(display_name="LATENT", tooltip="The sampled latent, at the rendered size."),
            ],
        )

    @classmethod
    def execute(cls, model, vae, image, positive, scale_by=2.0, supersample=False, skip_blocks="none",
                attention="dense", seed=0, flux_vae=None, noise_scale=1.0, tile_megapixels=80.0,
                low_vram=True, enlarge="bilinear") -> io.NodeOutput:
        """Upscale and report what ran.

        Raises:
            ValueError: The model is not MiniMax H3.
            ModelUnavailable: A FLUX.2 VAE is wired and the Steppe translator could not be found or fetched.
        """
        decoder = None
        if flux_vae is not None:
            names = steppe_models.offered(steppe_models.TRANSLATOR) or list(steppe_models.TRANSLATORS)
            translator = steppe_models.load_translator(names[0])
            decoder = steppe_decode.SteppeDecodedVAE(vae, translator, flux_vae, int(seed))
        settings = h3_image_upscale.Settings(
            scale_by=float(scale_by), supersample=bool(supersample), skip=skip_blocks, attention=attention,
            seed=int(seed), noise_scale=float(noise_scale), tile_megapixels=float(tile_megapixels),
            low_vram=bool(low_vram), enlarge=enlarge,
        )
        pictures, samples, facts, counts = h3_image_upscale.upscale(model, vae, image, positive, settings, decoder)
        run_result.publish(summary=f"{facts['input']} to {facts['output']}, rendered at {facts['sampled']}",
                           counts=counts, facts=facts)
        return io.NodeOutput(pictures, {"samples": samples})
