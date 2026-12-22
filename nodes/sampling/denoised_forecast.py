"""Denoised Forecast: sampling steps whose denoised latent is forecast instead of running the model."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.log import get_logger
from ...modules.model import denoised_forecast

logger = get_logger("nodes.sampling.denoised_forecast")

NODE_NAME = "Denoised Forecast"


class DenoisedForecast(io.ComfyNode):
    """Forecast some sampling steps from the steps that ran the model."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASDenoisedForecast",
            display_name=NODE_NAME,
            search_aliases=[
                "WASDenoisedForecast",
                NODE_NAME,
                "forecast cache",
                "step cache",
                "sampling speedup",
                "low vram cache",
            ],
            category="WAS Suite/Sampling",
            description=(
                "Make sampling faster by skipping the model on steps where reusing its last answer "
                "moves the result least, and running it again before the drift adds up. Works on any "
                "model and sampler, in context windows and with guidance passes, holding its one "
                "latent per pass in system memory."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip="The diffusion model to sample, after any LoRAs and patches.",
                ),
                io.Float.Input(
                    "tolerance", default=2.0, min=0.1, max=10.0, step=0.1,
                    tooltip=(
                        "Drift a run of skipped steps may add to the sampling path, in thousandths of "
                        "the latent's level: 1 = careful, fewest skips; 2 = default; 3 = fastest, about "
                        "half the steps on 50."
                    ),
                ),
                io.Int.Input(
                    "max_skip", default=3, min=1, max=10,
                    tooltip=(
                        "Most steps forecast in a row: 3; 1 or 2 for fast motion in video, 4 or more "
                        "for still images at many steps."
                    ),
                ),
                io.Float.Input(
                    "start_percent", default=0.0, min=0.0, max=1.0, step=0.01, optional=True, advanced=True,
                    tooltip=(
                        "Sampling percent before which every step runs the model: 0 = the tolerance "
                        "decides from the start; 0.2 = the first fifth always runs."
                    ),
                ),
                io.Float.Input(
                    "end_percent", default=1.0, min=0.0, max=1.0, step=0.01, optional=True, advanced=True,
                    tooltip=(
                        "Sampling percent from which every step runs the model: 1 = the tolerance "
                        "decides to the end; 0.9 = the last tenth always runs. The final step always runs."
                    ),
                ),
                io.Combo.Input(
                    "history", options=list(denoised_forecast.DEVICES), default=denoised_forecast.DEVICES[0],
                    optional=True, advanced=True,
                    tooltip=(
                        "Where the steps that ran are kept: `system memory` = no VRAM held between steps; "
                        "`gpu` = a few latents on the card, no copies."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(
                    display_name="model",
                    tooltip="The model, sampling with forecast steps. Connect it to the sampler or guider.",
                ),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model, tolerance=2.0, max_skip=3, start_percent=0.0, end_percent=1.0,
                history=denoised_forecast.DEVICES[0]) -> io.NodeOutput:
        """Patch the model to forecast steps.

        Args:
            model: The model.
            tolerance: Predicted error share under which a step is forecast.
            max_skip: Most steps forecast in a row.
            start_percent: Sampling percent before which every step runs the model.
            end_percent: Sampling percent from which every step runs the model.
            history: Where the steps that ran are kept.

        Returns:
            The patched model.
        """
        settings = denoised_forecast.Settings(
            tolerance=float(tolerance), max_skip=int(max_skip), start_percent=float(start_percent),
            end_percent=float(end_percent), history_device=str(history),
        )
        logger.info("%s: tolerance %g, at most %d forecast in a row, history in %s",
                    NODE_NAME, settings.tolerance, settings.max_skip, settings.history_device)
        return io.NodeOutput(denoised_forecast.apply(model, settings, node_id=cls.hidden.unique_id))
