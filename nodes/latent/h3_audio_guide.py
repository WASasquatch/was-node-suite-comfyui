"""Hold a guide track in a MiniMax H3 window's sound for the first share of the steps, so the action lands on it."""

from __future__ import annotations

from comfy_api.latest import io, ui

from ...modules.interface import run_result
from ...modules.sampling import h3_audio_guide


class H3AudioGuide(io.ComfyNode):
    """Steer a MiniMax H3 clip's timing with a guide track, then let the model make its own sound."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3AudioGuide",
            display_name="H3 Audio Guide",
            search_aliases=["WASH3AudioGuide", "H3 Audio Guide", "audio guide", "event curve", "timing guide",
                            "minimax h3", "beat sync"],
            category="WAS Suite/Latent/Video",
            is_output_node=True,
            description=(
                "Hold a guide track, such as Beat Guide Audio's punches, in a MiniMax H3 window's sound for the first "
                "share of the steps, then let the model make its own. The picture follows the sound it is made "
                "with, so the action lands on the guide. Sample the window it answers."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The MiniMax H3 model, after any LoRA or dial."),
                io.Latent.Input("window", tooltip="The window to sample, from H3 Extend Window or an Empty MiniMax H3 AV Latent."),
                io.Audio.Input("audio", tooltip="The guide track, from Beat Guide Audio, or any sound to time the clip to."),
                io.Vae.Input("audio_vae", tooltip="The H3 audio VAE, as Load VAE set to `minimax_h3_audio_vae_fp32`."),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=1.0, step=0.05,
                    tooltip="How firmly the guide is held while it holds: `1.0` = heard exactly; `0.5` = a nudge the sound may drift from.",
                ),
                io.Float.Input(
                    "end_at", default=0.5, min=0.0, max=1.0, step=0.05,
                    tooltip="Share of the steps the guide holds: `0.5` = default; `0.3` = timing only; `1.0` = the guide is the final sound.",
                ),
                io.Float.Input(
                    "offset_seconds", default=0.0, min=-36000.0, max=36000.0, step=0.025,
                    tooltip="Where the guide starts on the finished video: `0` = with the first frame; `-10` = skips its first 10 s.",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model", tooltip="The model that lets the guide go on time, for the guider of this window."),
                io.Latent.Output(display_name="window", tooltip="The window carrying the guide, for the sampler's latent input."),
                io.String.Output(display_name="report", tooltip="How much of the window the guide covers, how firmly and for how many steps."),
            ],
        )

    @classmethod
    def execute(cls, model, window, audio, audio_vae, strength, end_at, offset_seconds) -> io.NodeOutput:
        """Encode the guide's slice and put it on the model."""
        if not hasattr(model, "model_options"):
            raise ValueError("model takes the MiniMax H3 model the window is sampled with, after any LoRA")
        laid, guide = h3_audio_guide.prepare(window, audio, audio_vae, offset_seconds, strength, end_at)
        report = h3_audio_guide.describe(guide)
        run_result.publish(summary=report, facts={
            "covered": f"{len(guide.columns) / h3_audio_guide.AUDIO_FPS:.2f} s", "strength": f"{float(strength):.2f}",
            "holds for": f"{float(end_at) * 100:.0f}% of the steps"})
        return io.NodeOutput(h3_audio_guide.apply(model, guide), laid, report, ui=ui.PreviewText(report))
