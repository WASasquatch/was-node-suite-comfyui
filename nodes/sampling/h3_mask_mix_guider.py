"""A guider sampling MiniMax H3 under a scene and an effect conditioning, mixed by a mask per frame."""

from __future__ import annotations

from comfy_api.latest import io


class H3MaskMixGuider(io.ComfyNode):
    """Sample one MiniMax H3 clip under two conditionings, the effect shown where the mask is white."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3MaskMixGuider",
            display_name="MiniMax H3 Mask Mix Guider",
            search_aliases=[
                "WASH3MaskMixGuider", "MiniMax H3 Mask Mix Guider", "two prompts", "regional prompt video",
                "beat effect", "masked conditioning", "prompt mix", "minimax h3",
            ],
            category="WAS Suite/Sampling",
            description=(
                "Sample one MiniMax H3 clip under two prompts at once: the scene everywhere, and an effect wherever "
                "a mask is white, frame by frame. Wire Beat Masks in to make the effect burst through on the beat. "
                "Each mixed step runs the model twice."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The MiniMax H3 model, as the guider of the clip would take it."),
                io.Conditioning.Input(
                    "positive",
                    tooltip="The scene: the clip's positive conditioning, such as H3 Extend Window's positive.",
                ),
                io.Conditioning.Input(
                    "effect",
                    tooltip=(
                        "What shows where the mask is white: a second positive conditioning for the same clip, as a "
                        "second H3 Extend Window's positive written with another prompt."
                    ),
                ),
                io.Mask.Input(
                    "mask",
                    tooltip=(
                        "Where the effect shows, one plane per clip frame at 24 fps: white = the effect, black = the "
                        "scene, grey = a mix. Beat Masks makes one that pulses with a song."
                    ),
                ),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=1.0, step=0.01,
                    tooltip="How far white goes toward the effect: `1.0` = all the way; `0.5` = half; `0.0` = the scene alone.",
                ),
                io.Float.Input(
                    "end_at", default=1.0, min=0.0, max=1.0, step=0.01,
                    tooltip=(
                        "Share of the steps the mix covers: `1.0` = every step; `0.6` = the effect sets the shapes, "
                        "then the scene finishes them, and the late steps run the model once."
                    ),
                ),
                io.Int.Input(
                    "start_frame", default=0, min=0, max=10000000,
                    tooltip="Mask plane at the latent's first frame: `0` = the clip's start; a window's first frame when sampling an extend loop.",
                ),
            ],
            outputs=[io.Guider.Output(display_name="guider", tooltip="For Sampler Custom Advanced.")],
        )

    @classmethod
    def execute(cls, model, positive, effect, mask, strength, end_at, start_frame) -> io.NodeOutput:
        """Build the guider."""
        from ...modules.sampling import h3_mask_mix

        if not hasattr(model, "model_options"):
            raise ValueError("model takes the MiniMax H3 model the clip is sampled with, after any LoRA")
        guider = h3_mask_mix.MaskMixGuider(model, mask, strength, end_at, start_frame)
        guider.set_conds(positive, effect)
        return io.NodeOutput(guider)
