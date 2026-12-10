"""StripeAttn sparse attention for MiniMax H3 video."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import deps, log
from ...modules.sampling import h3_stripe_attention as h3_stripe

logger = log.get_logger("nodes.h3_stripe_attention")

REQUIRES = "triton"

NODE_NAME = "H3 Stripe Attention"

#: Share of the schedule run dense before sparse attention starts.
WARMUP = 0.2

#: Tooltip shared by the three routing weights, after each names its own default.
WEIGHT_TIP = "The three weights are scaled to sum to 1; `0` = that vote is left out."


class H3StripeAttention(io.ComfyNode):
    """Make a MiniMax H3 model's video attention sparse with StripeAttn."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3StripeAttention",
            display_name=NODE_NAME,
            search_aliases=[
                "WASH3StripeAttention", NODE_NAME,
                "stripeattn",
                "stripe attn",
                "stripe attention",
                "temporal stripes",
                "sparse attention",
                "minimax h3",
            ],
            category="WAS Suite/Sampling",
            description=(
                "Speed up full-precision MiniMax H3 video on PyTorch attention, with nothing quantised. Each "
                "video token reads its own horizontal stripe in every frame, the whole frames beside it and "
                "a few regions picked by the sound, the prompt and the picture. On Comfy Kitchen attention "
                "it is no faster than dense."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip=(
                        "The MiniMax H3 model, after any LoRA. Set Model Attention Backend to `pytorch "
                        "attention` on it so the dense steps stay full precision too."
                    ),
                ),
                io.Int.Input(
                    "stripes",
                    default=h3_stripe.STRIPES,
                    min=2,
                    max=64,
                    tooltip=(
                        "Horizontal stripes each frame is cut into; a token reads its own stripe in every "
                        "frame: `8` = default; higher is faster and reads less of distant frames."
                    ),
                ),
                io.Int.Input(
                    "window",
                    default=h3_stripe.WINDOW,
                    min=0,
                    max=8,
                    tooltip=(
                        "Frames on each side of a token's own frame read whole: `1` = default, three "
                        "frames; `0` = its own frame only; higher is slower and closer to dense."
                    ),
                ),
                io.Float.Input(
                    "routing_percent",
                    default=h3_stripe.BUDGET * 100.0,
                    min=0.0,
                    max=50.0,
                    step=0.5,
                    tooltip=(
                        "Share of the video, in 64-token regions, every video token also reads, picked "
                        "anew each layer and step: `4` = default; `0` = none, fastest."
                    ),
                ),
                io.Float.Input(
                    "anchor_percent",
                    default=h3_stripe.ANCHOR * 100.0,
                    min=0.0,
                    max=100.0,
                    step=5.0,
                    advanced=True,
                    tooltip=(
                        "Share of the routed regions placed at even spacing across the clip instead of "
                        "by score: `25` = default; `100` = all evenly spaced; `0` = all by score."
                    ),
                ),
                io.Float.Input(
                    "audio_weight",
                    default=h3_stripe.WEIGHTS[0],
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    advanced=True,
                    tooltip=f"Weight of the sound's vote on the routed regions: `0.4` = default. {WEIGHT_TIP}",
                ),
                io.Float.Input(
                    "text_weight",
                    default=h3_stripe.WEIGHTS[1],
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    advanced=True,
                    tooltip=f"Weight of the prompt's vote on the routed regions: `0.3` = default. {WEIGHT_TIP}",
                ),
                io.Float.Input(
                    "video_weight",
                    default=h3_stripe.WEIGHTS[2],
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    advanced=True,
                    tooltip=f"Weight of the picture's vote on the routed regions: `0.3` = default. {WEIGHT_TIP}",
                ),
                io.Float.Input(
                    "start_percent",
                    default=WARMUP,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    advanced=True,
                    tooltip=(
                        "Point in the schedule sparse attention starts; earlier steps run dense on the "
                        "model's attention backend: `0.2` = default; `0` = every step sparse, the published "
                        "schedule, under which long clips drift and morph."
                    ),
                ),
                io.Float.Input(
                    "end_percent",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    advanced=True,
                    tooltip="Point in the schedule sparse attention stops: `1.0` = default, the last step.",
                ),
            ],
            outputs=[
                io.Model.Output(
                    display_name="model",
                    tooltip="The model with StripeAttn on every layer, for a guider or sampler.",
                ),
                io.String.Output(
                    display_name="plan",
                    tooltip="The stripes, window, routing and steps the model runs under.",
                ),
            ],
        )

    @classmethod
    def execute(cls, model, stripes=h3_stripe.STRIPES, window=h3_stripe.WINDOW,
                routing_percent=h3_stripe.BUDGET * 100.0, anchor_percent=h3_stripe.ANCHOR * 100.0,
                audio_weight=h3_stripe.WEIGHTS[0], text_weight=h3_stripe.WEIGHTS[1],
                video_weight=h3_stripe.WEIGHTS[2], start_percent=WARMUP, end_percent=1.0) -> io.NodeOutput:
        """Patch every layer.

        Raises:
            ValueError: The model is not MiniMax H3, the weights are all zero, or no NVIDIA GPU is present.
            DependencyError: Triton is not installed.
        """
        weights = (float(audio_weight), float(text_weight), float(video_weight))
        if sum(weights) <= 0.0:
            raise ValueError(f"{NODE_NAME}: audio_weight, text_weight and video_weight are all 0. Set at least "
                             f"one above 0, or set routing_percent to 0 to route nothing.")
        h3_stripe.blocks_of(model)
        problem = h3_stripe.kernel_problem()
        if problem is not None:
            raise ValueError(f"{NODE_NAME} cannot run on this machine: {problem}.")
        deps.require("triton", feature="features.triton")
        patched = h3_stripe.patch(model, int(stripes), int(window), float(routing_percent) / 100.0,
                                  float(anchor_percent) / 100.0, weights, float(start_percent), float(end_percent))
        report = h3_stripe.describe(int(stripes), int(window), float(routing_percent) / 100.0,
                                    float(anchor_percent) / 100.0, weights, float(start_percent), float(end_percent))
        return io.NodeOutput(patched, report)
