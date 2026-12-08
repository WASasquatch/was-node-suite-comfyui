"""A clip's first frame held at the start of every later window of a MiniMax H3 extend loop."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log

logger = log.get_logger("nodes.h3_anchor_frame")

NODE_NAME = "H3 Anchor Frame"

BLOCKS_DEFAULT = "31-33, 36-44, 47"


class H3AnchorFrame(io.ComfyNode):
    """Hold the clip's first frame at the start of each later extend-loop window."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3AnchorFrame",
            display_name=NODE_NAME,
            search_aliases=["WASH3AnchorFrame", NODE_NAME, "keystone", "anchor", "drift", "extend loop",
                            "minimax h3"],
            category="WAS Suite/Latent/Video",
            description=(
                "Hold the clip's first frame at the start of every later window of a MiniMax H3 extend "
                "loop and draw attention toward it, so each new piece keeps the opening's cast, look and "
                "light. Place it between H3 Extend Window or H3 Pin Video and the sampler, and feed the "
                "guider its model."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The MiniMax H3 model this pass samples with, after any patch."),
                io.Latent.Input(
                    "window",
                    tooltip="The window this pass samples, from H3 Extend Window or H3 Pin Video.",
                ),
                io.Latent.Input(
                    "clip",
                    tooltip="The clip so far, the latent H3 Extend Window continues, from the loop's value.",
                ),
                io.Float.Input(
                    "anchor_attention",
                    default=20.0,
                    min=1.0,
                    max=100.0,
                    step=0.5,
                    tooltip=(
                        "Weight on the anchor frame against the carried frames: `1` = frame held only; "
                        "`20` = default, a strong pull toward the opening's look; `10` = gentler."
                    ),
                ),
                io.String.Input(
                    "blocks",
                    default=BLOCKS_DEFAULT,
                    advanced=True,
                    tooltip="Blocks the attention weight acts in, as `31-33, 36-44, 47`, the blocks that carry light.",
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model", tooltip="The model drawing attention to the anchor, for the guider."),
                io.Latent.Output(display_name="window", tooltip="The window with the anchor in its first row, for the sampler."),
                io.String.Output(display_name="report", tooltip="What the pass anchored, or that it passed through."),
            ],
        )

    @classmethod
    def execute(cls, model, window, clip, anchor_attention=20.0, blocks=BLOCKS_DEFAULT) -> io.NodeOutput:
        """Place the anchor and patch the model.

        Raises:
            ValueError: A latent is not MiniMax H3, or ``blocks`` names a block the model lacks.
        """
        from ...modules.sampling import h3_anchor

        patched, held, report = h3_anchor.anchored(model, window, clip, float(anchor_attention), str(blocks))
        logger.info("%s: %s", NODE_NAME, report)
        return io.NodeOutput(patched, held, report)
