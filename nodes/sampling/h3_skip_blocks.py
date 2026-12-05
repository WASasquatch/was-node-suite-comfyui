"""Skip MiniMax H3 transformer blocks in the low-noise steps."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.interface import run_result
from ...modules.sampling import h3_skip_blocks
from ...modules.sampling.h3_sparse_attention import blocks_of

NODE_NAME = "H3 Skip Blocks"


class H3SkipBlocks(io.ComfyNode):
    """Skip chosen MiniMax H3 blocks below a sigma."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3SkipBlocks",
            display_name=NODE_NAME,
            search_aliases=["WASH3SkipBlocks", NODE_NAME, "h3 block skip", "h3 upscale pass", "prune blocks"],
            category="WAS Suite/Sampling",
            description=(
                "Skips chosen MiniMax H3 or H3 Image transformer blocks in the low-noise steps, where they barely "
                "change the picture, so an upscale or refine pass computes less. Steps above below_sigma run "
                "every block."
            ),
            inputs=[
                io.Model.Input("model", tooltip="A MiniMax H3 or H3 Image model."),
                io.String.Input("blocks", default="",
                                tooltip="Blocks to skip, counting from 0: `2-18` = a range; `3, 7, 9` = a list; "
                                        "empty = none."),
                io.Float.Input("below_sigma", default=0.55, min=0.0, max=1.0, step=0.01,
                               tooltip="Highest sigma the blocks are skipped at: `0.55` = default, the last two "
                                       "H3 Image steps (0.53 and 0.23); `1.0` = every step."),
            ],
            outputs=[io.Model.Output(tooltip="The model, skipping those blocks below below_sigma.")],
        )

    @classmethod
    def execute(cls, model, blocks="", below_sigma=0.55) -> io.NodeOutput:
        """Patch the model and report what is skipped.

        Raises:
            ValueError: The model is not MiniMax H3, or a block number lies outside it.
        """
        count = len(blocks_of(model))
        chosen = h3_skip_blocks.parse_blocks(blocks, count)
        patched = h3_skip_blocks.skip(model, chosen, below_sigma) if chosen else model
        run_result.publish(
            summary=f"{len(chosen)} of {count} blocks skipped at sigma {below_sigma:g} and below",
            counts={"skipped": len(chosen), "running": count - len(chosen)},
            facts={"blocks": ", ".join(str(index) for index in chosen) or "none"},
        )
        return io.NodeOutput(patched)
