"""Block Residual Cache: sampling steps that run only the first and last blocks of the model."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.log import get_logger
from ...modules.model import block_residual

logger = get_logger("nodes.sampling.block_residual_cache")

NODE_NAME = "Block Residual Cache"


class BlockResidualCache(io.ComfyNode):
    """Reuse the middle blocks' contribution on steps where the first blocks barely change."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASBlockResidualCache",
            display_name=NODE_NAME,
            search_aliases=[
                "WASBlockResidualCache",
                NODE_NAME,
                "step cache",
                "first block cache",
                "sampling speedup",
                "low vram cache",
            ],
            category="WAS Suite/Sampling",
            description=(
                "Make MiniMax H3 sampling faster by running only the model's first and last blocks on "
                "steps where its first blocks barely changed, adding back what the middle blocks did "
                "on the last full step. The saved middle waits in system memory, so 8 GB cards hold "
                "nothing extra between steps."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip=(
                        "The MiniMax H3 model to sample, after LoRAs and every other patch that "
                        "replaces blocks, so this node comes last."
                    ),
                ),
                io.Float.Input(
                    "threshold", default=0.12, min=0.0, max=2.0, step=0.01,
                    tooltip=(
                        "Change of the first blocks' output, added up since the middle last ran, under "
                        "which a step reuses it: 0 = never reuse; 0.12 = default; 0.3 = fastest, softer."
                    ),
                ),
                io.Int.Input(
                    "max_skip", default=3, min=1, max=10,
                    tooltip=(
                        "Most steps in a row that reuse the middle blocks: 3; 1 or 2 for fast motion, "
                        "more for slow scenes at many steps."
                    ),
                ),
                io.Int.Input(
                    "head_blocks", default=1, min=1, max=8, optional=True, advanced=True,
                    tooltip=(
                        "Blocks run on every step before the reused middle: 1 = fastest; 2 or 3 follow "
                        "the picture more closely."
                    ),
                ),
                io.Int.Input(
                    "tail_blocks", default=2, min=0, max=8, optional=True, advanced=True,
                    tooltip=(
                        "Blocks run on every step after the reused middle: 2 = default; 0 = only the "
                        "first blocks run; 4 keeps more fine detail."
                    ),
                ),
                io.Float.Input(
                    "start_percent", default=0.15, min=0.0, max=1.0, step=0.01, optional=True, advanced=True,
                    tooltip=(
                        "Sampling percent before which every step runs every block: 0.15 = the first 15%, "
                        "where composition forms; 0 = fastest, the picture may compose differently."
                    ),
                ),
                io.Float.Input(
                    "end_percent", default=0.9, min=0.0, max=1.0, step=0.01, optional=True, advanced=True,
                    tooltip=(
                        "Sampling percent from which every step runs every block: 0.9 = the last tenth; "
                        "1 = the threshold decides to the end. The final step always runs."
                    ),
                ),
                io.Combo.Input(
                    "residual_device", options=list(block_residual.DEVICES),
                    default=block_residual.DEVICES[0], optional=True, advanced=True,
                    tooltip=(
                        "Where the middle blocks' contribution waits: `system memory` = pinned RAM, no "
                        "VRAM held; `gpu` = on the card, no copies, for 24 GB cards."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(
                    display_name="model",
                    tooltip="The model, sampling with reused middle blocks. Connect it to the sampler or guider.",
                ),
            ],
            hidden=[io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model, threshold=0.12, max_skip=3, head_blocks=1, tail_blocks=2, start_percent=0.15,
                end_percent=0.9, residual_device=block_residual.DEVICES[0]) -> io.NodeOutput:
        """Patch the model to reuse its middle blocks.

        Args:
            model: The model.
            threshold: Added-up change under which a step reuses the middle.
            max_skip: Most steps in a row that reuse it.
            head_blocks: Blocks run before the middle.
            tail_blocks: Blocks run after it.
            start_percent: Sampling percent before which every step runs every block.
            end_percent: Sampling percent from which every step runs every block.
            residual_device: Where the saved middle waits.

        Returns:
            The patched model.
        """
        settings = block_residual.Settings(
            threshold=float(threshold), max_skip=int(max_skip), head_blocks=int(head_blocks),
            tail_blocks=int(tail_blocks), start_percent=float(start_percent), end_percent=float(end_percent),
            residual_device=str(residual_device),
        )
        patched = block_residual.apply(model, settings, node_id=cls.hidden.unique_id)
        logger.info("%s: threshold %g, %d head and %d tail blocks, at most %d reused in a row, middle in %s",
                    NODE_NAME, settings.threshold, settings.head_blocks, settings.tail_blocks,
                    settings.max_skip, settings.residual_device)
        return io.NodeOutput(patched)
