"""H3 DiT Recur: MiniMax H3's text refiner and the text rows of chosen blocks run several times."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.model import h3_dit_recur
from ...modules.sampling.h3_sparse_attention import blocks_of

NODE_NAME = "H3 DiT Recur"

PRESETS = {
    "early (4-7)": "4-7",
    "early middle (12-15)": "12-15",
    "middle (20-23)": "20-23",
    "late middle (28-31)": "28-31",
    "late (36-39)": "36-39",
    "last (44-47)": "44-47",
    "early and middle (4-7, 20-23)": "4-7, 20-23",
}


class H3DiTRecur(io.ComfyNode):
    """Loop MiniMax H3's text refiner and the prompt's rows in chosen DiT blocks."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3DiTRecur",
            display_name=NODE_NAME,
            search_aliases=["WASH3DiTRecur", NODE_NAME, "DiT Recur", "H3 DiT Loop", "recurrence", "reread prompt"],
            category="WAS Suite/Sampling",
            description=(
                "Gives MiniMax H3 more passes over the prompt inside the video model: its text refiner runs "
                "several times, and the prompt's rows in chosen blocks reread the scene several times on the "
                "early steps before the picture is updated."
            ),
            inputs=[
                io.Model.Input("model", tooltip="A MiniMax H3 or H3 Image model."),
                io.Int.Input("refiner_loops", default=3, min=1, max=16,
                             tooltip="Passes over the text refiner, once per render: 1 = off; 3 = two extra."),
                io.DynamicCombo.Input(
                    "blocks",
                    options=[io.DynamicCombo.Option(key=preset, inputs=[]) for preset in PRESETS] + [
                        io.DynamicCombo.Option(key="none", inputs=[]),
                        io.DynamicCombo.Option(key="manual", inputs=[
                            io.String.Input("ranges", default="4-7",
                                            tooltip="Blocks whose prompt rows loop, counted from 0, each range "
                                                    "looped on its own: `4-7` = one range; `4-7, 20-23` = two; "
                                                    "`12` = one block."),
                        ]),
                    ],
                    tooltip="Blocks of the 50 whose prompt rows loop, counted from 0: each preset names its "
                            "range; none = refiner only; manual = type blocks and ranges.",
                ),
                io.Int.Input("block_loops", default=3, min=1, max=16,
                             tooltip="Passes over each block range per step: 1 = off; 3 = two extra, each about "
                                     "as costly as running the range again."),
                io.Float.Input("early_share", default=0.34, min=0.0, max=1.0, step=0.01,
                               tooltip="Share of the steps, from the first, the blocks loop on: 0.34 = the first "
                                       "third, where the layout is set; 1 = every step."),
            ],
            outputs=[io.Model.Output(tooltip="The model with the loops applied.")],
        )

    @classmethod
    def execute(cls, model, refiner_loops=3, blocks=None, block_loops=3, early_share=0.34) -> io.NodeOutput:
        """Patch the model with the loops.

        Args:
            model: A MiniMax H3 model.
            refiner_loops: Passes over the text refiner.
            blocks: The preset picked, with ``ranges`` when it is ``manual``.
            block_loops: Passes over each block range.
            early_share: Share of the steps the block ranges loop on.

        Returns:
            The patched model.

        Raises:
            ValueError: The model is not MiniMax H3, or a block range lies outside it.
        """
        count = len(blocks_of(model))
        first = next(iter(PRESETS))
        choice = blocks if isinstance(blocks, dict) else {"blocks": str(blocks or first)}
        key = str(choice.get("blocks", first))
        text = str(choice.get("ranges", "")) if key == "manual" else PRESETS.get(key, "")
        ranges = h3_dit_recur.parse_ranges(text, count) if text.strip() else []
        return io.NodeOutput(h3_dit_recur.loop(model, refiner_loops, ranges, block_loops, early_share))
