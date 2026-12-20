"""Combine two H3 dials into one, optionally taking the second's direction out of the first."""

from __future__ import annotations

import re

from comfy_api.latest import io, ui

from ...modules.compat.types import DIAL
from ...modules.interface import run_result
from ...modules.sampling import h3_dials


class H3CombineDials(io.ComfyNode):
    """Mix two dials into one new dial, and save it."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3CombineDials",
            display_name="H3 Combine Dials",
            search_aliases=["WASH3CombineDials", "H3 Combine Dials", "dials", "mix dials", "steering vector",
                            "minimax h3"],
            category="WAS Suite/Sampling",
            is_output_node=True,
            description=(
                "Mix two MiniMax H3 dials into one new dial, each at its own weight, optionally taking the second "
                "dial's direction out of the first so it no longer pulls that way. Saves it as a file H3 Load Dial "
                "lists."
            ),
            inputs=[
                DIAL.Input("dial_a", tooltip="The first dial, from H3 Load Dial or H3 Make Dial."),
                DIAL.Input("dial_b", tooltip="The second dial, at the same seam as the first."),
                io.Float.Input(
                    "weight_a", default=1.0, min=-20.0, max=20.0, step=0.05,
                    tooltip="Multiplier on the first dial: `1.0` = as made; `-1.0` = turned around.",
                ),
                io.Float.Input(
                    "weight_b", default=1.0, min=-20.0, max=20.0, step=0.05,
                    tooltip="Multiplier on the second dial: `1.0` = as made; `0.0` = left out, with orthogonalize = only a cleaned first dial.",
                ),
                io.Boolean.Input(
                    "orthogonalize", default=False,
                    tooltip="`false` = plain mix; `true` = the second dial's direction is taken out of the first before mixing.",
                ),
                io.String.Input(
                    "name", default="",
                    tooltip="Saved as `dials/<name>.safetensors` in the output folder, replacing one of that name: empty = not saved. Letters, digits, `_` and `-`.",
                ),
            ],
            outputs=[
                DIAL.Output(display_name="dial", tooltip="The combined dial, for H3 Apply Dial."),
                io.String.Output(display_name="report", tooltip="The mix, how far the two dials overlap and where the file went."),
            ],
        )

    @classmethod
    def execute(cls, dial_a, dial_b, weight_a, weight_b, orthogonalize, name) -> io.NodeOutput:
        """Mix the dials and save the result."""
        import os

        import folder_paths

        from ...modules.util import sandbox

        name = (name or "").strip()
        if name and not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", name):
            raise ValueError("name may hold letters, digits, `_` and `-` only, up to 80 characters, as `my_dial`")
        dial, report = h3_dials.combine(dial_a, dial_b, float(weight_a), float(weight_b), bool(orthogonalize), name)
        if name:
            folder = os.path.join(folder_paths.get_output_directory(), h3_dials.FOLDER)
            os.makedirs(folder, exist_ok=True)
            h3_dials.save_dial(dial, str(sandbox.resolve_write_file(folder, f"{name}.safetensors")))
            report += f"; saved as {h3_dials.FOLDER}/{name}.safetensors in the output folder"
        run_result.publish(
            summary=report.split(";")[0],
            facts={"size": f"{float(dial['vec'].norm()):.1f}", "seam": dial["mode"],
                   "saved": f"output/{h3_dials.FOLDER}/{name}.safetensors" if name else "not saved"},
        )
        return io.NodeOutput(dial, report, ui=ui.PreviewText(report))
