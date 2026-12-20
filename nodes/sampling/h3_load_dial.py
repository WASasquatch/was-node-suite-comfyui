"""Load an H3 dial file."""

from __future__ import annotations

import json

from comfy_api.latest import io, ui

from ...modules.compat.types import DIAL
from ...modules.interface import run_result
from ...modules.sampling import h3_dials


class H3LoadDial(io.ComfyNode):
    """Read a dial file from the dials folders or the output folder's dials folder."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3LoadDial",
            display_name="H3 Load Dial",
            search_aliases=["WASH3LoadDial", "H3 Load Dial", "dials", "load dial", "steering vector", "minimax h3"],
            category="WAS Suite/Sampling",
            is_output_node=True,
            description=(
                "Load a dial for MiniMax H3 from ComfyUI/models/dials or a dials folder inside loras, such as the "
                "H3-Dials library, or one H3 Make Dial saved. The panel shows what its two sides give and its useful "
                "strength."
            ),
            inputs=[
                io.Combo.Input(
                    "dial", options=h3_dials.dial_files(),
                    tooltip=(
                        "The dial file: `name.safetensors` from models/dials or loras/dials; `name.safetensors [output]` "
                        "from the output folder's dials folder, where H3 Make Dial saves."
                    ),
                ),
            ],
            outputs=[
                DIAL.Output(display_name="dial", tooltip="The dial, for H3 Apply Dial."),
                io.String.Output(display_name="info", tooltip="What the dial does, its labels, strengths and how it was made."),
            ],
        )

    @classmethod
    def execute(cls, dial) -> io.NodeOutput:
        """Read the file and describe the dial."""
        loaded = h3_dials.load_dial(h3_dials.dial_path(dial))
        meta = loaded["meta"]
        info = {}
        try:
            info = json.loads(meta.get("dial_info") or "{}")
        except ValueError:
            info = {}
        lines = [f"{meta.get('name')}: {loaded['mode']} seam, size {float(loaded['vec'].norm()):.1f}, "
                 f"{meta.get('n_pairs', '?')} pairs, agreement {meta.get('pair_agreement_cos', '?')}"]
        if info.get("negative_label") or info.get("positive_label"):
            lines.append(f"- gives {info.get('negative_label') or '?'}; + gives {info.get('positive_label') or '?'}")
        if info.get("useful") or info.get("overcook"):
            lines.append(f"useful about {info.get('useful', '?')}, overcooks near {info.get('overcook', '?')}")
        if info.get("description"):
            lines.append(str(info["description"]))
        text = "\n".join(lines)
        facts = {"seam": loaded["mode"], "size": f"{float(loaded['vec'].norm()):.1f}",
                 "pairs": str(meta.get("n_pairs", "?")), "agreement": str(meta.get("pair_agreement_cos", "?"))}
        for key, label in (("negative_label", "- gives"), ("positive_label", "+ gives"), ("useful", "useful"),
                           ("overcook", "overcooks"), ("description", "about")):
            if info.get(key):
                facts[label] = str(info[key])
        run_result.publish(summary=f"{meta.get('name')}, a {loaded['mode']} seam dial", facts=facts)
        return io.NodeOutput(loaded, text, ui=ui.PreviewText(text))
