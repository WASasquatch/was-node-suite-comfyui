"""Make an H3 dial, a steering direction for MiniMax H3, from prompt pairs."""

from __future__ import annotations

import re

from comfy_api.latest import io, ui

from ...modules.compat.types import DIAL
from ...modules.interface import run_result
from ...modules.sampling import h3_dials

DEFAULT_PAIRS = (
    "{subject} stands perfectly still. ||| {subject} moves quickly and energetically across the scene.\n"
    "{subject} waits without moving at all. ||| {subject} rushes about in constant motion."
)
DEFAULT_SUBJECTS = "A young woman\nAn old man\nA small dog\nA horse"


class H3MakeDial(io.ComfyNode):
    """Turn prompt pairs into a dial that steers MiniMax H3 like a strength slider."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3MakeDial",
            display_name="H3 Make Dial",
            search_aliases=["WASH3MakeDial", "H3 Make Dial", "dials", "steering vector", "concept slider",
                            "minimax h3", "make dial"],
            category="WAS Suite/Sampling",
            is_output_node=True,
            description=(
                "Make a dial for MiniMax H3 from prompt pairs that differ in one quality, such as still against "
                "running: a slider that moves every generation toward one side or the other. The Dials idea is "
                "aimatlow's."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The MiniMax H3 model the dial is made for, after any LoRA."),
                io.Clip.Input("clip", tooltip="The MiniMax H3 text encoder."),
                io.String.Input(
                    "pairs", multiline=True, default=DEFAULT_PAIRS,
                    tooltip=(
                        "One pair per line, `A ||| B`, identical but for the quality: `-` strength moves toward A, "
                        "`+` toward B. `:: 2` weights a pair; `! A ||| B` holds a quality; `+1 text` / `-1 text` "
                        "form two sets; `(words:1.5)` weights words."
                    ),
                ),
                io.String.Input(
                    "subjects", multiline=True, default=DEFAULT_SUBJECTS,
                    tooltip="One subject per line, put in place of `{subject}`; varied subjects cancel out and leave the quality.",
                ),
                io.Combo.Input(
                    "seam", options=list(h3_dials.SEAMS), default="post",
                    tooltip=(
                        "Where the dial is added: `post` = after H3's token refiner, where the model reads the prompt, "
                        "the most faithful; `pre` = before it, which washes the prompt out above about 1."
                    ),
                ),
                io.Boolean.Input(
                    "debias", default=True,
                    tooltip="`true` = remove the directions any extra wording adds, so the dial moves only its quality.",
                ),
                io.Int.Input(
                    "nuisance_dims", default=3, min=0, max=8,
                    tooltip="How many of those wording directions are removed: `3` = default; `0` = none.",
                ),
                io.String.Input(
                    "name", default="my_dial",
                    tooltip="Saved as `dials/<name>.safetensors` in the output folder, replacing one of that name: empty = not saved. Letters, digits, `_` and `-`.",
                ),
                io.String.Input("negative_label", default="", optional=True,
                                tooltip="What negative strength gives, as `still`; stored in the file."),
                io.String.Input("positive_label", default="", optional=True,
                                tooltip="What positive strength gives, as `lively`; stored in the file."),
                io.String.Input("description", default="", optional=True, multiline=True,
                                tooltip="What the dial does, as `plain light to glowing neon`; stored in the file for H3 Load Dial."),
                io.Float.Input("useful", default=0.0, min=0.0, max=20.0, step=0.05, optional=True,
                               tooltip="The strength that gives a clear, clean change, as `2.5`; stored in the file. `0` = not stated."),
                io.Float.Input("overcook", default=0.0, min=0.0, max=20.0, step=0.05, optional=True,
                               tooltip="The strength where pictures start to break, as `4.0`; stored in the file. `0` = not stated."),
            ],
            outputs=[
                DIAL.Output(display_name="dial", tooltip="The dial, for H3 Apply Dial."),
                io.String.Output(display_name="report", tooltip="Pair agreement, the wording removed and where the file went."),
            ],
        )

    @classmethod
    def execute(cls, model, clip, pairs, subjects, seam, debias, nuisance_dims, name, negative_label="",
                positive_label="", description="", useful=0.0, overcook=0.0) -> io.NodeOutput:
        """Encode the pairs and build, and save, the dial."""
        import os

        import comfy.model_management
        import folder_paths

        from ...modules.util import sandbox

        name = (name or "").strip()
        if name and not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", name):
            raise ValueError("name may hold letters, digits, `_` and `-` only, up to 80 characters, as `my_dial`")
        info = {k: v for k, v in (("negative_label", negative_label), ("positive_label", positive_label),
                                  ("description", description)) if v}
        info.update({k: float(v) for k, v in (("useful", useful), ("overcook", overcook)) if float(v or 0) > 0})
        comfy.model_management.load_models_gpu([model])
        dial, report = h3_dials.make_dial(model, clip, pairs, subjects, seam, bool(debias), int(nuisance_dims),
                                          name, info or None)
        if name:
            folder = os.path.join(folder_paths.get_output_directory(), h3_dials.FOLDER)
            os.makedirs(folder, exist_ok=True)
            target = str(sandbox.resolve_write_file(folder, f"{name}.safetensors"))
            h3_dials.save_dial(dial, target)
            report += f"; saved as {h3_dials.FOLDER}/{name}.safetensors in the output folder"
        meta = dial["meta"]
        run_result.publish(
            summary=f"{meta['name']}, a {seam} seam dial from {meta['n_pairs']} pair(s)",
            facts={"agreement": f"{meta['pair_agreement_cos']} (above 0.6 is a clean direction)",
                   "wording removed": str(meta["debias_removed"]), "size": f"{float(dial['vec'].norm()):.1f}",
                   "saved": f"output/{h3_dials.FOLDER}/{name}.safetensors" if name else "not saved"},
        )
        return io.NodeOutput(dial, report, ui=ui.PreviewText(report))
