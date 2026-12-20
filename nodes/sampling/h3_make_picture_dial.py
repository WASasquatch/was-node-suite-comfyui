"""Make an H3 dial from two groups of pictures, read under one framing line."""

from __future__ import annotations

import re

from comfy_api.latest import io, ui

from ...modules.compat.types import DIAL
from ...modules.interface import run_result
from ...modules.sampling import h3_dials

DEFAULT_FRAMING = "A frame from a video."


class H3MakePictureDial(io.ComfyNode):
    """Turn two groups of pictures into a dial that steers MiniMax H3 from the first look toward the second."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3MakePictureDial",
            display_name="H3 Make Dial from Pictures",
            search_aliases=["WASH3MakePictureDial", "H3 Make Dial from Pictures", "picture dial", "dials",
                            "steering vector", "style dial", "minimax h3"],
            category="WAS Suite/Sampling",
            is_output_node=True,
            description=(
                "Make a MiniMax H3 dial from two groups of pictures, such as daylight shots against night shots or "
                "one art style against another: negative strength moves toward the first group, positive toward "
                "the second. Saves a file H3 Load Dial lists. The Dials idea is aimatlow's."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The MiniMax H3 model the dial is made for, after any LoRA."),
                io.Clip.Input("clip", tooltip="The MiniMax H3 text encoder, which reads pictures."),
                io.Image.Input("pictures_a", tooltip="The look negative strength moves toward: one picture or a batch."),
                io.Image.Input("pictures_b", tooltip="The look positive strength moves toward; as many as pictures_a pairs them by order."),
                io.String.Input(
                    "framing", multiline=True, default=DEFAULT_FRAMING,
                    tooltip="The line every picture is read under, as `A frame from a video.`; keep it free of the quality the pictures differ in.",
                ),
                io.Combo.Input(
                    "seam", options=list(h3_dials.SEAMS), default="post",
                    tooltip="`post` = after the token refiner, the most faithful; `pre` = condition_proj's bias, one strength for the whole run.",
                ),
                io.String.Input(
                    "name", default="my_picture_dial",
                    tooltip="Saved as `dials/<name>.safetensors` in the output folder, replacing one of that name: empty = not saved. Letters, digits, `_` and `-`.",
                ),
                io.String.Input("negative_label", default="", optional=True,
                                tooltip="What negative strength gives, as `daylight`; stored in the file."),
                io.String.Input("positive_label", default="", optional=True,
                                tooltip="What positive strength gives, as `night`; stored in the file."),
            ],
            outputs=[
                DIAL.Output(display_name="dial", tooltip="The dial, for H3 Apply Dial."),
                io.String.Output(display_name="report", tooltip="How many pictures each side held, their agreement and where the file went."),
            ],
        )

    @classmethod
    def execute(cls, model, clip, pictures_a, pictures_b, framing, seam, name, negative_label="",
                positive_label="") -> io.NodeOutput:
        """Read the pictures and build, and save, the dial."""
        import os

        import comfy.model_management
        import folder_paths

        from ...modules.util import sandbox

        name = (name or "").strip()
        if name and not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", name):
            raise ValueError("name may hold letters, digits, `_` and `-` only, up to 80 characters, as `my_dial`")
        info = {k: v for k, v in (("negative_label", negative_label), ("positive_label", positive_label)) if v}
        comfy.model_management.load_models_gpu([model])
        dial, report = h3_dials.make_picture_dial(model, clip, pictures_a, pictures_b, framing or DEFAULT_FRAMING,
                                                  seam, name, info or None)
        if name:
            folder = os.path.join(folder_paths.get_output_directory(), h3_dials.FOLDER)
            os.makedirs(folder, exist_ok=True)
            h3_dials.save_dial(dial, str(sandbox.resolve_write_file(folder, f"{name}.safetensors")))
            report += f"; saved as {h3_dials.FOLDER}/{name}.safetensors in the output folder"
        meta = dial["meta"]
        run_result.publish(
            summary=f"{meta['name']}, a {seam} seam dial from pictures",
            facts={"pictures": f"{pictures_a.shape[0]} against {pictures_b.shape[0]}",
                   "agreement": str(meta["pair_agreement_cos"]), "size": f"{float(dial['vec'].norm()):.1f}",
                   "saved": f"output/{h3_dials.FOLDER}/{name}.safetensors" if name else "not saved"},
        )
        return io.NodeOutput(dial, report, ui=ui.PreviewText(report))
