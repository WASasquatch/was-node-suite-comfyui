"""Measure a picture's fine detail as the Steppe hff value."""

from __future__ import annotations

from comfy_api.latest import io

from ....modules.interface import run_result
from ....modules.model import steppe_models

NODE_NAME = "Steppe Measure HFF"


class SteppeMeasureHFF(io.ComfyNode):
    """Measure the Steppe high frequency feature of an image batch."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSteppeMeasureHFF",
            display_name=NODE_NAME,
            search_aliases=["WASSteppeMeasureHFF", NODE_NAME, "SteppeMeasureHFF", "hff", "measure sharpness"],
            category="WAS Suite/Image/Analyze",
            description=(
                "Measures how much fine detail a picture or a batch of frames holds, as the 0 to 1 hff value Steppe "
                "Upscale Latent and Steppe Translate Latent take. Measure a reference at the size the result will "
                "have, to match its sharpness."
            ),
            inputs=[io.Image.Input("image", tooltip="The reference picture or frames, at the target size.")],
            outputs=[io.Float.Output(display_name="hff",
                                     tooltip="The batch's hff, 0 to 1: higher = more fine detail. Wire it into hff.")],
        )

    @classmethod
    def execute(cls, image) -> io.NodeOutput:
        """Measure the batch and report each frame's value."""
        value, frames = steppe_models.measure_hff(image)
        run_result.publish(
            summary=f"hff {value:.3f} over {len(frames)} frame{'s' if len(frames) != 1 else ''}",
            counts={"hff": value, "lowest": min(frames), "highest": max(frames)},
            facts={"size": f"{int(image.shape[2])} x {int(image.shape[1])}"},
        )
        return io.NodeOutput(value)
