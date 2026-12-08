"""Load the Unlimited-SVG model for Image to SVG."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import UNLIMITED_SVG_MODEL
from ...modules.interface import run_result
from ...modules.io import picker
from ...modules.model import model_directories, unlimited_svg

NODE_NAME = "Image to SVG Model Loader"


def _checkpoints() -> list[str]:
    """The checkpoint menu: files on disk, and the released name when it is not there yet."""
    model_directories(unlimited_svg.FOLDER)
    return unlimited_svg.offered()


class UnlimitedSVGLoader(io.ComfyNode):
    """Load an Unlimited-SVG checkpoint and its tokenizer."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASUnlimitedSVGLoader",
            display_name=NODE_NAME,
            search_aliases=["WASUnlimitedSVGLoader", NODE_NAME, "Unlimited-SVG Loader", "Unlimited SVG", "svg model",
                            "vectorize model"],
            category="WAS Suite/Loaders",
            description=(
                "Loads Unlimited-SVG, the model Image to SVG redraws pictures with as editable SVG. The checkpoint "
                "and its tokenizer.json are read from ComfyUI/models/svg, and download on first use with "
                "features.network on."
            ),
            inputs=[
                picker.path_input(io.Combo.Input(
                    "model_name",
                    options=_checkpoints(),
                    tooltip=(
                        "From ComfyUI/models/svg: `unlimited_svg_bf16.safetensors` = the released 6.7 GB checkpoint, "
                        "with tokenizer.json beside it. Fetched with features.network on."
                    ),
                ), model=True),
                io.Combo.Input(
                    "dtype",
                    options=list(unlimited_svg.DTYPES),
                    default="auto",
                    tooltip=(
                        "Weight type: `auto` = bfloat16 where the GPU computes in it, float32 otherwise; "
                        "`float16` = half the memory of float32 on a GPU without bfloat16."
                    ),
                ),
            ],
            outputs=[
                UNLIMITED_SVG_MODEL.Output(
                    display_name="model",
                    tooltip="The loaded model, for Image to SVG's model input.",
                ),
            ],
        )

    @classmethod
    def execute(cls, model_name, dtype="auto") -> io.NodeOutput:
        """Load the checkpoint and report what it is.

        Raises:
            ModelUnavailable: The checkpoint or its tokenizer is not on disk and could not be fetched.
            ValueError: The file is not an Unlimited-SVG checkpoint.
        """
        model_directories(unlimited_svg.FOLDER)
        loaded = unlimited_svg.load(picker.model_name(model_name, (unlimited_svg.FOLDER,)), dtype)
        facts = unlimited_svg.describe(loaded)
        run_result.publish(summary=f"Unlimited-SVG, {facts['parameters']} parameters, {facts['dtype']}", facts=facts)
        return io.NodeOutput(loaded)
