"""Loading image upscale models, SPAN-F included."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.interface import run_result
from ...modules.io import picker

NODE_NAME = "Upscale Model Loader"

#: Model folder the menu lists.
FOLDER = "upscale_models"

#: Shown in the file list when the upscale_models folders hold nothing.
NO_FILE = "put an upscale model in models/upscale_models"


def upscale_model_names() -> list[str]:
    """The upscale models this install offers."""
    import folder_paths

    return folder_paths.get_filename_list(FOLDER)


def load(model_name: str):
    """Load the upscale model a menu entry or wired path names, and report it on the node.

    Returns:
        The loaded ``UPSCALE_MODEL``.

    Raises:
        ValueError: No file is chosen, or the file holds no single-picture upscale model.
        PathNotAllowed: A wired path lies outside the upscale_models folders.
    """
    import os

    import folder_paths

    from ...modules.model import upscale_models

    model_name = picker.model_name(model_name, (FOLDER,))
    if not model_name or model_name == NO_FILE:
        raise ValueError(
            f"{NODE_NAME} has no file to load. Put an upscale model in ComfyUI/models/upscale_models, "
            f"then refresh the node list."
        )
    path = folder_paths.get_full_path_or_raise(FOLDER, model_name)
    model = upscale_models.load(path)
    folded = sum(1 for module in model.model.modules() if "forward" in vars(module))
    precisions = [name for name, held in (("fp16", model.supports_half), ("bf16", model.supports_bfloat16)) if held]
    facts = {
        "architecture": model.architecture.name,
        "half precision": ", ".join(precisions) or "32 bit float only",
    }
    if model.tags:
        facts["shape"] = ", ".join(str(tag) for tag in model.tags)
    if folded:
        facts["folded"] = f"{folded} convolutions, folded once at load"
    run_result.publish(
        status=run_result.OK,
        summary=f"{os.path.basename(model_name)} is a {model.scale}x {model.architecture.name} model",
        counts={
            "scale": int(model.scale),
            "parameters (M)": round(sum(value.numel() for value in model.model.parameters()) / 1e6, 3),
            "file (MB)": round(os.path.getsize(path) / 1e6, 2),
        },
        facts=facts,
    )
    return model


class WASUpscaleModelLoader(io.ComfyNode):
    """Load an image upscale model, SPAN-F included, with SPAN folded for speed."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        files = upscale_model_names()
        return io.Schema(
            node_id="WASUpscaleModelLoader",
            display_name=NODE_NAME,
            search_aliases=[
                "WASUpscaleModelLoader", NODE_NAME, "load upscale model", "span-f", "spanf", "span",
                "esrgan", "upscaler", "super resolution",
            ],
            category="WAS Suite/Loaders",
            description=(
                "Load an image upscale model for any node that takes UPSCALE_MODEL. Reads every file "
                "Load Upscale Model reads plus SPAN-F, and runs SPAN models faster with the same output. "
                "The panel shows the architecture, scale and size it found."
            ),
            inputs=[
                picker.path_input(io.Combo.Input(
                    "model_name",
                    options=files or [NO_FILE],
                    tooltip=(
                        "An upscale model in models/upscale_models, such as ESRGAN, SPAN, SPAN-F, DAT "
                        "or HAT. Its own scale, usually 2x or 4x, sets how much larger the result is."
                    ),
                ), model=True),
            ],
            outputs=[
                io.UpscaleModel.Output(
                    tooltip=(
                        "The loaded model, for Upscale Image (using Model), Tiled Image Upscale "
                        "(With Model) or Video Temporal Upscale."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(cls, model_name) -> io.NodeOutput:
        return io.NodeOutput(load(model_name))
