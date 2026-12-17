"""YuNet face detection model loading."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import YUNET_MODEL
from ...modules.model import yunet

REQUIRES = "yunet"


class YuNetModelLoader(io.ComfyNode):
    """Open the YuNet detector for Image Crop Face (YuNet)."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASYuNetModelLoader",
            display_name="YuNet Track Model Loader",
            search_aliases=[
                "WASYuNetModelLoader",
                "YuNet Model Loader",
                "yunet",
                "face detection",
                "face detector",
            ],
            category="WAS Suite/Loaders",
            description=(
                "Load the YuNet face detector, which finds faces with their eyes, nose and mouth, "
                "for Image Crop Face (YuNet) and for locking Video Track Crop and Video Track Paste "
                "onto a face. The weights ship with the pack, so there is nothing to download or "
                "install, and it runs on whatever device ComfyUI is using."
            ),
            inputs=[],
            outputs=[
                YUNET_MODEL.Output(
                    display_name="yunet_model",
                    tooltip=(
                        "The loaded detector, for Image Crop Face (YuNet)'s yunet_model and the "
                        "face_model of Video Track Crop and Video Track Paste."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(cls) -> io.NodeOutput:
        """Answer the detector, built once and kept for the process."""
        return io.NodeOutput(yunet.load())
