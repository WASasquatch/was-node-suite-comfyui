"""Loading a Qwen4 MoE text encoder."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.interface import run_result
from ...modules.io import picker
from ...modules.model import qwen4

NODE_NAME = "Qwen4 Text Encoder Loader"

#: Shown in the file list when the text_encoders folders hold nothing.
NO_FILE = "put a Qwen4 text encoder in models/text_encoders"


class Qwen4TextEncoderLoader(io.ComfyNode):
    """Load a Qwen4-35B-A3B text encoder as a CLIP."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        files, likely = qwen4.offered()
        return io.Schema(
            node_id="WASQwen4TextEncoderLoader",
            display_name=NODE_NAME,
            search_aliases=[
                "WASQwen4TextEncoderLoader", NODE_NAME,
                "qwen4", "qwen 4", "qwen4 35b", "text encoder", "load clip",
            ],
            category="WAS Suite/Loaders",
            description=(
                "Load a Qwen4-35B-A3B text encoder as a CLIP for CLIP Text Encode, such as the one "
                "MiniMax H3 reads through a Plato's Key. It runs on 8 GB of VRAM, streamed through "
                "ComfyUI's memory management."
            ),
            inputs=[
                picker.path_input(io.Combo.Input(
                    "clip_name",
                    options=files or [NO_FILE],
                    default=likely,
                    tooltip=(
                        "A Qwen4 text encoder in models/text_encoders, such as "
                        "qwen4_35b_a3b_w4a8_gptq.safetensors (45.1 GB). A packed file loads with "
                        "Load Packed Text Encoder."
                    ),
                ), model=True),
                io.Combo.Input(
                    "device", options=["default", "cpu"], default="default", advanced=True,
                    tooltip="`default` = ComfyUI's choice; `cpu` = loaded and run on the CPU.",
                ),
            ],
            outputs=[
                io.Clip.Output(tooltip="The encoder, for CLIP Text Encode or Text Encoder Bridge."),
            ],
        )

    @classmethod
    def execute(cls, clip_name, device="default") -> io.NodeOutput:
        """Load the encoder in ``clip_name``.

        Raises:
            ValueError: No file is chosen, or the file is not a Qwen4 text encoder.
            PathNotAllowed: A wired path lies outside the text_encoders folders.
        """
        import os

        import folder_paths

        clip_name = picker.model_name(clip_name, (qwen4.FOLDER,))
        if not clip_name or clip_name == NO_FILE:
            raise ValueError(
                f"{NODE_NAME} has no file to load. Put qwen4_35b_a3b_w4a8_gptq.safetensors in "
                "ComfyUI/models/text_encoders, then refresh the node list."
            )
        path = folder_paths.get_full_path_or_raise(qwen4.FOLDER, clip_name)
        clip = qwen4.load_file(path, device)
        run_result.publish(
            status=run_result.OK,
            summary=f"{os.path.basename(clip_name)} is ready",
            counts={"file (GB)": round(os.path.getsize(path) / 1e9, 2)},
            facts={"model": "Qwen4-35B-A3B", "device": device},
        )
        return io.NodeOutput(clip)
