"""Loading the Kandinsky 6 video and sound transformer."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.interface import run_result
from ...modules.io import picker
from ...modules.model.kandinsky6 import model as kandinsky6

NODE_NAME = "Kandinsky 6 Model Loader"

#: Shown in the file list when the diffusion_models folders hold nothing.
NO_FILE = "put a Kandinsky 6 transformer in models/diffusion_models"


class Kandinsky6ModelLoader(io.ComfyNode):
    """Load a Kandinsky 6 Lite or Pro transformer as a MODEL."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        files, likely = kandinsky6.offered()
        return io.Schema(
            node_id="WASKandinsky6ModelLoader",
            display_name=NODE_NAME,
            search_aliases=[
                "WASKandinsky6ModelLoader", NODE_NAME,
                "kandinsky", "kandinsky 6", "k6", "load kandinsky", "video and sound",
            ],
            category="WAS Suite/Loaders",
            description=(
                "Load Kandinsky 6 Lite or Pro, the video model that makes sound with the picture, "
                "for KSampler with Empty Kandinsky 6 Latent or Kandinsky 6 Image To Video. The panel "
                "shows the file's size, its parameter count and how its weights are stored."
            ),
            inputs=[
                picker.path_input(io.Combo.Input(
                    "unet_name",
                    options=files or [NO_FILE],
                    default=likely,
                    tooltip=(
                        "A Kandinsky 6 transformer in models/diffusion_models: kandinsky6_lite_distill_5s_int8_convrot "
                        "(4.2 GB), kandinsky6_pro_distill_5s_w6a8 (29.4 GB), or Kandinsky Lab's own "
                        "diffusion_pytorch_model.safetensors."
                    ),
                ), model=True),
                io.Combo.Input(
                    "weight_dtype", options=list(kandinsky6.WEIGHT_DTYPES), default="default", advanced=True,
                    tooltip=(
                        "default = as stored; fp8_e4m3fn or fp8_e5m2 = store a bf16 file at 8 bits, half "
                        "the memory; fp8_e4m3fn_fast = also multiply at 8 bits on cards that can."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(
                    tooltip=(
                        "Kandinsky 6, for KSampler: euler, simple, cfg 1 and 10 steps for a distilled file; "
                        "cfg 5 and 50 steps for the others."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(cls, unet_name, weight_dtype="default") -> io.NodeOutput:
        """Load the transformer in ``unet_name``.

        Raises:
            ValueError: No file is chosen, or the file is not a Kandinsky 6 transformer.
            PathNotAllowed: A wired path lies outside the diffusion_models folders.
        """
        import os

        import comfy.utils
        import folder_paths

        unet_name = picker.model_name(unet_name, (kandinsky6.FOLDER,))
        if not unet_name or unet_name == NO_FILE:
            raise ValueError(
                f"{NODE_NAME} has no file to load. Put kandinsky6_lite_distill_5s_int8_convrot.safetensors "
                "or another Kandinsky 6 transformer in ComfyUI/models/diffusion_models, then refresh "
                "the node list."
            )
        path = folder_paths.get_full_path_or_raise(kandinsky6.FOLDER, unet_name)
        patcher = kandinsky6.load(path, weight_dtype)
        config = patcher.model.model_config.unet_config
        parameters = comfy.utils.calculate_parameters(patcher.model.diffusion_model.state_dict())
        run_result.publish(
            status=run_result.OK,
            summary=f"{os.path.basename(unet_name)} is ready",
            counts={
                "parameters (B)": round(parameters / 1e9, 2),
                "file (GB)": round(os.path.getsize(path) / 1e9, 2),
            },
            facts={
                "model": f"Kandinsky 6, {config.get('model_dim', 0)} wide",
                "storage": weight_dtype,
            },
        )
        return io.NodeOutput(patcher)
