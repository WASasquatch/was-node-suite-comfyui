"""Loading a PTD step-adapter file for H3 PTD Patch."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.interface import run_result
from ...modules.model import ptd

NODE_NAME = "Load PTD Patch"

#: Shown in the file list when neither folder holds a PTD file.
NO_FILE = "put a PTD file in models/ptd"


class LoadPTDPatch(io.ComfyNode):
    """Load a PTD file as a model patch for H3 PTD Patch."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        files = ptd.names()
        return io.Schema(
            node_id="WASLoadPTDPatch",
            display_name=NODE_NAME,
            search_aliases=[
                "WASLoadPTDPatch", NODE_NAME,
                "ptd", "pikatd", "parametric trajectory distillation", "load model patch",
                "few step", "minimax h3",
            ],
            category="WAS Suite/Loaders",
            description=(
                "Load a PTD or PikaTD file, the step adapters that make MiniMax H3 generate in 4 to "
                "8 steps, for H3 PTD Patch. The menu lists only PTD files, from models/ptd and "
                "models/model_patches."
            ),
            inputs=[
                io.Combo.Input(
                    "name",
                    options=files or [NO_FILE],
                    tooltip=(
                        "A PTD file: ptd_h3_4step_int8 or ptd_h3_ref2va_4step_int8 (EPFL), or "
                        "pika_h3_flex_td_4step_s050 (PikaTD), from ComfyUI/models/ptd or "
                        "ComfyUI/models/model_patches."
                    ),
                ),
            ],
            outputs=[
                io.ModelPatch.Output(tooltip="The file's step adapters and heads, for H3 PTD Patch."),
            ],
        )

    @classmethod
    def execute(cls, name) -> io.NodeOutput:
        """Load the PTD file ``name``.

        Raises:
            ValueError: No file is chosen, or the file is not a PTD release.
            FileNotFoundError: Neither folder holds it.
        """
        import os

        if not name or name == NO_FILE:
            raise ValueError(
                f"{NODE_NAME} has no file to load. Put a PTD file such as ptd_h3_4step_int8.safetensors "
                "in ComfyUI/models/ptd, then refresh the node list."
            )
        path = ptd.path_of(name)
        if not ptd.is_ptd_file(path):
            raise ValueError(
                f"{name} is not a PTD release. Load it with Load Model Patch, or pick a PTD file such "
                "as ptd_h3_4step_int8.safetensors."
            )
        patch = ptd.load(path)
        bank = patch.model
        run_result.publish(
            status=run_result.OK,
            summary=f"{os.path.basename(name)}: {bank.hops} steps",
            counts={"steps": int(bank.hops), "file (GB)": round(os.path.getsize(path) / 1e9, 2)},
            facts={key: value for key, value in ptd.describe(bank).items() if key in ("release", "sigmas", "adapters")},
        )
        return io.NodeOutput(patch)
