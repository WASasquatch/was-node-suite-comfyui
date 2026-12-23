"""Carry Ref2VA's reference reading onto a MiniMax H3 fl2va transformer from a patch file, after
DopeRef by Dopamine (CCP6)."""

from __future__ import annotations

import os

from comfy_api.latest import io

from ...modules import log
from ...modules.interface import run_result
from ...modules.io import picker

logger = log.get_logger("nodes.h3_ref2va_patch")

NODE_NAME = "H3 Ref2VA Patch"

#: The model folder patch files are listed from.
FOLDER = "model_patches"

#: Shown when the folder holds no file.
NONE_OPTION = "None"

_CACHE: dict = {}


def patch_names() -> list[str]:
    """The model patch files ComfyUI lists, Ref2VA patches first."""
    import folder_paths

    names = list(folder_paths.get_filename_list(FOLDER))
    names.sort(key=lambda name: ("ref2va_patch" not in name.lower(), name.lower()))
    return names or [NONE_OPTION]


def _patch(path: str):
    """A patch file's tensors and metadata, read once per path and modification time."""
    from ...modules.model import h3_ref2va_patch

    stamp = (path, os.path.getmtime(path))
    if _CACHE.get("stamp") != stamp:
        _CACHE.clear()
        _CACHE["data"] = h3_ref2va_patch.load(path)
        _CACHE["stamp"] = stamp
    return _CACHE["data"]


class H3Ref2VAPatch(io.ComfyNode):
    """Turn MiniMax H3 fl2va into a Ref2VA-reading model from a patch file."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        names = patch_names()
        return io.Schema(
            node_id="WASH3Ref2VAPatch",
            display_name=NODE_NAME,
            search_aliases=[
                "WASH3Ref2VAPatch", NODE_NAME,
                "doperef",
                "ref2va patch",
                "fl2va",
                "ref2va",
                "minimax h3",
                "reference",
                "model patch",
            ],
            category="WAS Suite/Sampling",
            description=(
                "Turn a MiniMax H3 fl2va transformer into one that reads <Picture>, <Video> and "
                "audio references like Ref2VA while keeping fl2va's motion, from a patch file "
                "instead of a second checkpoint. The DopeRef patch reproduces "
                "Dopamine's DopeRef checkpoint exactly on the bf16 fl2va."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    tooltip=(
                        "MiniMax H3 fl2va from Load Diffusion Model, pruned or not, bf16, int8 "
                        "or w6a8. Add LoRAs after this node so they apply on the patched weights."
                    ),
                ),
                picker.path_input(io.Combo.Input(
                    "patch_name",
                    options=names,
                    default=names[0],
                    tooltip=(
                        "Patch in models/model_patches, such as "
                        "`minimax_h3_ref2va_patch_doperef.safetensors`."
                    ),
                ), model=True),
                io.Float.Input(
                    "strength",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=(
                        "`1.0` = the patched model as built; `0.5` = halfway between fl2va and it; "
                        "`0` = fl2va unchanged."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(
                    display_name="model",
                    tooltip="The fl2va transformer reading references as Ref2VA does.",
                ),
            ],
        )

    @classmethod
    def execute(cls, model, patch_name=NONE_OPTION, strength=1.0) -> io.NodeOutput:
        """Apply the patch.

        Raises:
            ValueError: No patch is picked, the file is not a Ref2VA patch, or the model is not
                an fl2va MiniMax H3 transformer.
            PathNotAllowed: A wired patch path lies outside the model patch folders.
        """
        import folder_paths

        from ...modules.model import h3_ref2va_patch

        patch_name = picker.model_name(patch_name, (FOLDER,))
        if not patch_name or patch_name == NONE_OPTION:
            raise ValueError(
                f"{NODE_NAME} has no patch to apply. Put a Ref2VA patch such as "
                "minimax_h3_ref2va_patch_doperef.safetensors in ComfyUI/models/model_patches "
                "and refresh the node definitions"
            )
        tensors, meta = _patch(folder_paths.get_full_path_or_raise(FOLDER, patch_name))
        patched, info = h3_ref2va_patch.apply(model, tensors, meta, float(strength))
        shown = patch_name.replace("\\", "/").rsplit("/", 1)[-1]
        base = info["base"]
        run_result.publish(
            summary=f"{info['recipe']} at {float(strength):g} on {base}",
            counts={
                "tensors": info["tensors"],
                "replaced M": round(info["replaced"] / 1e6, 1),
                "sparse M": round(info["sparse"] / 1e6, 1),
            },
            facts={
                "patch": shown,
                "base": base if info["to fl2va"] == 0 else f"{base}, {info['to fl2va']:.2%} from fl2va",
                "AdaLN": info["AdaLN"],
                **({"earlier patch": "replaced"} if info["replaced earlier patch"] else {}),
            },
        )
        logger.info("%s: %s at %s on %s", NODE_NAME, shown, strength, base)
        return io.NodeOutput(patched)
