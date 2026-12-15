"""Apply any number of LoRAs to a model and CLIP from one growing list of rows."""

from __future__ import annotations

import os

from comfy_api.latest import io

from ....modules.compat.sockets import require_input
from ....modules.compat.types import LIST, LORA_STACK, NUMBER
from ....modules.io import picker
from ....modules.lora.runtime import APPLY_MODES, AXES as CURVE_AXES
from ....modules.log import get_logger
from ...legacy.loaders.lora_loader import NONE_OPTION, lora_names

logger = get_logger("nodes.extras.lora")

#: How many rows the node offers, and how many name outputs it answers. Neither a schema's
#: inputs nor its outputs can grow, so every row is declared up front and the interface draws
#: only as many as are in use. A row past this one is still counted into the joined names.
MAX_ROWS = 26

#: Tooltip on every row's switch. One wording for all of them: the row number is already on
#: the widget.
ROW_ON_TIP = (
    "Whether this row takes part. `true` applies it; `false` mutes it and keeps the file "
    "and the strength it was set to, so neither is typed again to bring it back."
)

#: Tooltip on every row's file widget.
ROW_NAME_TIP = (
    "LoRA file this row uses. `None` leaves the row empty, which counts the same as "
    "switching it off."
)

#: Tooltip on every row's strength widget.
ROW_WEIGHT_TIP = (
    "How strongly this row counts: 1.0 = as trained; below 1 weakens it; above 1 pushes past "
    "it; negative reverses it; 0 leaves the row out. A list, as Number Sequence's values, sets "
    "it per sampling step, times strength."
)

#: Tooltip on every row's curve widget, which the row's curve window edits.
ROW_CURVE_TIP = (
    "This row's strength over sampling progress, as the curve window writes it: points `x,y` on "
    "0 to 255, x from the first step to the last, y the share of the row's strength. Empty = "
    "default, flat at full strength."
)

#: Tooltip on every row's block weights widget, which the row's Blocks tab edits.
ROW_BLOCKS_TIP = (
    "This row's strength per model block, as the Blocks tab writes it: `blocks.0-9=0.5;"
    "final_layer=0`, a group, one index or a range, and a weight 0 to 2. Empty = default, every "
    "block at 1."
)

#: Tooltip carried by each per-row name output, filled in with that row's number.
NAME_TOOLTIP = (
    "File name of applied LoRA {slot}, without its folder or its extension, the same name "
    "that appears in the names output. Empty when the stack applies fewer LoRAs than that."
)


def _tensors_of(patch) -> list:
    """The tensors a loaded patch holds, from an adapter's weights or a ``(kind, values)`` pair."""
    values = getattr(patch, "weights", None)
    if values is None and isinstance(patch, tuple) and len(patch) == 2:
        values = patch[1]
    return [value for value in (values or ()) if hasattr(value, "shape")]


def name_slots(names: list[str]) -> list[str]:
    """The per-row name outputs, one string per slot.

    Args:
        names: The applied LoRA names, in the order they were applied.

    Returns:
        Exactly :data:`MAX_ROWS` strings, cut to that ceiling and padded with empty ones.
    """
    filled = list(names[:MAX_ROWS])
    return filled + [""] * (MAX_ROWS - len(filled))


class PowerLoraLoader(io.ComfyNode):
    """Stack several LoRAs onto a model in one node, each with its own strength and switch."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASPowerLoraLoader",
            display_name="Power LoRA Loader",
            search_aliases=[
                "WASPowerLoraLoader",
                "Power LoRA Loader",
                "power lora",
                "multi lora",
                "lora stack",
                "load loras",
            ],
            category="WAS Suite/LoRA",
            description=(
                "Apply any number of LoRAs and LoKrs in one node. Each row names a file, has a "
                "switch, a strength and a strength curve over sampling, and a list on a weight sets "
                "it per step. Layers where merging would lose the LoRA take it at run time. "
                "lora_stack hands the rows to Power LoRA Merger."
            ),
            inputs=[
                io.Model.Input(
                    "model",
                    optional=True,
                    tooltip=(
                        "The diffusion model the LoRAs are applied to, in row order. Needed "
                        "only where the model output is wired; lora_stack alone needs none."
                    ),
                ),
                io.Clip.Input(
                    "clip",
                    optional=True,
                    tooltip=(
                        "The text encoder the LoRAs are applied to. Optional: left "
                        "unconnected the model alone is patched, which is what a workflow "
                        "encoding its prompt elsewhere wants."
                    ),
                ),
                io.Boolean.Input(
                    "fuse",
                    default=False,
                    optional=True,
                    tooltip=(
                        "`false` = one patch per row; `true` = every row joined into one "
                        "patch, cheaper on a long stack, near-identical results within float "
                        "rounding. LoKr and other layers that cannot be joined apply on their "
                        "own at their row's strength."
                    ),
                ),
                io.MultiType.Input(
                    io.Float.Input(
                        "strength",
                        default=1.0,
                        min=-10.0,
                        max=10.0,
                        step=0.01,
                        optional=True,
                    ),
                    [io.Float, NUMBER, LIST],
                    optional=True,
                    tooltip=(
                        "Multiplies every row's strength; 1.0 leaves the rows as set. A list, as "
                        "Number Sequence's values, sets it per sampling step, stretched to fit; "
                        "the text encoder takes the first value and no curve."
                    ),
                ),
                io.Boolean.Input(
                    "lora_1_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_1", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_1_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_2_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_2", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_2_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_3_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_3", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_3_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_4_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_4", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_4_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_5_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_5", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_5_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_6_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_6", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_6_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_7_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_7", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_7_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_8_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_8", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_8_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_9_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_9", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_9_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_10_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_10", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_10_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_11_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_11", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_11_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_12_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_12", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_12_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_13_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_13", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_13_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_14_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_14", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_14_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_15_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_15", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_15_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_16_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_16", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_16_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_17_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_17", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_17_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_18_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_18", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_18_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_19_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_19", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_19_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_20_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_20", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_20_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_21_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_21", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_21_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_22_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_22", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_22_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_23_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_23", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_23_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_24_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_24", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_24_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_25_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_25", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_25_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Boolean.Input(
                    "lora_26_enabled", default=True, optional=True,
                    socketless=True, tooltip=ROW_ON_TIP,
                ),
                picker.path_input(io.Combo.Input(
                    "lora_26", options=lora_names(), default=NONE_OPTION,
                    optional=True, tooltip=ROW_NAME_TIP,
                ), model=True),
                io.MultiType.Input(
                    io.Float.Input("lora_26_weight", default=1.0, min=-10.0, max=10.0, step=0.01, optional=True),
                    [io.Float, NUMBER, LIST], optional=True, tooltip=ROW_WEIGHT_TIP,
                ),
                io.Combo.Input(
                    "apply_mode",
                    options=list(APPLY_MODES),
                    default=APPLY_MODES[0],
                    optional=True,
                    tooltip=(
                        "How LoRA layers are applied: `auto` = default, at run time where merging "
                        "would round away over 2% of the change, as on quantized models, else "
                        "merged; `run time` = every layer, as LoRAs are trained; `merged` = into "
                        "the weights, as ComfyUI does."
                    ),
                ),
                io.Combo.Input(
                    "curve_axis",
                    options=list(CURVE_AXES),
                    default=CURVE_AXES[0],
                    optional=True,
                    tooltip=(
                        "What a row's strength curve runs across: `steps` = default, the first "
                        "sampling step to the last; `noise level` = the model's noise range, as "
                        "ComfyUI's start and end percents count it."
                    ),
                ),
                io.String.Input(
                    "lora_1_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_2_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_3_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_4_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_5_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_6_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_7_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_8_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_9_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_10_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_11_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_12_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_13_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_14_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_15_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_16_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_17_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_18_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_19_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_20_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_21_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_22_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_23_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_24_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_25_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_26_curve", default="", optional=True, socketless=True,
                    tooltip=ROW_CURVE_TIP,
                ),
                io.String.Input(
                    "lora_1_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_2_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_3_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_4_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_5_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_6_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_7_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_8_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_9_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_10_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_11_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_12_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_13_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_14_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_15_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_16_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_17_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_18_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_19_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_20_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_21_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_22_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_23_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_24_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_25_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
                io.String.Input(
                    "lora_26_blocks", default="", optional=True, socketless=True,
                    tooltip=ROW_BLOCKS_TIP,
                ),
            ],
            outputs=[
                io.Model.Output(
                    display_name="model",
                    tooltip="The model with every switched-on row applied, in order.",
                ),
                io.Clip.Output(
                    display_name="clip",
                    tooltip=(
                        "The text encoder with the same rows applied. The input passes "
                        "through untouched when no CLIP was connected."
                    ),
                ),
                LORA_STACK.Output(
                    display_name="lora_stack",
                    tooltip=(
                        "The switched-on rows as a LoRA stack, each at its strength times "
                        "strength, a list counting at its first value, for the stack_data input "
                        "of Power LoRA Merger. Empty when every row is off."
                    ),
                ),
                io.String.Output(
                    display_name="names",
                    tooltip=(
                        "The LoRAs that were applied, one per line, as name and strength, or "
                        "under a list as name, `per step` and the strength at step 1. Empty when "
                        "every row is off."
                    ),
                ),
                # One per row, after the four fixed outputs: a link is kept by position.
                io.String.Output(display_name="name_1", tooltip=NAME_TOOLTIP.format(slot=1)),
                io.String.Output(display_name="name_2", tooltip=NAME_TOOLTIP.format(slot=2)),
                io.String.Output(display_name="name_3", tooltip=NAME_TOOLTIP.format(slot=3)),
                io.String.Output(display_name="name_4", tooltip=NAME_TOOLTIP.format(slot=4)),
                io.String.Output(display_name="name_5", tooltip=NAME_TOOLTIP.format(slot=5)),
                io.String.Output(display_name="name_6", tooltip=NAME_TOOLTIP.format(slot=6)),
                io.String.Output(display_name="name_7", tooltip=NAME_TOOLTIP.format(slot=7)),
                io.String.Output(display_name="name_8", tooltip=NAME_TOOLTIP.format(slot=8)),
                io.String.Output(display_name="name_9", tooltip=NAME_TOOLTIP.format(slot=9)),
                io.String.Output(display_name="name_10", tooltip=NAME_TOOLTIP.format(slot=10)),
                io.String.Output(display_name="name_11", tooltip=NAME_TOOLTIP.format(slot=11)),
                io.String.Output(display_name="name_12", tooltip=NAME_TOOLTIP.format(slot=12)),
                io.String.Output(display_name="name_13", tooltip=NAME_TOOLTIP.format(slot=13)),
                io.String.Output(display_name="name_14", tooltip=NAME_TOOLTIP.format(slot=14)),
                io.String.Output(display_name="name_15", tooltip=NAME_TOOLTIP.format(slot=15)),
                io.String.Output(display_name="name_16", tooltip=NAME_TOOLTIP.format(slot=16)),
                io.String.Output(display_name="name_17", tooltip=NAME_TOOLTIP.format(slot=17)),
                io.String.Output(display_name="name_18", tooltip=NAME_TOOLTIP.format(slot=18)),
                io.String.Output(display_name="name_19", tooltip=NAME_TOOLTIP.format(slot=19)),
                io.String.Output(display_name="name_20", tooltip=NAME_TOOLTIP.format(slot=20)),
                io.String.Output(display_name="name_21", tooltip=NAME_TOOLTIP.format(slot=21)),
                io.String.Output(display_name="name_22", tooltip=NAME_TOOLTIP.format(slot=22)),
                io.String.Output(display_name="name_23", tooltip=NAME_TOOLTIP.format(slot=23)),
                io.String.Output(display_name="name_24", tooltip=NAME_TOOLTIP.format(slot=24)),
                io.String.Output(display_name="name_25", tooltip=NAME_TOOLTIP.format(slot=25)),
                io.String.Output(display_name="name_26", tooltip=NAME_TOOLTIP.format(slot=26)),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, model=None, clip=None, fuse=False, strength=1.0, apply_mode=APPLY_MODES[0],
                curve_axis=CURVE_AXES[0], **rows) -> io.NodeOutput:
        """Apply every switched-on row.

        Args:
            model: The model to patch, or None where only the stack is read.
            clip: The text encoder to patch, or None to patch the model alone.
            fuse: Join the merged rows into one patch before applying, rather than one each.
            strength: Multiplier over every row's own strength, or a list of them, one per
                sampling step.
            apply_mode: One of ``APPLY_MODES``.
            curve_axis: One of ``CURVE_AXES``.
            rows: The row widgets the interface sends, read by ``rows_from_inputs``. A row's
                file may be a full path inside a LoRA folder, its weight a list, one per
                sampling step, and its curve the text the curve window writes.

        Returns:
            The patched model and CLIP, the LoRA stack, what was applied, and one name per row.

        Raises:
            ValueError: The model output is wired but nothing is connected to the model input,
                or a strength or weight list holds no number.
            PathNotAllowed: A row's file is a full path outside the LoRA folders.
        """
        import folder_paths

        from ....modules.lora import curve as lora_curve
        from ....modules.lora import rows as lora_rows
        from ....modules.lora import runtime
        from ....modules.lora import schedule as lora_schedule
        from ....modules.lora import stack as lora_stack
        from ...legacy.loaders.lora_loader import lora_state_dict

        if model is None and lora_stack.consumed(cls.hidden.prompt, cls.hidden.unique_id, 0):
            require_input(model, "Power LoRA Loader", "model", "model", "checkpoint loader", "MODEL")

        scale = lora_schedule.strength_list(strength) or [float(strength)]
        selected = lora_rows.rows_from_inputs(rows)
        weights = [lora_rows.weight_list(row.weight) for row in selected]
        timeline = runtime.Timeline(
            weights, scale, [lora_curve.points(row.curve) for row in selected], curve_axis)
        first = timeline.first()
        start = scale[0]

        # Every row at step 1, its curve aside: its first weight times the first strength.
        stack = [
            (row.lora, listed[0] * start, listed[0] * start)
            for row, listed in zip(selected, weights)
            if listed[0] * start != 0.0
        ]
        taking = [
            index for index in range(len(selected))
            if not timeline.steady(index) or first[index] != 0.0
        ]
        if not taking:
            logger.debug("no lora row is switched on, the model passes through")
            return io.NodeOutput(model, clip, [], "", *name_slots([]))

        names = [os.path.splitext(os.path.basename(selected[index].lora))[0] for index in taking]
        text = "\n".join(
            f"{name} per step, {first[index]:g} at step 1" if not timeline.steady(index)
            else f"{name} {first[index]:g}"
            for name, index in zip(names, taking)
        )
        if model is None:
            return io.NodeOutput(model, clip, stack, text, *name_slots(names))

        from pathlib import Path

        from ....modules.lora.output import header_metadata

        states, metadata = {}, {}
        for index in taking:
            name = selected[index].lora
            if name not in states:
                path = folder_paths.get_full_path_or_raise("loras", name)
                states[name] = lora_state_dict(path)
                metadata[name] = header_metadata(Path(path)) if path.lower().endswith(".safetensors") else None
        from ....modules.lora import blocks as lora_blocks

        rules = [lora_blocks.parse(selected[index].blocks) for index in taking]
        model, clip = cls.apply(
            model, clip, [states[selected[index].lora] for index in taking],
            runtime.Timeline([weights[index] for index in taking], scale,
                             [timeline.curves[index] for index in taking], curve_axis),
            apply_mode, fuse, names, [metadata[selected[index].lora] for index in taking], rules,
        )
        return io.NodeOutput(model, clip, stack, text, *name_slots(names))

    @staticmethod
    def apply(model, clip, states: list[dict], timeline, apply_mode: str, fuse: bool, names: list[str],
              metadata: list | None = None, rules: list | None = None):
        """Patch a model and text encoder with LoRAs, each at its own strength through a run.

        Args:
            model: The model to patch.
            clip: The text encoder to patch, or None.
            states: One LoRA state dict per row.
            timeline: The rows' strengths, a ``runtime.Timeline``.
            apply_mode: One of ``APPLY_MODES``.
            fuse: Join the merged rows into one patch before applying.
            names: One name per row, for messages.
            metadata: One safetensors metadata block per row, or None, read for an alpha.
            rules: One list of block rules per row, or None for every block at 1.

        Returns:
            The patched model and text encoder.
        """
        import comfy.lora
        import comfy.lora_convert

        from ....modules.lora import fit, h3, runtime
        from ....modules.model.fibo2 import model as fibo2

        first = timeline.first()
        unet_keys = comfy.lora.model_lora_keys_unet(model.model, {})
        clip_keys = comfy.lora.model_lora_keys_clip(clip.cond_stage_model, {}) if clip is not None else {}
        converted = [comfy.lora_convert.convert_lora(state) for state in states]
        maps = [unet_keys] * len(converted)
        if h3.is_h3(model):
            maps = []
            for index, state in enumerate(converted):
                state, extra, notes = h3.convert(model, state, (metadata or [None] * len(states))[index], names[index])
                converted[index] = state
                maps.append({**unet_keys, **extra})
                for note in notes:
                    logger.info(note)
        elif fibo2.is_fibo2(model):
            maps = [{**unet_keys, **fibo2.lora_key_map(model)}] * len(converted)
        loaded = [comfy.lora.load_lora(state, key_map, log_missing=False) for state, key_map in zip(converted, maps)]
        merged, factors, running, dropped, counts = runtime.plan_parts(model, loaded, timeline, apply_mode, rules)

        patched = model.clone()
        joined = {}
        if fuse and sum(1 for patches in merged if patches) > 1:
            merged, joined, paired = runtime.fuse_merged(merged, first, factors)
            logger.debug("fused %d weight(s) across rows", paired)
        if joined:
            patched.add_patches(joined, 1.0)
        for index, patches in enumerate(merged):
            if not patches or first[index] == 0.0:
                continue
            # One call per block weight, each at the row's strength times that weight.
            by_weight: dict[float, dict] = {}
            for key, patch in patches.items():
                by_weight.setdefault(factors[index].get(key, 1.0), {})[key] = patch
            for weight, part in by_weight.items():
                patched.add_patches(part, first[index] * weight)
        for index, lost in enumerate(dropped):
            if lost:
                logger.warning(fit._explain(names[index], lost))

        text_loaded = [comfy.lora.load_lora(state, clip_keys, log_missing=False) if clip is not None else {}
                       for state in converted]
        if clip is not None:
            clip = clip.clone()
            for index, patches in enumerate(text_loaded):
                strength_clip = timeline.weights[index][0] * timeline.strength[0]
                if strength_clip == 0.0 or not patches:
                    continue
                fitting = {key: patch for key, patch in patches.items()
                           if fit.fits(clip.patcher, key if isinstance(key, str) else key[0], patch,
                                       None if isinstance(key, str) else key[1])}
                clip.add_patches(fitting, strength_clip)

        for index, state in enumerate(converted):
            used = {id(tensor) for patches in (loaded[index], text_loaded[index])
                    for patch in patches.values() for tensor in _tensors_of(patch)}
            unmatched = [key for key, tensor in state.items()
                         if not key.endswith(".alpha") and id(tensor) not in used]
            if unmatched:
                logger.warning(
                    "%s: %d of its %d tensors match no layer of this model and are left out, the "
                    "first %s. The LoRA was likely made for another model.",
                    names[index], len(unmatched), len(state), unmatched[0])

        patched, layers, held = runtime.attach(patched, running, timeline)
        logger.info(
            "applied %d lora(s): %d part(s) merged, %d at run time (%d on quantized weights, %d "
            "where a merge rounds the change away) on %d layer(s), %.0f MB held for run time",
            len(states), counts["merged"], counts["run time"], counts["quantized"],
            counts["rounding"], layers, held / 2**20,
        )
        if counts["blocked"]:
            logger.info("%d LoRA part(s) sit on blocks weighted 0 and are left out", counts["blocked"])
        if counts["held"]:
            logger.info(
                "%d LoRA part(s) cannot follow a list or curve and stay at their strength at step 1",
                counts["held"])
        return patched, clip
