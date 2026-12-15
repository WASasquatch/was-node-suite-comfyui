"""Experimental settings for one reference of an H3 RAMP chain."""

from __future__ import annotations

import torch
from comfy_api.latest import io

from ...modules.compat.types import H3_RAMP
from ...modules.sampling import h3_ramp

NODE_NAME = "H3 RAMP Experiment"


class H3RampExperiment(io.ComfyNode):
    """Experimental settings for one tagged reference of a RAMP chain."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3RampExperiment",
            display_name=NODE_NAME,
            search_aliases=["WASH3RampExperiment", NODE_NAME, "RAMP experiment", "reference strength",
                            "minimax h3"],
            category="WAS Suite/Sampling",
            description=(
                "Try settings still being tested on one reference of an H3 RAMP Reference chain: its own "
                "full_at, a strength schedule that holds then moves, a separate strength for the sound, soft "
                "mask and window edges, and a mask over part of the reference picture, such as its face. Every "
                "default leaves the reference exactly as the chain set it."
            ),
            inputs=[
                H3_RAMP.Input("ramp", tooltip="The chain to change, from an H3 RAMP Reference."),
                io.Combo.Input(
                    "reference",
                    options=list(h3_ramp.REFERENCE_KINDS),
                    default=h3_ramp.REFERENCE_KINDS[0],
                    tooltip="The kind of the reference to change: `Picture` for <Picture i>, `Video` for <Video k>, `Audio` for <Audio j>.",
                ),
                io.Int.Input(
                    "index",
                    default=1,
                    min=1,
                    max=16,
                    tooltip="The number in its tag: 2 for <Picture 2>. Every setting in the chain naming that tag changes.",
                ),
                io.Float.Input(
                    "full_at",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=(
                        "This reference's own full_at: `0` = H3 Apply RAMP's; `0.25` = a character; `1.0` = a "
                        "video. Lets a picture and a video on one model fade at different rates."
                    ),
                ),
                io.Float.Input(
                    "ramp_start",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=(
                        "Share of sampling held at strength before moving toward late_strength: `0` = moves "
                        "from the first step; `0.3` = holds for the first 30%."
                    ),
                ),
                io.Float.Input(
                    "ramp_end",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=(
                        "Share of sampling where late_strength is reached and held: `1` = on the last step; "
                        "`0.5` = halfway. Equal to ramp_start = a switch there."
                    ),
                ),
                io.Float.Input(
                    "sound_strength",
                    default=1.0,
                    min=0.0,
                    max=8.0,
                    step=0.01,
                    tooltip=(
                        "How much the generated sound attends to this reference, relative to strength: `1` = "
                        "the same as the picture; `0` = the sound ignores it; `2` = doubled. The picture changes too, as H3 "
                        "makes both together."
                    ),
                ),
                io.Int.Input(
                    "mask_feather",
                    default=0,
                    min=0,
                    max=32,
                    tooltip="Tokens the mask's edges are softened over, one token being 32 pixels: `0` = the mask as drawn; `4` = about 128 pixels.",
                ),
                io.Float.Input(
                    "window_feather",
                    default=0.0,
                    min=0.0,
                    max=0.5,
                    step=0.01,
                    tooltip=(
                        "Share of the clip clip_start and clip_end ramp over instead of switching: `0` = a hard "
                        "cut; `0.1` = a tenth of the clip around each edge."
                    ),
                ),
                io.Mask.Input(
                    "reference_mask",
                    optional=True,
                    tooltip=(
                        "Which part of the reference picture the setting reaches, drawn over the picture as "
                        "loaded: white = reached; the rest of the picture stays at 1. A face mask with strength "
                        "`0` drops that face. `Picture` references only. Unwired = the whole picture."
                    ),
                ),
            ],
            outputs=[
                H3_RAMP.Output(display_name="ramp", tooltip="The chain with the reference changed, for H3 Apply RAMP."),
            ],
        )

    @classmethod
    def execute(cls, ramp, reference, index, full_at=0.0, ramp_start=0.0, ramp_end=1.0, sound_strength=1.0,
                mask_feather=0, window_feather=0.0, reference_mask=None) -> io.NodeOutput:
        """Add the experimental settings to every setting naming the tag.

        Raises:
            ValueError: No setting in the chain names the tag, or a reference mask names a non-picture.
        """
        changes = {}
        if reference_mask is not None:
            if reference != "Picture":
                raise ValueError(
                    f"H3 RAMP Experiment: reference_mask reaches Picture references only, and this node names "
                    f"<{reference} {int(index)}>. Unwire reference_mask or set reference to Picture."
                )
            changes["reference_mask"] = reference_mask.detach().to("cpu", torch.float32)
        if full_at > 0.0:
            changes["full_at"] = float(full_at)
        if ramp_start != 0.0 or ramp_end != 1.0:
            changes["ramp_start"] = float(min(ramp_start, ramp_end))
            changes["ramp_end"] = float(max(ramp_start, ramp_end))
        if sound_strength != 1.0:
            changes["sound_strength"] = float(sound_strength)
        if mask_feather > 0:
            changes["mask_feather"] = int(mask_feather)
        if window_feather > 0.0:
            changes["window_feather"] = float(window_feather)
        chain, found = [], False
        for spec in ramp or []:
            if spec["reference"] == reference and spec["index"] == int(index):
                spec = {**spec, **changes}
                found = True
            chain.append(spec)
        if not found:
            raise ValueError(
                f"{NODE_NAME}: no H3 RAMP Reference in the chain sets <{reference} {int(index)}>. Set reference "
                f"and index to a tag one of them names, or add an H3 RAMP Reference for it before this node.")
        return io.NodeOutput(chain)
