"""Set how much attention MiniMax H3 gives each reference."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import H3_RAMP
from ...modules.interface import run_result
from ...modules.sampling import h3_ramp

REFERENCE_NAME = "H3 RAMP Reference"
APPLY_NAME = "H3 Apply RAMP"


class H3RampReference(io.ComfyNode):
    """One reference's attention strength for H3 Apply RAMP."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3RampReference",
            display_name=REFERENCE_NAME,
            search_aliases=["WASH3RampReference", REFERENCE_NAME, "RAMP Reference (H3)", "WASRampReference",
                            "reference strength", "reference weight", "reference attention", "minimax h3",
                            "ref2va"],
            category="WAS Suite/Sampling",
            description=(
                "Set how strongly MiniMax H3 follows one reference picture, video or sound, from absent at 0 to "
                "unchanged at 1 and boosted above it. Chain one per reference into H3 Apply RAMP."
            ),
            inputs=[
                io.Combo.Input(
                    "reference",
                    options=list(h3_ramp.REFERENCE_KINDS),
                    default=h3_ramp.REFERENCE_KINDS[0],
                    tooltip="The reference's kind, as its tag in the prompt: `Picture` for <Picture i>, `Video` for <Video k>, `Audio` for <Audio j>.",
                ),
                io.Int.Input(
                    "index",
                    default=1,
                    min=1,
                    max=16,
                    tooltip="The reference's number in its tag: 2 for <Picture 2>.",
                ),
                io.Float.Input(
                    "strength",
                    default=1.0,
                    min=0.0,
                    max=16.0,
                    step=0.01,
                    tooltip=(
                        "How much the generated video and sound attend to this reference: `0` = absent; "
                        "`1` = unchanged; `2` = counted twice; up to `16`. Below 1 it spreads over H3 Apply RAMP's full_at."
                    ),
                ),
                io.Float.Input(
                    "late_strength",
                    default=1.0,
                    min=0.0,
                    max=16.0,
                    step=0.01,
                    tooltip=(
                        "Strength on the last step; it moves in a straight line from strength over sampling. "
                        "Equal to strength = constant; `0.2` with strength `1` = layout early, detail freed late."
                    ),
                ),
                io.Float.Input(
                    "binding",
                    default=1.0,
                    min=0.0,
                    max=8.0,
                    step=0.01,
                    tooltip=(
                        "How much the prompt's words attend to this reference, relative to strength: `1` = follows "
                        "strength; `0` = the prompt's link to it is cut; `2` = doubled."
                    ),
                ),
                io.Combo.Input(
                    "body",
                    options=list(h3_ramp.BODIES),
                    default=h3_ramp.BODIES[0],
                    tooltip=(
                        "Which copy of the reference is scaled: `both` = default; `latent` = the encoded picture "
                        "rows; `vision` = the reference as the text encoder saw it, inside the prompt."
                    ),
                ),
                io.Float.Input(
                    "clip_start",
                    default=0.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Where in the clip strength starts to apply: `0` = the first frame; `0.5` = halfway.",
                ),
                io.Float.Input(
                    "clip_end",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip="Where in the clip strength stops applying: `1` = the last frame; `0.5` = halfway.",
                ),
                io.Float.Input(
                    "outside_strength",
                    default=1.0,
                    min=0.0,
                    max=16.0,
                    step=0.01,
                    tooltip=(
                        "Strength outside the clip window and outside the mask: `1` = unchanged; `0` = the "
                        "reference is kept out there."
                    ),
                ),
                H3_RAMP.Input(
                    "ramp",
                    optional=True,
                    tooltip="References set before this one, from another H3 RAMP Reference. Unwired = the first.",
                ),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip=(
                        "Where in the frame strength applies, white = inside; a batch of masks spreads over "
                        "the clip. Unwired = the whole frame."
                    ),
                ),
            ],
            outputs=[
                H3_RAMP.Output(
                    display_name="ramp",
                    tooltip="This reference and the ones before it, for the next H3 RAMP Reference or H3 Apply RAMP.",
                ),
            ],
        )

    @classmethod
    def execute(cls, reference, index, strength, late_strength, binding, body, clip_start, clip_end,
                outside_strength, ramp=None, mask=None) -> io.NodeOutput:
        """Add one reference's settings to the chain."""
        spec = {
            "reference": reference,
            "index": int(index),
            "strength": float(strength),
            "late_strength": float(late_strength),
            "binding": float(binding),
            "body": body,
            "clip_start": float(min(clip_start, clip_end)),
            "clip_end": float(max(clip_start, clip_end)),
            "outside_strength": float(outside_strength),
            "mask": None if mask is None else mask.detach().cpu(),
        }
        return io.NodeOutput(list(ramp or []) + [spec])


class H3ApplyRamp(io.ComfyNode):
    """Patch a MiniMax H3 model with the reference strengths of a RAMP chain."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3ApplyRamp",
            display_name=APPLY_NAME,
            search_aliases=["WASH3ApplyRamp", APPLY_NAME, "Apply RAMP (H3)", "WASApplyRamp", "RAMP",
                            "reference strength", "reference attention", "minimax h3", "ref2va"],
            category="WAS Suite/Sampling",
            description=(
                "Give a MiniMax H3 model the per-reference strengths of an H3 RAMP Reference chain, changing "
                "only how much attention each reference receives. Place it between the model loader and the "
                "sampler; strength 1 everywhere samples exactly as without it."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The MiniMax H3 model, after any LoRA."),
                H3_RAMP.Input("ramp", tooltip="The references to set, from the last H3 RAMP Reference of a chain."),
                io.Combo.Input(
                    "branches",
                    options=list(h3_ramp.BRANCHES),
                    default=h3_ramp.BRANCHES[0],
                    tooltip="`both` = the positive and negative prompts; `positive` = the negative prompt's references unchanged.",
                ),
                io.Combo.Input(
                    "scale",
                    options=list(h3_ramp.SCALES),
                    default=h3_ramp.SCALES[0],
                    tooltip=(
                        "How a strength below 1 acts: `share` = the fraction of the reference's own attention "
                        "kept, a smooth fade; `multiplier` = its weight multiplied, like repeating its tokens."
                    ),
                ),
                io.Float.Input(
                    "full_at",
                    default=0.25,
                    min=0.01,
                    max=1.0,
                    step=0.01,
                    tooltip=(
                        "The share at which a reference reads as fully present; strengths below 1 spread over 0 "
                        "to it: `0.25` = characters; `1.0` = videos. Strength 1 is unchanged either way."
                    ),
                ),
                io.Conditioning.Input(
                    "conditioning",
                    optional=True,
                    tooltip="The positive prompt carrying the references, to list what each tag finds before sampling. Unwired = no list.",
                ),
                io.Combo.Input(
                    "sparse",
                    options=list(h3_ramp.SPARSE_MODES),
                    default=h3_ramp.SPARSE_MODES[0],
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Anchored steps under sparse attention on long clips: `accurate` = strengths as extra head "
                        "dimensions; `fast` = one key bias, a quarter quicker, strength about 20% high. Under `share` "
                        "with a reference below 1, both correct by each reference's share instead."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model", tooltip="The model with the reference strengths, for a guider or sampler."),
                io.String.Output(
                    display_name="report",
                    tooltip="Each attached reference with its latent rows, vision tokens and setting, and any tag that finds nothing.",
                ),
            ],
        )

    @classmethod
    def execute(cls, model, ramp, branches, scale="share", full_at=0.25, conditioning=None,
                sparse="accurate") -> io.NodeOutput:
        """Patch the model and list what each tag finds.

        Raises:
            ValueError: The model is not MiniMax H3, or carries a node RAMP cannot act beside.
        """
        specs = [dict(spec, branches=branches) for spec in ramp or []]
        patched = h3_ramp.apply(model, specs, scale, full_at, sparse)
        settings = f"{len(specs)} reference setting{'s' if len(specs) != 1 else ''}, {scale}, full_at {full_at:g}, {branches}."
        lines = h3_ramp.describe(conditioning, specs) if conditioning is not None else []
        if conditioning is None:
            lines = ["Wire conditioning to list what each tag finds."]
        elif not lines:
            lines = ["The conditioning carries no references."]
        report = "\n".join([settings] + lines)
        facts = {}
        for line in lines:
            name, _, text = line.partition(": ")
            if text and name.startswith("<"):
                facts[name] = text
        attached = sum(1 for text in facts.values() if not text.startswith("not attached"))
        run_result.publish(
            summary=settings,
            counts={"settings": len(specs), "attached": attached, "skipped": len(facts) - attached},
            facts=facts or {"references": lines[0]},
        )
        return io.NodeOutput(patched, report)
