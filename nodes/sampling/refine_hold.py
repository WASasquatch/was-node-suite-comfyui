"""A model whose refines keep the broad layout of the latent they start from."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log
from ...modules.sampling import refine_hold

logger = log.get_logger("nodes.refine_hold")

NODE_NAME = "Refine Hold"


class RefineHold(io.ComfyNode):
    """Hold a refine's composition, motion and colour to its source while detail is redrawn."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASRefineHold",
            display_name=NODE_NAME,
            search_aliases=[
                "WASRefineHold", NODE_NAME, "layout hold", "structure guidance", "low frequency guidance",
                "high resolution refine", "upscale refine", "detail refine", "face refine",
            ],
            category="WAS Suite/Sampling",
            description=(
                "Lets a refine run at a high denoise and redraw faces and fine detail while composition, "
                "motion and colour stay those of the latent it starts from. Wire the model out to the guider "
                "of a refine or upscale pass, after Context Windows or before."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The model the refine samples with."),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=1.0, step=0.05,
                    tooltip=(
                        "How firmly the layout is held on the first step: `1` = default, wholly the source's; "
                        "`0.5` = halfway; `0` = off."
                    ),
                ),
                io.Int.Input(
                    "layout_size", default=64, min=16, max=1024, step=16,
                    tooltip=(
                        "Shapes broader than this many pixels are held, finer ones redrawn: `64` = default; "
                        "`32` = holds more, closer to the source; `128` = redraws more. Set it near the size of "
                        "the features that need redrawing."
                    ),
                ),
                io.Float.Input(
                    "hold_until", default=1.0, min=0.05, max=1.0, step=0.05,
                    tooltip=(
                        "How far down the noise the hold eases off to nothing, along a half cosine: `1` = "
                        "default, the whole refine; `0.5` = the first half, leaving the rest free."
                    ),
                ),
            ],
            outputs=[io.Model.Output(display_name="model", tooltip="The model with its refines held.")],
        )

    @classmethod
    def execute(cls, model, strength=1.0, layout_size=64, hold_until=1.0) -> io.NodeOutput:
        """Set the model to hold its refines."""
        format_ = getattr(getattr(model, "model", None), "latent_format", None)
        ratio = int(getattr(format_, "spacial_downscale_ratio", 8) or 8)
        cells = max(1.0, float(layout_size) / ratio)
        held = refine_hold.install(model, float(strength), cells, float(hold_until), NODE_NAME)
        summary = (f"layout above {int(layout_size)} px ({cells:g} latent cells) held at {float(strength):g}, "
                   f"easing off by {float(hold_until):g} of the run" if strength > 0 else "off")
        logger.info("%s: %s", NODE_NAME, summary)
        return io.NodeOutput(held)
