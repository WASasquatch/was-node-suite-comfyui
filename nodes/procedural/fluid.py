"""Ink carried by a flowing fluid."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralFluid(io.ComfyNode):
    """A fluid pushed by one field and coloured by another."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralFluid",
            display_name="Procedural Fluid",
            search_aliases=["WASProceduralFluid", "Procedural Fluid", "smoke", "ink flow", "liquid", "fluid simulation"],
            category="WAS Suite/Procedural/Flow",
            description=(
                "A fluid that swirls, folds and flows round obstacles. Push it with motion from a clip, noise or "
                "wind, pour colour in, and hand its ink or its movement to any other block."
            ),
            inputs=[
                FIELD.Input("push", tooltip="The way it is dragged, in canvas heights a second, such as Procedural Motion. Still parts leave it be."),
                io.MultiType.Input("ink", [FIELD, io.Image], tooltip="Colour poured in on every frame. Clear parts pour nothing."),
                io.MultiType.Input("block", [FIELD, io.Mask], optional=True, tooltip="A matte nothing flows through, such as a subject."),
                io.Float.Input("strength", default=1.0, min=0.0, max=4.0, step=0.05,
                               tooltip="How firmly the push takes hold: `0.2` = a breeze; `1` = dragged along."),
                io.Float.Input("swirl", default=0.3, min=0.0, max=5.0, step=0.05,
                               tooltip="Keeps small eddies turning: `0` = syrup; `0.3` = ink; `2` = turbulent."),
                io.Float.Input("calm", default=0.2, min=0.0, max=20.0, step=0.05,
                               tooltip="How fast it settles: `0` = never; `0.2` = slowly; `3` = in a moment."),
                io.Float.Input("fade", default=0.2, min=0.0, max=20.0, step=0.05,
                               tooltip="How fast the ink fades: `0` = never; `0.2` = over seconds; `3` = short trails."),
                io.Int.Input("detail", default=512, min=32, max=2160, step=8,
                             tooltip="Rows it is worked out on: `256` = quick and soft; `720` = fine threads, slower."),
                io.Int.Input("substeps", default=3, min=1, max=32,
                             tooltip="Steps for each frame: `3` = most clips; `8` = where fast movement tears."),
            ],
            outputs=[
                FIELD.Output(display_name="ink", tooltip="The colour in the fluid, clear where there is none."),
                FIELD.Output(display_name="velocity", tooltip="How the fluid moves, to carry points or bend a picture."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, push, ink, block=None, strength=1.0, swirl=0.3, calm=0.2, fade=0.2, detail=512,
                substeps=3) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, flow

        keep(cls, push=push, ink=ink, block=block, strength=strength, swirl=swirl, calm=calm, fade=fade,
             detail=detail, substeps=substeps)
        held = None if block is None else core.as_field(block)
        return io.NodeOutput(*flow.fluid(push, core.as_field(ink), held, strength, swirl, calm, fade, detail, substeps))
