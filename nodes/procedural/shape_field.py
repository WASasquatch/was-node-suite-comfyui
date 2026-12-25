"""Shapes turned into a matte and a distance."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, SHAPES


class ProceduralShapeField(io.ComfyNode):
    """Inside and distance of shapes."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralShapeField",
            display_name="Procedural Shape Field",
            search_aliases=["WASProceduralShapeField", "Procedural Shape Field", "sdf", "distance field", "matte",
                            "outline glow"],
            category="WAS Suite/Procedural/Shapes",
            description=(
                "Turn shapes, or any matte, into the distance from their edge, for outlines, bevels, glows and solid 3D "
                "letters."
            ),
            inputs=[
                io.MultiType.Input("shapes", [SHAPES, FIELD, io.Mask, io.Image],
                                   tooltip="What is measured: Procedural Text, Procedural Shape, or any matte, mask or picture, whose edge is where it passes `0.5`."),
            ],
            outputs=[
                FIELD.Output(display_name="inside", tooltip="1 inside closed shapes, 0 outside."),
                FIELD.Output(display_name="distance", tooltip="Canvas heights from the line: above 0 outside, below 0 inside."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, shapes) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.shapes import distance, outline_of

        keep(cls, shapes=shapes)
        if not isinstance(shapes, core.Shapes):
            shapes = outline_of(core.as_field(shapes))
        return io.NodeOutput(*distance(shapes))
