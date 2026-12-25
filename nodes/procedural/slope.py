"""The way a procedural value climbs."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralSlope(io.ComfyNode):
    """The direction and steepness of a field."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralSlope",
            display_name="Procedural Slope",
            search_aliases=["WASProceduralSlope", "Procedural Slope", "gradient", "derivative", "normal", "edges"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Which way a value climbs and how steeply, read as a landscape. Drives refraction from a pattern, "
                "strokes that follow form, and edges."
            ),
            inputs=[
                io.MultiType.Input("field", [FIELD, io.Image, io.Mask], tooltip="The value read as height."),
                io.Float.Input("reach", default=0.004, min=0.0002, max=0.5, step=0.001,
                               tooltip="Distance compared over, in canvas heights: `0.002` = fine texture; `0.03` = broad form."),
            ],
            outputs=[
                FIELD.Output(display_name="direction", tooltip="The way up, length 1, or 0 where flat."),
                FIELD.Output(display_name="steepness", tooltip="How fast it climbs: high along edges."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, field, reach=0.004) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields

        keep(cls, field=field, reach=reach)
        return io.NodeOutput(*fields.slope(core.as_field(field), reach))
