"""Where a matte stands."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralMeasure(io.ComfyNode):
    """The place and size of whatever a matte shows."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralMeasure",
            display_name="Procedural Measure",
            search_aliases=["WASProceduralMeasure", "Procedural Measure", "bounding box", "tracking", "follow subject", "matte bounds",
                            "centroid", "area"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Find where a subject stands: its middle, its box and how much of the canvas it fills, frame by frame. "
                "Titles, lamps and shadows can then follow a person through a clip."
            ),
            inputs=[
                io.MultiType.Input("matte", [FIELD, io.Image, io.Mask], tooltip="White where the subject is, such as a cut-out's mask."),
                io.Float.Input("level", default=0.5, min=0.0, max=1.0, step=0.01,
                               tooltip="How white counts as the subject: `0.5` = half; `0.05` = faint edges too."),
            ],
            outputs=[
                FIELD.Output(display_name="center_x", tooltip="Its middle across the canvas, 0 to 1. `0.5` where there is nothing."),
                FIELD.Output(display_name="center_y", tooltip="Its middle down the canvas, 0 to 1."),
                FIELD.Output(display_name="left", tooltip="Its left edge across the canvas, 0 to 1."),
                FIELD.Output(display_name="right", tooltip="Its right edge across the canvas, 0 to 1."),
                FIELD.Output(display_name="top", tooltip="Its top edge down the canvas, 0 to 1."),
                FIELD.Output(display_name="bottom", tooltip="Its bottom edge down the canvas, 0 to 1, where a shadow or a floor begins."),
                FIELD.Output(display_name="width", tooltip="Its width in canvas heights."),
                FIELD.Output(display_name="height", tooltip="Its height in canvas heights."),
                FIELD.Output(display_name="share", tooltip="How much of the canvas it fills, 0 to 1."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, matte, level=0.5) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields

        keep(cls, matte=matte)
        return io.NodeOutput(*fields.measured(core.as_field(matte), level).values())
