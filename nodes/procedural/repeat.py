"""Any field repeated through space."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralRepeat(io.ComfyNode):
    """Copies of a field standing in rows, without end or up to a number."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralRepeat",
            display_name="Procedural Repeat",
            search_aliases=["WASProceduralRepeat", "Procedural Repeat", "tile", "instances", "array", "infinite", "copies", "kaleidoscope", "grid of"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Repeat a look, a picture or a solid in rows across, down and into the picture, without end. Each "
                "copy has its own random number, so a city can have towers of different heights and colours."
            ),
            inputs=[
                io.MultiType.Input("field", [FIELD, io.Image, io.Mask],
                                   tooltip="What is repeated about the middle of the canvas, small enough for one gap. `random` in a Procedural Formula or Attribute before it differs from copy to copy."),
                io.MultiType.Input(
                    io.Float.Input("gap_x", default=1.0, min=0.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights from one copy to the next across: `1` = one canvas height; `0` = a single copy."),
                io.MultiType.Input(
                    io.Float.Input("gap_y", default=1.0, min=0.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights from one copy to the next down: `1` = one canvas height; `0` = a single copy."),
                io.MultiType.Input(
                    io.Float.Input("gap_z", default=0.0, min=0.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights from one copy to the next into the picture, for solids and 3D views: `0` = a single copy."),
                io.Boolean.Input("mirror", default=False, tooltip="Turn every other copy round so edges meet: `true` = no seams; `false` = all alike."),
                io.Int.Input("copies", default=0, min=0, max=1000,
                             tooltip="Copies to each side of the first: `0` = without end; `2` = five in a row."),
            ],
            outputs=[
                FIELD.Output(display_name="field", tooltip="The copies, still a value, direction, colour or solid."),
                FIELD.Output(display_name="random", tooltip="A number from 0 to 1 for each copy, to colour or time them by."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, field, gap_x=1.0, gap_y=1.0, gap_z=0.0, mirror=False, copies=0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields

        keep(cls, field=field, gap_x=gap_x, gap_y=gap_y, gap_z=gap_z)
        gaps = tuple(core.as_field(gap) for gap in (gap_x, gap_y, gap_z))
        return io.NodeOutput(*fields.repeat(core.as_field(field), gaps, mirror, copies))
