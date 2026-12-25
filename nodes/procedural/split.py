"""A direction or colour taken apart."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralSplit(io.ComfyNode):
    """The separate channels of a field."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralSplit",
            display_name="Procedural Split",
            search_aliases=["WASProceduralSplit", "Procedural Split", "channels", "separate", "red green blue"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Take a direction apart into x, y and z, or a colour into red, green, blue and alpha. Colour is read as "
                "picture codes, 0 to 1."
            ),
            inputs=[io.MultiType.Input("field", [FIELD, io.Image], tooltip="The direction, colour or picture to split.")],
            outputs=[
                FIELD.Output(display_name="x_or_red", tooltip="A direction's x, or a colour's red."),
                FIELD.Output(display_name="y_or_green", tooltip="A direction's y, or a colour's green."),
                FIELD.Output(display_name="z_or_blue", tooltip="A colour's blue, or a direction's z."),
                FIELD.Output(display_name="alpha", tooltip="A colour's coverage; 1 for anything else."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, field) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields

        keep(cls, field=field)
        return io.NodeOutput(*fields.split(core.as_field(field)))
