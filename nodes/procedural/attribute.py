"""What a point carries, read back as a field."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralAttribute(io.ComfyNode):
    """A named value read from each point."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralAttribute",
            display_name="Procedural Attribute",
            search_aliases=["WASProceduralAttribute", "Procedural Attribute", "read attribute", "point id", "random per point"],
            category="WAS Suite/Procedural/Points",
            description=(
                "Read what each point carries, to drive a control point by point: a random size for every mark, or "
                "colour from speed. Reads `default` on the canvas, where there are no points."
            ),
            inputs=[
                io.String.Input("name", default="random",
                                tooltip="`random` = a number of its own, 0 to 1; `id` = its number; `spacing`; `depth` and `near` in 3D; `line`, `word` and `share` of letters; `strength` of joined points; `along` a path; or a name set by Procedural Set Attribute."),
                io.Float.Input("default", default=0.0, min=-100000.0, max=100000.0, step=0.01,
                               tooltip="Answered where nothing carries the name: `0` = nothing; `1` = full size."),
            ],
            outputs=[
                FIELD.Output(display_name="value", tooltip="The attribute as one number; a direction as its length."),
                FIELD.Output(display_name="direction", tooltip="The attribute as a direction."),
                FIELD.Output(display_name="color", tooltip="The attribute as a colour."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, name="random", default=0.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import fields

        keep(cls, name=name, default=default)
        return io.NodeOutput(*fields.attribute(str(name).strip(), default))
