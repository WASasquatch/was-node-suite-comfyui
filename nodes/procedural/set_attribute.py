"""A named value written onto points."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, POINTS


class ProceduralSetAttribute(io.ComfyNode):
    """Points given something to carry."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralSetAttribute",
            display_name="Procedural Set Attribute",
            search_aliases=["WASProceduralSetAttribute", "Procedural Set Attribute", "store", "point data", "velocity"],
            category="WAS Suite/Procedural/Points",
            description=(
                "Read a field at every point and have the point carry it under a name, such as a velocity, a heat or "
                "the colour it started on. Procedural Attribute reads it back."
            ),
            inputs=[
                POINTS.Input("points", tooltip="The points given the value; everything they already carry is kept."),
                io.String.Input("name", default="velocity", tooltip="Any name, as `velocity` or `heat`. Setting it again replaces it."),
                io.MultiType.Input("field", [FIELD, io.Image, io.Mask, io.Float],
                                   tooltip="What is read at each point, such as a picture's colour there."),
                io.Combo.Input("keep_as", options=["as wired", "value", "direction", "color"], default="as wired",
                               tooltip="What the points carry: `as wired` = the field's own kind; `direction` = for velocities started from a number."),
            ],
            outputs=[POINTS.Output(display_name="points", tooltip="The same points, carrying the value.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, points, name="velocity", field=0.0, keep_as="as wired") -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.points import set_attribute

        keep(cls, points=points, name=name, field=field, keep_as=keep_as)
        named = str(name).strip()
        if not named:
            raise ValueError("Procedural Set Attribute has no name to keep the value under. Write one, as `velocity`")
        kind = {"value": core.VALUE, "direction": core.VECTOR, "color": core.COLOR}.get(keep_as)
        return io.NodeOutput(set_attribute(points, named, core.as_field(field), kind))
