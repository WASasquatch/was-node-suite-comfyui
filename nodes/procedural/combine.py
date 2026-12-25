"""Two values joined into a direction."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralDirection(io.ComfyNode):
    """A direction from its x and y."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralDirection",
            display_name="Procedural Direction",
            search_aliases=["WASProceduralDirection", "Procedural Direction", "vector", "combine xy", "join"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Make a direction from two or three numbers or fields, for warps, winds, 3D moves and camera paths. Also "
                "holds several values together through one loop."
            ),
            inputs=[
                io.MultiType.Input(
                    io.Float.Input("x", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How far right; below 0 points left. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("y", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How far down; below 0 points up. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("z", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How far into the picture; below 0 points towards the viewer. Takes a field."),
            ],
            outputs=[FIELD.Output(display_name="direction", tooltip="x, y and z as one direction.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, x=0.0, y=0.0, z=0.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields

        keep(cls, x=x, y=y, z=z)
        return io.NodeOutput(fields.join(core.as_field(x), core.as_field(y), core.as_field(z)))
