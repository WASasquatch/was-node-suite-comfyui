"""Points moved along a field."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, POINTS


class ProceduralMovePoints(io.ComfyNode):
    """Points pushed along a direction."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralMovePoints",
            display_name="Procedural Move Points",
            search_aliases=["WASProceduralMovePoints", "Procedural Move Points", "offset", "particles", "advect"],
            category="WAS Suite/Procedural/Points",
            description=(
                "Move every point along a direction read where it stands. Once bends a layout; inside a loop the "
                "points travel, swarm and fall."
            ),
            inputs=[
                POINTS.Input("points", tooltip="The points to move, from Scatter Points or a loop's `state`."),
                FIELD.Input("direction", tooltip="Which way each goes, such as noise `flow`, a velocity or `toward` another point."),
                io.MultiType.Input(
                    io.Float.Input("amount", default=0.02, min=-10.0, max=10.0, step=0.001), [FIELD, io.Image, io.Mask],
                    tooltip="How far, in canvas heights for a direction of length 1. `1` = exactly the direction. Takes a field."),
            ],
            outputs=[POINTS.Output(display_name="points", tooltip="The moved points, still carrying everything.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, points, direction, amount=0.02) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.points import move

        keep(cls, points=points, direction=direction, amount=amount)
        return io.NodeOutput(move(points, direction, core.as_field(amount)))
