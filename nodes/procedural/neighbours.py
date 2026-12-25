"""How each position stands to a set of points."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, POINTS


class ProceduralNeighbours(io.ComfyNode):
    """The nearest point, or the one with the same number."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralNeighbours",
            display_name="Procedural Neighbours",
            search_aliases=["WASProceduralNeighbours", "Procedural Neighbours", "nearest point", "voronoi", "attract",
                            "goal", "neighbors"],
            category="WAS Suite/Procedural/Points",
            description=(
                "Look from every position to a point: how far, which way, and what it carries. Over the canvas it "
                "draws cells round the points; for moving points it gives each one a goal."
            ),
            inputs=[
                POINTS.Input("points", tooltip="The points looked for."),
                io.Combo.Input("find", options=["nearest", "same number"], default="nearest",
                               tooltip="`nearest` = the closest; `same number` = point 7 finds point 7, so a crowd shares out its goals."),
            ],
            outputs=[
                FIELD.Output(display_name="toward", tooltip="The way to that point, as long as the gap to it."),
                FIELD.Output(display_name="distance", tooltip="How far it is, in canvas heights."),
                FIELD.Output(display_name="color", tooltip="The `color` it carries, clear where it carries none."),
                FIELD.Output(display_name="random", tooltip="Its own random number, to tint each cell."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, points, find="nearest") -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural.points import neighbours

        keep(cls, points=points, find=find)
        made = neighbours(points, find == "same number")
        return io.NodeOutput(made["toward"], made["distance"], made["color"], made["random"])
