"""Lines through chosen places."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import POINTS, SHAPES


class ProceduralPath(io.ComfyNode):
    """Curves, routes, arrows and outlines drawn through places."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralPath",
            display_name="Procedural Path",
            search_aliases=["WASProceduralPath", "Procedural Path", "curve", "spline", "bezier", "route", "line drawing",
                            "motion path", "polyline"],
            category="WAS Suite/Procedural/Shapes",
            description=(
                "Draw a curve through places you choose, or through points in their order: routes on a map, arrows, swooshes and "
                "signatures. The line knows how far along it is, so it can draw itself."
            ),
            inputs=[
                io.String.Input("path", default="0.1, 0.7; 0.35, 0.3; 0.6, 0.65; 0.9, 0.25", multiline=True,
                                tooltip="Places it passes, across and down the canvas from 0 to 1, as `0.1, 0.7; 0.5, 0.3; 0.9, 0.6`."),
                io.Boolean.Input("smooth", default=True, tooltip="`true` = curves through the places; `false` = straight from one to the next."),
                io.Boolean.Input("closed", default=False, tooltip="`true` = comes back to its start and can be filled; `false` = an open line."),
                POINTS.Input("points", optional=True, tooltip="Points joined in the order of their numbers, in place of `path`, still or moving."),
            ],
            outputs=[
                SHAPES.Output(display_name="shapes", tooltip="The line. Procedural Attribute reads `along` on it, 0 at its start to 1 at its end: give Draw Shapes no width past a moving number and it draws itself."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, path="0.1, 0.7; 0.35, 0.3; 0.6, 0.65; 0.9, 0.25", smooth=True, closed=False, points=None) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import shapes

        keep(cls, path=path, points=points)
        return io.NodeOutput(shapes.path(None if points is not None else shapes.parse_path(path), smooth, closed, points))
