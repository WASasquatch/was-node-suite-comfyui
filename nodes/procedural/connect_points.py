"""Lines drawn between points that are near."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, POINTS, SHAPES


class ProceduralConnectPoints(io.ComfyNode):
    """A web between neighbouring points."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralConnectPoints",
            display_name="Procedural Connect Points",
            search_aliases=["WASProceduralConnectPoints", "Procedural Connect Points", "plexus", "network", "constellation", "web",
                            "link points", "join points"],
            category="WAS Suite/Procedural/Points",
            description=(
                "Draw lines between points that stand near one another: networks, constellations and webs that reach out "
                "and let go as the points drift. Each line knows how close its ends are, to fade by."
            ),
            inputs=[
                POINTS.Input("points", tooltip="The points joined, still or moving, on the canvas or in 3D."),
                io.MultiType.Input(
                    io.Float.Input("reach", default=0.12, min=0.0001, max=10.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights apart at which two points let go: `0.05` = close pairs; `0.2` = a dense web."),
                io.Int.Input("most", default=4, min=1, max=32,
                             tooltip="Neighbours each point reaches for: `1` = pairs; `4` = a web; `12` = a mesh."),
            ],
            outputs=[
                SHAPES.Output(display_name="shapes", tooltip="The lines, for Procedural Draw Shapes. Procedural Attribute reads `strength` along them, 0 at the reach to 1 where points touch."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, points, reach=0.12, most=4) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural.points import connected

        keep(cls, points=points, reach=reach)
        return io.NodeOutput(connected(points, reach, most))
