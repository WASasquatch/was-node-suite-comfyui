"""Points along shapes, or filling them."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import POINTS, SHAPES


class ProceduralPointsOnShapes(io.ComfyNode):
    """Points that take the form of shapes."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralPointsOnShapes",
            display_name="Procedural Points on Shapes",
            search_aliases=["WASProceduralPointsOnShapes", "Procedural Points on Shapes", "along path", "fill with points",
                            "text to particles"],
            category="WAS Suite/Procedural/Points",
            description="Lay points along the lines of shapes, or fill them: beads on an outline, or a word a swarm can form.",
            inputs=[
                SHAPES.Input("shapes", tooltip="What the points follow or fill, such as Procedural Text."),
                io.Combo.Input("place", options=["along the lines", "filling the inside"], default="along the lines",
                               tooltip="`along the lines` = points carry the line's `angle`; `filling the inside` = needs closed shapes."),
                io.Float.Input("spacing", default=0.01, min=0.0008, max=2.0, step=0.001, tooltip="Distance between points in canvas heights: `0.01` = beads; `0.003` = a fine line."),
                io.Float.Input("jitter", default=0.0, min=0.0, max=10.0, step=0.05, tooltip="Random movement against the spacing: `0` = none; `0.5` = loose."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF, control_after_generate=False, tooltip="The random movement drawn: `0` and `1` place the points differently."),
            ],
            outputs=[POINTS.Output(display_name="points", tooltip="The points, carrying `id`, `random` and `spacing`.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, shapes, place="along the lines", spacing=0.01, jitter=0.0, seed=0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural.points import on_shapes

        keep(cls, shapes=shapes, place=place, spacing=spacing, jitter=jitter, seed=seed)
        return io.NodeOutput(on_shapes(shapes, spacing, place == "filling the inside", jitter, seed))
