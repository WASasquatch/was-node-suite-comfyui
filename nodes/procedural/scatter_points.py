"""Points laid over the canvas."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, POINTS


class ProceduralScatterPoints(io.ComfyNode):
    """Points in a grid, a spiral or at random."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralScatterPoints",
            display_name="Procedural Scatter Points",
            search_aliases=["WASProceduralScatterPoints", "Procedural Scatter Points", "grid", "hex grid", "particles",
                            "instances", "phyllotaxis", "halftone"],
            category="WAS Suite/Procedural/Points",
            description=(
                "Lay points over the canvas for marks to be drawn at: halftone screens, mosaics, stitches, crowds "
                "and particles."
            ),
            inputs=[
                io.Combo.Input(
                    "layout", options=["grid", "brick", "hex", "spiral", "even", "random"], default="grid",
                    tooltip="`brick` = every other row shifted; `spiral` = a sunflower; `even` = loose with no gaps; `random` = clumps and gaps.",
                ),
                io.MultiType.Input(
                    io.Float.Input("spacing", default=0.02, min=0.0008, max=2.0, step=0.001), [FIELD, io.Image, io.Mask],
                    tooltip="Distance between points in canvas heights: `0.02` = 50 rows; `0.005` = 200 rows."),
                io.MultiType.Input(
                    io.Float.Input("turn", default=0.0, min=-360.0, max=360.0, step=1.0), [FIELD, io.Image, io.Mask],
                    tooltip="Degrees the layout is turned, as `15` or `45` for a print screen."),
                io.MultiType.Input(
                    io.Float.Input("jitter", default=0.0, min=0.0, max=10.0, step=0.05), [FIELD, io.Image, io.Mask],
                    tooltip="Random movement against the spacing: `0` = none; `0.5` = hand placed."),
                io.MultiType.Input(
                    io.Float.Input("density", default=1.0, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="The chance each point is kept: `1` = all; `0.3` = a third. Wire a picture or matte to gather points where it is bright."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF, control_after_generate=False, tooltip="The random movement and thinning drawn: `0` and `1` differ, each repeats."),
            ],
            outputs=[POINTS.Output(display_name="points", tooltip="The points, carrying `id`, `random` and `spacing`.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, layout="grid", spacing=0.02, turn=0.0, jitter=0.0, density=1.0, seed=0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, points

        keep(cls, layout=layout, spacing=spacing, turn=turn, jitter=jitter, density=density, seed=seed)
        kept = None if isinstance(density, (int, float)) and density >= 1 else core.as_field(density)
        return io.NodeOutput(points.scatter(layout, spacing, turn, jitter, kept, seed))
