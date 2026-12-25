"""Endless regular patterns."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralPattern(io.ComfyNode):
    """Stripes, rings, tiles and dots as a value."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralPattern",
            display_name="Procedural Pattern",
            search_aliases=["WASProceduralPattern", "Procedural Pattern", "stripes", "checkerboard", "grid lines", "brick", "hexagon", "polka dots", "tiles", "texture", "parquet", "herringbone",
                            "fabric", "fish scales"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Stripes, rings, tiles, dots and bricks that fill 3D space without end, with every measure open to "
                "a wire. Each piece has its own random number, and edges stay smooth at any size and distance."
            ),
            inputs=[
                io.Combo.Input("pattern", options=["stripes", "waves", "rings", "checker", "grid", "dots", "bricks", "hexagons",
                                                   "herringbone", "weave", "scales", "triangles"],
                               default="stripes",
                               tooltip="`stripes` = upright bars; `waves` = soft bars; `rings` = round the centre; `grid` = lines between squares; `hexagons` = honeycomb; `herringbone` = parquet; `weave` = cloth; `scales` = roof tiles. Procedural Transform turns it."),
                io.MultiType.Input(
                    io.Float.Input("scale", default=8.0, min=0.01, max=2000.0, step=0.1), [FIELD, io.Image, io.Mask],
                    tooltip="Repeats down the canvas: `4` = large; `40` = fine. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("width", default=0.5, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Share of each repeat that is filled: `0.1` = thin lines; `0.5` = half; `0.9` = thin gaps. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("softness", default=0.0, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Share of a repeat its edges fade over: `0` = crisp; `0.5` = blurred."),
                FIELD.Input("position", optional=True,
                            tooltip="Positions to read instead of the canvas's own, such as a warp or Procedural Position."),
                io.Float.Input("tile", default=0.0, min=0.0, max=1000.0, step=1.0,
                               tooltip="Canvases after which it repeats without a seam, `scale` moved a hair to fit: `0` = as it falls; `1` = opposite edges meet, for textures and wallpaper."),
            ],
            outputs=[
                FIELD.Output(display_name="value", tooltip="The pattern, 1 where filled and 0 between."),
                FIELD.Output(display_name="random", tooltip="A number from 0 to 1 for each piece, to colour or time them by."),
                FIELD.Output(display_name="inside", tooltip="The way from the middle of each piece, -0.5 to 0.5, to draw something in every one."),
                FIELD.Output(display_name="edge", tooltip="0 at the border of each piece, rising to 1 at its middle, for bevels and heights."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, pattern="stripes", scale=8.0, width=0.5, softness=0.0, position=None, tile=0.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import fields

        keep(cls, scale=scale, width=width, softness=softness, position=position)
        made = fields.pattern(pattern, scale, width, softness, position, tile)
        return io.NodeOutput(made["value"], made["random"], made["inside"], made["edge"])
