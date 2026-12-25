"""Seeded procedural noise."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralNoise(io.ComfyNode):
    """Noise as a value and as a swirling direction."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralNoise",
            display_name="Procedural Noise",
            search_aliases=["WASProceduralNoise", "Procedural Noise", "perlin", "worley", "voronoi", "curl noise",
                            "fractal noise", "shader noise", "marble",
                            "domain warp", "scratches", "brushed metal", "wood grain"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Seeded noise that fills 3D space without end, for mattes, texture, terrain and movement. The canvas is one "
                "slice of it. Answers a 0 to 1 value, and a direction that swirls, for warping and stirring."
            ),
            inputs=[
                io.Combo.Input(
                    "pattern", options=["smooth", "ridged", "cells", "cell edges", "random", "billow", "warped", "plates", "crystals",
                                        "spots", "scratches"],
                    default="smooth",
                    tooltip=(
                        "`smooth` = clouds; `ridged` = veins; `cells` = pebbles; `cell edges` = cracks; `random` = a value per "
                        "square; `billow` = puffs; `warped` = marble and smoke; `plates` = flat shards; `crystals` = facets; "
                        "`spots` = dots of many sizes; `scratches` = fine marks."
                    ),
                ),
                io.MultiType.Input(
                    io.Float.Input("scale", default=4.0, min=0.01, max=2000.0, step=0.1), [FIELD, io.Image, io.Mask],
                    tooltip="Features down the canvas: `2` = broad shapes; `40` = fine grain."),
                io.Int.Input("detail", default=4, min=1, max=10,
                             tooltip="Layers added, each twice as fine: `1` = soft blobs; `6` = crisp and busy."),
                io.MultiType.Input(
                    io.Float.Input("roughness", default=0.5, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How strong the finer layers are: `0.3` = smooth; `0.7` = gritty."),
                io.Float.Input("speed", default=0.0, min=0.0, max=60.0, step=0.01,
                               tooltip="How fast it changes: `0` = still; `0.3` = drifting; `4` = boiling."),
                io.Int.Input("hold", default=1, min=1, max=1000,
                             tooltip="Frames each moment stays up: `1` = smooth; `3` = the jitter of stop motion. Needs `speed`."),
                io.Int.Input("seed", default=0, min=0, max=0xFFFFFFFF, control_after_generate=False,
                             tooltip="The pattern drawn: `0`, `1`, `2` are three patterns, each the same at every size."),
                FIELD.Input("position", optional=True,
                            tooltip="Positions to read instead of the canvas's own, from Procedural Position, Combine or a warp. Its z goes into the noise."),
                FIELD.Input("evolve", optional=True,
                            tooltip="How far the noise has changed, on top of `speed`. Wire a beat or a curve to have sound stir it."),
                io.Float.Input("tile", default=0.0, min=0.0, max=1000.0, step=1.0,
                               tooltip="Canvases after which it repeats without a seam: `0` = never; `1` = opposite edges meet, for textures; `4` = every fourth. Into the picture it counts canvas heights, so a camera flown that far loops."),
                io.Float.Input("loop", default=0.0, min=0.0, max=100000.0, step=0.1,
                               tooltip="Seconds after which `speed` has brought it back to where it began: `0` = never; `4` = a clip of four seconds loops without a jump. Set it to the clip's length."),
                io.Float.Input("stretch", default=1.0, min=0.01, max=200.0, step=0.1,
                               tooltip="Its grain's width against its height: `1` = even; `12` = brushed metal, wood and water; `0.1` = rain."),
            ],
            outputs=[
                FIELD.Output(display_name="value", tooltip="The noise, 0 to 1."),
                FIELD.Output(display_name="flow", tooltip="A swirling direction, for Procedural Warp and Move Points."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, pattern="smooth", scale=4.0, detail=4, roughness=0.5, speed=0.0, hold=1, seed=0,
                position=None, evolve=None, tile=0.0, loop=0.0, stretch=1.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import fields

        keep(cls, pattern=pattern, scale=scale, detail=detail, roughness=roughness, speed=speed, hold=hold, seed=seed,
             position=position, evolve=evolve)
        return io.NodeOutput(*fields.noise(pattern, scale, detail, roughness, speed, seed, position, hold, evolve, tile, loop,
                                           stretch))
