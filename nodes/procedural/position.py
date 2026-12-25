"""Where each position of the canvas is, as fields."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralPosition(io.ComfyNode):
    """Position measured from a centre, straight and round."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralPosition",
            display_name="Procedural Position",
            search_aliases=["WASProceduralPosition", "Procedural Position", "uv", "coordinates", "polar", "falloff",
                            "gradient"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Where each part of the canvas is, measured from a centre you place. The start of gradients, "
                "falloffs, stripes and rays, with distances in canvas heights and a third axis into the picture."
            ),
            inputs=[
                io.MultiType.Input(
                    io.Float.Input("center_x", default=0.5, min=-2.0, max=3.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Centre across the canvas: `0` = left; `0.5` = middle; `1` = right."),
                io.MultiType.Input(
                    io.Float.Input("center_y", default=0.5, min=-2.0, max=3.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Centre down the canvas: `0` = top; `0.5` = middle; `1` = bottom."),
                io.MultiType.Input(
                    io.Float.Input("turn", default=0.0, min=-360.0, max=360.0, step=1.0), [FIELD, io.Image, io.Mask],
                    tooltip="Degrees the x and y directions are turned, as `45` for diagonal stripes."),
                io.MultiType.Input(
                    io.Float.Input("center_z", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Centre into the picture, in canvas heights: `0` = on the canvas; `2` = two behind it."),
            ],
            outputs=[
                FIELD.Output(display_name="x", tooltip="Distance right of the centre, below 0 to its left."),
                FIELD.Output(display_name="y", tooltip="Distance below the centre, below 0 above it."),
                FIELD.Output(display_name="distance", tooltip="Distance from the centre, for round falloffs and rings."),
                FIELD.Output(display_name="angle", tooltip="Direction round the centre, 0 to 1, for rays and spirals."),
                FIELD.Output(display_name="position", tooltip="x, y and z together, to warp and hand to Procedural Noise."),
                FIELD.Output(display_name="z", tooltip="Distance into the picture. 0 on the canvas; it counts inside solids, 3D views and volumes."),
                FIELD.Output(display_name="reach", tooltip="Distance from the centre through space, for balls and shells."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, center_x=0.5, center_y=0.5, turn=0.0, center_z=0.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import fields

        keep(cls, center_x=center_x, center_y=center_y, turn=turn, center_z=center_z)
        made = fields.position(center_x, center_y, turn, center_z)
        return io.NodeOutput(made["x"], made["y"], made["distance"], made["angle"], made["position"],
                             made["z"], made["reach"])
