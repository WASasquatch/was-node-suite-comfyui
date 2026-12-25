"""Points hung in space, seen through a camera."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, POINTS, PROCEDURAL_CAMERA


class Procedural3DPoints(io.ComfyNode):
    """Points placed in depth, met and passed by a camera."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProcedural3DPoints",
            display_name="Procedural 3D Points",
            search_aliases=["WASProcedural3DPoints", "Procedural 3D Points", "stars", "starfield", "warp speed", "3d particles", "dust", "snow", "swarm in space"],
            category="WAS Suite/Procedural/Space",
            description=(
                "Hang points in space, so stars, scraps, letters or a whole swarm come towards the camera and pass "
                "it. Each is drawn larger as it nears, and can stay hidden behind what stands in front of it."
            ),
            inputs=[
                PROCEDURAL_CAMERA.Input("camera", tooltip="Where they are seen from, from Procedural Camera."),
                POINTS.Input("points", tooltip="The points. Where each stands on the canvas is where it hangs across the way."),
                io.Float.Input("reach", default=12.0, min=0.5, max=1000.0, step=0.5,
                               tooltip="Canvas heights ahead that are filled with them: `4` = close by; `12` = far ahead."),
                io.MultiType.Input(
                    io.Float.Input("spread", default=1.0, min=0.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How far apart they hang against their places on the canvas: `0.5` = down the middle; `3` = all around. Takes a field."),
                io.MultiType.Input("depth", [FIELD, io.Image, io.Mask], optional=True,
                                   tooltip="How far along the way each one hangs, a field read at each point. Unwired = scattered over `reach`."),
                io.Boolean.Input("again", default=True, tooltip="Bring each back ahead once it is passed: `true` = without end; `false` = passed once."),
                io.Boolean.Input("shuffle", default=True, tooltip="Bring each back somewhere else: `true` = never the same twice; `false` = keeps its place, for words and grids."),
                io.MultiType.Input("behind", [FIELD, io.Image, io.Mask], optional=True,
                                   tooltip="The `depth` of a 3D view or volume: points beyond it are hidden. Unwired = all are seen."),
            ],
            outputs=[
                POINTS.Output(display_name="points", tooltip="The points as the camera sees them. They carry `depth`, and `near` from 0 far away to 1 at the camera."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, camera, points, reach=12.0, spread=1.0, depth=None, again=True, shuffle=True, behind=None) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.space import travelling

        keep(cls, camera=camera, points=points, spread=spread, depth=depth, behind=behind)
        return io.NodeOutput(travelling(camera, points, reach, core.as_field(spread),
                                        None if depth is None else core.as_field(depth), again, shuffle,
                                        None if behind is None else core.as_field(behind)))
