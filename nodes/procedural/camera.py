"""A camera any field can fly."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, PROCEDURAL_CAMERA


class ProceduralCamera(io.ComfyNode):
    """Where a 3D view is taken from, and which way it looks."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralCamera",
            display_name="Procedural Camera",
            search_aliases=["WASProceduralCamera", "Procedural Camera", "fly through", "dolly", "orbit", "viewpoint", "camera path", "flight"],
            category="WAS Suite/Procedural/Space",
            description=(
                "A camera placed and turned by any wire: time, a beat, a curve or a formula. It starts where the "
                "canvas fills the view, travels along z, and can follow a path that bends the whole space with it."
            ),
            inputs=[
                io.MultiType.Input(
                    io.Float.Input("x", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights right of the way: `0` = on it; below 0 = left. Read at the middle of the canvas."),
                io.MultiType.Input(
                    io.Float.Input("y", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights below the way: `0` = on it; `-1` = one above, for a view from the air."),
                io.MultiType.Input(
                    io.Float.Input("z", default=-1.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Distance travelled: `-1` = the canvas fills the view. Wire seconds times a speed, or a beat count for a push on each beat."),
                io.MultiType.Input(
                    io.Float.Input("pan", default=0.0, min=-100000.0, max=100000.0, step=1.0), [FIELD, io.Image, io.Mask],
                    tooltip="Degrees turned right: `30` = looking to the side; `180` = looking back."),
                io.MultiType.Input(
                    io.Float.Input("tilt", default=0.0, min=-100000.0, max=100000.0, step=1.0), [FIELD, io.Image, io.Mask],
                    tooltip="Degrees turned upwards: `-20` = looking down at the ground."),
                io.MultiType.Input(
                    io.Float.Input("roll", default=0.0, min=-100000.0, max=100000.0, step=1.0), [FIELD, io.Image, io.Mask],
                    tooltip="Degrees rolled clockwise: `90` = on its side. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("lens", default=1.0, min=0.02, max=20.0, step=0.05), [FIELD, io.Image, io.Mask],
                    tooltip="How wide it sees: `0.5` = a long lens; `1` = natural; `2.5` = very wide and fast."),
                io.MultiType.Input("path", [FIELD], optional=True,
                                   tooltip="How the way bends: a direction read at each `z`, such as the formula `way(sin(z * 0.3), 0)`. Everything seen bends along with it. Unwired = straight."),
            ],
            outputs=[
                PROCEDURAL_CAMERA.Output(display_name="camera", tooltip="The camera, for Procedural 3D View, Volume and 3D Points. One camera can serve several."),
                FIELD.Output(display_name="looking", tooltip="The way each pixel looks through space. Wire it into the position of Noise or Pattern for a sky."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, x=0.0, y=0.0, z=-1.0, pan=0.0, tilt=0.0, roll=0.0, lens=1.0, path=None) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.space import Camera

        keep(cls, x=x, y=y, z=z, pan=pan, tilt=tilt, roll=roll, lens=lens, path=path)
        held = Camera(*(core.as_field(each) for each in (x, y, z, pan, tilt, roll)), path, core.as_field(lens))
        return io.NodeOutput(held, held.direction())
