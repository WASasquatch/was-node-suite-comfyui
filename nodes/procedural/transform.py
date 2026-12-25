"""Any field moved, turned and scaled in space."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralTransform(io.ComfyNode):
    """A field read from moved, turned and scaled positions."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralTransform",
            display_name="Procedural Transform",
            search_aliases=["WASProceduralTransform", "Procedural Transform", "move", "translate", "rotate", "scale", "fly through noise", "scroll", "3d transform"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Move, turn and scale anything through 3D space: noise, a pattern, a picture, a solid or a whole "
                "look. Wire time into move_z to travel through noise, or a beat into scale to make a look pulse."
            ),
            inputs=[
                io.MultiType.Input("field", [FIELD, io.Image, io.Mask],
                                   tooltip="What is moved: any field, picture or solid."),
                io.MultiType.Input(
                    io.Float.Input("move_x", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights moved right: `0.5` = half a canvas; below 0 = left. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("move_y", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights moved down: `0.5` = half a canvas; below 0 = up. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("move_z", default=0.0, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights moved into the picture. On noise, wire time here and the canvas slices through it: `-1` = one canvas height deeper."),
                io.MultiType.Input(
                    io.Float.Input("turn", default=0.0, min=-100000.0, max=100000.0, step=1.0), [FIELD, io.Image, io.Mask],
                    tooltip="Degrees turned clockwise: `45` = an eighth of a turn. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("tilt", default=0.0, min=-100000.0, max=100000.0, step=1.0), [FIELD, io.Image, io.Mask],
                    tooltip="Degrees the top leans away: `45` = leaning back; `90` = lying flat."),
                io.MultiType.Input(
                    io.Float.Input("pan", default=0.0, min=-100000.0, max=100000.0, step=1.0), [FIELD, io.Image, io.Mask],
                    tooltip="Degrees the right side turns away: `45` = seen from an angle; `180` = from behind."),
                io.MultiType.Input(
                    io.Float.Input("scale", default=1.0, min=-1000.0, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Size against what it was: `0.5` = half; `2` = double. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("center_x", default=0.5, min=-2.0, max=3.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Point it turns and grows about, across the canvas: `0` = left; `1` = right."),
                io.MultiType.Input(
                    io.Float.Input("center_y", default=0.5, min=-2.0, max=3.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Point it turns and grows about, down the canvas: `0` = top; `1` = bottom."),
            ],
            outputs=[
                FIELD.Output(display_name="field", tooltip="The moved field, still a value, direction, colour or solid."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, field, move_x=0.0, move_y=0.0, move_z=0.0, turn=0.0, tilt=0.0, pan=0.0, scale=1.0, center_x=0.5,
                center_y=0.5) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields

        keep(cls, field=field, move_x=move_x, move_y=move_y, move_z=move_z, turn=turn, tilt=tilt, pan=pan, scale=scale,
             center_x=center_x, center_y=center_y)
        given = (core.as_field(each) for each in (turn, tilt, pan, scale, center_x, center_y))
        move = fields.join(core.as_field(move_x), core.as_field(move_y), core.as_field(move_z))
        return io.NodeOutput(fields.transform(core.as_field(field), move, *given))
