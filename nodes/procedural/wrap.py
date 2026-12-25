"""A flat look laid over 3D space."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralWrap(io.ComfyNode):
    """A flat field wrapped round a tube, a ball or the ground."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralWrap",
            display_name="Procedural Wrap",
            search_aliases=["WASProceduralWrap", "Procedural Wrap", "uv map", "texture mapping", "project", "cylinder", "sphere map"],
            category="WAS Suite/Procedural/Space",
            description=(
                "Lay a flat look, picture, video or spectrum over 3D space, as paper round a tube or tiles on the "
                "ground. Use it as the surface of a 3D view, or take it off a solid to raise it as relief."
            ),
            inputs=[
                io.MultiType.Input("field", [FIELD, io.Image, io.Mask],
                                   tooltip="The flat look laid over space: a picture, a video or anything drawn on the canvas."),
                io.Combo.Input("onto", options=["tube", "square tube", "ball", "ground", "position"], default="tube",
                               tooltip="`tube` = round a tunnel; `square tube` = on four walls; `ball` = round a globe; `ground` = lying flat; `position` = wherever the `position` wire says."),
                io.Combo.Input("tile", options=["mirror", "repeat", "endless"], default="mirror",
                               tooltip="`mirror` = canvases side by side with no seams; `repeat` = side by side; `endless` = keeps going, for noise, formulas and sound."),
                io.Int.Input("around", default=4, min=1, max=64,
                             tooltip="Canvases round a tube or a ball: `4` = four. An even number meets itself."),
                io.MultiType.Input(
                    io.Float.Input("length", default=1.0, min=0.01, max=1000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights one canvas covers along the way: `1` = one; `3` = stretched to three."),
                FIELD.Input("position", optional=True,
                            tooltip="Positions to lay it by instead of the space's own, measured from the middle of the canvas."),
            ],
            outputs=[
                FIELD.Output(display_name="field", tooltip="The look laid over space, still a value, direction or colour."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, field, onto="tube", tile="mirror", around=4, length=1.0, position=None) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.space import wrap

        keep(cls, field=field, length=length, position=position)
        return io.NodeOutput(wrap(core.as_field(field), onto, tile, around, core.as_field(length), position))
