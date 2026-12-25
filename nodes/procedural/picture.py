"""A picture or clip as a procedural field."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralPicture(io.ComfyNode):
    """A picture read as a field, with its fit and edges chosen."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralPicture",
            display_name="Procedural Picture",
            search_aliases=["WASProceduralPicture", "Procedural Picture", "shader texture", "image field", "sampler"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "Bring a picture or clip into a procedural graph, choosing how it fits the canvas and what lies "
                "past its edges. A clip plays one frame for each frame drawn."
            ),
            inputs=[
                io.Image.Input("image", optional=True,
                               tooltip="The picture, or a clip whose frames play in order and start again. Unwired = a drawn landscape, to try a graph with."),
                io.Combo.Input(
                    "fit", options=["cover", "contain", "stretch"], default="cover",
                    tooltip="`cover` = fills the canvas, cropping; `contain` = all of it shown; `stretch` = forced to shape.",
                ),
                io.Combo.Input(
                    "edge", options=["clamp", "repeat", "mirror", "empty"], default="clamp",
                    tooltip=(
                        "What a warp finds past the border: `clamp` = the edge pixels drawn out; `repeat` = tiles; "
                        "`mirror` = flipped tiles; `empty` = nothing."
                    ),
                ),
                io.Int.Input("hold", default=1, min=1, max=1000,
                             tooltip="Frames each picture of a clip stays up: `1` = smooth; `2` = on twos; `3` = stop motion."),
                io.Mask.Input("mask", optional=True, tooltip="Shows the picture where white, such as a cut-out subject."),
                io.MultiType.Input("delay", [FIELD, io.Mask, io.Image, io.Float], optional=True,
                                   tooltip="Seconds late each place sees a clip: a gradient up to `1` = slit scan; `0.2` everywhere = an echo; below `0` = ahead."),
            ],
            outputs=[
                FIELD.Output(display_name="color", tooltip="The picture's colour."),
                FIELD.Output(display_name="alpha", tooltip="Where the picture shows, 0 to 1."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, image=None, fit="cover", edge="clamp", hold=1, mask=None, delay=None) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.landscape import landscape

        keep(cls, image=image, fit=fit, edge=edge, hold=hold, mask=mask, delay=delay)
        color = landscape(mask) if image is None else \
            core.picture(image, mask, edge, fit, hold, None if delay is None else core.as_field(delay))
        alpha = core.Field(core.VALUE, lambda place: color.at(place)[..., 3:], (color,))
        return io.NodeOutput(color, alpha)
