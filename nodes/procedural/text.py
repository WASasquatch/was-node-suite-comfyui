"""Text as procedural shapes."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, POINTS, SHAPES
from ...modules.data import paths
from ...modules.image import draw


class ProceduralText(io.ComfyNode):
    """Lettering to outline, fill or cover with points."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralText",
            display_name="Procedural Text",
            search_aliases=["WASProceduralText", "Procedural Text", "type", "title", "lettering", "kinetic type",
                            "counter", "lower third", "typography"],
            category="WAS Suite/Procedural/Shapes",
            description=(
                "Words as shapes: fill them with a pattern, trace them, or give a swarm of points something to become. The "
                "second output is a point for each letter, to move, turn and colour them one by one."
            ),
            inputs=[
                io.String.Input("text", default="PROCEDURAL", multiline=True,
                                tooltip="The words, as `OPEN LATE`. `{value}` writes the number wired to `value`; `{value:.1f}` = one decimal; `{value:%}` = percent; `{value:clock}` = 1:05."),
                io.Combo.Input("font", options=list(paths.font_names()), default=draw.DEFAULT_FONT,
                               tooltip="The typeface. Fonts placed in ComfyUI/user/was-node-suite/fonts are listed by name."),
                io.MultiType.Input(
                    io.Float.Input("size", default=0.3, min=0.005, max=4.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Height of one line against the canvas: `0.3` = a title; `0.05` = a caption."),
                io.Float.Input("line_spacing", default=1.0, min=0.1, max=5.0, step=0.05,
                               tooltip="Distance between lines against their height: `0.8` = tight; `1.2` = open."),
                io.MultiType.Input(
                    io.Float.Input("center_x", default=0.5, min=-2.0, max=3.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Centre across the canvas, 0 to 1."),
                io.MultiType.Input(
                    io.Float.Input("center_y", default=0.5, min=-2.0, max=3.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Centre down the canvas, 0 to 1."),
                io.Combo.Input("align", options=["center", "left", "right"], default="center",
                               tooltip="Where lines meet `center_x`: `center` = their middles; `left` = where they start; `right` = where they end."),
                io.Combo.Input("fit", options=["off", "shrink", "fill"], default="off",
                               tooltip="`off` = `size` as set; `shrink` = made smaller when wider than `width`; `fill` = every line sized to `width`, like a poster."),
                io.MultiType.Input(
                    io.Float.Input("width", default=0.9, min=0.01, max=4.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Share of the canvas `fit` keeps the words to: `0.9` = nearly all; `0.5` = half."),
                io.MultiType.Input(
                    io.Float.Input("value", default=0.0, min=-1000000000.0, max=1000000000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="The number `{value}` writes, as `1250`. Wire Procedural Time or Remap for a counter."),
            ],
            outputs=[
                SHAPES.Output(display_name="shapes", tooltip="The letters' outlines."),
                POINTS.Output(display_name="letters", tooltip="A point for each letter, for Procedural Draw Points set to `letters` at size `1`. They carry `line`, `word`, and `share` from 0 for the first to 1 for the last."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, text="PROCEDURAL", font=draw.DEFAULT_FONT, size=0.3, line_spacing=1.0, center_x=0.5,
                center_y=0.5, align="center", fit="off", width=0.9, value=0.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import shapes

        keep(cls, text=text, font=font, size=size, line_spacing=line_spacing, center_x=center_x, center_y=center_y,
             width=width, value=value)
        laid = shapes.Letters(text, lambda pixels: draw.load_font(pixels, None, font), size, center_x, center_y, line_spacing,
                              align, fit, width, value)
        return io.NodeOutput(shapes.lettering(laid), shapes.letters_of(laid))
