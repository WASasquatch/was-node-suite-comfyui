"""A mark drawn at every point."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, POINTS
from ...modules.data import paths
from ...modules.image import draw


class ProceduralDrawPoints(io.ComfyNode):
    """Dots, crosses, letters or pictures, one for each point."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralDrawPoints",
            display_name="Procedural Draw Points",
            search_aliases=["WASProceduralDrawPoints", "Procedural Draw Points", "halftone", "ascii", "mosaic",
                            "cross stitch", "particles", "stipple", "instance"],
            category="WAS Suite/Procedural/Draw",
            description=(
                "Draw a mark at every point, each with its own size, colour and angle. Wire a photo into `size` for "
                "a halftone, letters for ASCII, or a whole graph as the mark itself."
            ),
            inputs=[
                POINTS.Input("points", tooltip="Where marks are drawn."),
                io.Combo.Input(
                    "mark", options=["circle", "square", "line", "cross", "plus", "ring", "triangle", "letters", "picture"],
                    default="circle",
                    tooltip="What is drawn. `letters` uses `text`; `picture` draws whatever is wired to `picture`.",
                ),
                io.MultiType.Input(
                    io.Float.Input("size", default=0.9, min=0.0, max=100.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Width against the gap between points: `1` = touching; `0.3` = sparse. Wire a field to size each mark."),
                io.MultiType.Input(
                    io.String.Input("color", default="#111111"), [FIELD, io.Image],
                    tooltip="One colour, as `#111111`. Wire a picture or field to colour each mark by what is under it."),
                io.MultiType.Input(
                    io.Float.Input("angle", default=0.0, min=-100.0, max=100.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Turns of the mark: `0.25` = a quarter turn. A direction is followed. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("thickness", default=0.25, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Line width against the mark, for `line`, `cross`, `plus` and `ring`. Takes a field."),
                io.Combo.Input("join", options=["cover", "add", "in order"], default="cover",
                               tooltip="Where marks meet: `cover` = like ink; `add` = like light, for glowing particles; `in order` = each over the last, the nearest on top for 3D points."),
                io.String.Input("text", default="PROCEDURAL ", tooltip="Letters drawn by `letters`, as `HELLO `, spelled out from point to point. The points of a Procedural Text draw their own."),
                io.Combo.Input("font", options=list(paths.font_names()), default=draw.DEFAULT_FONT, tooltip="The typeface `letters` uses."),
                io.MultiType.Input("choice", [FIELD, io.Image, io.Mask], optional=True,
                                   tooltip="Picks each point's letter instead: 0 the first, 1 the last. Order the text light to dark for ASCII."),
                io.MultiType.Input("picture", [FIELD, io.Image], optional=True,
                                   tooltip="What `picture` draws in each mark, its whole canvas inside. Procedural Attribute varies it per point."),
            ],
            outputs=[FIELD.Output(display_name="color", tooltip="The marks, clear between them, to lay over anything.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, points, mark="circle", size=0.9, color="#111111", angle=0.0, thickness=0.25, join="cover",
                text="PROCEDURAL ", font=draw.DEFAULT_FONT, choice=None, picture=None) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields
        from ...modules.procedural.draw import marks

        keep(cls, points=points, mark=mark, size=size, color=color, angle=angle, thickness=thickness, join=join,
             text=text, font=font, choice=choice, picture=picture)
        if mark == "picture" and picture is None:
            raise ValueError("Procedural Draw Points is set to draw `picture` and nothing is wired to its picture "
                             "input. Wire a picture or a procedural colour there, or choose another mark")
        return io.NodeOutput(marks(
            points, mark, core.as_field(size), fields.color_of(color), fields.turns_of(core.as_field(angle)),
            core.as_field(thickness), join, text, None if choice is None else core.as_field(choice),
            lambda pixels: draw.load_font(pixels, None, font), None if picture is None else core.as_field(picture)))
