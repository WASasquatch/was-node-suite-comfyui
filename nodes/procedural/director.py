"""Procedural looks played by a timeline."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, TIMELINE


class ProceduralDirector(io.ComfyNode):
    """Up to eight looks laid over one another as a timeline says."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralDirector",
            display_name="Procedural Director",
            search_aliases=["WASProceduralDirector", "Procedural Director", "timeline", "layers", "visualizer",
                            "vj", "compositor"],
            category="WAS Suite/Procedural/Flow",
            description=(
                "Play up to eight looks over a picture or video, each while its clips on Procedural Timeline run, faded "
                "and blended as they say. A look is worked out only while it shows."
            ),
            inputs=[
                TIMELINE.Input("timeline", tooltip="When each look plays, from Procedural Timeline: lane 1 plays `look_1`."),
                io.Float.Input("softness", default=0.2, min=0.0, max=1.0, step=0.01,
                               tooltip="Edge of a fade that goes through `wipe`: `0` = hard; `0.2` = soft."),
                io.MultiType.Input("under", [FIELD, io.Image], optional=True, tooltip="What plays beneath every look, such as the video itself."),
                io.MultiType.Input("look_1", [FIELD, io.Image], optional=True,
                                   tooltip="The look on lane 1, laid over the picture under it while its clips play."),
                io.MultiType.Input("look_2", [FIELD, io.Image], optional=True,
                                   tooltip="The look on lane 2, laid over lane 1 while its clips play."),
                io.MultiType.Input("look_3", [FIELD, io.Image], optional=True,
                                   tooltip="The look on lane 3, laid over lane 2 while its clips play."),
                io.MultiType.Input("look_4", [FIELD, io.Image], optional=True,
                                   tooltip="The look on lane 4, laid over lane 3 while its clips play."),
                io.MultiType.Input("look_5", [FIELD, io.Image], optional=True,
                                   tooltip="The look on lane 5, laid over lane 4 while its clips play."),
                io.MultiType.Input("look_6", [FIELD, io.Image], optional=True,
                                   tooltip="The look on lane 6, laid over lane 5 while its clips play."),
                io.MultiType.Input("look_7", [FIELD, io.Image], optional=True,
                                   tooltip="The look on lane 7, laid over lane 6 while its clips play."),
                io.MultiType.Input("look_8", [FIELD, io.Image], optional=True,
                                   tooltip="The look on lane 8, laid over lane 7 while its clips play."),
                io.MultiType.Input("wipe", [FIELD, io.Mask, io.Image], optional=True,
                                   tooltip="Fades spread in where this is brightest first, instead of evenly: noise, depth or a drawn mask."),
            ],
            outputs=[
                FIELD.Output(display_name="color", tooltip="The looks as the timeline plays them, over `under`."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, timeline, softness=0.2, under=None, look_1=None, look_2=None, look_3=None, look_4=None,
                look_5=None, look_6=None, look_7=None, look_8=None, wipe=None) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.timeline import direct

        keep(cls, under=under, look_1=look_1, look_2=look_2, look_3=look_3, look_4=look_4, look_5=look_5,
             look_6=look_6, look_7=look_7, look_8=look_8, wipe=wipe)
        wired = (look_1, look_2, look_3, look_4, look_5, look_6, look_7, look_8)
        looks = {number: core.as_field(look) for number, look in enumerate(wired, start=1) if look is not None}
        color = direct(timeline, looks, None if under is None else core.as_field(under),
                       None if wipe is None else core.as_field(wipe), softness)
        return io.NodeOutput(color)
