"""When procedural looks play, and curves over time."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import BEATS, FIELD, TIMELINE


class ProceduralTimeline(io.ComfyNode):
    """Clips on up to eight lanes, and four curves."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralTimeline",
            display_name="Procedural Timeline",
            search_aliases=["WASProceduralTimeline", "Procedural Timeline", "sequencer", "edit", "keyframes", "curves",
                            "shots", "animation", "automation"],
            category="WAS Suite/Procedural/Flow",
            description=(
                "Say when each look plays, how it fades and how it meets the others, on lanes with a song's bars and a "
                "video's cuts marked. Its curves drive any control of any block; Procedural Director plays the looks."
            ),
            inputs=[
                io.String.Input("timeline", default="look 1 = Look 1\nlook 1: 0-2", multiline=True,
                                tooltip="What the timeline draws, one clip to a line, as `look 1: 8.5-16.4 in 0.1 blend add`, or a curve, as `knob 1: 0=0, 2=1 smooth`."),
                BEATS.Input("beats", optional=True, tooltip="Marks the bars and beats of a song on the timeline, for clips to snap to."),
                io.Image.Input("video", optional=True, tooltip="Marks this clip's own cuts on the timeline, for clips to snap to."),
            ],
            outputs=[
                TIMELINE.Output(display_name="timeline", tooltip="The clips and curves, for Procedural Director and Procedural Cue."),
                FIELD.Output(display_name="knob_1", tooltip="Curve 1 of the timeline, for any control of any block."),
                FIELD.Output(display_name="knob_2", tooltip="Curve 2 of the timeline, for any control of any block."),
                FIELD.Output(display_name="knob_3", tooltip="Curve 3 of the timeline, for any control of any block."),
                FIELD.Output(display_name="knob_4", tooltip="Curve 4 of the timeline, for any control of any block."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, timeline="", beats=None, video=None) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural.timeline import knob_field, parse

        keep(cls, beats=beats, video=video)
        made = parse(timeline)
        return io.NodeOutput(made, *(knob_field(made, number) for number in (1, 2, 3, 4)))
