"""The bottom of a procedural loop."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, POINTS, PROCEDURAL_LOOP


class ProceduralLoopEnd(io.ComfyNode):
    """What a loop has built so far."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        held = io.MatchType.Template("held", [FIELD, POINTS])
        return io.Schema(
            node_id="WASProceduralLoopEnd",
            display_name="Procedural Loop End",
            search_aliases=["WASProceduralLoopEnd", "Procedural Loop End", "simulate", "feedback", "repeat"],
            category="WAS Suite/Procedural/Flow",
            description=(
                "Close a loop from Procedural Loop Start. With `over_time` on it is a simulation, one step for each "
                "frame; otherwise the blocks repeat a set number of times on every frame."
            ),
            inputs=[
                PROCEDURAL_LOOP.Input("loop", tooltip="From Procedural Loop Start."),
                io.MatchType.Input("next", held, tooltip="The next value, built from `state`. The same kind the loop started from."),
                io.Int.Input("passes", default=1, min=1, max=1000,
                             tooltip="Times the blocks run on each frame: `1` = one step; `16` = faster growth."),
                io.Boolean.Input("over_time", default=True,
                                 tooltip="`true` = each frame carries on from the last, a simulation; `false` = starts again on every frame."),
            ],
            outputs=[io.MatchType.Output(held, display_name="result", tooltip="What the loop has built at each frame.")],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, loop, next, passes=1, over_time=True) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural.flow import loop_end

        keep(cls, loop=loop, next=next, passes=passes, over_time=over_time)
        return io.NodeOutput(loop_end(loop, next, passes, over_time))
