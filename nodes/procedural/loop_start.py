"""The top of a procedural loop."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, POINTS, PROCEDURAL_LOOP


class ProceduralLoopStart(io.ComfyNode):
    """What a loop remembers, as it stands on each pass."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        held = io.MatchType.Template("held", [FIELD, POINTS])
        return io.Schema(
            node_id="WASProceduralLoopStart",
            display_name="Procedural Loop Start",
            search_aliases=["WASProceduralLoopStart", "Procedural Loop Start", "simulate", "feedback", "repeat",
                            "reaction diffusion", "particles"],
            category="WAS Suite/Procedural/Flow",
            description=(
                "Begin a loop that remembers a field or points. Build the next value from `state` with any blocks, "
                "then close it with Procedural Loop End: feedback, growth, particles and simulations."
            ),
            inputs=[
                io.MatchType.Input("initial", held, tooltip="What the loop starts from: a field, or points."),
                io.Int.Input("detail", default=0, min=0, max=8192, step=8,
                             tooltip="Rows a field is remembered at: `0` = the canvas's own; `512` = the same growth at every size, and quicker. Points ignore it."),
            ],
            outputs=[
                io.MatchType.Output(held, display_name="state", tooltip="The value as the last pass left it."),
                PROCEDURAL_LOOP.Output(display_name="loop", tooltip="Wire to Procedural Loop End."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, initial, detail=0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural.flow import loop_start

        keep(cls, initial=initial, detail=detail)
        return io.NodeOutput(*loop_start(initial, detail))
