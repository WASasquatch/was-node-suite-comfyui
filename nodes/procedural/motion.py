"""A clip's measured motion as a procedural field."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, MOTION


class ProceduralMotion(io.ComfyNode):
    """How a clip moves, frame by frame."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralMotion",
            display_name="Procedural Motion",
            search_aliases=["WASProceduralMotion", "Procedural Motion", "optical flow", "motion map", "velocity"],
            category="WAS Suite/Procedural/Fields",
            description=(
                "How a clip moves, as a direction in canvas heights a second. Drags fluid, throws points and marks "
                "whatever is moving."
            ),
            inputs=[MOTION.Input("motion", tooltip="The movement, from Video Motion on the same clip.")],
            outputs=[
                FIELD.Output(display_name="direction", tooltip="Which way each position is moving, and how fast."),
                FIELD.Output(display_name="speed", tooltip="How fast alone: a matte of what moves, after Procedural Remap."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, motion) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import fields

        keep(cls, motion=motion)
        return io.NodeOutput(*fields.motion(motion))
