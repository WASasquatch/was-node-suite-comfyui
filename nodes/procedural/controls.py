"""Named knobs that drive a whole graph."""

from __future__ import annotations

from comfy_api.latest import io


class ProceduralControls(io.ComfyNode):
    """Up to eight numbers, each with a name and an output."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralControls",
            display_name="Procedural Controls",
            search_aliases=["WASProceduralControls", "Procedural Controls", "global controls", "macro", "knobs", "master",
                            "control panel"],
            category="WAS Suite/Procedural/Flow",
            description=(
                "Named knobs for a whole graph, such as Energy, Travel and Glow. Wire one into as many blocks as it "
                "should drive, or into any other node's number, and turn everything from one place."
            ),
            inputs=[
                io.String.Input("names", default="Energy\nSpeed\nGlow", multiline=True,
                                tooltip="One name to a line, eight at most, as `Energy`. Each line is a knob and an output."),
                io.Float.Input("knob_1", default=1.0, min=-100000.0, max=100000.0, step=0.01,
                               tooltip="The first knob's value, as `0.5`, shown under the name on line 1 of `names`."),
                io.Float.Input("knob_2", default=1.0, min=-100000.0, max=100000.0, step=0.01,
                               tooltip="The second knob's value, as `0.5`, shown under the name on line 2 of `names`."),
                io.Float.Input("knob_3", default=1.0, min=-100000.0, max=100000.0, step=0.01,
                               tooltip="The third knob's value, as `0.5`, shown under the name on line 3 of `names`."),
                io.Float.Input("knob_4", default=1.0, min=-100000.0, max=100000.0, step=0.01,
                               tooltip="The fourth knob's value, as `0.5`, shown under the name on line 4 of `names`."),
                io.Float.Input("knob_5", default=1.0, min=-100000.0, max=100000.0, step=0.01,
                               tooltip="The fifth knob's value, as `0.5`, shown under the name on line 5 of `names`."),
                io.Float.Input("knob_6", default=1.0, min=-100000.0, max=100000.0, step=0.01,
                               tooltip="The sixth knob's value, as `0.5`, shown under the name on line 6 of `names`."),
                io.Float.Input("knob_7", default=1.0, min=-100000.0, max=100000.0, step=0.01,
                               tooltip="The seventh knob's value, as `0.5`, shown under the name on line 7 of `names`."),
                io.Float.Input("knob_8", default=1.0, min=-100000.0, max=100000.0, step=0.01,
                               tooltip="The eighth knob's value, as `0.5`, shown under the name on line 8 of `names`."),
            ],
            outputs=[
                io.Float.Output(display_name="knob_1", tooltip="The first knob, for any number on any node."),
                io.Float.Output(display_name="knob_2", tooltip="The second knob, for any number on any node."),
                io.Float.Output(display_name="knob_3", tooltip="The third knob, for any number on any node."),
                io.Float.Output(display_name="knob_4", tooltip="The fourth knob, for any number on any node."),
                io.Float.Output(display_name="knob_5", tooltip="The fifth knob, for any number on any node."),
                io.Float.Output(display_name="knob_6", tooltip="The sixth knob, for any number on any node."),
                io.Float.Output(display_name="knob_7", tooltip="The seventh knob, for any number on any node."),
                io.Float.Output(display_name="knob_8", tooltip="The eighth knob, for any number on any node."),
            ],
        )

    @classmethod
    def execute(cls, names="", knob_1=1.0, knob_2=1.0, knob_3=1.0, knob_4=1.0, knob_5=1.0, knob_6=1.0, knob_7=1.0,
                knob_8=1.0) -> io.NodeOutput:
        return io.NodeOutput(knob_1, knob_2, knob_3, knob_4, knob_5, knob_6, knob_7, knob_8)
