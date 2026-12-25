"""A procedural graph written as text."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import BEAT_KEYS, BEATS, FIELD
from ...modules.procedural.script import DEFAULT


class ProceduralScript(io.ComfyNode):
    """Blocks named and joined in lines of text, by a person or a language model."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralScript",
            display_name="Procedural Script",
            search_aliases=["WASProceduralScript", "Procedural Script", "code", "director", "llm shader", "text to shader",
                            "generate shader", "language model"],
            category="WAS Suite/Procedural/Output",
            description=(
                "Write a whole procedural graph as a few lines of text, or have a language model write it with the built-in "
                "Procedural Director skill. Nothing in it can run code or read files. One button lays it out as nodes."
            ),
            inputs=[
                io.String.Input("script", default=DEFAULT, multiline=True,
                                tooltip="Lines such as `sky = noise(scale=4)`, ending with `out = ...`. Every procedural block is there by name. A language model's whole answer can be wired in: the script is found in it."),
                io.MultiType.Input("image", [FIELD, io.Image, io.Mask], optional=True,
                                   tooltip="What the script calls `image`: a picture, clip or look. Unwired = a drawn landscape."),
                io.MultiType.Input("image_2", [FIELD, io.Image, io.Mask], optional=True, tooltip="What the script calls `image_2`, such as the picture a wipe goes to."),
                io.MultiType.Input("image_3", [FIELD, io.Image, io.Mask], optional=True, tooltip="What the script calls `image_3`, such as a depth map or a logo."),
                io.MultiType.Input("mask", [FIELD, io.Mask, io.Image], optional=True, tooltip="What the script calls `mask`: white where the subject is. Unwired = white all over."),
                io.MultiType.Input("beats", [BEATS, BEAT_KEYS], optional=True, tooltip="What the script calls `beats`: a song from Audio Beat Map, for beat(beats, \"kick\")."),
                io.Audio.Input("audio", optional=True, tooltip="What the script calls `audio`: the sound itself, for spectrum(audio)."),
                io.MultiType.Input(
                    io.Float.Input("knob_1", default=0.5, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="What the script calls `knob_1`, to turn without rewriting it: `0` = least; `1` = most. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("knob_2", default=0.5, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="What the script calls `knob_2`: `0` = least; `1` = most. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("knob_3", default=0.5, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="What the script calls `knob_3`: `0` = least; `1` = most. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("knob_4", default=0.5, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="What the script calls `knob_4`: `0` = least; `1` = most. Takes a field."),
                io.Combo.Input("on_trouble", options=["stop", "tell"], default="stop",
                               tooltip="What a mistake in the script does: `stop` = ends the run with its line; `tell` = goes on with a clear picture and says it in `trouble`, for a model to try again."),
            ],
            outputs=[
                FIELD.Output(display_name="color", tooltip="What the script draws, for Procedural Render or any other block."),
                io.String.Output(display_name="trouble", tooltip="What is wrong and on which line, for a language model to put right. Empty when all is well."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, script=DEFAULT, image=None, image_2=None, image_3=None, mask=None, beats=None, audio=None, knob_1=0.5,
                knob_2=0.5, knob_3=0.5, knob_4=0.5, on_trouble="stop") -> io.NodeOutput:
        from ...modules import log
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.landscape import landscape
        from ...modules.procedural.script import WIRES, Trouble, blocks, built, read

        given = {"image": image, "image_2": image_2, "image_3": image_3, "mask": mask, "beats": beats, "audio": audio,
                 "knob_1": knob_1, "knob_2": knob_2, "knob_3": knob_3, "knob_4": knob_4}
        keep(cls, script=script, **given)
        for name in ("image", "image_2", "image_3"):
            given[name] = landscape() if given[name] is None else given[name]
        given["mask"] = core.constant(1.0) if mask is None else mask
        given |= {name: core.as_field(value) for name, value in given.items() if name.startswith("knob")}
        table = blocks()
        try:
            made = read(script, table, WIRES)
            for note in made.notes:
                log.get_logger("procedural.script").info("Procedural Script, %s", note)
            return io.NodeOutput(core.as_field(built(made, table, given)), "")
        except Trouble as error:
            if on_trouble == "tell":
                return io.NodeOutput(core.constant((0.0, 0.0, 0.0, 0.0), core.COLOR), str(error))
            raise ValueError(f"Procedural Script, {error}") from None
