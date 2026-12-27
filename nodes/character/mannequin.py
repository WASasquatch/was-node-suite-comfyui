"""A whole human figure to dress, pose and move."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import MODEL_3D


class CharacterMannequin(io.ComfyNode):
    """Make a human figure of any adult build, rigged and ready to move."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASCharacterMannequin",
            display_name="Character Mannequin",
            search_aliases=["WASCharacterMannequin", "Character Mannequin", "human", "person", "body", "figure", "base mesh", "dummy", "man", "woman",
                            "makehuman", "basemesh", "rigged figure", "anatomy"],
            category="WAS Suite/3D/Character",
            description=(
                "Make an adult human figure of any build, with a skeleton, fingers, eyes and a mouth that can speak. Dress it with "
                "Mesh Attach and Mesh Cloth, stand it with Character Pose and move it with Character Motion."
            ),
            inputs=[
                io.Float.Input("sex", default=1.0, min=0.0, max=1.0, step=0.01, display_mode=io.NumberDisplay.slider, tooltip="The build: `0` = a woman's; `1` = a man's; `0.5` = between them."),
                io.Float.Input("age", default=25.0, min=18.0, max=90.0, step=1.0, tooltip="Years: `25` = young; `60` = lined and heavier in the face; `80` = old."),
                io.Float.Input("muscle", default=0.6, min=0.0, max=1.0, step=0.01, display_mode=io.NumberDisplay.slider, tooltip="How strong it is: `0` = slight; `0.5` = average; `1` = an athlete."),
                io.Float.Input("weight", default=0.5, min=0.0, max=1.0, step=0.01, display_mode=io.NumberDisplay.slider, tooltip="How heavy it is: `0` = thin; `0.5` = average; `1` = stout."),
                io.Float.Input("height", default=1.8, min=0.05, max=100.0, step=0.01, tooltip="Metres from sole to crown: `1.8`; `0.3` = an artist's lay figure."),
                io.Combo.Input("pose", options=["A-pose", "T-pose", "arms down"], default="A-pose",
                               tooltip="How it stands at rest: `A-pose` = arms half lowered, which bends best; `T-pose` = arms level, as VRM files want it; `arms down` = at its sides."),
                io.Combo.Input("hands", options=["relaxed", "open", "gripping", "fist", "right holds", "left holds"], default="relaxed",
                               tooltip="`relaxed` = fingers a little bent, as they hang; `open` = straight and spread; `gripping` = round a handle or a cup; `fist` = closed; `right holds`, `left holds` = one gripping, the other relaxed."),
                io.Int.Input("detail", default=1, min=0, max=3, step=1, tooltip="How smooth its surface is: `0` = 27 thousand triangles; `1` = 110 thousand; `2` = 440 thousand, for close views; `3` = 1.7 million."),
                io.String.Input("color", default="#9a9189", tooltip="Its colour, as `#c0a060` or `orange`."),
                io.Float.Input("roughness", default=0.55, min=0.0, max=1.0, step=0.01, tooltip="How it shines: `0.2` = lacquered; `0.55` = satin; `1` = chalk."),
                io.Boolean.Input("face", default=True, tooltip="`true` = teeth, a tongue and expressions: blinking, moods and the five mouth shapes of speech; `false` = a still face."),
                io.String.Input("name", default="", advanced=True, tooltip="What its body is called in the model. Empty = `figure`."),
            ],
            outputs=[
                MODEL_3D.Output("model_3d", tooltip="The rigged figure, facing the viewer with its feet at 0, for the character and mesh nodes, Three Load Model and 3D Model Save."),
                io.Mesh.Output("mesh", tooltip="The same model as one mesh for core's mesh nodes and Save 3D Model. The skeleton is left out."),
                io.String.Output("report", tooltip="Its size, bones, expressions and the time taken."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def execute(cls, sex=1.0, age=25.0, muscle=0.6, weight=0.5, height=1.8, pose="A-pose", hands="relaxed", detail=1, color="#9a9189", roughness=0.55, face=True,
                name="") -> io.NodeOutput:
        import time

        from ...modules.character import mannequin
        from ...modules.model3d import made

        began = time.perf_counter()
        name = made.named(name, "figure")
        model = mannequin.made(sex, age, muscle, weight, height, pose, hands, detail, made.surface(name, color, roughness, 0.0), bool(face), name)
        said = f"{height:g} m tall, {model.triangle_count:,} triangles, {model.skeleton.count} bones"
        return made.answer(cls, model, "Character Mannequin", said, time.perf_counter() - began, counts={"bones": model.skeleton.count, "expressions": len(model.expressions)})
