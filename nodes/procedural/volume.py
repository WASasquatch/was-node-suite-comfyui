"""What a camera sees looking through a field."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, PROCEDURAL_CAMERA


class ProceduralVolume(io.ComfyNode):
    """A coloured field seen through, as cloud or as hanging sheets."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralVolume",
            display_name="Procedural Volume",
            search_aliases=["WASProceduralVolume", "Procedural Volume", "clouds", "fog", "nebula", "smoke", "volumetric", "paper layers", "parallax"],
            category="WAS Suite/Procedural/Space",
            description=(
                "Look or fly through any coloured field, thick where it is solid and clear where it is not. Makes "
                "clouds, nebulae and fog from 3D noise, or hangs flat sheets of paper or glass one behind another."
            ),
            inputs=[
                PROCEDURAL_CAMERA.Input("camera", tooltip="Where it is seen from, from Procedural Camera."),
                io.MultiType.Input("field", [FIELD, io.Image],
                                   tooltip="The colour filling the space. Its transparency is how thick it is: multiply a colour by noise for cloud."),
                io.Combo.Input("how", options=["cloud", "sheets"], default="cloud",
                               tooltip="`cloud` = thickness adds up; `sheets` = flat slices across the way, each with its own `random` in a Procedural Formula or Attribute."),
                io.Float.Input("gap", default=0.15, min=0.01, max=100.0, step=0.01,
                               tooltip="Canvas heights between slices: `0.05` = fine and slow; `0.2` = quick; for sheets, `0.7` = one every 0.7."),
                io.MultiType.Input(
                    io.Float.Input("density", default=1.0, min=0.0, max=1000.0, step=0.1), [FIELD, io.Image, io.Mask],
                    tooltip="How thick a cloud is: `0.3` = haze; `1` = cloud; `5` = nearly solid. Takes a field, read at the middle of the canvas."),
                io.MultiType.Input(
                    io.Float.Input("fade", default=4.0, min=0.05, max=1000.0, step=0.1), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights away at which it is half gone: `2` = close; `8` = far and slower."),
            ],
            outputs=[
                FIELD.Output(display_name="color", tooltip="What the camera sees, clear where nothing is in the way."),
                FIELD.Output(display_name="depth", tooltip="Canvas heights to where it turns solid, for hiding points behind it."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, camera, field, how="cloud", gap=0.15, density=1.0, fade=4.0) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.space import through

        keep(cls, camera=camera, field=field, density=density, fade=fade)
        made = through(camera, core.as_field(field), how, gap, core.as_field(density), core.as_field(fade))
        return io.NodeOutput(made["color"], made["depth"])
