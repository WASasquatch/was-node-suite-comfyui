"""A flat look lit again."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralRelight(io.ComfyNode):
    """A picture or material lit by a lamp that can move."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralRelight",
            display_name="Procedural Relight",
            search_aliases=["WASProceduralRelight", "Procedural Relight", "light", "normal map lighting", "relighting", "spot light",
                            "pbr render", "specular", "lamp"],
            category="WAS Suite/Procedural/Materials",
            description=(
                "Light any picture or material with a lamp held over it. Wire a normal map from Procedural Material or an "
                "estimated one, and move the lamp with time, a beat or a tracked subject."
            ),
            inputs=[
                io.MultiType.Input("color", [FIELD, io.Image], tooltip="What is lit. A base colour map gives the cleanest light; a photo keeps the light it has."),
                io.MultiType.Input("normal", [FIELD, io.Image], optional=True,
                                   tooltip="The way each place points: a normal map, or the `facing` of Procedural Material. Unwired = flat."),
                io.MultiType.Input(
                    io.Float.Input("lamp_x", default=0.3, min=-10.0, max=10.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="The lamp's place across the canvas: `0` = left; `1` = right. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("lamp_y", default=0.2, min=-10.0, max=10.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="The lamp's place down the canvas: `0` = top; `1` = bottom. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("lamp_height", default=0.5, min=0.01, max=100.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights the lamp is held above it: `0.1` = raking light; `0.5` = near; `5` = like the sun."),
                io.MultiType.Input(
                    io.String.Input("lamp_color", default="#fff4e6"), [FIELD, io.Image], tooltip="The lamp's colour, as `#ffb070` for a sunset."),
                io.MultiType.Input(
                    io.Float.Input("brightness", default=1.4, min=0.0, max=100.0, step=0.05), [FIELD, io.Image, io.Mask],
                    tooltip="How bright the lamp is: `1` = as it was; `3` = strong. Takes a field."),
                io.Float.Input("shade", default=0.8, min=0.0, max=1.0, step=0.01,
                               tooltip="Share of the light that comes from the lamp: `0.3` = a hint; `0.8` = clear; `1` = black where it does not reach."),
                io.Float.Input("falloff", default=0.0, min=0.0, max=20.0, step=0.05,
                               tooltip="How quickly it dies away across the canvas: `0` = never; `1` = a pool of light; `5` = a candle."),
                io.MultiType.Input(
                    io.Float.Input("roughness", default=0.6, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How it shines: `0.1` = wet; `0.6` = satin; `1` = chalk. Takes a field or a roughness map."),
                io.MultiType.Input(
                    io.Float.Input("metal", default=0.0, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="What it is: `0` = stone, wood, cloth or skin; `1` = bare metal. Takes a field."),
                io.MultiType.Input("occlusion", [FIELD, io.Image, io.Mask], optional=True, tooltip="Where light is shut out, dark, from Procedural Material or an estimated map."),
                io.Float.Input("reflections", default=0.5, min=0.0, max=4.0, step=0.05,
                               tooltip="How much of a studio stands mirrored in it: `0` = the lamp alone; `0.5` = usual; `1` = for metal."),
                io.Combo.Input("normal_format", options=["OpenGL", "DirectX"], default="OpenGL",
                               tooltip="Which way green points in a normal map: `OpenGL` = up; `DirectX` = down. Lumps that look like dents need the other."),
            ],
            outputs=[
                FIELD.Output(display_name="color", tooltip="The look, lit."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, color, normal=None, lamp_x=0.3, lamp_y=0.2, lamp_height=0.5, lamp_color="#fff4e6", brightness=1.4, shade=0.8,
                falloff=0.0, roughness=0.6, metal=0.0, occlusion=None, reflections=0.5, normal_format="OpenGL") -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields
        from ...modules.procedural.material import facing_of, relit

        keep(cls, color=color, normal=normal, lamp_x=lamp_x, lamp_y=lamp_y, lamp_height=lamp_height, lamp_color=lamp_color,
             brightness=brightness, roughness=roughness, metal=metal, occlusion=occlusion)
        facing = None if normal is None else facing_of(core.as_field(normal), normal_format)
        lamp = tuple(core.as_field(each) for each in (lamp_x, lamp_y, lamp_height))
        return io.NodeOutput(relit(fields.color_of(color), facing, core.as_field(roughness), core.as_field(metal),
                                   None if occlusion is None else core.as_field(occlusion), lamp, fields.color_of(lamp_color),
                                   core.as_field(brightness), shade, falloff, reflections))
