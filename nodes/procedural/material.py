"""A height turned into the maps of a material."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


class ProceduralMaterial(io.ComfyNode):
    """Colour, normal, roughness, metal and occlusion maps from any height."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralMaterial",
            display_name="Procedural Material",
            search_aliases=["WASProceduralMaterial", "Procedural Material", "pbr", "normal map", "ambient occlusion", "roughness map",
                            "metallic", "substance", "bump", "texture maps", "orm"],
            category="WAS Suite/Procedural/Materials",
            description=(
                "Turn any height into a full material for Blender, Unreal, Unity or Three.js: normal, roughness, metal, "
                "occlusion and curvature, with a lit preview. Where the height tiles, so does every map."
            ),
            inputs=[
                io.MultiType.Input("height", [FIELD, io.Image, io.Mask],
                                   tooltip="What stands out, 0 to 1: Procedural Noise, a pattern's `edge`, a matte's distance, or a depth map."),
                io.MultiType.Input("color", [FIELD, io.Image], optional=True, tooltip="Its own colour, without light or shadow. Unwired = pale grey."),
                io.MultiType.Input(
                    io.Float.Input("depth", default=0.04, min=0.0, max=2.0, step=0.005), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights a height of 1 stands out: `0.005` = cloth; `0.04` = brick; `0.2` = rock."),
                io.MultiType.Input(
                    io.Float.Input("roughness", default=0.6, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How it shines: `0.1` = polished; `0.6` = satin; `1` = chalk. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("metal", default=0.0, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="What it is: `0` = stone, wood, cloth or skin; `1` = bare metal. Takes a field."),
                io.Float.Input("shading", default=0.03, min=0.002, max=0.5, step=0.002,
                               tooltip="Canvas heights around each place that `occlusion` and `curvature` look at: `0.01` = pores; `0.03` = joints; `0.1` = folds."),
                io.Combo.Input("normal_format", options=["OpenGL", "DirectX"], default="OpenGL",
                               tooltip="Which way green points in `normal`: `OpenGL` = up, for Blender, Unity and Three.js; `DirectX` = down, for Unreal."),
            ],
            outputs=[
                FIELD.Output(display_name="preview", tooltip="The material lit by a lamp from the upper left, to look at."),
                FIELD.Output(display_name="color", tooltip="Its own colour, for the base colour or albedo."),
                FIELD.Output(display_name="normal", tooltip="The normal map, in `normal_format`."),
                FIELD.Output(display_name="roughness", tooltip="The roughness map: black is polished."),
                FIELD.Output(display_name="metal", tooltip="The metallic map: white is bare metal."),
                FIELD.Output(display_name="occlusion", tooltip="Ambient occlusion: dark where the surface is shut in."),
                FIELD.Output(display_name="height", tooltip="The height, for displacement."),
                FIELD.Output(display_name="curvature", tooltip="Grey where flat, lighter on edges and darker in hollows, to wear paint off corners and gather dirt."),
                FIELD.Output(display_name="packed", tooltip="Occlusion in red, roughness in green and metal in blue: one picture for glTF and Unreal."),
                FIELD.Output(display_name="facing", tooltip="The way it points as a direction, for Procedural Relight."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, height, color=None, depth=0.04, roughness=0.6, metal=0.0, shading=0.03, normal_format="OpenGL") -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, fields
        from ...modules.procedural.material import maps_of, relit

        keep(cls, height=height, color=color, depth=depth, roughness=roughness, metal=metal)
        height, rough, bare = core.as_field(height), core.as_field(roughness), core.as_field(metal)
        look = fields.color_of("#c8c8c8" if color is None else color)
        made = maps_of(height, core.as_field(depth), shading, rough, bare, normal_format)
        lamp = tuple(core.constant(each) for each in (0.25, 0.15, 0.5))
        shown = relit(look, made["facing"], rough, bare, made["occlusion"], lamp, fields.color_of("#fff4e6"), core.constant(1.4))
        return io.NodeOutput(shown, look, made["normal"], rough, bare, made["occlusion"], height, made["curvature"],
                             made["packed"], made["facing"])
