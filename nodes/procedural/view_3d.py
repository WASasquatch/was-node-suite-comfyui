"""What a camera sees of a solid."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD, PROCEDURAL_CAMERA


class Procedural3DView(io.ComfyNode):
    """A solid drawn from a camera, painted by any field."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProcedural3DView",
            display_name="Procedural 3D View",
            search_aliases=["WASProcedural3DView", "Procedural 3D View", "raymarch", "ray march", "render 3d", "sdf render", "terrain", "tunnel", "fly through", "visualizer"],
            category="WAS Suite/Procedural/Space",
            description=(
                "See any solid through a camera, painted by any look, and lit by a lamp with shadows, shine and "
                "reflections. What is far fades to clear, or to a sky. The other outputs let any block light, fog or "
                "texture it."
            ),
            inputs=[
                PROCEDURAL_CAMERA.Input("camera", tooltip="Where it is seen from, from Procedural Camera."),
                io.MultiType.Input("solid", [FIELD],
                                   tooltip="What is seen: Procedural Solid, joined solids, or any maths where below 0 is inside."),
                io.MultiType.Input("surface", [FIELD, io.Image], optional=True,
                                   tooltip="What it is made of: 3D noise, a pattern, a colour, or a flat look through Procedural Wrap. Unwired = white."),
                io.MultiType.Input(
                    io.Float.Input("fade", default=8.0, min=0.05, max=1000.0, step=0.1), [FIELD, io.Image, io.Mask],
                    tooltip="Canvas heights away at which it is half gone: `2` = a dark cave; `8` = a long view."),
                io.Float.Input("shade", default=0.6, min=0.0, max=1.0, step=0.01,
                               tooltip="Darkens sides seen edge on: `0` = flat colour; `0.6` = solid; `1` = harsh."),
                io.Float.Input("crevices", default=0.3, min=0.0, max=1.0, step=0.01,
                               tooltip="Darkens corners and hollows: `0` = none; `0.5` = deep."),
                io.Int.Input("samples", default=1, min=1, max=4,
                             tooltip="Looks taken per pixel each way: `1` = fast; `2` = smooth edges, four times slower."),
                FIELD.Input("lamp", optional=True,
                            tooltip="The way to a lamp, a direction from Procedural Combine: x right, y down, z into the picture, so `-1` in z = from the front. Unwired = lit from the camera."),
                io.Float.Input("shadow", default=0.0, min=0.0, max=1.0, step=0.01,
                               tooltip="How dark the shadows a `lamp` throws are: `0` = none, fast; `0.8` = strong."),
                io.MultiType.Input(
                    io.Float.Input("roughness", default=1.0, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="How it shines: `1` = no shine at all; `0.5` = satin; `0.1` = polished. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("metal", default=0.0, min=0.0, max=1.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="What it is: `0` = plastic, stone or skin; `1` = bare metal, coloured by `surface`. Takes a field."),
                io.MultiType.Input("sky", [FIELD, io.Image], optional=True,
                                   tooltip="What stands all around, seen behind the solid and mirrored in it. Unwired = clear behind, and a plain studio in the reflections."),
            ],
            outputs=[
                FIELD.Output(display_name="color", tooltip="What the camera sees, clear where there is nothing or it has faded away."),
                FIELD.Output(display_name="depth", tooltip="Canvas heights to the surface, for fog, blur or hiding points behind it."),
                FIELD.Output(display_name="light", tooltip="Shading and fade alone, 0 to 1."),
                FIELD.Output(display_name="position", tooltip="Where on the surface each pixel lands, measured from the middle of the canvas."),
                FIELD.Output(display_name="facing", tooltip="The way the surface points. Procedural Math `dot` with a direction makes a lamp."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, camera, solid, surface=None, fade=8.0, shade=0.6, crevices=0.3, samples=1,
                lamp=None, shadow=0.0, roughness=1.0, metal=0.0, sky=None) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core
        from ...modules.procedural.space import Lighting, seen

        keep(cls, camera=camera, solid=solid, surface=surface, fade=fade, lamp=lamp, roughness=roughness,
             metal=metal, sky=sky)
        plain = all(isinstance(each, (int, float)) for each in (roughness, metal)) and roughness >= 1 and metal <= 0
        lights = Lighting(lamp, shadow, None if plain else core.as_field(roughness), None if plain else core.as_field(metal),
                          None if sky is None else core.as_field(sky))
        made = seen(camera, core.as_field(solid), None if surface is None else core.as_field(surface),
                    core.as_field(fade), shade, crevices, samples=samples, lights=lights)
        return io.NodeOutput(made["color"], made["depth"], made["light"], made["position"], made["facing"])
