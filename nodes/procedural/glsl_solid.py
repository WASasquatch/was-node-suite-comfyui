"""A 3D solid written in GLSL, as a field."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


#: A solid to start from.
DEFAULT = """// x runs right, y up and z towards the viewer. The canvas is 1 tall, with 0 in its middle.
uniform float u_float0; // control_1

float solid(vec3 p) {
  float ball = length(p) - 0.35;
  float waves = sin(p.x * 30.0) * sin(p.y * 30.0) * sin(p.z * 30.0);
  return ball - 0.03 * u_float0 * waves;
}

void surface(vec3 p, vec3 n, inout vec3 color, inout float roughness, inout float metal) {
  float raised = smoothstep(0.34, 0.37, length(p));
  color = mix(vec3(0.05, 0.03, 0.02), vec3(0.95, 0.60, 0.28), raised);
  roughness = mix(0.7, 0.25, raised);
  metal = 1.0;
}"""


class ProceduralGLSLSolid(io.ComfyNode):
    """A solid and its material from pasted GLSL functions."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralGLSLSolid",
            display_name="Procedural GLSL Solid",
            search_aliases=["WASProceduralGLSLSolid", "Procedural GLSL Solid", "sdf", "signed distance", "distance function", "raymarching",
                            "sculpt", "code solid", "csg"],
            category="WAS Suite/Procedural/Space",
            description=(
                "Sculpt a 3D solid in a few lines of GLSL: one function gives the distance to its surface, another its "
                "colour, roughness and metal. Turn it into a real model with Procedural Mesh, or join it with other solids."
            ),
            inputs=[
                io.String.Input("shader", default=DEFAULT, multiline=True,
                                tooltip="GLSL with `float solid(vec3 p)`, below 0 inside, and, for its look, `void surface(vec3 p, vec3 n, inout vec3 color, inout float roughness, inout float metal)`."),
                io.MultiType.Input(
                    io.Float.Input("control_1", default=0.5, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Read as `u_float0`, once the shader declares `uniform float u_float0;`: `0.5` = halfway for most. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("control_2", default=0.5, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Read as `u_float1`, once the shader declares `uniform float u_float1;`: `0.5` = halfway for most."),
                io.MultiType.Input(
                    io.Float.Input("control_3", default=0.5, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Read as `u_float2`, once the shader declares `uniform float u_float2;`: `0.5` = halfway for most."),
                io.MultiType.Input(
                    io.Float.Input("control_4", default=0.5, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Read as `u_float3`, once the shader declares `uniform float u_float3;`: `0.5` = halfway for most."),
            ],
            outputs=[
                FIELD.Output(display_name="solid", tooltip="Distance to the surface in canvas heights, below 0 inside."),
                FIELD.Output(display_name="color", tooltip="The colour `surface` gives it, white where there is none."),
                FIELD.Output(display_name="roughness", tooltip="The roughness `surface` gives it: 0 polished, 1 dull."),
                FIELD.Output(display_name="metal", tooltip="The metal `surface` gives it: 1 for bare metal."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, shader=DEFAULT, control_1=0.5, control_2=0.5, control_3=0.5, control_4=0.5) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import foreign

        keep(cls, shader=shader, control_1=control_1, control_2=control_2, control_3=control_3, control_4=control_4)
        controls = [foreign.control(each) for each in (control_1, control_2, control_3, control_4)]
        return io.NodeOutput(*foreign.solid_of(shader, controls))
