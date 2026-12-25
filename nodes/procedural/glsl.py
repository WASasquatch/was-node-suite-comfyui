"""A shader written elsewhere, run as a field."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.compat.types import FIELD


#: A shader to start from.
DEFAULT = """void mainImage(out vec4 color, in vec2 at) {
  vec2 p = (at * 2.0 - iResolution.xy) / iResolution.y;
  float wave = 0.5 + 0.5 * sin(length(p) * 9.0 - iTime * 2.0);
  color = vec4(mix(vec3(0.07, 0.10, 0.30), vec3(1.0, 0.55, 0.30), wave), 1.0);
}"""


class ProceduralGLSL(io.ComfyNode):
    """A pasted GLSL shader as a colour field."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASProceduralGLSL",
            display_name="Procedural GLSL",
            search_aliases=["WASProceduralGLSL", "Procedural GLSL", "shadertoy", "glsl shader", "fragment shader", "import shader", "webgl", "custom shader"],
            category="WAS Suite/Procedural/Output",
            description=(
                "Run a GLSL shader from Shadertoy, ComfyUI or the web as one more look to warp, mask, mix and wrap "
                "round solids. Pictures, looks and sliders wire into it. It reads nothing but what is wired in, and "
                "a loop without an end is stopped."
            ),
            inputs=[
                io.String.Input("shader", default=DEFAULT, multiline=True,
                                tooltip="The whole shader, with a `mainImage` or a `main` function. Shadertoy sets its own licence for each one: without a note it is CC BY-NC-SA, so no selling."),
                io.MultiType.Input("picture_1", [FIELD, io.Image, io.Mask], optional=True,
                                   tooltip="Read as `iChannel0`, `u_image0` or the first picture named: any look, picture or video."),
                io.MultiType.Input("picture_2", [FIELD, io.Image, io.Mask], optional=True,
                                   tooltip="Read as `iChannel1`, `u_image1` or the second picture named."),
                io.MultiType.Input("picture_3", [FIELD, io.Image, io.Mask], optional=True,
                                   tooltip="Read as `iChannel2`, `u_image2` or the third picture named."),
                io.MultiType.Input("picture_4", [FIELD, io.Image, io.Mask], optional=True,
                                   tooltip="Read as `iChannel3`, `u_image3` or the fourth picture named."),
                io.MultiType.Input(
                    io.Float.Input("control_1", default=0.5, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Read as `u_float0`, or the first number the shader asks for by a name of its own: `0.5` = halfway for most. Takes a field."),
                io.MultiType.Input(
                    io.Float.Input("control_2", default=0.5, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Read as `u_float1`, or the second number the shader asks for: `0.5` = halfway for most."),
                io.MultiType.Input(
                    io.Float.Input("control_3", default=0.5, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Read as `u_float2`, or the third number the shader asks for: `0.5` = halfway for most."),
                io.MultiType.Input(
                    io.Float.Input("control_4", default=0.5, min=-100000.0, max=100000.0, step=0.01), [FIELD, io.Image, io.Mask],
                    tooltip="Read as `u_float3`, or the fourth number the shader asks for: `0.5` = halfway for most."),
                io.Combo.Input("edge", options=["mirror", "repeat", "clamp", "empty"], default="mirror",
                               tooltip="What lies past the borders once it is warped or moved: `mirror` = turned round; `repeat` = side by side; `clamp` = the last pixel; `empty` = clear."),
                io.Boolean.Input("opaque", default=True, tooltip="Whether the alpha it answers is ignored: `true` = solid, as most shaders expect; `false` = clear where it says so."),
            ],
            outputs=[
                FIELD.Output(display_name="color", tooltip="What the shader draws, as a look for any other block."),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.prompt],
        )

    @classmethod
    def fingerprint_inputs(cls, **inputs) -> str:
        from ...modules.interface.procedural_view import stamp

        return stamp()

    @classmethod
    def execute(cls, shader=DEFAULT, picture_1=None, picture_2=None, picture_3=None, picture_4=None, control_1=0.5,
                control_2=0.5, control_3=0.5, control_4=0.5, edge="mirror", opaque=True) -> io.NodeOutput:
        from ...modules.interface.procedural_view import keep
        from ...modules.procedural import core, foreign
        from ...modules.procedural.gl import compiles

        keep(cls, shader=shader, picture_1=picture_1, picture_2=picture_2, picture_3=picture_3, picture_4=picture_4,
             control_1=control_1, control_2=control_2, control_3=control_3, control_4=control_4)
        pictures = [None if each is None else core.as_field(each) for each in (picture_1, picture_2, picture_3, picture_4)]
        controls = [foreign.control(each) for each in (control_1, control_2, control_3, control_4)]
        made = foreign.foreign(shader, pictures, controls, opaque, edge)
        wrong = compiles(made.op[1]["ready"].text)
        if wrong:
            raise ValueError(f"the shader does not compile: {wrong}")
        return io.NodeOutput(made)
