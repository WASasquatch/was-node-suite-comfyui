"""Procedural work taken elsewhere: as one shader's text, or as a web page that plays."""

from __future__ import annotations

import json

from .core import COLOR, Field, Run
from .draw import finished
from .shader import NoShader, written_out

__all__ = ["STYLES", "page", "text"]

#: Ways one shader is written.
STYLES = ("shadertoy", "glsl")

#: What each part that no single shader can hold is called on the canvas.
_NAMES = {
    "blur": "Procedural Blur", "marks": "Procedural Draw Points", "strokes": "Procedural Draw Shapes",
    "raster": "Procedural Text, a loop or a fluid", "levels": "a picture or video", "table": "a beat map",
    "beat": "a beat map", "track": "a beat map", "spectrum": "Procedural Spectrum", "away": "Procedural Shape Field", "foreign": "Procedural GLSL",
    "wrap": "Procedural Wrap set to `mirror` or `repeat`", "pass": "Procedural Wrap set to `mirror` or `repeat`",
}

_TOY = """// Made with Procedural Math Functions, WAS Node Suite for ComfyUI. Paste it into Shadertoy's Image tab.
#define TIME {time}
#define FPS {fps}
#define FRAMES {frames}
#define ONE (iFrame < 0 ? 2 : 1)

{body}
void mainImage(out vec4 made, in vec2 at) {{
  R = vec4(iResolution.xy, iResolution.x / iResolution.y, 1.0 / iResolution.y);
  made = vec4(picture(vec2(at.x, iResolution.y - at.y)).rgb, 1.0);
}}
"""

_PLAIN = """#version 300 es
// Made with Procedural Math Functions, WAS Node Suite for ComfyUI. Set `u_resolution` to the size in pixels and `u_time` to the seconds.
precision highp float;
precision highp int;
uniform vec2 u_resolution;
uniform float u_time;
layout(location = 0) out vec4 fragColor0;
#define TIME {time}
#define FPS {fps}
#define FRAMES {frames}
#define ONE (u_resolution.x < 0.0 ? 2 : 1)

{body}
void main() {{
  R = vec4(u_resolution, u_resolution.x / u_resolution.y, 1.0 / u_resolution.y);
  fragColor0 = picture(vec2(gl_FragCoord.x, u_resolution.y - gl_FragCoord.y));
}}
"""


def text(field: Field, background: Field, width: int, height: int, frames: int, fps: float, style: str = "shadertoy") -> str:
    """A field as one fragment shader.

    Args:
        field: The field.
        background: Colour behind whatever is clear.
        width: Pixels across, for its shape.
        height: Pixels down, for its shape.
        frames: Frames before it starts again, 1 for one that never does.
        fps: Frames a second.
        style: One of :data:`STYLES`.

    Raises:
        ValueError: Part of it does not fit in one shader.
    """
    from .gl import available, on_thread

    if not available():
        raise ValueError("this machine cannot build shaders: ComfyUI's own shader support did not start")
    run = Run(width, height, max(1, frames), fps)
    run.shaders = True
    whole = finished(field, background)
    from .gl import Drawer

    run.drawer = Drawer(run)
    try:
        body = on_thread(written_out, whole, run.drawer)
    except NoShader as error:
        name = _NAMES.get(str(error).split()[0] if str(error) else "", "a part of it")
        raise ValueError(f"this work does not fit in one shader, because of {name}. Export it as a `web page`, which "
                         f"holds any number of them") from None
    clock = "iTime" if style == "shadertoy" else "u_time"
    length = frames / fps
    values = {"time": f"mod({clock}, {length:.6g})" if frames > 1 and "." in f"{length:.6g}" else
              f"mod({clock}, {length:.6g}.0)" if frames > 1 else clock,
              "fps": f"{float(fps):.6g}" + ("" if "." in f"{float(fps):.6g}" else ".0"), "frames": f"{float(max(1, frames)):.1f}"}
    return (_TOY if style == "shadertoy" else _PLAIN).format(body=body, **values)


#: Bytes of drawing instructions one page may hold.
MAX_PAGE = 160_000_000


def page(field: Field, background: Field, width: int, height: int, frames: int, fps: float, title: str = "",
         step=None) -> str:
    """A field as a web page that draws it with its own shaders.

    Args:
        field: The field.
        background: Colour behind whatever is clear.
        width: Pixels across.
        height: Pixels down.
        frames: Frames in the loop.
        fps: Frames a second.
        title: Shown on the browser's tab.
        step: Called after each frame.

    Raises:
        ValueError: It takes too much to say, or there is no shader support.
    """
    import html

    from .gl import available, recorded

    if not available():
        raise ValueError("this machine cannot build shaders: ComfyUI's own shader support did not start")
    run = Run(width, height, max(1, frames), fps)
    run.shaders = True
    packed, about = recorded(run, finished(field, background), max(1, frames), MAX_PAGE, step)
    about = {**about, "width": width, "height": height, "fps": fps}
    return (_PAGE.replace("@TITLE@", html.escape(title or "Procedural Math Functions")[:200])
            .replace("@ABOUT@", json.dumps(about).replace("<", "\\u003c")).replace("@DATA@", packed))


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title>
<style>
html, body { margin: 0; height: 100%; background: #0b0b0d; color: #9a9aa2; font: 14px/1.5 system-ui, sans-serif; }
body { display: flex; align-items: center; justify-content: center; }
canvas { max-width: 100vw; max-height: 100vh; }
p { position: fixed; inset: auto 0 45% 0; text-align: center; margin: 0; }
</style>
</head>
<body>
<canvas></canvas>
<p>Loading</p>
<script type="application/json" id="about">@ABOUT@</script>
<script type="text/plain" id="data">@DATA@</script>
<script>
"use strict";
(async () => {
  const say = document.querySelector("p");
  try {
    const about = JSON.parse(document.getElementById("about").textContent);
    const raw = Uint8Array.from(atob(document.getElementById("data").textContent), (c) => c.charCodeAt(0));
    const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream("deflate"));
    const bytes = await new Response(stream).arrayBuffer();
    const said = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes, 0, about.words)));
    const store = said.blobs.map(([start, size]) => bytes.slice(about.words + start, about.words + start + size));
    const canvas = document.querySelector("canvas");
    canvas.width = about.width;
    canvas.height = about.height;
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: false });
    if (!gl || !gl.getExtension("EXT_color_buffer_float") || !gl.getExtension("OES_texture_float_linear")) {
      throw new Error("This browser cannot draw to float textures");
    }
    gl.getExtension("EXT_float_blend");
    const things = new Map([[0, null]]);
    const places = new Map();
    const views = { f: Float32Array, h: Uint16Array, u: Uint32Array };
    const read = (value) => {
      if (value === null || typeof value !== "object") return value;
      if ("o" in value) return things.get(value.o) ?? null;
      if ("b" in value) return new views[value.t](store[value.b]);
      if ("l" in value) {
        const key = `${value.l[0]}.${value.l[1]}`;
        if (!places.has(key)) places.set(key, gl.getUniformLocation(things.get(value.l[0]), value.l[1]));
        return places.get(key);
      }
      return value;
    };
    const play = (calls) => {
      for (const index of calls) {
        const [name, args, made] = said.calls[index];
        const answer = gl[name](...args.map(read));
        if (!made) continue;
        // A thing made again when the loop comes round takes the place of the last one.
        const last = things.get(made);
        if (last && made[0] === "t") gl.deleteTexture(last);
        things.set(made, answer);
      }
    };
    gl.bindVertexArray(gl.createVertexArray());
    play(said.begin);
    const show = gl.createProgram();
    for (const [sort, text] of [[gl.VERTEX_SHADER, said.show[0]], [gl.FRAGMENT_SHADER, said.show[1]]]) {
      const part = gl.createShader(sort);
      gl.shaderSource(part, text);
      gl.compileShader(part);
      gl.attachShader(show, part);
    }
    gl.linkProgram(show);
    say.remove();
    let drawn = -1;
    const start = performance.now();
    const tick = () => {
      const frame = Math.floor(((performance.now() - start) / 1000) * about.fps) % said.frames.length;
      if (frame !== drawn) {
        // Frames build on the ones before them, so those passed over are played too.
        while (drawn !== frame) {
          drawn = (drawn + 1) % said.frames.length;
          play(said.frames[drawn].calls);
        }
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.viewport(0, 0, about.width, about.height);
        gl.useProgram(show);
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D, things.get(said.frames[drawn].picture));
        gl.uniform1i(gl.getUniformLocation(show, "T0"), 0);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
      }
      requestAnimationFrame(tick);
    };
    tick();
  } catch (error) {
    say.textContent = error.message;
  }
})();
</script>
</body>
</html>
"""
