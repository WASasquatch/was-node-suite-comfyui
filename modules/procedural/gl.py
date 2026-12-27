"""Shader passes drawn on the graphics card through ANGLE, on a thread of their own."""

from __future__ import annotations

import ctypes
import logging
import queue
import threading
import weakref
from concurrent.futures import Future

import numpy as np
import torch

from .core import CHANNELS, COLOR, VALUE, VECTOR, Field, Run
from .shader import NoShader, Source, Texture, mark_source, source_of

__all__ = ["Drawer", "available", "compiles", "draw", "on_thread", "recorded"]

log = logging.getLogger("was-node-suite")

VERTEX = """#version 300 es
void main() { vec2 at = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2); gl_Position = vec4(at * 2.0 - 1.0, 0.0, 1.0); }
"""

#: Halves a picture, an odd last row or column standing for itself.
HALVE = """#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D T0; layout(location = 0) out vec4 made;
void main() {
  ivec2 at = ivec2(gl_FragCoord.xy) * 2, most = textureSize(T0, 0) - 1;
  made = (texelFetch(T0, at, 0) + texelFetch(T0, min(at + ivec2(1, 0), most), 0) + texelFetch(T0, min(at + ivec2(0, 1), most), 0)
          + texelFetch(T0, min(at + ivec2(1, 1), most), 0)) * 0.25;
}
"""

#: One direction of a Gaussian.
SOFTEN = """#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D T0; uniform vec4 B; layout(location = 0) out vec4 made;
void main() {
  ivec2 at = ivec2(gl_FragCoord.xy), most = textureSize(T0, 0) - 1, way = ivec2(B.xy);
  int reach = int(B.w);
  vec4 total = vec4(0.0);
  float weight = 0.0;
  for (int k = -reach; k <= reach; k++) {
    float share = exp(-0.5 * float(k * k) / (B.z * B.z));
    total += texelFetch(T0, clamp(at + way * k, ivec2(0), most), 0) * share;
    weight += share;
  }
  made = total / weight;
}
"""

#: Stands a square on every point.
STAND = """#version 300 es
precision highp float;
layout(location = 0) in vec4 a; layout(location = 1) in vec4 b; layout(location = 2) in vec4 c; layout(location = 3) in vec2 d;
uniform vec2 W; uniform float SPREAD;
flat out vec4 at; flat out vec4 way; flat out vec4 tint; flat out vec2 own;
void main() {
  at = a; way = b; tint = c; own = d;
  float reach = ceil(max(a.z, 0.5) * SPREAD + 1.0);
  vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
  gl_Position = vec4((a.xy + corner * reach) / W * 2.0 - 1.0, 0.0, 1.0);
}
"""

#: The head of a mark's fragments where nothing is drawn inside it.
MARK_HEAD = """#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
"""

#: What a mark covers, and what it adds to the sheet.
MARK = """
precision highp sampler2DArray;
flat in vec4 at; flat in vec4 way; flat in vec4 tint; flat in vec2 own;
uniform sampler2DArray LETTERS; uniform float ROOMY;
layout(location = 1) out vec4 cleared;
float covered(vec2 q, float r, float thin) {
  float away;
#if SORT == 0
  away = length(q) - r;
#elif SORT == 1
  away = max(abs(q.x), abs(q.y)) - r;
#elif SORT == 5
  away = abs(length(q) - (r - thin)) - thin;
#elif SORT == 6
  away = max(q.y - r * 0.5, abs(q.x) * 0.8660254 - q.y * 0.5 - r * 0.5);
#else
#if SORT == 3
  q = vec2(q.x + q.y, q.y - q.x) * 0.70710678;
  r *= 1.25;
#endif
  away = max(abs(q.x) - r, abs(q.y) - thin);
#if SORT != 2
  away = min(away, max(abs(q.y) - r, abs(q.x) - thin));
#endif
#endif
  return clamp(0.5 - away, 0.0, 1.0);
}
void main() {
  vec2 d = gl_FragCoord.xy - at.xy, q = vec2(d.x * way.x + d.y * way.y, d.y * way.x - d.x * way.y);
  float r = max(at.z, 0.5);
  vec4 color = tint;
#if SORT == 7
  vec2 uv = (q / r / ROOMY + 1.0) * 0.5;
  float cover = texture(LETTERS, vec3(uv, way.w)).r * step(0.0, min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y)));
#else
  float cover = covered(q, r, at.w);
#endif
#ifdef INNER
  vec2 spot = (q / r + 1.0) * 0.5;
  color = look(P(vec2(spot.x * R.z, spot.y), 0.0, 0.5 / r, own.x, own.y)) * tint.a;
#endif
  cover *= way.z;
  if (cover <= 0.0) discard;
  float alpha = color.a * cover;
  made = vec4(color.rgb * cover, alpha);
  cleared = vec4(log(1.0 - clamp(alpha, 0.0, 0.9999)), 0.0, 0.0, 1.0);
}
"""

#: Marks that meet, as sheets of film laid over one another in no order.
JOIN = """#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D T0; uniform sampler2D T1; uniform vec4 B; layout(location = 0) out vec4 made;
void main() {
  vec4 paint = texelFetch(T0, ivec2(gl_FragCoord.xy), 0);
  float alpha = 1.0 - exp(texelFetch(T1, ivec2(gl_FragCoord.xy), 0).r);
  if (alpha > 0.9995) alpha = 1.0;
  made = vec4(B.x > 0.5 ? paint.rgb : paint.rgb / max(paint.a, 1e-6) * alpha, alpha);
}
"""

#: Stands a box round every piece of a line.
STRETCH = """#version 300 es
precision highp float;
layout(location = 0) in vec4 a; layout(location = 1) in vec4 b; layout(location = 2) in vec4 c; layout(location = 3) in vec4 d;
uniform vec2 W;
flat out vec4 ends; flat out vec2 wide; flat out vec4 one; flat out vec4 two;
void main() {
  ends = a; wide = b.xy; one = c; two = d;
  vec2 way = a.zw - a.xy;
  float far = length(way), reach = max(max(b.x, b.y), 0.5) + 1.5;
  way = far > 1e-6 ? way / far : vec2(1.0, 0.0);
  vec2 corner = vec2(gl_VertexID & 1, gl_VertexID >> 1) * 2.0 - 1.0;
  vec2 spot = (corner.x < 0.0 ? a.xy : a.zw) + way * corner.x * reach + vec2(-way.y, way.x) * corner.y * reach;
  gl_Position = vec4(spot / W * 2.0 - 1.0, 0.0, 1.0);
}
"""

#: A piece of a line drawn with a round nib.
NIB = """#version 300 es
precision highp float;
flat in vec4 ends; flat in vec2 wide; flat in vec4 one; flat in vec4 two;
uniform float SUM; layout(location = 0) out vec4 made;
void main() {
  vec2 way = ends.zw - ends.xy;
  float along = clamp(dot(gl_FragCoord.xy - ends.xy, way) / max(dot(way, way), 1e-9), 0.0, 1.0);
  float r = mix(wide.x, wide.y, along), away = length(gl_FragCoord.xy - ends.xy - way * along);
  float held = clamp(max(r, 0.5) + 0.5 - away, 0.0, 1.0) * min(r * 2.0, 1.0);
  if (held <= 0.0) discard;
  made = SUM > 0.5 ? mix(one, two, along) * held : vec4(held);
}
"""

#: Lines where they are widest, in their average colour.
INK = """#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D T0; uniform sampler2D T1; layout(location = 0) out vec4 made;
void main() {
  vec4 paint = texelFetch(T0, ivec2(gl_FragCoord.xy), 0);
  float cover = texelFetch(T1, ivec2(gl_FragCoord.xy), 0).r;
  made = vec4(paint.rgb / max(paint.a, 1e-6) * cover, cover);
}
"""

#: A picture as other shaders expect it: picture codes, its first row at the bottom.
HAND = """#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D T0; layout(location = 0) out vec4 made;
vec3 encode(vec3 l) { return mix(l * 12.92, 1.055 * pow(max(l, vec3(1e-8)), vec3(0.4166666667)) - 0.055, step(vec3(0.0031308), l)); }
void main() {
  ivec2 size = textureSize(T0, 0), at = ivec2(gl_FragCoord.xy);
  vec4 c = texelFetch(T0, ivec2(at.x, size.y - 1 - at.y), 0);
  made = vec4(encode(c.rgb / max(c.a, 1e-6)), c.a);
}
"""

#: The way back. Numbers that are not numbers become black.
TAKE = """#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D T0; uniform vec4 B; layout(location = 0) out vec4 made;
vec3 decode(vec3 c) { return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c)); }
void main() {
  ivec2 size = textureSize(T0, 0), at = ivec2(gl_FragCoord.xy);
  vec4 c = texelFetch(T0, ivec2(at.x, size.y - 1 - at.y), 0);
  c = clamp(mix(c, vec4(0.0), vec4(isnan(c))), 0.0, 1.0);
  if (B.x > 0.5) c.a = 1.0;
  made = vec4(decode(c.rgb) * c.a, c.a);
}
"""

#: Whether anything in a picture was stopped.
STOPPED = """#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D T4; layout(location = 0) out vec4 made;
void main() { if (texelFetch(T4, ivec2(gl_FragCoord.xy), 0).r < 0.5) discard; made = vec4(1.0); }
"""

#: A shader without an end, timed once to learn how much work a card does in a second.
TRIAL = """void mainImage(out vec4 c, in vec2 p) {
  vec4 s = vec4(p, 0.3, 0.7);
  while (true) { s = fract(sin(s * 9.1 + p.xyxy) * 4.7) + 0.1 * cos(s.wzyx); }
  c = s;
}"""

#: Pixels across the trial, and the words of work it does over all of them.
TRIAL_SIDE, TRIAL_WORK = 256, 1_000_000_000

#: Words of a foreign shader one draw may work through over all its pixels, least and most.
LEAST_WORK, MOST_WORK = 1_000_000_000, 100_000_000_000

#: Seconds the largest draw of a foreign shader is sized for.
AIMED = 0.1

#: Draws sent before the card is waited for, and the seconds they take before later ones are made smaller.
TOGETHER, DRAW_SECONDS = 8, 1.0

#: Seconds one frame of a foreign shader may take.
FRAME_SECONDS = 60

#: Pixels across the smallest part of a canvas drawn by itself.
SMALLEST = 8

#: Places a shader answers in one row of a picture.
ANSWERED = 2048

#: Internal formats, transfer formats and types of a drawn field.
_FORMS = {VALUE: ("GL_R32F", "GL_RED", 1), VECTOR: ("GL_RGBA32F", "GL_RGBA", 4), COLOR: ("GL_RGBA16F", "GL_RGBA", 4)}
_FINE = ("GL_RGBA32F", "GL_RGBA", 4)

#: Blocks that hand on a picture's own numbers, moved or blended.
_CARRIES = ("blur", "read", "warp", "transform", "repeat", "streak", "wrap")


def _colourless(field) -> bool:
    """Whether a colour field only hands on pictures that hold no colour, such as depth maps."""
    name, parts = field.op or ("", {})
    if name == "picture":
        return bool(parts.get("grey"))
    looks = [parent for parent in field.parents if getattr(parent, "kind", None) == COLOR]
    return name in _CARRIES and bool(looks) and all(_colourless(look) for look in looks)


def _form(field):
    """The texture a field's numbers are kept in: 16 bits for colour, 32 for everything else."""
    return _FINE if field.kind == COLOR and _colourless(field) else _FORMS[field.kind]

#: Work for the drawing thread, ``(work, its arguments, the Future that waits for it or None)``. Putting takes no lock.
_jobs: queue.SimpleQueue = queue.SimpleQueue()
_starting = threading.Lock()
_started: list[threading.Thread] = []
_state = threading.local()
_failed: list[str] = []


class _Card:
    """The graphics context of the drawing thread, and the programs it has built."""

    def __init__(self):
        from comfy_extras import nodes_glsl as core

        from OpenGL.error import GLError

        self.gl, egl, self.refusal = core.gl, core.EGL, GLError
        self.egl = egl
        display, _, _ = core._get_egl_display()
        if not egl.eglBindAPI(egl.EGL_OPENGL_ES_API):
            raise RuntimeError("no OpenGL ES")
        config, count = egl.EGLConfig(), ctypes.c_int32(0)
        wanted = (egl.EGL_RENDERABLE_TYPE, 0x0040, egl.EGL_SURFACE_TYPE, egl.EGL_PBUFFER_BIT, egl.EGL_NONE)
        if not egl.eglChooseConfig(display, (ctypes.c_int32 * 5)(*wanted), ctypes.byref(config), 1, ctypes.byref(count)) \
                or not count.value:
            raise RuntimeError("no OpenGL ES 3 configuration")
        size = (ctypes.c_int32 * 5)(egl.EGL_WIDTH, 16, egl.EGL_HEIGHT, 16, egl.EGL_NONE)
        surface = egl.eglCreatePbufferSurface(display, config, size)
        context = None
        # Robust access answers reads out of bounds with zeros, and a lost card with an error.
        for extra in ((0x30BF, 1, 0x3138, 0x31BF, 0x3453, 1), (0x30BF, 1, 0x3138, 0x31BF), ()):
            asked = (egl.EGL_CONTEXT_CLIENT_VERSION, 3, *extra, egl.EGL_NONE)
            try:
                context = egl.eglCreateContext(display, config, egl.EGL_NO_CONTEXT, (ctypes.c_int32 * len(asked))(*asked))
            except Exception:
                context = None
            if context:
                break
        if not context or not egl.eglMakeCurrent(display, surface, surface, context):
            raise RuntimeError("the graphics context could not be made")
        gl = self.gl
        self.names = core._gl_str(gl.GL_RENDERER)
        self.vertices = gl.glGenVertexArrays(1)
        gl.glBindVertexArray(self.vertices)
        held = " ".join(core._gl_str_i(gl.GL_EXTENSIONS, i) for i in range(gl.glGetIntegerv(gl.GL_NUM_EXTENSIONS))) \
            if hasattr(core, "_gl_str_i") else core._gl_str(gl.GL_EXTENSIONS)
        if "EXT_color_buffer_float" not in held:
            raise RuntimeError("the card cannot draw to float textures")
        self.smooth = "OES_texture_float_linear" in held
        if not self.smooth:
            raise RuntimeError("the card cannot blend float textures")
        self.programs: dict[str, int] = {}
        self.able: int | None = None
        self.frame = gl.glGenFramebuffers(1)
        gl.glDisable(gl.GL_BLEND)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
        self.vertices_of = {VERTEX: self._shader(VERTEX, gl.GL_VERTEX_SHADER)}
        self.buffer = gl.glGenBuffers(1)

    def _shader(self, text: str, sort: int) -> int:
        gl = self.gl
        made = gl.glCreateShader(sort)
        gl.glShaderSource(made, text)
        gl.glCompileShader(made)
        if not gl.glGetShaderiv(made, gl.GL_COMPILE_STATUS):
            said = gl.glGetShaderInfoLog(made)
            gl.glDeleteShader(made)
            raise NoShader(said.decode(errors="replace") if isinstance(said, bytes) else str(said))
        return made

    def program(self, text: str, vertex: str = VERTEX) -> int:
        """The program a fragment shader makes, built once."""
        key = text if vertex is VERTEX else vertex + text
        held = self.programs.pop(key, None)
        if held is None:
            gl = self.gl
            part = self._shader(text, gl.GL_FRAGMENT_SHADER)
            held = gl.glCreateProgram()
            if vertex not in self.vertices_of:
                self.vertices_of[vertex] = self._shader(vertex, gl.GL_VERTEX_SHADER)
            gl.glAttachShader(held, self.vertices_of[vertex])
            gl.glAttachShader(held, part)
            gl.glLinkProgram(held)
            gl.glDeleteShader(part)
            if not gl.glGetProgramiv(held, gl.GL_LINK_STATUS):
                said = gl.glGetProgramInfoLog(held)
                gl.glDeleteProgram(held)
                raise NoShader(said.decode(errors="replace") if isinstance(said, bytes) else str(said))
            while len(self.programs) > 256:
                gl.glDeleteProgram(self.programs.pop(next(iter(self.programs))))
        self.programs[key] = held
        return held

    def texture(self, width: int, height: int, form, linear: bool = True, repeat: str = "clamp", mips: bool = False,
                pixels=None, half: bool = False) -> int:
        """A new texture, empty or holding ``(height, width, channels)`` numbers."""
        gl = self.gl
        inner, outer, _ = form
        made = gl.glGenTextures(1)
        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, made)
        levels = 1 + (max(width, height).bit_length() - 1 if mips else 0)
        gl.glTexStorage2D(gl.GL_TEXTURE_2D, levels, getattr(gl, inner), width, height)
        if pixels is not None:
            gl.glTexSubImage2D(gl.GL_TEXTURE_2D, 0, 0, 0, width, height, getattr(gl, outer),
                               gl.GL_HALF_FLOAT if half else gl.GL_FLOAT, pixels)
        near = gl.GL_LINEAR if linear else gl.GL_NEAREST
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR if mips else near)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, near)
        past = {"clamp": gl.GL_CLAMP_TO_EDGE, "repeat": gl.GL_REPEAT, "mirror": gl.GL_MIRRORED_REPEAT}[repeat]
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, past)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, past)
        if mips and pixels is not None:
            gl.glGenerateMipmap(gl.GL_TEXTURE_2D)
        return int(made)

    def into(self, texture: int, width: int, height: int) -> None:
        """Send what is drawn next to a texture."""
        gl = self.gl
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.frame)
        gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0, gl.GL_TEXTURE_2D, texture, 0)
        gl.glViewport(0, 0, width, height)

    def bind(self, program: int, unit: int, texture: int) -> None:
        """Hand a program one of its textures."""
        gl = self.gl
        gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
        gl.glBindTexture(gl.GL_TEXTURE_2D, texture)
        gl.glUniform1i(gl.glGetUniformLocation(program, f"T{unit}"), unit)

    def go(self) -> None:
        """Draw."""
        self.gl.glDrawArrays(self.gl.GL_TRIANGLES, 0, 3)

    def many(self, numbers, widths, targets, width: int, height: int, meet: str = "sum") -> None:
        """Draw one square for each row of numbers.

        Args:
            numbers: ``(count, floats)`` float32.
            widths: Floats handed to each input, in order.
            targets: Textures drawn into.
            width: Pixels across.
            height: Pixels down.
            meet: Where they meet: ``sum``, ``largest``, or ``over`` to lay each on those before it.
        """
        gl = self.gl
        gl.glBindFramebuffer(gl.GL_FRAMEBUFFER, self.frame)
        for index, target in enumerate(targets):
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0 + index, gl.GL_TEXTURE_2D, target, 0)
        gl.glDrawBuffers(len(targets), [gl.GL_COLOR_ATTACHMENT0 + index for index in range(len(targets))])
        gl.glViewport(0, 0, width, height)
        gl.glClearColor(0, 0, 0, 0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        if len(numbers):
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.buffer)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, numbers.nbytes, numbers, gl.GL_STREAM_DRAW)
            start = 0
            for index, wide in enumerate(widths):
                gl.glEnableVertexAttribArray(index)
                gl.glVertexAttribPointer(index, wide, gl.GL_FLOAT, False, numbers.shape[1] * 4, ctypes.c_void_p(start * 4))
                gl.glVertexAttribDivisor(index, 1)
                start += wide
            gl.glEnable(gl.GL_BLEND)
            gl.glBlendEquation(gl.GL_MAX if meet == "largest" else gl.GL_FUNC_ADD)
            gl.glBlendFunc(gl.GL_ONE, gl.GL_ONE_MINUS_SRC_ALPHA if meet == "over" else gl.GL_ONE)
            gl.glDrawArraysInstanced(gl.GL_TRIANGLE_STRIP, 0, 4, len(numbers))
            gl.glDisable(gl.GL_BLEND)
            for index in range(len(widths)):
                gl.glDisableVertexAttribArray(index)
        for index in range(1, len(targets)):
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0 + index, gl.GL_TEXTURE_2D, 0, 0)
        gl.glDrawBuffers(1, [gl.GL_COLOR_ATTACHMENT0])

    def room(self) -> int:
        """Words of a foreign shader one draw may work through on this card."""
        import time

        from .foreign import prepared

        if self.able is None:
            gl, program = self.gl, self.program(prepared(TRIAL).text)
            target = self.texture(TRIAL_SIDE, TRIAL_SIDE, _FORMS[VECTOR], False)
            self.into(target, TRIAL_SIDE, TRIAL_SIDE)
            gl.glUseProgram(program)
            took = []
            # The first draw is the driver's own work on the program.
            for work in (1, TRIAL_WORK // TRIAL_SIDE ** 2, TRIAL_WORK // TRIAL_SIDE ** 2):
                gl.glUniform1i(gl.glGetUniformLocation(program, "was_most"), work)
                start = time.perf_counter()
                self.go()
                gl.glFinish()
                took.append(time.perf_counter() - start)
            self.drop([target])
            self.able = int(max(LEAST_WORK, min(MOST_WORK, TRIAL_WORK * AIMED / max(1e-6, min(took[1:])))))
        return self.able

    def drop(self, textures) -> None:
        """Let textures go."""
        textures = [int(each) for each in textures]
        if textures:
            self.gl.glDeleteTextures(len(textures), textures)


def _card() -> _Card:
    if not hasattr(_state, "card"):
        _state.card = _Card()
        log.info("Procedural nodes draw with shaders on %s", _state.card.names)
    return _state.card


def _works() -> None:
    """The drawing thread: one job after another."""
    _state.drawing = True
    while True:
        work, given, answer = _jobs.get()
        try:
            with torch.inference_mode():
                made = work(*given)
        except BaseException as error:
            if answer is None:
                log.debug("a texture was not let go (%s)", type(error).__name__)
            else:
                answer.set_exception(error)
        else:
            if answer is not None:
                answer.set_result(made)
        # Nothing drawn is held while the thread waits.
        work = given = answer = made = None


def on_thread(work, *given):
    """Run something on the drawing thread and answer what it does."""
    if getattr(_state, "drawing", False):
        return work(*given)
    if not _started:
        with _starting:
            if not _started:
                thread = threading.Thread(target=_works, name="was-procedural-gl", daemon=True)
                thread.start()
                _started.append(thread)
    answer = Future()
    _jobs.put((work, given, answer))
    try:
        return answer.result()
    finally:
        answer = None


def available() -> bool:
    """Whether this machine draws procedural fields with shaders."""
    if _failed:
        return False
    try:
        on_thread(_card)
        return True
    except Exception as error:
        _failed.append(str(error))
        log.info("Procedural nodes draw with PyTorch: %s", str(error).splitlines()[0][:200])
        return False


class Drawer:
    """Draws the fields of one run with shaders.

    Attributes:
        run: A small twin of the run on the processor, for numbers that are the same everywhere.
        whole: The run itself, for what has no shader.
    """

    def __init__(self, whole: Run):
        self.whole = weakref.ref(whole)
        self.run = Run(whole.width, whole.height, whole.frames, whole.fps, "cpu")
        self.run.drawer, self.run.shaders, self.run.quick = weakref.proxy(self), True, whole.quick
        self.sheets: dict = {}
        self.built: dict = {}
        self.unwritten: set = set()
        self.held: dict = {}
        self.steep: dict = {}
        self.steeps: dict = {}
        self.heavy: dict = {}
        self.greys: dict = {}
        self.crowds: dict = {}
        self.splits: dict = {}
        self.stopped: set = set()
        self.room = 0
        weakref.finalize(self, _forget, self.held)

    # What each frame keeps ---------------------------------------------------------------------------------------

    def _stamp(self, field) -> tuple:
        whole = self.whole()
        return (whole.frame if field.timed else 0,
                tuple(whole.version.get(slot, 0) for slot in sorted(field.slots, key=lambda slot: slot.order)))

    def _kept(self, key, stamp, make):
        """A texture ``(name, width, height)``, made again once its stamp has changed."""
        held = self.held.get(key)
        if held is None or held[0] != stamp:
            made = make(held[1] if held else None)
            if held is not None and held[1][0] != made[0]:
                _card().drop([held[1][0]])
            held = self.held[key] = (stamp, made)
        return held[1]

    def _target(self, old, width, height, form, linear=True, mips=False):
        """A texture to draw into, the last one where it still fits."""
        if old is not None and old[1:] == (width, height):
            return old
        return _card().texture(width, height, form, linear, mips=mips), width, height

    # Passes ------------------------------------------------------------------------------------------------------

    def source(self, field: Field) -> Source:
        """The shader a field is drawn with at this frame."""
        for made in self.built.get(field, ()):
            if all(bool(question(self.run)) == answer for question, answer in made.asked):
                return made
        made = source_of(field, lambda question: question(self.run))
        self.built.setdefault(field, []).append(made)
        return made

    def _fill(self, program: int, source: Source, width: int, height: int) -> None:
        card, gl = _card(), _card().gl
        textures = [self.texture(each, height) for each in source.textures]
        gl.glUseProgram(program)
        gl.glUniform4f(gl.glGetUniformLocation(program, "R"), width, height, self.run.aspect, 1 / height)
        gl.glUniform1i(gl.glGetUniformLocation(program, "ONE"), 1)
        if source.slots:
            numbers = np.zeros((len(source.slots), 4), np.float32)
            for index, item in enumerate(source.slots):
                if isinstance(item, tuple):
                    numbers[index] = item
                elif isinstance(item, Field):
                    read = self.run.level(item)[0]
                    numbers[index, :len(read)] = read.numpy()
                else:
                    read = item(self)
                    numbers[index, :len(read)] = read
            gl.glUseProgram(program)
            gl.glUniform4fv(gl.glGetUniformLocation(program, "U"), len(numbers), numbers)
        if source.seeds:
            gl.glUniform1uiv(gl.glGetUniformLocation(program, "S"), len(source.seeds), np.array(source.seeds, np.uint32))
        for unit, texture in enumerate(textures):
            card.bind(program, unit, texture[0])

    def passed(self, field: Field, rows: int, linear: bool = True, mips: bool = False):
        """A field drawn on the canvas into a texture, by a shader or by PyTorch."""
        card, height = _card(), rows
        width = self.run.size_at(rows)[1]

        def make(old):
            if field not in self.unwritten:
                try:
                    source = self.source(field)
                    program = card.program(source.text)
                except NoShader as error:
                    self.unwritten.add(field)
                    log.debug("A procedural field is drawn with PyTorch: %s", error)
                else:
                    made = self._target(old, width, height, _form(field), linear, mips)
                    self._fill(program, source, width, height)
                    card.into(made[0], width, height)
                    try:
                        card.go()
                    except card.refusal:
                        # Some drivers only build a shader once it is drawn with, and may refuse it then.
                        log.warning("The graphics driver refused a procedural shader, so PyTorch draws that part")
                        self.unwritten.add(field)
                        return self._sent(self.whole().drawn_plainly(field, rows), field.kind, linear, mips)
                    if mips:
                        card.gl.glActiveTexture(card.gl.GL_TEXTURE0)
                        card.gl.glBindTexture(card.gl.GL_TEXTURE_2D, made[0])
                        card.gl.glGenerateMipmap(card.gl.GL_TEXTURE_2D)
                    return made
            return self._sent(self.whole().drawn_plainly(field, rows), field.kind, linear, mips)

        return self._kept((field, rows, linear, mips), self._stamp(field), make)

    def _sent(self, raster, kind, linear=True, mips=False, repeat="clamp"):
        """Torch numbers ``(height, width, channels)`` as a texture."""
        height, width = int(raster.shape[0]), int(raster.shape[1])
        if kind == VECTOR:
            raster = torch.cat((raster[..., :3], torch.ones_like(raster[..., :1])), -1)
        half = kind == COLOR
        numbers = raster.to(torch.float16 if half else torch.float32).contiguous().cpu().numpy()
        return _card().texture(width, height, _FORMS[kind], linear, repeat, mips, numbers, half), width, height

    def texture(self, wanted: Texture, rows: int):
        """One of the pictures a pass reads."""
        sort, item = wanted.sort, wanted.item
        if sort == "pass":
            tiles = bool(wanted.parts)
            return self.passed(item, max(self.whole().height, 720) if tiles else rows, wanted.linear, wanted.mips)
        if sort == "blur":
            return self._kept((item, "blur", rows), self._stamp(item), lambda old: self._blurred(item, *wanted.parts, rows))
        if sort in ("marks", "strokes"):
            return self._kept((item, sort, rows), self._stamp(item),
                              lambda old: (self._marks if sort == "marks" else self._strokes)(item, old, rows))
        if sort == "foreign":
            return self._kept((item, sort, rows, wanted.repeat), self._stamp(item),
                              lambda old: self._foreign(item, rows, wanted.repeat))
        if sort == "table":
            def table(old):
                numbers = np.array(wanted.parts, np.float32).T[None]
                return (_card().texture(numbers.shape[1], 1, ("GL_RG32F", "GL_RG", 2), False,
                                        pixels=np.ascontiguousarray(numbers)), numbers.shape[1], 1)
            return self._kept((item, "table"), 0, table)

        def raster(old):
            drawn = wanted.parts[0](self.whole())
            if sort == "levels":
                shown, kind = (drawn[0][..., :1], VALUE) if wanted.parts[1] else (drawn[0], COLOR)
                return self._sent(shown, kind, True, True, wanted.repeat)
            return self._sent(drawn, item.kind, True, False, wanted.repeat)

        stamp = 0 if item.op and item.op[0] in ("spectrum", "track") else self._stamp(item)
        return self._kept((item, sort), stamp, raster)

    def _hand(self, *items) -> Run:
        """Where numbers at points are worked out: the processor, or the card where they take whole pictures."""
        def heavy(item):
            if item is None:
                return False
            if item not in self.heavy:
                name = (item.op[0] if getattr(item, "op", None) else "")
                self.heavy[item] = bool(item.slots) or name in ("blur", "raster", "marks", "strokes", "away", "spectrum") \
                    or self.crowds.get(item, 0) > 40_000 or any(heavy(each) for each in item.parents)
            return self.heavy[item]

        return self.whole() if any(heavy(item) for item in items) else self.run

    def _marks(self, item, old, rows):
        """Marks at points, each a square of its own."""
        from .draw import MARKS, WIDEST, spelled, stacked
        from .points import place_of

        card, gl, parts = _card(), _card().gl, item.op[1]
        height, width = self.run.size_at(rows)
        inner, mark = parts["inner"], parts["mark"]
        source = None
        if mark == "picture" and inner is not None:
            if inner in self.unwritten:
                return self._sent(parts["draw"](self.whole()), COLOR)
            held = self.built.setdefault((inner, "mark"), [])
            source = next((made for made in held if all(bool(ask(self.run)) == said for ask, said in made.asked)), None)
            if source is None:
                try:
                    source = mark_source(inner, lambda question: question(self.run))
                    held.append(source)
                except NoShader:
                    self.unwritten.add(inner)
                    return self._sent(parts["draw"](self.whole()), COLOR)
        controls = [parts[name] for name in ("size", "color", "angle", "thickness", "choice")]
        run = self._hand(parts["points"], *controls)
        held = stacked(parts["points"].now(run), parts["join"])
        count = len(held)
        self.crowds[parts["points"]] = count
        if count > 40_000 and run is self.run:
            self.heavy.clear()
        place = place_of(run, held)
        numbers = np.zeros((0, 14), np.float32)
        sheet, room = None, 1.0
        if count:
            def at(field, kind, wide):
                return field.at(place, kind).expand(count, wide)

            radius = at(controls[0], VALUE, 1)[:, 0] * held.attrs["spacing"][:, 0] * height / 2
            thin = (at(controls[3], VALUE, 1)[:, 0] * radius).clamp_min(0.25)
            faint = (radius * 2).clamp(0, 1) ** 2
            turned = at(controls[2], VALUE, 1)[:, 0] * (2 * np.pi)
            radius = radius.clamp(0, WIDEST / 2)
            which = torch.zeros_like(radius)
            if mark == "letters":
                text, which, room = spelled(held, parts["text"], None if parts["choice"] is None else
                                            at(parts["choice"], VALUE, 1)[:, 0])
                sheet = self._letters(text, parts["typeface"], float(radius.max()) * 2 * room, room)
            own = torch.stack([held.attrs[name][:, 0].to(radius.dtype) if name in held.attrs else torch.zeros_like(radius)
                               for name in ("random", "id")], -1)
            whole = torch.cat((held.xy * height, radius[:, None], thin[:, None], turned.cos()[:, None], turned.sin()[:, None],
                               faint[:, None], which.to(radius.dtype)[:, None], at(controls[1], COLOR, 4), own), -1)
            reach = radius * 1.42 * room + 2
            seen = (faint > 1e-4) & (whole[:, 0] > -reach) & (whole[:, 0] < width + reach) & (whole[:, 1] > -reach) \
                & (whole[:, 1] < height + reach)
            numbers = whole[seen].to(torch.float32).cpu().numpy()
        body = MARK
        if source is None:
            head = MARK_HEAD + "layout(location = 0) out vec4 made;\n"
        else:
            head, body = source.text, "#define INNER\n" + body
        program = card.program(f"{head}\n#define SORT {1 if mark == 'picture' else MARKS.index(mark)}\n{body}", STAND)
        ordered = parts["join"] == "in order"
        paint, clear = (card.texture(width, height, form, False) for form in (_FORMS[COLOR], ("GL_R16F", "GL_RED", 1)))
        made = self._target(old, width, height, _FORMS[COLOR]) if ordered else None
        if source is not None:
            self._fill(program, source, width, height)
        gl.glUseProgram(program)
        gl.glUniform2f(gl.glGetUniformLocation(program, "W"), width, height)
        gl.glUniform1f(gl.glGetUniformLocation(program, "SPREAD"), 1.0 if mark in ("circle", "ring") else 1.42 * room)
        gl.glUniform1f(gl.glGetUniformLocation(program, "ROOMY"), room)
        gl.glUniform1i(gl.glGetUniformLocation(program, "LETTERS"), 15)
        if sheet is not None:
            gl.glActiveTexture(gl.GL_TEXTURE0 + 15)
            gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, sheet)
        card.many(numbers, (4, 4, 4, 2), (made[0],) if ordered else (paint, clear), width, height, "over" if ordered else "sum")
        made = made or self._joined(JOIN, (paint, clear), old, width, height, float(parts["join"] == "add"))
        card.drop((paint, clear))
        return made

    def _joined(self, text, textures, old, width, height, *numbers):
        card, gl = _card(), _card().gl
        program, made = card.program(text), self._target(old, width, height, _FORMS[COLOR])
        gl.glUseProgram(program)
        for unit, texture in enumerate(textures):
            card.bind(program, unit, texture)
        if numbers:
            gl.glUniform4f(gl.glGetUniformLocation(program, "B"), *numbers, *(0.0,) * (4 - len(numbers)))
        card.into(made[0], width, height)
        card.go()
        return made

    def _letters(self, text, typeface, wide, room=1.0):
        """Letters as layers of one texture, sharp enough for marks so many pixels wide."""
        from .draw import letters

        gl = _card().gl
        side = 32
        while side < min(1024, wide):
            side *= 2
        key = (text, id(typeface), side, room)
        if key not in self.sheets:
            drawn = letters(text, typeface, side, "cpu", room).numpy().astype(np.float32)
            made = gl.glGenTextures(1)
            gl.glActiveTexture(gl.GL_TEXTURE0 + 15)
            gl.glBindTexture(gl.GL_TEXTURE_2D_ARRAY, made)
            gl.glTexStorage3D(gl.GL_TEXTURE_2D_ARRAY, side.bit_length(), gl.GL_R16F, side, side, len(text))
            gl.glTexSubImage3D(gl.GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, side, side, len(text), gl.GL_RED, gl.GL_FLOAT, drawn)
            gl.glTexParameteri(gl.GL_TEXTURE_2D_ARRAY, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR_MIPMAP_LINEAR)
            gl.glTexParameteri(gl.GL_TEXTURE_2D_ARRAY, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)
            gl.glTexParameteri(gl.GL_TEXTURE_2D_ARRAY, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
            gl.glTexParameteri(gl.GL_TEXTURE_2D_ARRAY, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
            gl.glGenerateMipmap(gl.GL_TEXTURE_2D_ARRAY)
            self.sheets[key] = int(made)
            self.held[("letters", key)] = (0, (int(made), side, side))
        return self.sheets[key]

    def _foreign(self, item, rows, repeat):
        """What a shader written elsewhere draws."""
        card, gl, parts = _card(), _card().gl, item.op[1]
        made, height = parts["ready"], rows
        width = self.run.size_at(rows)[1]
        try:
            program = card.program(made.text)
        except NoShader as error:
            raise ValueError(f"the shader does not compile: {tidied(error)}") from None
        self.room = self.room or card.room()
        handed, spare = {}, []
        for index in sorted({index for _, index in made.pictures}):
            field = parts["pictures"][index] if index < len(parts["pictures"]) else None
            if field is None:
                handed[index] = card.texture(2, 2, _FORMS[COLOR], pixels=np.zeros((2, 2, 4), np.float32))
            else:
                read, wide, tall = self.passed(field if field.kind == COLOR else self._as_color(field), rows)
                step = card.program(HAND)
                handed[index] = card.texture(wide, tall, _FORMS[COLOR], True, "repeat", True)
                gl.glUseProgram(step)
                card.bind(step, 0, read)
                card.into(handed[index], wide, tall)
                card.go()
                gl.glActiveTexture(gl.GL_TEXTURE0)
                gl.glBindTexture(gl.GL_TEXTURE_2D, handed[index])
                gl.glGenerateMipmap(gl.GL_TEXTURE_2D)
            spare.append(handed[index])
        # Made first, as making a texture takes the place of the one bound.
        target = card.texture(width, height, _FORMS[VECTOR], False)
        stopped, spot = (card.texture(width, height, ("GL_R8", "GL_RED", 1), False) for _ in range(2))
        spare += [stopped, spot]
        gl.glUseProgram(program)
        for unit, (name, index) in enumerate(made.pictures):
            gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
            gl.glBindTexture(gl.GL_TEXTURE_2D, handed[index])
            gl.glUniform1i(gl.glGetUniformLocation(program, name), unit)
        self._told(program, made, parts["controls"], width, height)
        try:
            self._in_parts(card, program, made.text, target, stopped, spot, width, height)
        finally:
            card.into(target, width, height)
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0 + 1, gl.GL_TEXTURE_2D, 0, 0)
            gl.glDrawBuffers(1, [gl.GL_COLOR_ATTACHMENT0])
            gl.glDisable(gl.GL_SCISSOR_TEST)
        step = card.program(TAKE)
        out = card.texture(width, height, _FORMS[COLOR], True, repeat)
        gl.glUseProgram(step)
        card.bind(step, 0, target)
        gl.glUniform4f(gl.glGetUniformLocation(step, "B"), float(parts["opaque"]), 0, 0, 0)
        card.into(out, width, height)
        card.go()
        card.drop([*spare, target])
        return out, width, height

    def _told(self, program, made, controls, width, height):
        """Hand a foreign shader its clock, its sizes and its controls."""
        gl = _card().gl
        run, values = self.run, [self.run.number(each) for each in controls]
        gl.glUniform2f(gl.glGetUniformLocation(program, "was_size"), width, height)
        for name, sort, meaning in made.numbers:
            read = {"time": (run.seconds,), "frame": (run.frame,), "size": (width, height, 1.0, 1.0),
                    "iTimeDelta": (1 / run.fps,), "iFrameRate": (run.fps,), "iMouse": (0.0,) * 4, "iDate": (0.0,) * 4,
                    "iSampleRate": (44100.0,), "iChannelTime": (run.seconds,) * 4,
                    "sizes": (width, height, 1.0) * 4}.get(meaning)
            if read is None:
                read = (values[meaning] if meaning < len(values) else 0.0,) * 4
            place = gl.glGetUniformLocation(program, name)
            if place < 0:
                continue
            if meaning == "sizes":
                gl.glUniform3fv(place, 4, np.array(read, np.float32))
            elif meaning == "iChannelTime":
                gl.glUniform1fv(place, 4, np.array(read, np.float32))
            elif sort in ("int", "bool", "uint"):
                (gl.glUniform1ui if sort == "uint" else gl.glUniform1i)(place, int(round(read[0])))
            else:
                count = {"float": 1, "vec2": 2, "vec3": 3, "vec4": 4}.get(sort)
                if count is None:
                    raise ValueError(f"the shader asks for `{name[:30]}`, a {sort}, which cannot be handed to it")
                getattr(gl, f"glUniform{count}f")(place, *read[:count])

    def answered(self, made, controls, points):
        """What a foreign shader answers at places in space.

        Args:
            made: The shader, which reads its places from its first picture, one for each pixel.
            controls: Fields it reads as numbers.
            points: ``(count, 3)`` places.

        Returns:
            ``(count, 4)`` on the processor.
        """
        card, gl, count = _card(), _card().gl, int(points.shape[0])
        try:
            program = card.program(made.text)
        except NoShader as error:
            raise ValueError(f"the shader does not compile: {tidied(error)}") from None
        self.room = self.room or card.room()
        width, height = min(count, ANSWERED), -(-count // ANSWERED)
        held = np.zeros((height * width, 4), np.float32)
        held[:count, :3] = points.to(torch.float32).cpu().numpy()
        places = card.texture(width, height, _FORMS[VECTOR], False, pixels=held.reshape(height, width, 4))
        target = card.texture(width, height, _FORMS[VECTOR], False)
        stopped, spot = (card.texture(width, height, ("GL_R8", "GL_RED", 1), False) for _ in range(2))
        try:
            gl.glUseProgram(program)
            for unit, (name, _) in enumerate(made.pictures):
                gl.glActiveTexture(gl.GL_TEXTURE0 + unit)
                gl.glBindTexture(gl.GL_TEXTURE_2D, places)
                gl.glUniform1i(gl.glGetUniformLocation(program, name), unit)
            self._told(program, made, controls, width, height)
            try:
                self._in_parts(card, program, made.text, target, stopped, spot, width, height)
            finally:
                card.into(target, width, height)
                gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0 + 1, gl.GL_TEXTURE_2D, 0, 0)
                gl.glDrawBuffers(1, [gl.GL_COLOR_ATTACHMENT0])
                gl.glDisable(gl.GL_SCISSOR_TEST)
            read = np.empty((height * width, 4), np.float32)
            gl.glReadPixels(0, 0, width, height, gl.GL_RGBA, gl.GL_FLOAT, read)
        finally:
            card.drop([places, target, stopped, spot])
        return torch.from_numpy(read[:count])

    def _in_parts(self, card, program, text, target, stopped, spot, width, height):
        """Draw a foreign shader whole, and again in smaller parts wherever its pixels need more work than that allows.

        Args:
            card: The graphics context.
            program: The shader, with its pictures and numbers handed over.
            text: What it is remembered by.
            target: The texture drawn into.
            stopped: A texture that marks the pixels that were stopped.
            spot: A texture to draw the marks into.
            width: Pixels across.
            height: Pixels down.
        """
        import time

        from .foreign import MAX_WORK

        gl, began = card.gl, time.perf_counter()
        most, check = gl.glGetUniformLocation(program, "was_most"), card.program(STOPPED)

        def part(place, split):
            left, top = (size * at // split for size, at in zip((width, height), place))
            right, bottom = (size * (at + 1) // split for size, at in zip((width, height), place))
            gl.glScissor(left, top, max(0, right - left), max(0, bottom - top))

        def any_stopped(places, split):
            """Whether a pixel of these parts was stopped."""
            number = gl.glGenQueries(1)
            gl.glBeginQuery(gl.GL_ANY_SAMPLES_PASSED, number)
            for place in places:
                part(place, split)
                card.go()
            gl.glEndQuery(gl.GL_ANY_SAMPLES_PASSED)
            said = ctypes.c_uint32(0)
            gl.glGetQueryObjectuiv(number, gl.GL_QUERY_RESULT, ctypes.byref(said))
            gl.glDeleteQueries(1, [number])
            return bool(said.value)

        def aim():
            card.into(target, width, height)
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0 + 1, gl.GL_TEXTURE_2D, stopped, 0)
            gl.glDrawBuffers(2, [gl.GL_COLOR_ATTACHMENT0, gl.GL_COLOR_ATTACHMENT0 + 1])
            gl.glUseProgram(program)

        aim()
        gl.glClearColor(0, 0, 0, 0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        gl.glEnable(gl.GL_SCISSOR_TEST)
        gl.glScissor(0, 0, 1, 1)
        gl.glUniform1i(most, 1000)
        try:
            card.go()
        except card.refusal:
            raise ValueError("the graphics driver refused the shader. Dividing by zero and loops that cannot be "
                             "followed are the usual causes") from None
        split = first = self.splits.get(text, 1)
        places = [(across, down) for down in range(split) for across in range(split)]
        while places:
            size = -(-width // split) * -(-height // split)
            last = size * MAX_WORK <= self.room or min(width, height) // split <= SMALLEST
            aim()
            gl.glUniform1i(most, MAX_WORK if last else max(1, min(MAX_WORK, self.room // size)))
            for step in range(0, len(places), TOGETHER):
                whole = self.whole()
                if whole is not None and whole.halt is not None:
                    whole.halt()
                start = time.perf_counter()
                for place in places[step:step + TOGETHER]:
                    part(place, split)
                    card.go()
                    gl.glFlush()
                gl.glFinish()
                if gl.glGetError():
                    raise RuntimeError("the graphics card stopped while drawing a shader")
                now = time.perf_counter()
                if now - start > DRAW_SECONDS:
                    self.room = max(LEAST_WORK // 64, self.room // 4)
                if now - began > FRAME_SECONDS:
                    raise ValueError("the shader is too slow to draw. Lower the size, or the steps written in it")
            card.into(spot, width, height)
            gl.glFramebufferTexture2D(gl.GL_FRAMEBUFFER, gl.GL_COLOR_ATTACHMENT0 + 1, gl.GL_TEXTURE_2D, 0, 0)
            gl.glDrawBuffers(1, [gl.GL_COLOR_ATTACHMENT0])
            gl.glUseProgram(check)
            card.bind(check, 4, stopped)
            if not any_stopped(places, split):
                break
            if last:
                if text not in self.stopped:
                    self.stopped.add(text)
                    log.warning("Procedural GLSL ended a loop at its limit of %s words of work a pixel, so part of the "
                                "picture may be unfinished", f"{MAX_WORK:,}")
                break
            again = [place for place in places if any_stopped([place], split)] if len(places) > 1 else places
            split *= 2
            if len(again) * 4 > len(places):
                first = split
            places = [(across * 2 + right, down * 2 + below) for across, down in again
                      for below in range(2) for right in range(2)]
        self.splits[text] = first

    def _as_color(self, field):
        """A value or direction as grey or colour, the same one each time."""
        if field not in self.greys:
            self.greys[field] = Field(COLOR, lambda place: field.at(place, COLOR), (field,), op=("read", {"field": field}))
        return self.greys[field]

    def _strokes(self, item, old, rows):
        """Lines, each piece a box of its own."""
        from .core import Place
        from .draw import WIDEST

        card, gl, parts = _card(), _card().gl, item.op[1]
        height, width = self.run.size_at(rows)
        run = self._hand(parts["shapes"], parts["width"], parts["color"])
        drawn = parts["shapes"].now(self.whole())
        lines = drawn.lines.to(run.device)
        numbers = np.zeros((0, 14), np.float32)
        if len(lines):
            carried = {name: values.to(run.device).repeat_interleave(2, 0) for name, values in drawn.attrs.items()}
            place = Place(run, lines.reshape(-1, 2), 1 / height, carried)
            count = len(lines) * 2
            radius = (parts["width"].at(place, VALUE)[:, 0] * height / 2).expand(count).clamp(0, WIDEST / 2)
            tint = parts["color"].at(place, COLOR).expand(count, 4).reshape(-1, 8)
            numbers = torch.cat((lines.reshape(-1, 4) * height, radius.reshape(-1, 2), tint), -1).to(torch.float32).cpu().numpy()
        program = card.program(NIB, STRETCH)
        paint, cover = card.texture(width, height, _FORMS[COLOR], False), card.texture(width, height, _FORMS[COLOR], False)
        for target, adds in ((paint, True), (cover, False)):
            gl.glUseProgram(program)
            gl.glUniform2f(gl.glGetUniformLocation(program, "W"), width, height)
            gl.glUniform1f(gl.glGetUniformLocation(program, "SUM"), float(adds))
            card.many(numbers, (4, 2, 4, 4), (target,), width, height, "sum" if adds else "largest")
        made = self._joined(INK, (paint, cover), old, width, height)
        card.drop((paint, cover))
        return made

    def _blurred(self, item, field, radius, rows):
        """A field softened as ``fields.blurred`` does."""
        import math

        card, gl = _card(), _card().gl
        read, width, height = self.passed(field, rows)
        size, form = max(0.0, self.run.number(radius)) * rows, _form(item)
        spare, held = [], read

        def step(text, wide, tall, *numbers):
            program = card.program(text)
            made = card.texture(wide, tall, form)
            gl.glUseProgram(program)
            card.bind(program, 0, held)
            if numbers:
                gl.glUniform4f(gl.glGetUniformLocation(program, "B"), *numbers)
            card.into(made, wide, tall)
            card.go()
            spare.append(made)
            return made

        wide, tall = width, height
        while size > 8 and min(wide, tall) > 16:
            wide, tall, size = -(-wide // 2), -(-tall // 2), size / 2
            held = step(HALVE, wide, tall)
        if size > 0.05:
            reach = min(max(1, math.ceil(size * 3)), min(wide, tall) - 1)
            held = step(SOFTEN, wide, tall, 1, 0, size, reach)
            held = step(SOFTEN, wide, tall, 0, 1, size, reach)
        else:
            held = step(SOFTEN, wide, tall, 1, 0, 1, 0)
        card.drop(each for each in spare if each != held)
        return held, wide, tall

    def steepness(self, view) -> float:
        """How many times faster than a true distance a solid changes in view, at least 1."""
        frame = self.whole().frame
        held = self.steep.get(view.key)
        if held is not None and held[0] == frame:
            return held[1]
        card, gl, side = _card(), _card().gl, 72
        made = self.steeps.get(view.key)
        if made is None:
            made = self.steeps[view.key] = view.source(lambda question: question(self.run))
        # The pass is written before its own steepness is known, so nothing in it may ask.
        self.steep[view.key] = (frame, 1.0)
        program = card.program(made.text)
        target = self._kept(("steep", view.key), 0, lambda old: (card.texture(side, side, _FORMS[VECTOR], False), side, side))
        self._fill(program, made, side, side)
        card.into(target[0], side, side)
        card.go()
        read = np.empty((side, side, 4), np.float32)
        gl.glReadPixels(0, 0, side, side, gl.GL_RGBA, gl.GL_FLOAT, read)
        near = read[..., 0][np.abs(read[..., 1]) < 0.6]
        near = near[np.isfinite(near)]
        answer = min(5.0, max(1.0, float(np.quantile(near, 0.97)))) if len(near) > 40 else 1.0
        self.steep[view.key] = (frame, answer)
        return answer

    def read(self, texture, kind):
        """A drawn texture as Torch numbers ``(height, width, channels)`` on the processor."""
        card, gl = _card(), _card().gl
        name, width, height = texture
        card.into(name, width, height)
        numbers = np.empty((height, width, 4), np.float32)
        gl.glReadPixels(0, 0, width, height, gl.GL_RGBA, gl.GL_FLOAT, numbers)
        return torch.from_numpy(numbers)[..., :CHANNELS[kind]]

    def drawn(self, field: Field, rows: int):
        """A field over the canvas, as ``Run.drawn`` answers it, or ``None`` where it has no shader."""
        self.run.frame = self.whole().frame
        made = self.passed(field, rows)
        lost = _card().gl.glGetError()
        if lost:
            raise RuntimeError(f"the graphics card answered error {lost:#x}")
        return None if field in self.unwritten else self.read(made, field.kind)


def tidied(error) -> str:
    """What a compiler said, its first complaints alone."""
    import re

    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    said = [re.sub(r"^ERROR: \d+:(\d+):", r"line \1:", line) for line in lines if line.startswith("ERROR")] or lines
    return "; ".join(said[:3])[:400]


def compiles(text: str) -> str:
    """What is wrong with a finished fragment shader, empty where nothing is."""
    if not available():
        return ""
    try:
        on_thread(lambda: _card().program(text))
    except NoShader as error:
        return tidied(error)
    return ""


def answered(run: Run, made, controls, points):
    """What a foreign shader answers at ``(count, 3)`` places, as ``(count, 4)`` on the run's device.

    Raises:
        ValueError: The shader is wrong or too slow, or this machine cannot run shaders.
    """
    if not available():
        raise ValueError("this machine cannot run shaders: ComfyUI's own shader support did not start. ComfyUI's log "
                         "names the reason")
    if run.drawer is None:
        run.drawer = Drawer(run)
    parts = [on_thread(run.drawer.answered, made, controls, part) for part in points.split(ANSWERED * 1024)]
    return torch.cat(parts).to(run.device)


def _let_go(names: list) -> None:
    """Delete textures, on the drawing thread."""
    if hasattr(_state, "card"):
        _state.card.drop(names)


def _forget(held: dict) -> None:
    """Have a drawer's textures deleted. It takes no lock, as Python may call it in the middle of anything."""
    names = [made[0] for _, made in held.values()]
    if names and not _failed:
        _jobs.put((_let_go, (names,), None))


def draw(run: Run, field: Field, rows: int):
    """A field over the canvas drawn by shaders, or ``None`` where that cannot be done.

    Args:
        run: The run, at the frame wanted.
        field: The field.
        rows: Canvas height drawn.

    Returns:
        ``(height, width, channels)`` on the processor.
    """
    if field.slots or not available():
        return None
    if run.drawer is None:
        run.drawer = Drawer(run)
    try:
        return on_thread(run.drawer.drawn, field, rows)
    except NoShader:
        return None
    except RuntimeError as error:
        _failed.append(str(error))
        log.warning("Procedural nodes went back to PyTorch: %s", str(error).splitlines()[0][:200])
        return None


#: Calls that name a thing, and which of their parts do.
_NAMED = {
    "glAttachShader": {0: "p", 1: "s"}, "glLinkProgram": {0: "p"}, "glUseProgram": {0: "p"}, "glShaderSource": {0: "s"},
    "glCompileShader": {0: "s"}, "glBindFramebuffer": {1: "f"}, "glFramebufferTexture2D": {3: "t"},
    "glBindTexture": {1: "t"}, "glBindBuffer": {1: "b"},
}

#: Calls that make a thing, and what sort it is.
_MAKES = {"glGenTextures": ("createTexture", "t"), "glGenFramebuffers": ("createFramebuffer", "f"),
          "glGenBuffers": ("createBuffer", "b"), "glCreateShader": ("createShader", "s"),
          "glCreateProgram": ("createProgram", "p")}

#: Calls that only ask or tidy, and are not written down.
_SILENT = ("glGet", "glReadPixels", "glFinish", "glDeleteShader", "glDeleteProgram", "glGenVertexArrays", "glBindVertexArray")


class _Place(int):
    """Where a uniform is, remembering whose it is and its name."""


class _Notes:
    """The graphics library, writing down every call made through it."""

    def __init__(self, gl):
        self._gl, self.said, self.numbers, self.blobs, self.sizes, self.size = gl, [], {}, {}, [], 0

    def __getattr__(self, name):
        real = getattr(self._gl, name)
        if not name.startswith("gl") or not callable(real):
            return real

        def call(*given):
            answer = real(*given)
            if name == "glGetUniformLocation":
                answer = _Place(answer)
                answer.whose = (int(given[0]), str(given[1]))
            elif not name.startswith(_SILENT):
                self._write(name, given, answer)
            return answer

        self.__dict__[name] = call
        return call

    def _data(self, numbers):
        raw = np.ascontiguousarray(numbers)
        sort = {"f": "f", "e": "h", "I": "u", "L": "u"}[raw.dtype.char]
        held = raw.tobytes()
        if held not in self.blobs:
            self.blobs[held] = len(self.blobs)
            self.size += len(held)
        return {"b": self.blobs[held], "t": sort}

    def _write(self, name, given, answer):
        made = None
        if name in _MAKES:
            told, sort = _MAKES[name]
            given = given if name.startswith("glCreate") else ()
            made = f"{sort}{int(answer)}"
        elif name == "glDeleteTextures":
            for each in given[1]:
                self._keep(["deleteTexture", [{"o": f"t{int(each)}"}]])
            return
        else:
            told = name[2].lower() + name[3:]
            if name == "glBufferData":
                given = (given[0], given[2], given[3])
            elif name == "glDrawBuffers":
                given = (given[1],)
            elif name.startswith("glUniform") and name.endswith("v"):
                given = (given[0], given[2])
        named, parts = _NAMED.get(name, {}), []
        for index, part in enumerate(given):
            if index in named:
                parts.append({"o": f"{named[index]}{int(part)}"} if int(part) else None)
            elif isinstance(part, _Place):
                parts.append({"l": [f"p{part.whose[0]}", part.whose[1]]})
            elif isinstance(part, np.ndarray):
                parts.append(self._data(part))
            elif isinstance(part, ctypes.c_void_p):
                parts.append(int(part.value or 0))
            elif isinstance(part, (str, bool)) or part is None:
                parts.append(part)
            elif isinstance(part, (list, tuple)):
                parts.append([int(each) for each in part])
            elif isinstance(part, float):
                parts.append(float(part))
            else:
                parts.append(int(part) if float(part) == int(part) else float(part))
        self._keep([told, parts, *([made] if made else [])])

    def _keep(self, call):
        import json

        text = json.dumps(call, separators=(",", ":"))
        if text not in self.numbers:
            self.numbers[text] = len(self.numbers)
            self.size += len(text)
        self.said.append(self.numbers[text])

    def taken(self) -> list:
        """The calls since the last time this was asked, by number."""
        said, self.said = self.said, []
        self.size += len(said) * 3
        return said


def recorded(run: Run, field: Field, frames: int, most: int, step=None) -> tuple[str, dict]:
    """Every call that draws a field's frames, packed.

    Args:
        run: The run.
        field: The field, already in picture codes.
        frames: Frames drawn.
        most: Bytes it may come to.
        step: Called after each frame.

    Returns:
        ``(base64 of deflated bytes, {"words": bytes of JSON before the numbers})``.

    Raises:
        ValueError: It comes to more than ``most``.
    """
    import base64
    import json
    import zlib

    def work():
        card = _card()
        kept = card.gl, card.programs, card.vertices_of, card.frame, card.buffer
        notes = _Notes(card.gl)
        try:
            card.gl, card.programs, card.vertices_of = notes, {}, {}
            notes.glDisable(notes.GL_BLEND)
            notes.glPixelStorei(notes.GL_UNPACK_ALIGNMENT, 1)
            card.frame, card.buffer = notes.glGenFramebuffers(1), notes.glGenBuffers(1)
            drawer = run.drawer = Drawer(run)

            def draw_one(frame):
                run.seek(frame)
                drawer.run.frame = frame
                made = drawer.passed(field, run.height)
                if field in drawer.unwritten:
                    raise ValueError("part of this work has no shader, so it cannot be exported")
                if notes.size > most:
                    raise ValueError(f"the page would come to more than {most // 1_000_000} MB. Export fewer frames or a "
                                     f"smaller picture; video, loops and fluids take the most room")
                return made[0]

            draw_one(0)
            begin, said = notes.taken(), []
            for frame in range(frames):
                picture = draw_one(frame)
                said.append({"calls": notes.taken(), "picture": f"t{int(picture)}"})
                if step is not None:
                    step()
            blobs, spots, at = list(notes.blobs), [], 0
            for blob in blobs:
                spots.append([at, len(blob)])
                at += len(blob)
            show = """#version 300 es
precision highp float; precision highp sampler2D;
uniform sampler2D T0; out vec4 made;
void main() { ivec2 size = textureSize(T0, 0); made = vec4(texelFetch(T0, ivec2(int(gl_FragCoord.x), size.y - 1 - int(gl_FragCoord.y)), 0).rgb, 1.0); }
"""
            words = json.dumps({"begin": begin, "frames": said, "calls": [json.loads(text) for text in notes.numbers],
                                "blobs": spots, "show": [VERTEX, show]}, separators=(",", ":")).encode()
            words += b" " * (-len(words) % 4)
            return base64.b64encode(zlib.compress(words + b"".join(blobs), 6)).decode(), {"words": len(words)}
        finally:
            card.gl, card.programs, card.vertices_of, card.frame, card.buffer = kept
            run.drawer = None

    return on_thread(work)
