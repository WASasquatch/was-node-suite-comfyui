"""Shaders written elsewhere, made ready to run as a field.

Reads Shadertoy's ``mainImage``, ComfyUI's GLSL Shader and plain fragment shaders with a ``main``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .core import COLOR, VALUE, Field, sample

__all__ = ["CONTROLS", "INPUTS", "Prepared", "foreign", "prepared"]

#: Letters of shader text accepted.
MAX_CHARS = 60_000

#: Times one pixel may go round loops that have no fixed end.
MAX_TURNS = 20_000

#: Pictures and numbers a shader may be handed.
INPUTS, CONTROLS = 4, 4

_WORDS = {"define", "undef", "if", "ifdef", "ifndef", "else", "elif", "endif", "version", "pragma", "extension", "line"}

_TIME = {"iTime", "iGlobalTime", "time", "u_time", "uTime", "iTimeDelta", "iFrame", "u_frame", "frame", "iDate"}

_HEAD = """#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
layout(location = 0) out vec4 was_made;
uniform vec2 was_size;
int was_turns = 0;
bool was_going() { return ++was_turns < %d; }
""" % MAX_TURNS

_SHADERTOY = """uniform vec3 iResolution;
uniform float iTime;
uniform float iTimeDelta;
uniform float iFrameRate;
uniform int iFrame;
uniform vec4 iMouse;
uniform vec4 iDate;
uniform float iSampleRate;
uniform float iChannelTime[4];
uniform vec3 iChannelResolution[4];
uniform sampler2D iChannel0;
uniform sampler2D iChannel1;
uniform sampler2D iChannel2;
uniform sampler2D iChannel3;
"""


@dataclass(frozen=True)
class Prepared:
    """A shader ready to compile.

    Attributes:
        text: The whole fragment shader.
        numbers: ``(name, type, meaning)`` for each number it is handed. ``meaning`` is a clock, a size, a mouse, or
            the index of a control.
        pictures: ``(name, index)`` for each picture it reads.
        timed: Whether it reads a clock.
    """

    text: str
    numbers: tuple
    pictures: tuple
    timed: bool


def _bare(text: str) -> str:
    """The text without comments, its lines kept where they were."""
    def blank(match):
        return "\n" * match[0].count("\n") + " "

    return re.sub(r"//[^\n]*|/\*.*?\*/", blank, text, flags=re.S)


def _closing(text: str, start: int, opens: str, shuts: str) -> int:
    """Where the bracket opened at ``start`` closes, or -1."""
    depth = 0
    for index in range(start, len(text)):
        if text[index] == opens:
            depth += 1
        elif text[index] == shuts:
            depth -= 1
            if not depth:
                return index
    return -1


def _fixed(head: str, body: str) -> bool:
    """Whether a ``for`` loop ends by itself: it counts one way to a number, and nothing inside touches the count."""
    parts = head.split(";")
    if len(parts) != 3:
        return False
    test = re.fullmatch(r"\s*(\w+)\s*(<|<=|>|>=|!=)\s*(?:int|float)?\s*\(?\s*([\w.+\-*/ ]+)\)?\s*", parts[1])
    if not test or test[2] == "!=":
        return False
    name = test[1]
    step = parts[2].strip()
    sign = "+" if test[2] in ("<", "<=") else "-"
    plain = re.sub(r"\s+", "", step)
    by = re.fullmatch(r"(\w+)[+\-]=([\d.]+)", plain)
    if plain not in (f"{name}{sign * 2}", f"{sign * 2}{name}") and not (
            by and by[1] == name and plain[len(name)] == sign and by[2].strip("0.")):
        return False
    # Every name something is given to, counted up or counted down inside.
    changed = re.findall(r"\b(\w+)\s*(?:[+\-*/%]?=(?!=)|\+\+|--)|(?:\+\+|--)\s*(\w+)", body)
    return not re.search(r"\binout\b", body) and all(name not in pair for pair in changed)


def _guarded(text: str) -> str:
    """The text with an end put to every loop that might not have one."""
    out, at = [], 0
    for match in re.finditer(r"\b(for|while)\b\s*\(", text):
        if match.start() < at:
            continue
        start = match.end() - 1
        end = _closing(text, start, "(", ")")
        if end < 0:
            raise ValueError("a loop in the shader has no closing bracket")
        head = text[start + 1:end]
        if match[1] == "while":
            out += [text[at:start], f"(({head}) && was_going())"]
            at = end + 1
            continue
        after = re.match(r"\s*\{", text[end + 1:])
        close = _closing(text, end + 1 + after.end() - 1, "{", "}") if after else text.find(";", end)
        parts = head.split(";")
        if len(parts) != 3:
            raise ValueError("a `for` loop in the shader could not be read. Write it with its three parts, as "
                             "`for (int i = 0; i < 8; i++)`")
        if not _fixed(head, text[end + 1:close if close > 0 else len(text)]):
            parts[1] = f" ({parts[1].strip() or 'true'}) && was_going()"
        out += [text[at:start], f"({';'.join(parts)})"]
        at = end + 1
    out.append(text[at:])
    return "".join(out)


def _index(name: str, order: int) -> int:
    digits = re.search(r"(\d+)$", name)
    return int(digits[1]) if digits else order


def prepared(text: str) -> Prepared:
    """A shader's text checked and completed.

    Args:
        text: What was pasted.

    Raises:
        ValueError: It is empty, too long, or uses something that is not offered here.
    """
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        raise ValueError("no shader is written. Paste one with a `mainImage` or a `main` function")
    if len(text) > MAX_CHARS:
        raise ValueError(f"the shader runs to {len(text):,} letters, and {MAX_CHARS:,} is the most")
    if not text.isascii():
        # Only comments may hold other letters.
        text = "".join(letter if letter.isascii() else "?" for letter in _bare(text))
    held = _bare(text)
    for match in re.finditer(r"^[ \t]*#[ \t]*(\w*)([^\n]*)", held, re.M):
        if match[1] and match[1] not in _WORDS:
            raise ValueError(f"the shader holds `#{match[1][:20]}`, which is not GLSL. Shadertoy's Common tab goes "
                             f"above the rest of the text")
    if re.search(r"\bsampler(3D|Cube|2DArray)\b|\bmainSound\b|\bmainVR\b|\bmainCubemap\b", held):
        raise ValueError("the shader reads a cube, a volume or sound, and only flat pictures can be handed to it")
    held = re.sub(r"^[ \t]*#[ \t]*(version|extension|pragma|line)[^\n]*", "", held, flags=re.M)
    held = re.sub(r"^[ \t]*precision\s+\w+\s+\w+\s*;", "", held, flags=re.M)
    toy = re.search(r"\bvoid\s+mainImage\s*\(", held)
    head, tail = _HEAD, ""
    if toy:
        head += _SHADERTOY
        held = re.sub(r"\buniform\s+\w+\s+i[A-Z]\w*\s*(\[\d+\])?\s*;", "", held)
        tail = "\nvoid main() { vec4 c = vec4(0.0, 0.0, 0.0, 1.0); mainImage(c, gl_FragCoord.xy); was_made = c; }\n"
        known = _SHADERTOY + held
    elif re.search(r"\bvoid\s+main\s*\(", held):
        known = held
        # Whatever is handed across the picture is where on it the pixel lies.
        for name in re.findall(r"(?:^|;)\s*(?:in|varying)\s+(?:\w+p\s+)?vec2\s+(\w+)\s*(?=;)", held):
            head += f"#define {name} (gl_FragCoord.xy / was_size)\n"
        count = 1
        while count:
            held, count = re.subn(r"(^|;)(\s*)(?:in|varying)\s+(?:\w+p\s+)?vec2\s+\w+\s*;", r"\1\2", held)
        if re.search(r"(?:^|;)\s*(?:in|varying)\s", held):
            raise ValueError("the shader is handed something besides a place on the picture, such as a normal, and "
                             "there is no model here to hand it from")
        outs = re.findall(r"(?:layout\s*\([^)]*\)\s*)?\bout\s+(?:\w+p\s+)?vec4\s+(\w+)\s*;", held)
        held = re.sub(r"(?:layout\s*\([^)]*\)\s*)?\bout\s+(?:\w+p\s+)?vec4\s+\w+\s*;", "", held)
        if len(outs) > 1:
            head += "".join(f"vec4 {name};\n" for name in outs[1:])
        head += f"#define {outs[0] if outs else 'gl_FragColor'} was_made\n"
        head += "#define texture2D texture\n#define texture2DLod textureLod\n#define texture2DLodEXT textureLod\n"
    else:
        raise ValueError("the shader has no `mainImage` and no `main` function. Paste the whole of it")
    held = _guarded(held)
    numbers, pictures, spare = [], [], 0
    for match in re.finditer(r"\buniform\s+(?:\w+p\s+)?(\w+)\s+([^;]+);", known):
        for name in (each.strip() for each in match[2].split(",")):
            plain = name.split("[")[0].strip()
            if match[1] == "sampler2D":
                index = _index(plain, len(pictures))
                if index >= INPUTS:
                    raise ValueError(f"the shader reads a picture called `{plain[:30]}`, and {INPUTS} can be wired in")
                pictures.append((plain, index))
                continue
            low = plain.lower()
            if plain in ("iTime", "iGlobalTime", "time", "u_time", "uTime"):
                meaning = "time"
            elif plain in ("iTimeDelta", "iFrameRate", "iDate", "iMouse", "iSampleRate", "iChannelTime"):
                meaning = plain
            elif plain == "iChannelResolution":
                meaning = "sizes"
            elif low in ("iframe", "frame", "u_frame"):
                meaning = "frame"
            elif "resolution" in low or low in ("u_size", "rendersize"):
                meaning = "size"
            elif "mouse" in low:
                meaning = "iMouse"
            else:
                meaning = _index(plain, spare) if re.match(r"u_(float|int|bool)\d", plain) else spare
                spare += 1
                if meaning >= CONTROLS:
                    raise ValueError(f"the shader asks for a number called `{plain[:30]}`, and {CONTROLS} can be set")
            numbers.append((plain, match[1], meaning))
    used = set(re.findall(r"\w+", held))
    pictures = tuple(entry for entry in pictures if entry[0] in used)
    numbers = tuple(entry for entry in numbers if entry[0] in used)
    whole = f"{head}#line 1\n{held}{tail}"
    return Prepared(whole, numbers, pictures, bool(used & _TIME))


def foreign(text: str, pictures: list, controls: list, opaque: bool = True, edge: str = "clamp") -> Field:
    """A shader's picture as a colour field.

    Args:
        text: The shader.
        pictures: Fields it reads as pictures, ``None`` for black.
        controls: Fields it reads as numbers, at the middle of the canvas.
        opaque: Ignore the alpha it answers, which many leave unset.
        edge: ``clamp``, ``repeat``, ``mirror`` or ``empty`` past the borders.

    Raises:
        ValueError: The shader cannot be used.
    """
    made = prepared(text)

    def body(place):
        from .gl import draw

        run = place.run
        raster = run.once(field, "foreign", lambda: draw(run, field, run.height))
        if raster is None:
            raise ValueError("this machine cannot run shaders: ComfyUI's own shader support did not start. ComfyUI's "
                             "log names the reason")
        return sample(raster.to(run.device), place.xy, run.aspect, edge)

    parents = (*pictures, *controls)
    field = Field(COLOR, body, parents, timed=made.timed, op=("foreign", {
        "ready": made, "pictures": tuple(pictures), "controls": tuple(controls), "opaque": opaque, "edge": edge}))
    return field


def control(value) -> Field:
    """A number a shader is handed, as a field."""
    from .core import as_field

    read = as_field(value)
    return read if read.kind == VALUE else Field(VALUE, lambda place: read.at(place, VALUE), (read,),
                                                 op=("read", {"field": read}))
