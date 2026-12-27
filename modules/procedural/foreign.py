"""Shaders written elsewhere, made ready to run as a field.

Reads Shadertoy's ``mainImage``, ComfyUI's GLSL Shader and plain fragment shaders with a ``main``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .core import COLOR, VALUE, Field, sample
from .macros import bare, written_out

__all__ = ["CONTROLS", "INPUTS", "Prepared", "foreign", "prepared", "solid_of"]

#: Letters of shader text accepted.
MAX_CHARS = 60_000

#: Words of a shader one pixel may work through inside its loops.
MAX_WORK = 20_000_000

#: Words of a shader once every function is written in where it is called.
MAX_SIZE = 200_000

#: What reading a picture counts as in a pixel's work, in words.
READ_WORK = 64

#: What the parts that compile slowly count as in a shader's size, in words.
SLOW = {"for": 500, "while": 500, "case": 500, "inverse": 1500, "if": 100, "?": 100, "texture": 100}

#: How deep a statement may go with the functions it calls, in signs, and what each kind of bracket counts as.
MAX_DEPTH, BRACKET_DEPTH, BRACE_DEPTH = 4096, 32, 8

TOO_DEEP = (f"a statement in the shader goes too deep: more than {MAX_DEPTH // BRACKET_DEPTH} brackets inside each other "
            f"with those of the functions it calls, or {MAX_DEPTH:,} signs in a row. Split it into smaller ones")

#: Pictures and numbers a shader may be handed.
INPUTS, CONTROLS = 4, 4

_TIME = {"iTime", "iGlobalTime", "time", "u_time", "uTime", "iTimeDelta", "iFrame", "u_frame", "frame", "iDate"}

_HEAD = """#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
layout(location = 0) out vec4 was_made;
layout(location = 1) out vec4 was_stopped;
uniform vec2 was_size;
uniform int was_most;
int was_done = 0;
bool was_going(int work) { if (was_done < was_most) was_done += work; return was_done < was_most; }
"""

_TAIL = """
void main() {
  was_made = vec4(0.0, 0.0, 0.0, 1.0);
  %s
  was_stopped = vec4(was_done < was_most ? 0.0 : 1.0);
}
"""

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


class _Read:
    """A shader's words, which bracket closes which, and what each function comes to.

    Attributes:
        words: ``(word, start, end)`` of each.
        match: Where the bracket at each place closes.
    """

    def __init__(self, text: str):
        self.words = [(each[0], each.start(), each.end()) for each in re.finditer(r"[A-Za-z_]\w*|\.?\d[\w.]*|\S", text)]
        if len(self.words) > MAX_SIZE:
            raise ValueError(f"the shader comes to more than {MAX_SIZE:,} words once its macros are written in")
        self.match, opened = {}, []
        for index, (word, _, _) in enumerate(self.words):
            if word in "([{":
                opened.append(index)
            elif word in ")]}":
                if not opened or "([{".index(self.words[opened[-1]][0]) != ")]}".index(word):
                    raise ValueError(f"the shader holds a `{word}` that closes nothing")
                self.match[opened.pop()] = index
        if opened:
            raise ValueError(f"the shader holds a `{self.words[opened[-1]][0]}` that is never closed")
        self._depths()
        self.functions, promised, index = [], set(), 0
        while index < len(self.words):
            word, close = self.words[index][0], self.match.get(index)
            if close is None:
                index += 1
                continue
            name = self.words[index - 1][0] if index else ""
            after = self.words[close + 1][0] if close + 1 < len(self.words) else ""
            if word == "(" and after == "{":
                self.functions.append((name, close + 1, self.match[close + 1]))
                close = self.match[close + 1]
            elif word == "(" and after == ";":
                promised.add(name)
            index = close + 1
        self._weigh(promised)

    def _depths(self) -> None:
        """How deep each bracket at the top level goes, and a refusal of any that a compiler could not follow."""
        self.deep = {}
        # Signs since the last comma or line end, the deepest bracket among them, the deepest so far, and where it opened.
        levels = [[0, 0, 0, 0]]
        for index, (word, _, _) in enumerate(self.words):
            here = levels[-1]
            if here[0] + here[1] > MAX_DEPTH:
                raise ValueError(TOO_DEEP)
            if word in "([{":
                levels.append([0, 0, 0, index])
            elif word in ")]}":
                levels.pop()
                deep = (BRACE_DEPTH if word == "}" else BRACKET_DEPTH) + max(here[2], here[0] + here[1])
                if deep > MAX_DEPTH:
                    raise ValueError(TOO_DEEP)
                place = 2 if word == "}" else 1
                levels[-1][place] = max(levels[-1][place], deep)
                if len(levels) == 1:
                    self.deep[here[3]] = deep
            elif word in ",;":
                here[:3] = 0, 0, max(here[2], here[0] + here[1])
            elif not (word[0].isalnum() or word[0] in "_."):
                here[0] += 1

    def _weigh(self, promised: set) -> None:
        """Work out what each word comes to with the functions it calls written in."""
        known: dict[str, list[int]] = {}
        for index, (name, _, _) in enumerate(self.functions):
            known.setdefault(name, []).append(index)
        plain, slow, calls = [], [], []
        for index, (word, _, _) in enumerate(self.words):
            called = index + 1 < len(self.words) and self.words[index + 1][0] == "("
            reads = called and word.startswith(("texture", "texel"))
            plain.append(READ_WORK if reads else 1)
            slow.append(SLOW["texture"] if reads else SLOW.get(word, 1))
            if called and word in known:
                calls.append((index, word))
        inside = [[each for each in calls if start < each[0] < end] for _, start, end in self.functions]

        def settled(own, most, over=sum):
            """What each function comes to with those it calls, given what its own words do."""
            sizes = [0] * len(own)
            for _ in range(len(own) + 1):
                before = list(sizes)
                for index, base in enumerate(own):
                    sizes[index] = base + over([0, *(
                        max((sizes[each] for each in known[name] if each != index
                             and (name in promised or each < index)), default=0) for _, name in inside[index])])
                    if sizes[index] > most and over is max:
                        raise ValueError(TOO_DEEP)
                    if sizes[index] > most:
                        raise ValueError(f"the shader is too large once its functions and loops are written in where "
                                         f"they are called: `{self.functions[index][0][:30]}` alone comes to more than "
                                         f"{most:,} words. Call it fewer times, or in a loop")
                # One pass is enough where every function stands above those that call it.
                if sizes == before or not promised:
                    return sizes
            raise ValueError("the shader's functions call each other in a circle, which GLSL does not allow")

        settled([self.deep[start] for _, start, _ in self.functions], MAX_DEPTH, max)
        settled([sum(slow[start:end]) for _, start, end in self.functions], MAX_SIZE)
        sizes = settled([sum(plain[start:end]) for _, start, end in self.functions], MAX_SIZE * READ_WORK)
        most = {name: max(sizes[each] for each in held) for name, held in known.items()}
        for index, name in calls:
            plain[index] += most[name]
        self.sums = [0]
        for each in plain:
            self.sums.append(self.sums[-1] + each)

    def work(self, start: int, end: int) -> int:
        """What the words from one place up to another come to."""
        return min(MAX_WORK, self.sums[max(start, end)] - self.sums[start])

    def after(self, index: int) -> int:
        """Where the statement that begins at a word ends."""
        ends = 0
        while index < len(self.words):
            word = self.words[index][0]
            if word == "{":
                ends = self.match[index] + 1
            elif word in ("for", "while", "if", "switch") and index + 1 in self.match:
                index = self.match[index + 1] + 1
                continue
            elif word == "do":
                ends = self.after(index + 1)
                if ends < len(self.words) and self.words[ends][0] == "while" and ends + 1 in self.match:
                    ends = self.match[ends + 1] + 2
            else:
                while index < len(self.words) and self.words[index][0] != ";":
                    index = self.match.get(index, index) + 1
                ends = index + 1
            if ends < len(self.words) and self.words[ends][0] == "else":
                index = ends + 1
                continue
            break
        return min(ends, len(self.words))


def _counted(text: str) -> str:
    """The text with every loop counting its work, and ending once a pixel has done its share."""
    read = _Read(text)
    words, puts, tails = read.words, [], {}
    for index, (word, _, _) in enumerate(words):
        if word == "do":
            end = read.after(index + 1)
            if end >= len(words) or words[end][0] != "while":
                raise ValueError("a `do` in the shader has no `while` after it")
            tails[end] = read.work(index, end)
    for index, (word, _, _) in enumerate(words):
        if word not in ("for", "while"):
            continue
        close = read.match.get(index + 1)
        if close is None or words[index + 1][0] != "(":
            raise ValueError(f"a `{word}` in the shader has no brackets after it")
        first, last = index + 2, close
        work = 2 + read.work(index, close) + (tails[index] if index in tails else read.work(close, read.after(close + 1)))
        if word == "for":
            parts, look = [], first
            while look < close:
                if words[look][0] == ";":
                    parts.append(look)
                look = read.match.get(look, look) + 1
            if len(parts) != 2:
                raise ValueError("a `for` loop in the shader could not be read. Write it with its three parts, as "
                                 "`for (int i = 0; i < 8; i++)`")
            first, last = parts[0] + 1, parts[1]
        puts.append((words[first - 1][2], " (" if first < last else " (true"))
        puts.append((words[last][1], f") && was_going({work})"))
    out, at = [], 0
    for place, put in sorted(puts, key=lambda each: each[0]):
        out += [text[at:place], put]
        at = place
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
    held = bare(text)
    if not held.isascii():
        # Only comments may hold other letters.
        held = "".join(letter if letter.isascii() else "?" for letter in held)
    if re.search(r"\bwas_", held):
        raise ValueError("the shader uses a name that begins with `was_`, which is kept for this block. Rename it")
    held = written_out(held)
    if re.search(r"\bsampler(3D|Cube|2DArray)\b|\bmainSound\b|\bmainVR\b|\bmainCubemap\b", held):
        raise ValueError("the shader reads a cube, a volume or sound, and only flat pictures can be handed to it")
    held = re.sub(r"\bprecision\s+\w+\s+\w+\s*;", "", held)
    toy = re.search(r"\bvoid\s+mainImage\s*\(", held)
    head = _HEAD
    if toy:
        head += _SHADERTOY
        held = re.sub(r"\buniform\s+\w+\s+i[A-Z]\w*\s*(\[\d+\])?\s*;", "", held)
        tail = _TAIL % "vec4 c = was_made; mainImage(c, gl_FragCoord.xy); was_made = c;"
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
        held = re.sub(r"\bvoid\s+main\s*\(", "void was_main(", held)
        tail = _TAIL % "was_main();"
        head += "#define texture2D texture\n#define texture2DLod textureLod\n#define texture2DLodEXT textureLod\n"
    else:
        raise ValueError("the shader has no `mainImage` and no `main` function. Paste the whole of it")
    held = _counted(held)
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
    try:
        made = prepared(text)
    except RecursionError:
        raise ValueError("the shader's brackets, loops or macros stand too deep inside each other") from None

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


#: What is asked of a pasted solid: its distance, and what it is made of there.
_AWAY = """
uniform sampler2D iChannel0;
void mainImage(out vec4 made, in vec2 at) { made = vec4(solid(texelFetch(iChannel0, ivec2(at), 0).xyz)); }
"""
_LOOK = """
uniform sampler2D iChannel0;
void mainImage(out vec4 made, in vec2 at) {
  vec3 p = texelFetch(iChannel0, ivec2(at), 0).xyz, n = vec3(0.0), color = vec3(1.0);
  float roughness = 0.6, metal = 0.0;
  for (int i = 0; i < 4; i++) {
    vec3 e = vec3(i == 0 || i == 3 ? 1.0 : -1.0, i == 1 || i == 3 ? 1.0 : -1.0, i == 2 || i == 3 ? 1.0 : -1.0);
    n += e * solid(p + e * 0.001);
  }
  surface(p, normalize(n), color, roughness, metal);
  made = vec4(max(color, 0.0), floor(clamp(roughness, 0.0, 1.0) * 1000.0) + clamp(metal, 0.0, 0.999));
}
"""


def solid_of(text: str, controls: list) -> tuple[Field, Field, Field, Field]:
    """A solid written in GLSL, and what it is made of.

    Args:
        text: Shader text with ``float solid(vec3 p)`` and, for its look, ``void surface(vec3 p, vec3 n,
            inout vec3 color, inout float roughness, inout float metal)``.
        controls: Fields it reads as numbers, at the middle of the canvas.

    Returns:
        ``(solid, color, roughness, metal)``. In the shader x runs right, y up and z towards the viewer from the
        middle of the canvas, in canvas heights, and colour is linear.

    Raises:
        ValueError: The shader cannot be used.
    """
    from .core import constant, way

    plain = bare(str(text).replace("\r\n", "\n").replace("\r", "\n"))
    if not re.search(r"\bfloat\s+solid\s*\(\s*(?:in\s+)?vec3\b", plain):
        raise ValueError("the shader has no `float solid(vec3 p)`. Name the function that answers the distance to the "
                         "surface `solid`")
    if re.search(r"\bvoid\s+main(?:Image)?\s*\(", plain):
        raise ValueError("the shader draws a picture as well. Leave its `mainImage` or `main` out, so only the solid is left")
    try:
        away_from = prepared(str(text) + _AWAY)
        look = prepared(str(text) + _LOOK) if re.search(r"\bvoid\s+surface\s*\(", plain) else None
    except RecursionError:
        raise ValueError("the shader's brackets, loops or macros stand too deep inside each other") from None

    def asked(place, made):
        from .gl import answered

        spots = way(place.xy[..., 0] - place.run.aspect / 2, 0.5 - place.xy[..., 1], -place.deep())
        return answered(place.run, made, controls, spots.reshape(-1, 3)).reshape(*spots.shape[:-1], 4)

    parents = tuple(controls)
    solid = Field(VALUE, lambda place: asked(place, away_from)[..., :1], parents, timed=away_from.timed)
    if look is None:
        return solid, constant((1.0, 1.0, 1.0, 1.0), COLOR), constant(0.6), constant(0.0)
    held = Field(COLOR, lambda place: asked(place, look), parents, timed=look.timed)

    def colored(place):
        import torch

        read = held.at(place)
        return torch.cat((read[..., :3], torch.ones_like(read[..., 3:])), -1)

    return (solid, Field(COLOR, colored, (held,)),
            Field(VALUE, lambda place: held.at(place)[..., 3:].floor() / 1000, (held,)),
            Field(VALUE, lambda place: held.at(place)[..., 3:] % 1 / 0.999, (held,)))
