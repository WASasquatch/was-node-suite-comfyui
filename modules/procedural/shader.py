"""Fields written as GLSL ES 3.00.

A :class:`Program` is one drawing pass. Numbers that change are uniforms, and whole pictures are textures.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field as made_field

from .core import CHANNELS, COLOR, LUMA, VALUE, VECTOR, Field, constant
from .shader_library import LIBRARY

__all__ = ["NoShader", "Program", "Source", "Texture", "mark_source", "source_of", "written_out"]

#: What each kind of field is in a shader.
TYPES = {VALUE: "float", VECTOR: "vec3", COLOR: "vec4"}

#: Textures and letters of code one pass may hold before part of it is drawn on its own first.
MOST_TEXTURES, MOST_CODE = 9, 26_000

#: Fields always drawn on their own, as each costs more than all around it.
HEAVY = ("seen", "through")


class NoShader(Exception):
    """A field that has no shader where it is asked for."""


@dataclass(frozen=True)
class Texture:
    """A picture a pass reads.

    Attributes:
        sort: ``pass`` (a field drawn on the canvas), ``blur``, ``raster`` (drawn by Torch), ``levels`` (a picture)
            or ``table`` (numbers).
        item: The field drawn, or what the numbers belong to.
        parts: What the sort needs besides.
        linear: Blend neighbouring pixels.
        mips: Keep smaller copies.
        repeat: ``clamp``, ``repeat`` or ``mirror`` past the borders.
    """

    sort: str
    item: object
    parts: tuple = ()
    linear: bool = True
    mips: bool = False
    repeat: str = "clamp"


@dataclass(frozen=True)
class Mode:
    """Where a function reads its positions.

    Attributes:
        own: At the pixels being drawn, unmoved.
        deep: Anywhere in space rather than on the canvas.
        given: Inside something that hands out ``random`` and ``id``.
        rooms: As the distance to a solid, while looking for it.
        marked: Inside a mark drawn at a point, which carries more than a shader is handed.
    """

    own: bool = False
    deep: bool = False
    given: bool = False
    rooms: bool = False
    marked: bool = False


@dataclass
class Source:
    """A finished pass.

    Attributes:
        text: The fragment shader.
        slots: What fills each uniform vector, in order: a field, or a function of the drawer answering numbers.
        seeds: Whole numbers handed over as they are.
        textures: The pictures it reads, in order.
        asked: ``(question, answer)`` pairs the text was written for.
        kind: The kind of field drawn.
    """

    text: str
    slots: list
    seeds: list
    textures: list
    asked: list
    kind: str
    names: list = made_field(default_factory=list)


def _number(value: float) -> str:
    text = repr(float(value))
    return text if "." in text or "e" in text or "n" in text else text + ".0"


def converted(text: str, kind: str, wanted: str) -> str:
    """A value of one kind read as another, as ``core.convert`` does."""
    if kind == wanted:
        return text
    if wanted == VALUE:
        return f"length({text})" if kind == VECTOR else f"bright({text})"
    if wanted == VECTOR:
        return f"vec3({text}, {text}, 0.0)" if kind == VALUE else f"vec3({text}.xy, 0.0)"
    return f"vec4(decode({text} * 0.5 + 0.5), 1.0)" if kind == VECTOR else f"vec4(decode(vec3({text})), 1.0)"


def _is_zero(field: Field | None) -> bool:
    return field is None or bool(field.op and field.op[0] == "constant" and not any(field.op[1]["numbers"]))


def _flat(field: Field, deep: bool) -> bool:
    """Whether a direction never leaves the canvas."""
    if field.kind != VECTOR:
        return True
    name, parts = field.op or ("", {})
    if name == "constant":
        return parts["numbers"][2:] in ((), (0.0,))
    if name == "join":
        return _is_zero(parts["parts"][2])
    if name == "position":
        return not deep and _is_zero(parts["given"][3])
    if name in ("noise", "pattern", "slope"):
        return not deep and (parts.get("where") is None or _flat(parts["where"], deep))
    if name == "math":
        a, b = parts["a"], parts["b"]
        if parts["operation"] == "turn":
            return _flat(a, deep)
        vectors = [each for each in (a, b) if each.kind == VECTOR]
        return all(_flat(each, deep) for each in vectors) and (len(vectors) == 2 or parts["operation"] in ("multiply", "divide"))
    if name == "mix":
        return _flat(parts["under"], deep) and _flat(parts["over"], deep)
    if name == "warp" or name == "transform":
        return not deep and _flat(parts["field"], deep)
    return name == ""


class Scope:
    """The body of one function, written a line at a time.

    Attributes:
        place: The name of the position it reads.
        mode: Where that position may be.
    """

    def __init__(self, program: "Program", place: str, mode: Mode):
        self.program, self.place, self.mode = program, place, mode
        self.lines: list[str] = []
        self.memo: dict = {}

    def let(self, kind: str, text: str) -> str:
        """Keep a value under a new name, and answer the name."""
        name = self.program.name("v")
        self.lines.append(f"{kind} {name} = {text};")
        return name

    def say(self, text: str) -> None:
        """Write a line as it is."""
        self.lines.append(text)

    def shared(self, token, make):
        """What ``make`` answers, written once in this function."""
        if token not in self.memo:
            self.memo[token] = make()
        return self.memo[token]

    def get(self, field: Field, kind: str | None = None) -> str:
        """A field at this function's position."""
        kind = kind or field.kind
        if self.program.handed(field):
            return converted(self.program.slot(field), field.kind, kind)
        held = self.memo.get(id(field))
        if held is None:
            held = self.memo[id(field)] = self._written(field)
        return converted(held, field.kind, kind)

    def _written(self, field: Field) -> str:
        program, own = self.program, self.mode.own
        apart = own and field is not program.root and not program.whole
        if apart and ((field.op and field.op[0] in HEAVY) or field in program.apart):
            return self._fetched(field)
        kept = len(self.lines), dict(self.memo), program.mark()
        try:
            text = self.let(TYPES[field.kind], _write(self, field))
        except NoShader:
            if not apart:
                raise
            text = None
        if text is None or (apart and program.crowded(kept[2])):
            del self.lines[kept[0]:]
            self.memo = kept[1]
            program.back(kept[2])
            program.apart.add(field)
            return self._fetched(field)
        return text

    def _fetched(self, field: Field) -> str:
        unit = self.program.texture(Texture("pass", field, linear=False))
        part = {VALUE: ".r", VECTOR: ".rgb", COLOR: ""}[field.kind]
        return self.let(TYPES[field.kind], f"texelFetch({unit}, ivec2(gl_FragCoord.xy), 0){part}")

    def call(self, field: Field, place: str, mode: Mode, kind: str | None = None) -> str:
        """A field at another position."""
        kind = kind or field.kind
        if self.program.handed(field):
            return converted(self.program.slot(field), field.kind, kind)
        return converted(f"{self.program.function(field, mode)}({place})", field.kind, kind)

    def pixel(self) -> str:
        """The height one position stands for."""
        return f"({self.place}.spread > 0.0 ? {self.place}.spread : R.w)"

    def loose(self, **changes) -> Mode:
        """This function's mode away from the pixels being drawn."""
        held = {"deep": self.mode.deep, "given": self.mode.given, "rooms": self.mode.rooms,
                "marked": self.mode.marked, **changes}
        return Mode(False, **held)


class Program:
    """One pass being written.

    Args:
        root: The field drawn.
        ask: Answers a question about the frame being drawn, as ``ask(function)``.
        whole: Never draw part of it on its own first.
        alone: The drawer of a run whose numbers are written into the text, for a shader that is to run elsewhere.
            What changes with time is then written out rather than handed over.
    """

    def __init__(self, root: Field, ask, whole: bool = False, alone=None):
        self.root, self.ask, self.whole, self.alone = root, ask, whole or alone is not None, alone
        self.globals: list[str] = []
        self.first: list[str] = []
        self.functions: list[str] = []
        self.made: dict = {}
        self.slots: list = []
        self.seeds: list[int] = []
        self.textures: list[Texture] = []
        self.asked: list = []
        self.apart: set = set()
        self.keys: dict = {}
        self.count = 0

    def name(self, letter: str) -> str:
        """A name nothing else has."""
        self.count += 1
        return f"{letter}{self.count}"

    def mark(self) -> tuple:
        """Where writing stands."""
        return len(self.functions), dict(self.made), len(self.slots), len(self.seeds), len(self.textures), dict(self.keys)

    def back(self, mark: tuple) -> None:
        """Take back all written since a mark."""
        functions, made, slots, seeds, textures, keys = mark
        del self.functions[functions:], self.slots[slots:], self.seeds[seeds:], self.textures[textures:]
        self.made, self.keys = dict(made), dict(keys)

    def crowded(self, mark: tuple) -> bool:
        """Whether what was written since a mark is better drawn on its own."""
        return len(self.textures) > MOST_TEXTURES or sum(len(text) for text in self.functions) > MOST_CODE

    def handed(self, field: Field) -> bool:
        """Whether a field arrives as a number rather than being written out."""
        return field.even and (self.alone is None or not field.timed)

    def truth(self, question, field: Field | None = None) -> bool:
        """The answer to a question about this frame, which the pass is then written for."""
        if self.alone is not None and field is not None and field.timed:
            return False
        answer = bool(self.ask(question))
        self.asked.append((question, answer))
        return answer

    def slot(self, item, width: int | None = None) -> str:
        """A uniform holding an even field, or numbers a function answers."""
        if self.alone is not None and isinstance(item, _Now) and item.text is not None:
            return item.text
        key = ("slot", id(item))
        if key not in self.keys:
            self.keys[key] = len(self.slots)
            self.slots.append(item)
        index = self.keys[key]
        width = width or (CHANNELS[item.kind] if isinstance(item, Field) else 4)
        return f"U[{index}]" + {1: ".x", 2: ".xy", 3: ".xyz", 4: ""}[width]

    def numbers(self, *values) -> str:
        """Plain numbers as one uniform vector."""
        held = tuple(float(value) for value in values) + (0.0,) * (4 - len(values))
        key = ("numbers", held, len(self.slots))
        self.keys[key] = len(self.slots)
        self.slots.append(held)
        return f"U[{self.keys[key]}]"

    def seed(self, value: int) -> str:
        """A whole number as a uniform."""
        self.seeds.append(int(value) & 0xFFFFFFFF)
        return f"S[{len(self.seeds) - 1}]"

    def texture(self, wanted: Texture) -> str:
        """The name of a picture this pass reads."""
        if self.alone is not None:
            raise NoShader(wanted.sort)
        if wanted not in self.textures:
            self.textures.append(wanted)
        return f"T{self.textures.index(wanted)}"

    def function(self, field: Field, mode: Mode) -> str:
        """The name of a function answering a field anywhere."""
        key = (id(field), mode)
        if key not in self.made:
            scope = Scope(self, "p", mode)
            answer = scope.get(field)
            name = self.name("f")
            body = "\n  ".join(scope.lines)
            self.functions.append(f"{TYPES[field.kind]} {name}(P p) {{\n  {body}\n  return {answer};\n}}")
            self.made[key] = name
        return self.made[key]

    def helper(self, key, make) -> str:
        """The name of a function ``make`` writes, given the name it is to have."""
        if key not in self.made:
            name = self.name("h")
            self.functions.append(make(name))
            self.made[key] = name
        return self.made[key]

    def finished(self, lines: list[str], answer: str, kind: str) -> Source:
        """The whole shader."""
        head = ["#version 300 es", "precision highp float;", "precision highp int;", "precision highp sampler2D;",
                "uniform vec4 R;", "uniform int ONE;"]
        if self.slots:
            head.append(f"uniform vec4 U[{len(self.slots)}];")
        if self.seeds:
            head.append(f"uniform uint S[{len(self.seeds)}];")
        if self.alone is not None:
            return self._alone(lines, answer, kind)
        head += [f"uniform sampler2D T{index};" for index in range(len(self.textures))]
        head += ["layout(location = 0) out vec4 made;"]
        body = "\n  ".join(lines)
        wide = {VALUE: f"vec4({answer}, 0.0, 0.0, 1.0)", VECTOR: f"vec4({answer}, 1.0)", COLOR: answer}[kind]
        text = "\n".join(head) + "\n" + LIBRARY + "\n" + "\n\n".join(self.functions) + (
            "\n\nvoid main() {\n  P p = P(vec2(gl_FragCoord.x * R.z / R.x, gl_FragCoord.y * R.w), 0.0, 0.0, 0.0, 0.0);\n"
            f"  {body}\n  made = {wide};\n}}\n")
        return Source(text, self.slots, self.seeds, self.textures, self.asked, kind)


    def _alone(self, lines, answer, kind) -> Source:
        """The whole shader with its numbers in it, as ``vec4 picture(vec2 at)`` for a place in pixels.

        Returns:
            The source. ``R``, ``TIME``, ``FPS``, ``FRAMES`` and ``ONE`` are left for its user to define.
        """
        drawer, numbers = self.alone, []
        for item in self.slots:
            if isinstance(item, tuple):
                read = item
            elif isinstance(item, Field):
                read = drawer.run.level(item)[0].tolist()
            else:
                read = [float(each) for each in item(drawer)]
            numbers.append([*read, 0.0, 0.0, 0.0][:4])
        head = []
        if numbers:
            rows = ",\n  ".join("vec4(" + ", ".join(_number(round(each, 7)) for each in row) + ")" for row in numbers)
            head.append(f"const vec4 U[{len(numbers)}] = vec4[{len(numbers)}](\n  {rows}\n);")
        if self.seeds:
            head.append(f"const uint S[{len(self.seeds)}] = uint[{len(self.seeds)}](" + ", ".join(f"{each}u" for each in self.seeds) + ");")
        wide = {VALUE: f"vec4(vec3({answer}), 1.0)", VECTOR: f"vec4({answer}, 1.0)", COLOR: answer}[kind]
        body = "\n  ".join([*self.first, *lines])
        own = "\n\n".join(self.functions) + ("\n\nvec4 picture(vec2 at) {\n  P p = P(at / R.y, 0.0, 0.0, 0.0, 0.0);\n"
                                             f"  {body}\n  return {wide};\n}}\n")
        text = "vec4 R;\n" + "\n".join([*head, *self.globals]) + "\n" + used(LIBRARY, own) + "\n" + own
        return Source(text, [], [], [], self.asked, kind)


def used(library: str, text: str) -> str:
    """The parts of a library a text calls on, and those they call on."""
    import re

    parts, held, depth = [], [], 0
    for line in library.strip().splitlines():
        held.append(line)
        depth += line.count("{") - line.count("}")
        if not depth and line.strip():
            parts.append("\n".join(held).strip())
            held = []
    names = [set(re.findall(r"^(?:struct|\w+)\s+(\w+)", part)) for part in parts]
    wanted = [index for index, part in enumerate(parts) if part.startswith(("struct", "float ROOM"))]
    asked = text + "".join(parts[index] for index in wanted)
    grown = True
    while grown:
        grown = False
        for index, part in enumerate(parts):
            if index not in wanted and names[index] & set(re.findall(r"\w+", asked)):
                wanted.append(index)
                asked += part
                grown = True
    return "\n".join(parts[index] for index in sorted(wanted))


def written_out(field: Field, drawer) -> str:
    """A field as one shader that needs nothing handed to it, as ``Program._alone`` describes.

    Raises:
        NoShader: Part of it needs a picture or a pass of its own.
    """
    program = Program(field, lambda question: question(drawer.run), alone=drawer)
    scope = Scope(program, "p", Mode(own=True))
    answer = scope.get(field)
    return program.finished(scope.lines, answer, field.kind).text


def source_of(field: Field, ask) -> Source:
    """A field as one pass over the canvas.

    Args:
        field: The field.
        ask: Answers a question about the frame being drawn.

    Raises:
        NoShader: Part of it has no shader.
    """
    program = Program(field, ask)
    scope = Scope(program, "p", Mode(own=True))
    answer = scope.get(field)
    return program.finished(scope.lines, answer, field.kind)


def mark_source(inner: Field, ask) -> Source:
    """A field drawn inside marks, as the function ``vec4 look(P p)``."""
    program = Program(inner, ask, whole=True)
    name = program.function(inner, Mode(given=True, marked=True))
    made = program.finished([], "vec4(0.0)", COLOR)
    text = converted(f"{name}(p)", inner.kind, COLOR)
    made.text = made.text[:made.text.index("void main()")] + f"vec4 look(P p) {{ return {text}; }}\n"
    return made


_WRITERS: dict = {}


def _writes(name: str):
    def keep(function):
        _WRITERS[name] = function
        return function

    return keep


def _write(scope: Scope, field: Field) -> str:
    """The text answering a field in a function."""
    if field.op is None or field.slots:
        raise NoShader(field.kind)
    writer = _WRITERS.get(field.op[0])
    if writer is None:
        raise NoShader(field.op[0])
    return writer(scope, field, **field.op[1])


@_writes("read")
def _read(s, made, field):
    return s.get(field, made.kind)


@_writes("written")
def _expression(s, made, parts, kind, text):
    return text.format(*(s.get(part, kind) for part in parts))


@_writes("length")
def _length(s, made, field):
    return f"length({s.get(field, VECTOR)})"


@_writes("scaled")
def _scaled(s, made, parts):
    reading, amount, rest = (s.get(part, VALUE) for part in parts)
    return f"{rest} + {reading} * {amount}"


_MATHS = {
    "add": "({0} + {1})", "subtract": "({0} - {1})", "multiply": "({0} * {1})", "divide": "({0} / nonzero({1}))",
    "power": "power({0}, {1})", "minimum": "min({0}, {1})", "maximum": "max({0}, {1})", "difference": "abs({0} - {1})",
    "greater than": "above({0}, {1})", "remainder": "wrapped({0}, nonzero({1}))",
    "sine wave": "sin({0} * {1} * 6.283185307179586)", "round to steps": "(roundEven({0} * nonzero({1})) / nonzero({1}))",
}


@_writes("math")
def _math(s, made, operation, a, b):
    if operation == "turn":
        return f"turned({s.get(a, VECTOR)}, {s.get(b, VALUE)})"
    if operation == "dot":
        return f"dot({s.get(a, VECTOR)}, {s.get(b, VECTOR)})"
    if operation == "round to steps" and a.kind == COLOR and b.kind == VALUE:
        return f"stepped({s.get(a)}, nonzero({s.get(b)}))"
    kind = made.kind

    def read(field):
        if field.kind == VALUE and kind != VALUE:
            return f"{TYPES[kind]}({s.get(field)})"
        return s.get(field, kind)

    answer = _MATHS[operation].format(read(a), read(b))
    return f"covered({answer})" if kind == COLOR else answer


@_writes("lighter")
def _lighter(s, made, color, light):
    held, more = s.let("vec4", s.get(color)), s.let("float", s.get(light))
    low = s.let("float", f"clamp({held}.a, 0.0, 1.0)")
    return f"vec4(decode(encode({held}.rgb) + {more}), {low} + (1.0 - {low}) * clamp({more}, 0.0, 1.0))"


@_writes("join")
def _join(s, made, parts):
    return "vec3({}, {}, {})".format(*(s.get(part, VALUE) for part in parts))


@_writes("join_color")
def _join_color(s, made, parts):
    red, green, blue, alpha = (s.get(part, VALUE) for part in parts)
    cover = s.let("float", f"clamp({alpha}, 0.0, 1.0)")
    return f"vec4(decode(max(vec3({red}, {green}, {blue}), vec3(0.0))) * {cover}, {cover})"


@_writes("split")
def _split(s, made, field, index):
    held = s.get(field)
    if field.kind == COLOR:
        return f"{held}.a" if index == 3 else f"encode({held}.rgb / max({held}.a, 1e-6)).{'xyz'[index]}"
    if index < CHANNELS[field.kind]:
        return held if field.kind == VALUE else f"{held}.{'xyz'[index]}"
    return "1.0" if index == 3 else "0.0"


@_writes("turns")
def _turns(s, made, field):
    held = s.get(field)
    return f"atan2({held}.y, {held}.x) / 6.283185307179586"


@_writes("remap")
def _remap(s, made, parts, path, hold):
    field, low, high, out_low, out_high = (s.get(part, VALUE) for part in parts)
    t = f"({field} - {low}) / nonzero({high} - {low})"
    if hold or path != "straight":
        t = f"clamp({t}, 0.0, 1.0)"
    t = s.let("float", t)
    shaped = {"smooth": f"({t} * {t} * (3.0 - 2.0 * {t}))", "ease in": f"({t} * {t} * {t})",
              "ease out": f"(1.0 - (1.0 - {t}) * (1.0 - {t}) * (1.0 - {t}))", "step": f"step(0.5, {t})"}.get(path, t)
    return f"{out_low} + ({out_high} - {out_low}) * {shaped}"


@_writes("attribute")
def _attribute(s, made, name, default):
    if s.mode.given and name in ("random", "id"):
        return converted(f"{s.place}.{name}", VALUE, made.kind)
    if s.mode.marked:
        raise NoShader(name)
    return f"{TYPES[made.kind]}({_number(default)})"


@_writes("position")
def _position(s, made, given, which):
    def local():
        across, down, angle, ahead = (s.get(each, VALUE) for each in given)
        p = s.place
        spot = s.let("vec2", f"{p}.xy - vec2({across} * R.z, {down})")
        turn = s.let("float", f"{angle} * 0.017453292519943295")
        return s.let("vec3", f"vec3({spot}.x * cos({turn}) + {spot}.y * sin({turn}), "
                             f"{spot}.y * cos({turn}) - {spot}.x * sin({turn}), {p}.z - {ahead})")

    spot = s.shared(("position", tuple(id(each) for each in given)), local)
    return {"x": f"{spot}.x", "y": f"{spot}.y", "z": f"{spot}.z", "position": spot,
            "distance": f"length({spot}.xy)", "reach": f"length({spot})",
            "angle": f"fract(atan2({spot}.y, {spot}.x) / 6.283185307179586)"}[which]


@_writes("ramp")
def _ramp(s, made, field, placed, steps):
    t = s.let("float", f"clamp({s.get(field, VALUE)}, 0.0, 1.0)")
    if steps > 1:
        t = s.let("float", f"min(floor({t} * {_number(steps)}), {_number(steps - 1)}) / {_number(steps - 1)}")
    first = None
    for spot, code in placed:
        soft = s.program.numbers(*(channel * code[3] for channel in code[:3]), code[3])
        s.program.numbers(spot)
        first = first or soft
    start = int(first[2:-1])
    blend = s.let("vec4", first) if len(placed) == 1 else s.let("vec4", "vec4(0.0)")
    if len(placed) > 1:
        name = s.program.helper(("ramp", start, len(placed), id(field)), lambda name: f"""vec4 {name}(float t) {{
  int right = {len(placed) - 1};
  for (int i = 1; i < {len(placed) - 1}; i++) {{ if (U[{start} + 2 * i + 1].x >= t) {{ right = i; break; }} }}
  float low = U[{start} + 2 * right - 1].x;
  float share = clamp((t - low) / max(U[{start} + 2 * right + 1].x - low, 1e-6), 0.0, 1.0);
  return mix(U[{start} + 2 * right - 2], U[{start} + 2 * right], share);
}}""")
        blend = s.let("vec4", f"{name}({t})")
    return f"vec4(decode({blend}.rgb / max({blend}.a, 1e-6)) * {blend}.a, {blend}.a)"


@_writes("mix")
def _mix(s, made, under, over, amount, blend):
    kind = made.kind
    if kind != COLOR:
        low, high = s.get(under, kind), s.get(over, kind)
        return f"{low} + ({high} - {low}) * {s.get(amount, VALUE)}"
    # A layer that shows nowhere, or hides all beneath it, is written as if it stood alone.
    level = amount.op[1]["level"] if amount.op and amount.op[0] == "wiped" else amount
    if level.even and s.program.truth(lambda run, field=level: run.number(field) <= 0, level):
        return s.get(under, COLOR)
    share = s.let("float", f"clamp({s.get(amount, VALUE)}, 0.0, 1.0)")
    above = s.let("vec4", f"{s.get(over, COLOR)} * {share}")
    below = s.get(under, COLOR)
    return f"{'blend_' + blend}({below}, {above})"


@_writes("finished")
def _finished(s, made, field, background):
    drawn = s.get(field, COLOR)
    alpha = s.let("float", f"clamp({drawn}.a, 0.0, 1.0)")
    if background is None:
        return f"vec4(clamp(encode({drawn}.rgb / max({alpha}, 1e-4)), 0.0, 1.0), {alpha})"
    return f"vec4(clamp(encode({drawn}.rgb + {s.get(background, COLOR)}.rgb * (1.0 - {alpha})), 0.0, 1.0), {alpha})"


@_writes("crossed")
def _crossed(s, made, a, b, share, level, mask):
    kind = made.kind
    # The side that shows nowhere is left out.
    if level.even and s.program.truth(lambda run, field=level: run.number(field) <= 0, level):
        return s.get(a, kind)
    if level.even and mask is None and s.program.truth(lambda run, field=level: run.number(field) >= 1, level):
        return s.get(b, kind)
    part = s.let("float", f"clamp({s.get(share, VALUE)}, 0.0, 1.0)" + ("" if mask is None else f" * clamp({s.get(mask, VALUE)}, 0.0, 1.0)"))
    first = s.get(a, kind)
    return f"{first} + ({s.get(b, kind)} - {first}) * {part}"


@_writes("wiped")
def _wiped(s, made, level, wipe, soft):
    share, width = s.get(level, VALUE), s.program.numbers(max(1e-3, float(soft))) + ".x"
    edge = s.let("float", f"clamp((clamp({s.get(wipe, VALUE)}, 0.0, 1.0) - 1.0 + {share} * (1.0 + {width})) / {width}, 0.0, 1.0)")
    return f"{edge} * {edge} * (3.0 - 2.0 * {edge})"


def _moment(s, speed, hold):
    from .fields import held_seconds

    if not speed:
        return "0.0"
    return s.program.slot(_keep(s.program, _Now(("moment", hold, speed), lambda run: (held_seconds(run, hold) * speed,),
                                                   f"(floor(TIME * FPS / {_number(hold)} + 1e-3) * {_number(hold)} / FPS * "
                                                   f"{_number(speed)})")), 1)


class _Now:
    """Numbers worked out from a run at each frame.

    ``text`` writes them out instead, for a shader that runs elsewhere, where they change with time.
    """

    def __init__(self, key, read, text: str | None = None):
        self.key, self.read, self.text = key, read, text

    def __call__(self, drawer):
        return self.read(drawer.run)


@_writes("noise")
def _noise(s, made, pattern, size, rough, detail, speed, seed, where, hold, evolve, lively, tile, turns, stretch, flow):
    p = s.place
    big = s.let("float", f"max({s.get(size, VALUE)}, 1e-3)")
    if where is None:
        spot, deep = f"vec3({p}.xy, {p}.z)", s.mode.deep
    else:
        spot, deep = s.get(where, VECTOR), not _flat(where, s.mode.deep)
    moment = _moment(s, speed, hold)
    if evolve is not None:
        moment = s.let("float", f"{moment} + {s.get(evolve, VALUE)}")
    piece = {"plates": 0, "crystals": 1, "spots": 2}.get(pattern)
    sort = {"random": 3, "cells": 5, "cell edges": 5, "plates": 7, "crystals": 7, "spots": 7}.get(pattern, 0) + (
        (2 if lively and sort_smooth(pattern) else 1) if deep else 0)
    layers = 1 if pattern == "random" else detail
    if layers > 2 and s.program.truth(_quick):
        layers = -(-layers * 3 // 5)
    average = {"smooth": 0.5, "ridged": 0.7, "cells": 0.45, "cell edges": 0.2, "random": 0.5, "billow": 0.3,
               "warped": 0.5, "plates": 0.5, "crystals": 0.35, "spots": 0.25, "scratches": 0.1}[pattern]
    one = {0: "gradient(vec3(q.xy * fine, moment * fine), own, vec3(ends.xy, ends.w) * fine)",
           1: "gradient(q * fine, own, ends.xyz * fine)", 2: "gradient4(vec4(q, moment) * fine, own, ends * fine)",
           3: "hash3(held_in(ivec3(floor(vec3(q.xy, moment))), vec3(ends.xy, ends.w)), own)",
           4: "hash4(held_in(ivec4(floor(vec4(q.xy, moment, q.z))), ends.xywz), own)",
           5: "cells2(q.xy * fine, moment * fine, own, ends.xy * fine)",
           6: "cells3(q * fine, moment * fine, own, ends.xyz * fine)",
           7: f"pieces({piece}, vec3(q.xy, 0.0) * fine, moment * fine, own, vec3(ends.xy, 0.0) * fine, false)",
           8: f"pieces({piece}, q * fine, moment * fine, own, ends.xyz * fine, true)"}[sort]
    if pattern == "scratches":
        one = "scratches(q.xy * fine, moment * fine, own, ends.xy * fine)"
    elif pattern == "warped":
        one = "pushed(q * fine, own, ends.xyz * fine)" if deep else \
            "pushed(vec3(q.xy, moment) * fine, own, vec3(ends.xy, ends.w) * fine)"
    shaped = {"smooth": f"{one} * 0.9 + 0.5", "ridged": f"1.0 - abs({one} * 2.0)", "billow": f"abs({one} * 2.0)",
              "warped": f"{one} * 0.9 + 0.5", "cells": f"{one}.x", "cell edges": f"edged({one})"}.get(pattern, one)
    name = s.program.helper(("noise", pattern, sort), lambda name: f"""float {name}(vec3 q, float moment, float rough, int layers, uint seed, float spread, vec4 ends) {{
  float total = 0.0, weight = 0.0, strength = 1.0;
  for (int layer = 0; layer < layers * ONE; layer++) {{
    float fine = exp2(float(layer)), value = {_number(average)};
    float sharp = clamp(2.0 - spread * fine * 3.0, 0.0, 1.0);
    uint own = seed + uint(layer) * 1013u;
    if (sharp > 0.0) value += ({shaped} - {_number(average)}) * sharp;
    total += value * strength;
    weight += strength;
    strength *= rough;
  }}
  return clamp(total{"" if pattern == "scratches" else " / weight"}, 0.0, 1.0);
}}""")
    soft = s.get(rough, VALUE)

    thin = f"vec3({_number(1 / stretch)}, 1.0, 1.0)"
    if tile > 0:
        # Whole cells fit each repeat, the grain stretched by a hair where they would not.
        wide = f"vec3(R.z * {_number(tile)}, {_number(tile)}, {_number(tile)})"
        ends = s.let("vec4", f"vec4(max(roundEven({big} * {wide} * {thin}), vec3(1.0)), {_number(turns)})")
        grown = f"{spot} * {ends}.xyz / {wide}"
    else:
        ends, grown = f"vec4(0.0, 0.0, 0.0, {_number(turns)})", f"{spot} * {thin} * {big}"

    def read(q, offset):
        return f"{name}({q}, {moment}, {soft}, {layers}, {s.program.seed(seed + offset)}, {p}.spread * {big}, {ends})"

    if not flow:
        return read(grown, 0)
    q, step = s.let("vec3", grown), "0.08"
    if not deep:
        seeds, held = s.program.seed(seed + 77), ends
        ends = s.program.name("v")
        s.say(f"float {ends}[4]; for (int k = 0; k < 4 * ONE; k++) {ends}[k] = {name}({q} + {step} * vec3(k == 0 ? 1.0 : "
              f"k == 1 ? -1.0 : 0.0, k == 2 ? 1.0 : k == 3 ? -1.0 : 0.0, 0.0), {moment}, {soft}, {layers}, {seeds}, "
              f"{p}.spread * {big}, {held});")
        return f"vec3({ends}[2] - {ends}[3], {ends}[1] - {ends}[0], 0.0) / (2.0 * {step})"
    seeds = [s.program.seed(seed + offset) for offset in (77, 177, 277)]
    held, ends = ends, s.program.name("v")
    # Six slopes, each of two ends: down and ahead of the first, ahead and across of the second, and so on.
    s.say(f"float {ends}[12]; for (int k = 0; k < 12 * ONE; k++) {{ int pair = k / 2; int axis = pair == 0 || pair == 5 ? 1 : "
          f"pair == 1 || pair == 2 ? 2 : 0; uint own = pair == 0 || pair == 3 ? {seeds[0]} : pair == 2 || pair == 5 ? {seeds[1]} : "
          f"{seeds[2]}; vec3 by = vec3(0.0); by[axis] = (k % 2 == 0) ? {step} : -{step}; "
          f"{ends}[k] = {name}({q} + by, {moment}, {soft}, {layers}, own, {p}.spread * {big}, {held}); }}")
    c = [f"({ends}[{2 * k}] - {ends}[{2 * k + 1}])" for k in range(6)]
    return f"vec3({c[0]} - {c[1]}, {c[2]} - {c[3]}, {c[4]} - {c[5]}) / (2.0 * {step})"


def sort_smooth(pattern: str) -> bool:
    """Whether a noise is made of slopes, and so moves through a fourth axis."""
    return pattern in ("smooth", "ridged", "billow")


@_writes("pattern")
def _pattern(s, made, name, size, wide, soft, where, tile, which):
    def found():
        big = s.let("float", f"max({s.get(size, VALUE)}, 1e-3)")
        spot = f"vec3({s.place}.xy - vec2(R.z * 0.5, 0.5), {s.place}.z)" if where is None else s.get(where, VECTOR)
        cells, inside = s.program.name("v"), s.program.name("v")
        s.say(f"vec3 {cells}, {inside};")
        if tile <= 0:
            away = s.let("float", f"pattern_{name}({spot} * {big}, {cells}, {inside})")
            return big, cells, inside, away
        unit = {"bricks": "vec3(0.5, 1.0, 1.0)", "hexagons": "vec3(1.0, 0.5773502691896258, 1.0)",
                "triangles": "vec3(1.0, 1.1547005383792515, 1.0)"}.get(name, "vec3(1.0)")
        step = {"bricks": "vec3(1.0, 2.0, 1.0)", "checker": "vec3(2.0)", "herringbone": "vec3(4.0, 4.0, 1.0)",
                "weave": "vec3(2.0, 2.0, 1.0)", "triangles": "vec3(1.0, 2.0, 1.0)"}.get(name, "vec3(1.0)")
        across = s.let("vec3", f"vec3(R.z, 1.0, 1.0) * {_number(tile)} * {unit}")
        count = s.let("vec3", f"max(roundEven({big} * {across} / {step}), vec3(1.0)) * {step}")
        away = s.let("float", f"pattern_{name}({spot} * {count} / {across}, {cells}, {inside})")
        more = {"hexagons": " * vec3(2.0, 2.0, 1.0)", "scales": " * vec3(1.0, 2.0, 1.0)"}.get(name, "")
        s.say(f"{cells} = held_cells({cells}, {count}{more});")
        return big, cells, inside, away

    big, cells, inside, away = s.shared(("pattern", name, id(size), id(where), tile), found)
    if which == "inside":
        return inside
    if which == "edge":
        return f"clamp(1.0 - 2.0 * {away}, 0.0, 1.0)"
    if which == "random":
        return f"hash3(ivec3({cells}), 17u)"
    fine = s.let("float", f"{s.pixel()} * {big}")
    if name == "checker":
        return (f"0.5 + (mod({cells}.x + {cells}.y + {cells}.z, 2.0) - 0.5) * "
                f"(2.0 * (clamp((0.5 - {away}) / max({fine}, 1e-6), 0.0, 0.5) + 0.5) - 1.0)")
    if name == "waves":
        return f"0.5 + 0.5 * cos({away} * 6.283185307179586)"
    if name == "weave":
        thread = s.let("float", f"clamp({away} * 2.0 / max({s.get(wide, VALUE)}, 0.05), 0.0, 1.0)")
        return f"sqrt(1.0 - {thread} * {thread}) * (0.62 + 0.38 * cos({inside}.x * 6.283185307179586))"
    reach = s.let("float", f"{s.get(wide, VALUE)} * 0.5")
    blend = s.let("float", f"max(max({s.get(soft, VALUE)} * 0.5, {fine} * 0.5), 1e-6)")
    edge = f"{away} - 0.5 + {reach}" if name == "grid" else f"{reach} - {away}"
    inner = s.let("float", f"clamp(({edge}) / {blend} * 0.5 + 0.5, 0.0, 1.0)")
    return f"{inner} * {inner} * (3.0 - 2.0 * {inner})"


@_writes("warp")
def _warp(s, made, field, by, amount):
    way = s.let("vec3", f"{s.get(by, VECTOR)} * {s.get(amount, VALUE)}")
    deep = s.mode.deep or not _flat(by, s.mode.deep)
    place = s.let("P", s.place)
    s.say(f"{place}.xy += {way}.xy;" + (f" {place}.z += {way}.z;" if deep else ""))
    return s.call(field, place, s.loose(deep=deep))


@_writes("transform")
def _transform(s, made, field, move, parts):
    turn, tilt, pan, scale, center_x, center_y = (s.get(part, VALUE) for part in parts)
    lifted = move.op and move.op[0] == "join" and _is_zero(move.op[1]["parts"][2])
    deep = s.mode.deep or not (lifted and _is_zero(parts[1]) and _is_zero(parts[2]))
    middle = s.let("vec2", f"vec2({center_x} * R.z, {center_y})")
    size = s.let("float", f"abs({scale}) < 1e-4 ? 1e-4 : {scale}")
    q = s.let("vec3", f"vec3({s.place}.xy - {middle}, {s.place}.z) - {s.get(move, VECTOR)}")
    q = s.let("vec3", f"unturned({q}, vec3({turn}, {tilt}, {pan}) * 0.017453292519943295) / {size}")
    place = s.let("P", s.place)
    s.say(f"{place}.xy = {q}.xy + {middle};" + (f" {place}.z = {q}.z;" if deep else "")
          + f" {place}.spread = {s.place}.spread / abs({size});")
    return s.call(field, place, s.loose(deep=deep))


@_writes("repeat")
def _repeat(s, made, field, gaps, mirror, copies, which):
    def cells():
        spot = s.let("vec3", f"vec3({s.place}.xy - vec2(R.z * 0.5, 0.5), {s.place}.z)")
        apart = s.let("vec3", "vec3({}, {}, {})".format(*(s.get(gap, VALUE) for gap in gaps)))
        apart = s.let("vec3", f"{apart} * vec3(greaterThan({apart}, vec3(1e-4)))")
        most = _number(copies) if copies > 0 else "1e9"
        number = s.let("vec3", f"clamp(roundEven({spot} / max({apart}, vec3(1e-4))) * vec3(greaterThan({apart}, vec3(0.0))), "
                               f"-{most}, {most})")
        return spot, apart, number, most

    spot, apart, number, most = s.shared(("repeat", tuple(id(gap) for gap in gaps), copies), cells)
    if which == "random":
        return f"hash3(ivec3({number}), 29u)"
    deep = s.mode.deep
    child = s.loose(given=True)

    def one(number):
        """Lines standing a copy's position in ``q``."""
        turn = f" at *= 1.0 - 2.0 * mod({number}, 2.0);" if mirror else ""
        return (f"P q = {s.place}; vec3 at = {spot} - {number} * {apart};{turn} q.xy = at.xy + vec2(R.z * 0.5, 0.5); "
                + ("q.z = at.z; " if deep else "")
                + f"q.random = hash3(ivec3({number}), 29u); q.id = dot({number}, vec3(1.0, 101.0, 10007.0));")

    answer = s.program.name("v")
    if not s.mode.rooms or field.kind != VALUE:
        s.say(f"{TYPES[field.kind]} {answer}; {{ {one(number)} {answer} = {s.call(field, 'q', child)}; }}")
        return answer
    # The distance to a solid is the distance to the nearest copy, which may stand in the next cell.
    s.say(f"float {answer} = 1e6; {{ vec3 here = {spot} - {number} * {apart}; vec3 side = vec3(here.x >= 0.0 ? 1.0 : -1.0, "
          f"here.y >= 0.0 ? 1.0 : -1.0, here.z >= 0.0 ? 1.0 : -1.0); vec3 left = mix(vec3(1e6), {apart} * 0.5 - abs(here), "
          f"vec3(greaterThan({apart}, vec3(0.0)))); for (int k = 0; k < 8 * ONE; k++) {{ vec3 bits = vec3(k & 1, (k >> 1) & 1, "
          f"(k >> 2) & 1); if (length(max(left, 0.0) * bits) >= {answer}) continue; vec3 next = clamp({number} + side * bits, "
          f"-{most}, {most}); {one('next')} {answer} = min({answer}, {s.call(field, 'q', child)}); }} "
          f"vec3 far = mix(vec3(1e6), {apart}, vec3(greaterThan({apart}, vec3(0.0)))); ROOM = min(ROOM, min(far.x, min(far.y, far.z)) * 0.5); }}")
    return answer


@_writes("slope")
def _slope(s, made, field, reach, which):
    def climb():
        ends, axes, deep = s.program.name("v"), 3 if s.mode.deep else 2, s.mode.deep
        step = s.program.numbers(reach) + ".x"
        s.say(f"float {ends}[6]; for (int k = 0; k < {2 * axes} * ONE; k++) {{ P q = {s.place}; float by = k % 2 == 0 ? {step} : "
              f"-{step}; if (k < 2) q.xy.x += by; else if (k < 4) q.xy.y += by;{' else q.z += by;' if deep else ''} "
              f"{ends}[k] = {s.call(field, 'q', s.loose(), VALUE)}; }}")
        ahead = f"{ends}[4] - {ends}[5]" if deep else "0.0"
        return s.let("vec3", f"vec3({ends}[0] - {ends}[1], {ends}[2] - {ends}[3], {ahead}) / (2.0 * {step})")

    found = s.shared(("slope", id(field), reach), climb)
    if which == "whole":
        return found
    if which == "steepness":
        return f"length({found})"
    return f"(length({found}) > 1e-5 ? normalize({found}) : vec3(0.0))"


def _sampled(s, unit, kind, x, y, edge):
    part = {VALUE: ".r", VECTOR: ".rgb", COLOR: ""}[kind]
    uv = s.let("vec2", f"vec2({x} / R.z, {y})")
    read = f"texture({unit}, {uv}){part}"
    return f"{read} * inside({uv}, vec2(textureSize({unit}, 0)))" if edge == "empty" else read


@_writes("raster")
def _raster(s, made, draw, edge, page=None):
    unit = s.program.texture(Texture("raster", made, (draw,)))
    if page is not None:
        held = s.let("vec4", s.program.slot(_keep(s.program, _Now(("page", id(made)), page)), 4))
        uv = s.let("vec2", f"({s.place}.xy.xy - {held}.xy) / {held}.zw")
        return f"texture({unit}, {uv}).r * inside({uv}, vec2(textureSize({unit}, 0)))"
    return _sampled(s, unit, made.kind, f"{s.place}.xy.x", f"{s.place}.xy.y", edge)


@_writes("marks")
def _marks(s, made, draw, **parts):
    unit = s.program.texture(Texture("marks", made, (draw,)))
    return _sampled(s, unit, COLOR, f"{s.place}.xy.x", f"{s.place}.xy.y", "empty")


@_writes("foreign")
def _foreign(s, made, edge, **parts):
    repeat = {"repeat": "repeat", "mirror": "mirror"}.get(edge, "clamp")
    unit = s.program.texture(Texture("foreign", made, repeat=repeat))
    return _sampled(s, unit, COLOR, f"{s.place}.xy.x", f"{s.place}.xy.y", edge)


@_writes("strokes")
def _strokes(s, made, shapes, width, color, fill):
    if shapes.slots:
        raise NoShader("strokes")
    unit = s.program.texture(Texture("strokes", made))
    lines = s.let("vec4", _sampled(s, unit, COLOR, f"{s.place}.xy.x", f"{s.place}.xy.y", "empty"))
    held = getattr(shapes, "inside", None)
    if fill is None:
        return lines
    if held is None:
        raise NoShader("strokes")
    return f"{lines} + {s.get(fill, COLOR)} * {s.get(held, VALUE)} * (1.0 - {lines}.a)"


@_writes("away")
def _away(s, made, draw):
    unit = s.program.texture(Texture("raster", made, (draw,)))
    p = s.place
    near = _sampled(s, unit, VALUE, f"{p}.xy.x", f"{p}.xy.y", "clamp")
    return f"{near} + length({p}.xy - clamp({p}.xy, vec2(0.0), vec2(R.z, 1.0)))"


@_writes("blur")
def _blur(s, made, field, radius, draw):
    sort = Texture("blur", made, (field, radius)) if radius.even else Texture("raster", made, (draw,))
    return _sampled(s, s.program.texture(sort), made.kind, f"{s.place}.xy.x", f"{s.place}.xy.y", "clamp")


@_writes("streak")
def _streak(s, made, field, how, amount, centre, fade, looks):
    unit = s.program.texture(Texture("pass", field))
    part, sort = {VALUE: ".r", VECTOR: ".rgb", COLOR: ""}[made.kind], TYPES[made.kind]
    middle = s.let("vec2", f"vec2({s.get(centre[0], VALUE)} * R.z, {s.get(centre[1], VALUE)})")
    by = s.let("vec3" if how == "along" else "float", s.get(amount, VECTOR if how == "along" else VALUE))
    p, total = s.place, s.program.name("v")
    move = {"along": f"{p}.xy + {by}.xy * at", "zoom": f"{p}.xy - ({p}.xy - {middle}) * {by} * at",
            "spin": f"{middle} + turned(vec3({p}.xy - {middle}, 0.0), {by} * at / 360.0).xy"}[how]
    share = "1.0" if fade <= 0 else f"pow(1.0 - along, {_number(2 * fade)})"
    s.say(f"{sort} {total} = {sort}(0.0); {{ float weight = 0.0; for (int k = 0; k < {looks} * ONE; k++) {{ "
          f"float along = (float(k) + 0.5) / {_number(looks)}, at = along{'' if fade > 0 else ' - 0.5'}, share_ = {share}; "
          f"vec2 spot = {move}; {total} += textureLod({unit}, vec2(spot.x / R.z, spot.y), 0.0){part} * share_; "
          f"weight += share_; }} {total} /= weight; }}")
    return total


@_writes("relief")
def _relief(s, made, height, depth, reach, which):
    up, found = s.get(depth, VALUE), s.program.name("v")
    call = s.call(height, "q", s.loose(), VALUE)
    if which == "normal":
        s.say(f"float {found}[4]; for (int k = 0; k < 4 * ONE; k++) {{ P q = {s.place}; float by = k % 2 == 0 ? 0.0012 : "
              f"-0.0012; if (k < 2) q.xy.x += by; else q.xy.y += by; {found}[k] = {call}; }}")
        return f"normalize(vec3(vec2({found}[1] - {found}[0], {found}[3] - {found}[2]) * {up} / 0.0024, 1.0))"

    def around():
        s.say(f"vec2 {found} = vec2(0.0); {{ float here = 0.0; for (int k = 0; k < 31 * ONE; k++) {{ P q = {s.place}; "
              f"int ring = k == 0 ? 0 : (k - 1) / 10; float far = {_number(reach)} * float(ring + 1) / 3.0, "
              f"turn = (float(k - 1 - ring * 10) + 0.5 * float(ring)) * 0.6283185307179586; "
              f"if (k > 0) q.xy += vec2(cos(turn), sin(turn)) * far; float high = {call}; if (k == 0) here = high; else {{ "
              f"float rise = (high - here) * {up} / far; {found} += vec2(clamp(rise / sqrt(1.0 + rise * rise), 0.0, 1.0), "
              f"rise) / 30.0; }} }} }}")
        return found

    held = s.shared(("relief", id(height), id(depth), reach), around)
    return f"(1.0 - {held}.x) * (1.0 - {held}.x)" if which == "occlusion" else f"clamp(0.5 - {held}.y * 0.8, 0.0, 1.0)"


@_writes("facing_read")
def _facing_read(s, made, field, flip):
    code = s.let("vec3", f"encode(max({s.get(field, COLOR)}.rgb, vec3(0.0))) * 2.0 - 1.0")
    return f"normalize({code} * vec3(1.0, {_number(-1.0 if flip else 1.0)}, 1.0) + vec3(0.0, 0.0, 1e-6))"


@_writes("codes")
def _codes(s, made, field, sign):
    return f"{s.get(field, VECTOR)} * vec3(0.5, {_number(0.5 * sign)}, 0.5) + 0.5"


@_writes("painted")
def _painted(s, made, field):
    return f"vec4(decode({s.get(field, VECTOR)}), 1.0)"


@_writes("relit")
def _relit(s, made, color, normal, rough, metal, free, lamp, light, power, shade, falloff, mirror):
    x, y, up = (s.get(each, VALUE) for each in lamp)
    look = s.let("vec4", s.get(color, COLOR))
    facing = s.let("vec3", "vec3(0.0, 0.0, -1.0)" if normal is None else
                   f"normalize({s.get(normal, VECTOR)} * vec3(1.0, 1.0, -1.0) + vec3(0.0, 0.0, -1e-6))")
    way = s.let("vec3", f"vec3({x} * R.z - {s.place}.xy.x, {y} - {s.place}.xy.y, -max({up}, 0.01))")
    ray = s.let("vec3", f"normalize(vec3(({s.place}.xy - vec2(R.z * 0.5, 0.5)) * 0.35, 1.0))")
    shine = s.let("vec3", f"{s.get(light, COLOR)}.rgb * {s.get(power, VALUE)} / (1.0 + {_number(8 * falloff)} * dot({way}.xy, {way}.xy))")
    open_ = "1.0" if free is None else s.get(free, VALUE)
    return (f"vec4(lit_flat({look}.rgb / max({look}.a, 1e-6), {facing}, clamp({s.get(rough, VALUE)}, 0.04, 1.0), "
            f"clamp({s.get(metal, VALUE)}, 0.0, 1.0), {open_}, {ray}, normalize({way}), {shine}, {_number(shade)}, "
            f"{_number(mirror)}) * {look}.a, {look}.a)")


@_writes("picture")
def _picture(s, made, levels, edge, fit, tall, shape, delay=None, grey=False):
    repeat = {"repeat": "repeat", "mirror": "mirror"}.get(edge, "clamp")
    if delay is not None and not delay.even:
        raise NoShader("picture")
    unit = s.program.texture(Texture("levels", made, (levels, grey), mips=True, repeat=repeat))
    size = s.program.slot(_Now(("fit", id(made)), lambda run: _fitted(run, shape, fit, tall)))
    uv = s.let("vec2", f"(({s.place}.xy / vec2(R.z, 1.0)) - 0.5) * {size}.xy + 0.5")
    lod = s.let("float", f"clamp(log2(max(1.0, {s.pixel()} * {size}.z)), 0.0, 7.0)")
    read = f"vec4(textureLod({unit}, {uv}, {lod}).rrr, 1.0)" if grey else f"textureLod({unit}, {uv}, {lod})"
    return f"{read} * inside({uv}, vec2(textureSize({unit}, 0)) / exp2({lod}))" if edge == "empty" else read


def _fitted(run, shape, fit, tall):
    wide = run.aspect * shape
    if fit == "cover":
        x, y, scale = (wide, 1.0, 1.0) if wide < 1 else (1.0, 1.0 / wide, max(1.0, wide))
    elif fit == "contain":
        x, y, scale = (1.0, 1.0 / wide, min(1.0, wide)) if wide < 1 else (wide, 1.0, min(1.0, wide))
    else:
        x, y, scale = 1.0, 1.0, 1.0
    return x, y, tall / scale


@_writes("outline")
def _outline(s, made, shape, sides, parts, edge):
    tall, wide, rounding, turn, x, y = (s.get(part, VALUE) for part in parts)
    away = (f"outline_{shape}(unspun({s.place}.xy - vec2({x} * R.z, {y}), {turn}), max({tall} * 0.5, 1e-4), "
            f"max({wide}, 1e-4), {rounding}, {_number(sides)})")
    return away if edge else f"clamp(0.5 - {away} / {s.pixel()}, 0.0, 1.0)"


@_writes("beat")
def _beat(s, made, times, strengths, fall, delay, start, tables, which):
    def found():
        unit = s.program.texture(Texture("table", tables, (tuple(times), tuple(strengths)), linear=False))
        now = s.program.slot(_keep(s.program, _Now(("now", start), lambda run: (run.seconds + float(start),))), 1)
        now = s.let("float", f"{now} - {s.get(delay, VALUE)}")
        return unit, now, s.let("int", f"last_before({unit}, {now})")

    unit, now, index = s.shared(("beat", id(tables), id(delay)), found)
    at = f"texelFetch({unit}, ivec2({index}, 0), 0).r"
    if which == "count":
        return f"float({index})"
    if which == "strength":
        return f"texelFetch({unit}, ivec2({index}, 0), 0).g"
    if which == "phase":
        return (f"({index} > 0 && {index} < textureSize({unit}, 0).x - 2 ? clamp(({now} - {at}) / "
                f"max(texelFetch({unit}, ivec2({index} + 1, 0), 0).r - {at}, 1e-4), 0.0, 1.0) : 0.0)")
    since = f"clamp({now} - {at}, 0.0, 1000.0)"
    if which == "since":
        return since
    return f"texelFetch({unit}, ivec2({index}, 0), 0).g * exp(-3.0 * {since} / {_number(max(1e-3, float(fall)))})"


@_writes("track")
def _track(s, made, table, delay, start, count, rate):
    unit = s.program.texture(Texture("raster", made, (table,)))
    now = s.program.slot(_keep(s.program, _Now(("now", start), lambda run: (run.seconds + float(start),))), 1)
    now = s.let("float", f"{now} - {s.get(delay, VALUE)}")
    spot = s.let("float", f"clamp({now} * {_number(rate)}, 0.0, {_number(count - 1)})")
    low = s.let("int", f"int(floor({spot}))")
    high = s.let("int", f"min({low} + 1, {count - 1})")
    wide = f"textureSize({unit}, 0).x"
    ends = [f"texelFetch({unit}, ivec2({at} % {wide}, {at} / {wide}), 0).r" for at in (low, high)]
    return f"mix({ends[0]}, {ends[1]}, {spot} - float({low})) * step(0.0, {now})"


@_writes("spectrum")
def _spectrum(s, made, table, across, delay, start, count, rate):
    unit = s.program.texture(Texture("raster", made, (table,)))
    now = s.program.slot(_keep(s.program, _Now(("now", start), lambda run: (run.seconds + float(start),))), 1)
    now = s.let("float", f"{now} - {s.get(delay, VALUE)}")
    column = f"({now} * {_number(rate)} + 0.5) / float(textureSize({unit}, 0).x)"
    row = f"(clamp({s.get(across, VALUE)}, 0.0, 1.0) * {_number(count - 1)} + 0.5) / {_number(count)}"
    return f"texture({unit}, vec2({column}, {row})).r * step(0.0, {now})"


@_writes("solid")
def _solid(s, made, shape, parts, hollow):
    tall, wide, thick, rounding, x, y, z = (s.get(part, VALUE) for part in parts)
    q = s.let("vec3", f"vec3({s.place}.xy - vec2(R.z * 0.5, 0.5), {s.place}.z) - vec3({x}, {y}, {z})")
    away = {
        "ball": f"length({q}) - {tall} * 0.5",
        "box": f"box3(abs({q}) - vec3({tall} * {wide}, {tall}, {thick}) * 0.5, {rounding})",
        "tube": f"length({q}.xy) - {tall} * 0.5",
        "square tube": f"box2(abs({q}.xy) - vec2({tall} * {wide}, {tall}) * 0.5, {rounding})",
        "pillar": f"length({q}.xz) - {tall} * 0.5",
        "ring": f"length(vec2(length({q}.xy) - {tall} * 0.5, {q}.z)) - {thick} * 0.5",
        "ground": f"-{q}.y",
        "slab": f"abs({q}.z) - {thick} * 0.5",
    }[shape]
    return f"-({away})" if hollow else away


@_writes("joined")
def _joined(s, made, a, b, how, softness, which):
    def both():
        first, second = s.get(a, VALUE), s.get(b, VALUE)
        soft = s.let("float", f"max({s.get(softness, VALUE)}, 1e-6)")
        one = s.let("float", first if how == "join" else f"-{first}")
        two = s.let("float", second if how != "overlap" else f"-{second}")
        share = s.let("float", f"clamp(0.5 + 0.5 * ({one} - {two}) / {soft}, 0.0, 1.0)")
        melted = f"{one} + ({two} - {one}) * {share} - {soft} * {share} * (1.0 - {share})"
        return s.let("float", melted if how == "join" else f"-({melted})"), share

    return s.shared(("joined", id(a), id(b), how, id(softness)), both)[which]


@_writes("wrap")
def _wrap(s, made, field, onto, tile, around, length, where):
    q = s.let("vec3", f"vec3({s.place}.xy - vec2(R.z * 0.5, 0.5), {s.place}.z)" if where is None else s.get(where, VECTOR))
    long = s.let("float", f"max({s.get(length, VALUE)}, 1e-3)")
    round_ = _number(around)
    uv = {
        "tube": f"vec2((atan2({q}.y, {q}.x) / 6.283185307179586 + 0.5) * {round_}, {q}.z / {long})",
        "square tube": f"vec2(four_walls({q}.xy) * {_number(around / 4)}, {q}.z / {long})",
        "ball": f"vec2((atan2({q}.x, {q}.z) / 6.283185307179586 + 0.5) * {round_}, (asin(clamp({q}.y / max(length({q}), "
                f"1e-6), -1.0, 1.0)) / 3.141592653589793 + 0.5) * {_number(max(1, around // 2))})",
        "ground": f"{q}.xz / {long}", "position": f"{q}.xy / {long}",
    }[onto]
    uv = s.let("vec2", uv)
    if tile == "endless":
        place = s.let("P", s.place)
        s.say(f"{place}.xy = {uv}; {place}.z = 0.0; {place}.spread = {s.place}.spread / {long};")
        return s.call(field, place, Mode(given=s.mode.given, marked=s.mode.marked))
    unit = s.program.texture(Texture("pass", field, ("tiles",), mips=True))
    held = s.let("vec2", f"1.0 - abs(mod({uv}, 2.0) - 1.0)" if tile == "mirror" else f"fract({uv})")
    lod = f"clamp(log2(max({s.pixel()} / {long} * float(textureSize({unit}, 0).y), 1.0)), 0.0, 12.0)"
    part = {VALUE: ".r", VECTOR: ".rgb", COLOR: ""}[field.kind]
    return f"textureLod({unit}, {held}, {lod}){part}"


def _camera(s, held):
    """The uniforms a camera fills, and the text of its way at a distance."""
    def numbers(which):
        def read(run):
            where, forward, right, down, lens = held.now(run)
            return [*{"where": where, "forward": forward, "right": right, "down": down}[which].tolist(), lens]
        return read

    if s.program.alone is not None and any(each.timed for each in held.key.parents):
        return _written_camera(s, held)
    where, forward, right, down = (s.program.slot(s.shared(("camera", id(held), which), lambda which=which:
                                   _keep(s.program, _Now((id(held), which), numbers(which)))))
                                   for which in ("where", "forward", "right", "down"))
    way = None
    if held.path is not None:
        way = lambda z: s.call(held.path, f"P(vec2(R.z * 0.5, 0.5), {z}, 0.0, 0.0, 0.0)", Mode(deep=True), VECTOR) + ".xy"
    return where, forward, right, down, way


def _written_camera(s, held):
    """A moving camera worked out in the shader, once for each pixel."""
    program = s.program
    way = None
    if held.path is not None:
        way = lambda z: s.call(held.path, f"P(vec2(R.z * 0.5, 0.5), {z}, 0.0, 0.0, 0.0)", Mode(deep=True), VECTOR) + ".xy"
    names = [f"CAMERA_{part}_{program.keys.setdefault(('camera', id(held)), len(program.globals))}"
             for part in ("where", "forward", "right", "down")]
    if names[0] in " ".join(program.globals):
        return (*names, way)
    program.globals.append("vec4 " + ", ".join(names) + ";")

    def look(name):
        inner = Scope(program, "p", Mode())
        x, y, z, pan, tilt, roll, lens = (inner.get(each, VALUE) for each in (held.x, held.y, held.z, held.pan, held.tilt,
                                                                               held.roll, held.lens))
        here, there = (way(f"({z})"), way(f"({z} + 1.6)")) if way else ("vec2(0.0)", "vec2(0.0)")
        body = "\n  ".join(inner.lines)
        return f"""void {name}() {{
  P p = P(vec2(R.z * 0.5, 0.5), 0.0, 0.0, 0.0, 0.0);
  {body}
  vec2 at = {here}, next = {there};
  vec3 forward = normalize(vec3(next - at, 1.6)), right = normalize(cross(vec3(0.0, 1.0, 0.0), forward)), down = cross(forward, right), kept;
  vec3 turn = vec3({pan}, {tilt}, {roll}) * 0.017453292519943295, c = cos(turn), s = sin(turn);
  kept = forward; forward = forward * c.x + right * s.x; right = right * c.x - kept * s.x;
  kept = forward; forward = forward * c.y - down * s.y; down = down * c.y + kept * s.y;
  kept = right; right = right * c.z + down * s.z; down = down * c.z - kept * s.z;
  float lens = max({lens}, 0.02);
  {names[0]} = vec4(at + vec2({x}, {y}), {z}, lens);
  {names[1]} = vec4(forward, lens);
  {names[2]} = vec4(right, lens);
  {names[3]} = vec4(down, lens);
}}"""

    program.first.append(program.helper(("camera", id(held)), look) + "();")
    return (*names, way)


@_writes("clock")
def _clock(s, made, which, cycles):
    return {"seconds": "TIME", "loop": "fract(floor(TIME * FPS + 1e-3) / FRAMES)", "frame": "floor(TIME * FPS + 1e-3)", "progress": "(floor(TIME * FPS + 1e-3) / max(1.0, FRAMES - 1.0))",
            "wave": f"(0.5 - 0.5 * cos(6.283185307179586 * {_number(cycles)} * TIME * FPS / FRAMES))"}[which]


@_writes("cue")
def _cue(s, made, cues, fade, which):
    if len(cues) > 64:
        raise NoShader("cue")
    answer = "0.0"
    for index, (start, end) in reversed(list(enumerate(cues))):
        a, b, edge = _number(start), _number(end), _number(max(1e-6, float(fade)))
        value = {"level": f"min(1.0, min((TIME - {a} + 1.0 / FPS) / {edge}, ({b} - TIME) / {edge}))" if fade else "1.0",
                 "progress": f"(max(0.0, TIME - {a}) / {_number(max(1e-6, end - start))})", "since": f"max(0.0, TIME - {a})",
                 "number": _number(index + 1)}[which]
        answer = f"(TIME >= {a} - 0.5 / FPS && TIME < {b} - 0.5 / FPS ? {value} : {answer})"
    return answer


@_writes("keys")
def _keys(s, made, keys):
    if len(keys) > 64:
        raise NoShader("keys")
    if not keys:
        return "0.0"
    answer = _number(keys[-1][1])
    for (start, low, ease), (end, high, _) in reversed(list(zip(keys, keys[1:]))):
        share = f"clamp((TIME - {_number(start)}) / {_number(max(1e-9, end - start))}, 0.0, 1.0)"
        share = {"hold": "0.0", "smooth": f"smoothstep(0.0, 1.0, {share})"}.get(ease, share)
        answer = f"(TIME < {_number(end)} ? mix({_number(low)}, {_number(high)}, {share}) : {answer})"
    return answer


def _quick(run) -> bool:
    """Whether a rough look will do."""
    return run.quick


def _keep(program, item):
    """The one already held for the same numbers."""
    return program.keys.setdefault(("now", item.key), item)


def _asked(way) -> str:
    """The body of a function straightening a bent space."""
    bend = f" - {way('at.z')}" if way else ""
    return f"P(at.xy{bend} + vec2(R.z * 0.5, 0.5), at.z, spread, 0.0, 0.0)"


@_writes("looking")
def _looking(s, made, held):
    where, forward, right, down, _ = _camera(s, held)
    across = f"({s.place}.xy - vec2(R.z * 0.5, 0.5)) * {where}.w"
    return f"normalize({forward}.xyz + ({across}).x * {right}.xyz + ({across}).y * {down}.xyz)"


@_writes("seen")
def _seen(s, made, held, field, surface, fade, shade, crevices, steps, care, samples, lights, token, which):
    where, forward, right, down, way = _camera(s, held)
    program = s.program
    if program.truth(_quick):
        crevices, samples, steps = 0.0, 1, min(int(steps), 90)
    view = program.slot(_keep(program, _Now(("view", id(token)), lambda run: _viewed(run, fade, shade, crevices),
                                             _view_text(s, fade, shade, crevices))))
    steep = program.slot(_keep(program, _Steep(("steep", id(token)), held, field, fade)), 1)

    def distance(name):
        solid = s.call(field, "q", Mode(deep=True, rooms=True), VALUE)
        return f"float {name}(vec3 at, float spread) {{ ROOM = 1e6; P q = {_asked(way)}; return {solid}; }}"

    away = program.helper(("away", id(token)), distance)

    lamp = ""
    if lights.lamp is not None:
        dark = "" if lights.shadow <= 0 else f"""float clear = 1.0, far = 0.03;
    for (int i = 0; i < 40 * ONE; i++) {{
      float free = {away}(at + normal * 0.004 + lamp * far, far * 0.02) / steep;
      clear = min(clear, clamp(10.0 * free / far, 0.0, 1.0));
      far += min(clamp(free, 0.02, 0.45), ROOM);
      if (clear <= 0.01 || far >= 9.0) break;
    }}
    fall *= 1.0 - {_number(lights.shadow)} * (1.0 - clear * clear * (3.0 - 2.0 * clear));"""
        lamp = f"""{{
    float spread = t * cone;
    P q = {_asked(way)};
    lamp = normalize({s.call(lights.lamp, 'q', Mode(deep=True), VECTOR)} + 1e-9);
    fall = clamp(dot(normal, lamp), 0.0, 1.0);
    {dark}
  }}"""

    def sky(ways, spread):
        """The text of what arrives from a direction."""
        if lights.sky is None:
            return f"studio({ways})"
        place = f"P({ways}.xy + vec2(R.z * 0.5, 0.5), {ways}.z, {spread}, 0.0, 0.0)"
        return s.call(lights.sky, place, Mode(deep=True), COLOR) + ".rgb"

    def march(name):
        return f"""Hit {name}(vec2 xy) {{
  vec2 across = (xy - vec2(R.z * 0.5, 0.5)) * {where}.w;
  vec3 from = {where}.xyz, ray = normalize({forward}.xyz + across.x * {right}.xyz + across.y * {down}.xyz);
  float steep = {steep}, longer = steep < 1.1 ? 1.45 : 1.0, cone = R.w * {where}.w, reach = {view}.y;
  float t = 0.0, last_t = 0.0, last = -1.0;
  bool met = false;
  for (int i = 0; i < {int(steps)} * ONE; i++) {{
    float away = {away}(from + ray * t, t * cone) / steep, room = ROOM, before = last, gone = t - last_t;
    float slope = before > 0.0 && gone > 1e-6 ? (before - away) / gone : 1.0;
    float next = min(away * (slope > 1.02 ? {_number(care)} / clamp(slope, 1.0, 8.0) : longer), room);
    if (before > 0.0 && gone > before + max(away, 0.0)) {{ t = last_t + before * {_number(care)}; last = -1e-9; continue; }}
    if (away < 0.0 && before <= 0.0 && t > 0.02 && i < 12) {{ last_t = t; last = away; t = max(t * 0.75 - 0.01, 0.0); continue; }}
    if (away < 0.0008 + t * cone * 0.5) {{
      if (away < 0.0 && before > 0.0) t = last_t + gone * before / max(before - away, 1e-6);
      met = true;
      break;
    }}
    last_t = t;
    last = away;
    t += max(next, 1e-4);
    if (t >= reach) break;
  }}
  if (!met && t < reach && last < 4.0 * cone * t) met = true;
  Hit hit = Hit(from + ray * t, vec3(0.0), {_number(FAR_AWAY)}, 0.0, 0.0, 0.0, false, 1.0, 0.0, ray, -ray);
  if (!met) return hit;
  float held[9], size = 0.0;
  vec3 at = from + ray * t, normal = vec3(0.0);
  // Two steps settle the place, four read its slope and three the room in front of it.
  for (int k = 0; k < {9 if crevices > 0 else 6} * ONE; k++) {{
    vec3 spot = at;
    float spread = t * cone;
    if (k >= 3 && k < 6) spot[k - 3] += size;
    if (k >= 6) {{ float ahead = k == 6 ? 0.03 : k == 7 ? 0.09 : 0.2; spot += normal * ahead; spread += ahead * 0.5; }}
    held[k] = {away}(spot, spread);
    if (k < 2) {{ t = max(t + clamp(held[k] / steep, -0.05, 0.05) * 0.8, 1e-4); at = from + ray * t; size = max(t * cone * 0.75, 0.0015); }}
    if (k == 5) normal = normalize(vec3(held[3], held[4], held[5]) - held[2] + vec3(1e-12));
  }}
  float facing = clamp(-dot(normal, ray), 0.0, 1.0), open = 1.0, fall = facing;
  {"open -= " + view + ".w * (clamp(1.0 - held[6] / 0.03, 0.0, 1.0) * 0.5 + clamp(1.0 - held[7] / 0.09, 0.0, 1.0) * 0.3 + clamp(1.0 - held[8] / 0.2, 0.0, 1.0) * 0.2);" if crevices > 0 else ""}
  vec3 lamp = -ray;
  {lamp}
  float light = (1.0 - {view}.z + {view}.z * fall) * open;
  return Hit(at, normal, t, exp(-0.6931471805599453 * pow(t / {view}.x, 1.5)), light, t * cone / sqrt(max(facing, 0.12)), true, open, fall, ray, lamp);
}}"""

    hit = program.helper(("met", id(token)), march)
    if which == "color":
        def paint(name):
            look = "vec4(1.0)" if surface is None else s.call(surface, "q", Mode(deep=True), COLOR)
            lit = "look.rgb * hit.light"
            shine = ""
            if lights.shiny:
                rough = "0.55" if lights.roughness is None else f"clamp({s.call(lights.roughness, 'q', Mode(deep=True), VALUE)}, 0.04, 1.0)"
                metal = "0.0" if lights.metal is None else f"clamp({s.call(lights.metal, 'q', Mode(deep=True), VALUE)}, 0.0, 1.0)"
                shine = f"""float rough = {rough}, metal = {metal}, towards = clamp(-dot(hit.normal, hit.ray), 1e-3, 1.0);
  float fall = {'hit.fall' if lights.lamp is not None else 'towards'};
  vec3 first = mix(vec3(0.04), look.rgb, metal), mirrored = hit.ray + hit.normal * 2.0 * towards;
  vec3 rim = first + (max(vec3(1.0 - rough), first) - first) * pow(1.0 - towards, 5.0);
  vec3 shone = look.rgb * (1.0 - metal) * (1.0 - {view}.z + {view}.z * fall) * hit.open
    + clamp(spark(first, rough, towards, fall, hit.normal, hit.ray, hit.lamp) * {view}.z, 0.0, 40.0)
    + {sky('mirrored', 'rough * 0.9')} * rim * hit.open;"""
                lit = "shone"
            behind = "return paint;"
            if lights.sky is not None:
                behind = f"return vec4(paint.rgb + {sky('hit.ray', '0.0')} * (1.0 - clamp(paint.a, 0.0, 1.0)), 1.0);"
            return f"""vec4 {name}(vec2 xy) {{
  Hit hit = {hit}(xy);
  vec4 paint = vec4(0.0);
  if (hit.met) {{
    vec3 at = hit.at;
    float spread = hit.spread;
    P q = {_asked(way)};
    vec4 look = {look};
    {shine}
    paint = vec4({lit}, look.a) * hit.near;
  }}
  {behind}
}}"""

        name = program.helper(("paint", id(token)), paint)
        if samples <= 1:
            return f"{name}({s.place}.xy)"
        total = program.name("v")
        s.say(f"vec4 {total} = vec4(0.0); for (int k = 0; k < {samples * samples} * ONE; k++) {total} += {name}({s.place}.xy + "
              f"((vec2(k % {samples}, k / {samples}) + 0.5) / {_number(samples)} - 0.5) * R.w);")
        return f"{total} / {_number(samples * samples)}"
    if samples > 1 and which in ("light", "facing"):
        kind, read = ("float", "one.light * one.near") if which == "light" else ("vec3", "one.normal")
        total = program.name("v")
        s.say(f"{kind} {total} = {kind}(0.0); for (int k = 0; k < {samples * samples} * ONE; k++) {{ Hit one = {hit}({s.place}.xy + "
              f"((vec2(k % {samples}, k / {samples}) + 0.5) / {_number(samples)} - 0.5) * R.w); {total} += {read}; }}")
        return f"{total} / {_number(samples * samples)}"
    found = s.shared(("hit", id(token)), lambda: s.let("Hit", f"{hit}({s.place}.xy)"))
    if which == "position":
        bend = f" - {way(found + '.at.z')}" if way else ""
        return f"vec3({found}.at.xy{bend}, {found}.at.z)"
    return {"depth": f"{found}.far", "light": f"{found}.light * {found}.near", "facing": f"{found}.normal"}[which]


#: Distance answered where nothing is met.
FAR_AWAY = 60.0


def _viewed(run, fade, shade, crevices):
    gone = max(0.05, run.number(fade))
    return gone, min(FAR_AWAY, gone * 3.6), float(shade), float(crevices)


def _view_text(s, fade, shade, crevices):
    if s.program.alone is None or not fade.timed:
        return None
    gone = s.program.name("GONE")
    s.program.globals.append(f"vec4 {gone};")
    s.say(f"{gone} = vec4(max(0.05, {s.get(fade, VALUE)}), 0.0, {_number(shade)}, {_number(crevices)}); "
          f"{gone}.y = min({_number(FAR_AWAY)}, {gone}.x * 3.6);")
    return gone


class _Steep:
    """How steep a solid is in view, measured by the drawer at each frame."""

    def __init__(self, key, held, field, fade):
        self.key, self.held, self.field, self.fade = key, held, field, fade

    def __call__(self, drawer):
        return (drawer.steepness(self),)

    def source(self, ask) -> Source:
        """A pass answering the slope at scattered places in view, and how far off the surface each is."""
        program = Program(self.field, ask, whole=True)
        scope = Scope(program, "p", Mode())
        where, forward, right, down, way = _camera(scope, self.held)
        view = program.slot(_keep(program, _Now(("view", self.key), lambda run: _viewed(run, self.fade, 0, 0))))
        solid = scope.call(self.field, "q", Mode(deep=True, rooms=True), VALUE)
        lines = ["ROOM = 1e6;", "int number = int(gl_FragCoord.x) + int(gl_FragCoord.y) * int(R.x);",
                 "vec2 xy = vec2(hash1(number, 81u) * R.z, hash1(number, 82u));",
                 f"vec2 across = (xy - vec2(R.z * 0.5, 0.5)) * {where}.w;",
                 f"vec3 ray = normalize({forward}.xyz + across.x * {right}.xyz + across.y * {down}.xyz);",
                 f"vec3 from = {where}.xyz + ray * pow(hash1(number, 83u), 1.5) * min({view}.y, 16.0);",
                 "float held[4], spread = 0.0;",
                 f"for (int k = 0; k < 4 * ONE; k++) {{ vec3 at = from; if (k > 0) at[k - 1] += 0.004; P q = {_asked(way)}; "
                 f"held[k] = {solid}; }}"]
        return program.finished(lines, "vec4(length(vec3(held[1], held[2], held[3]) - held[0]) / 0.004, held[0], 0.0, 1.0)", COLOR)


@_writes("through")
def _through(s, made, held, field, how, gap, density, fade, token, which):
    where, forward, right, down, way = _camera(s, held)
    program, sheets = s.program, how == "sheets"
    if not sheets and program.truth(_quick):
        gap *= 2

    def numbers(run):
        gone, thick = max(0.05, run.number(fade)), max(0.0, run.number(density))
        spot, ahead, _, _, _ = held.now(run)
        sign = 1.0 if float(ahead[2]) >= 0 else -1.0
        along = float(spot[2]) * sign if sheets else float((spot * ahead).sum())
        return gone, thick, along, sign

    text = None
    if program.alone is not None and any(each.timed for each in (*held.key.parents, fade, density)):
        side = f"({forward}.z >= 0.0 ? 1.0 : -1.0)"
        along = f"{where}.z * {side}" if sheets else f"dot({where}.xyz, {forward}.xyz)"
        text = s.let("vec4", f"vec4(max(0.05, {s.get(fade, VALUE)}), max(0.0, {s.get(density, VALUE)}), {along}, {side})")
        program.globals.append(f"vec4 G{text};")
        s.say(f"G{text} = {text};")
        text = f"G{text}"
    view = program.slot(_keep(program, _Now(("through", id(token)), numbers, text)))

    def look(name):
        paint = s.call(field, "q", Mode(deep=True, given=sheets), COLOR)
        own = "q.random = hash1(number, 71u); q.id = float(number);" if sheets else ""
        far = f"left / (ray.z * {view}.w)" if sheets else "left"
        flat = f"at.z = float(number) * {_number(gap)} * {view}.w;" if sheets else ""
        thin = "" if sheets else (f"float cover = paint.a; paint = paint / max(cover, 1e-6) * (1.0 - exp(-max(cover, 0.0) * "
                                  f"{view}.y * {_number(gap * 4)}));")
        return f"""vec4 {name}(vec2 xy, out float depth) {{
  vec2 across = (xy - vec2(R.z * 0.5, 0.5)) * {where}.w;
  vec3 ray = {forward}.xyz + across.x * {right}.xyz + across.y * {down}.xyz;
  vec4 color = vec4(0.0);
  float clear = 1.0;
  depth = {_number(FAR_AWAY)};
  int first = int(floor({view}.z / {_number(gap)})) + 1;
  int most = clamp(int(ceil({view}.x * {_number(2.2 / gap)})), 1, 192);
  for (int k = 0; k < most * ONE; k++) {{
    if (clear <= 0.004{f' || ray.z * {view}.w <= 1e-3' if sheets else ''}) break;
    int number = first + k;
    float left = float(number) * {_number(gap)} - {view}.z, far = {far}, spread = far * R.w * {where}.w;
    vec3 at = {where}.xyz + ray * far;
    {flat}
    P q = {_asked(way)};
    {own}
    vec4 paint = {paint};
    float bright = exp(-0.6931471805599453 * pow(left / {view}.x, 1.5)) * min(1.0, left / {_number((0.12 if sheets else 1.0) * gap)});
    {thin}
    paint *= bright;
    color += paint * clear;
    float after = clear * (1.0 - clamp(paint.a, 0.0, 1.0));
    if (after < 0.5 && clear >= 0.5) depth = far;
    clear = after;
  }}
  return color;
}}"""

    name = program.helper(("look", id(token)), look)

    def found():
        depth = program.name("v")
        s.say(f"float {depth};")
        return s.let("vec4", f"{name}({s.place}.xy, {depth})"), depth

    color, depth = s.shared(("looked", id(token)), found)
    return color if which == "color" else depth
