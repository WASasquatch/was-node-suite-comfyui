"""Procedural graphs written as text, one block to a call.

The text is parsed and walked, never run: it can name blocks, numbers, words and arithmetic, and nothing else.
"""

from __future__ import annotations

import ast
import difflib
import importlib
import math
import pkgutil
import re
from dataclasses import dataclass, field as made_field

import torch

from .core import Field, as_field
from .formula import FUNCTIONS, LETTERS, NAMES

__all__ = ["DEFAULT", "MAX_CHARS", "MAX_STEPS", "Script", "Trouble", "WIRES", "blocks", "built", "called", "laid_out", "read"]

#: Characters one script may run to, blocks it may be made of, turns of one loop, and statements walked in all.
MAX_CHARS, MAX_STEPS, MAX_TURNS, MAX_WALKED = 40_000, 400, 64, 4000

#: How procedural node ids begin, where their classes live, and those a script does not call.
PREFIX, HOME = "WASProcedural", ".nodes.procedural."
LEFT_OUT = ("WASProceduralControls", "WASProceduralExport", "WASProceduralMesh", "WASProceduralRender", "WASProceduralScript")

#: Blocks that are a new one at every call.
OWN = ("WASProceduralLoopStart", "WASProceduralLoopEnd")

FORMULA, RAMP = "WASProceduralFormula", "WASProceduralColorRamp"

#: What a script may read from outside by name, and what each can be wired into.
WIRES = {name: {"WAS_FIELD", "IMAGE", "MASK"} for name in (
    "image", "image_2", "image_3", "mask", "knob_1", "knob_2", "knob_3", "knob_4")} | {
    "beats": {"WAS_BEATS", "WAS_BEAT_KEYS"}, "audio": {"AUDIO"}}

#: The script a new node holds.
DEFAULT = """# Every line gives a name to a block. The last one, out, is the picture.
sky = color_ramp(y + noise("warped", scale=2, speed=0.1) * 0.4, "#0b1030, #5a2a7a, #ff7a50")
title = text("PROCEDURAL", size=0.3, fit="shrink", width=0.8)
glow = draw_shapes(title, width=0.008, color="#ffd040")
look = mix(sky, blur(glow, 0.03) * 2, blend="add")
out = mix(look, draw_shapes(title, width=0.004, color="#fff4d0"))
"""

#: Socket types, and what they are called in a message.
SORTS = {"WAS_FIELD": "a look or value", "WAS_POINTS": "points", "WAS_SHAPES": "shapes", "WAS_PROCEDURAL_CAMERA": "a camera",
         "WAS_PROCEDURAL_LOOP": "a loop", "IMAGE": "a picture", "MASK": "a mask", "AUDIO": "a sound", "STRING": "words",
         "FLOAT": "a number", "INT": "a whole number", "BOOLEAN": "True or False", "COMBO": "one of its choices"}

#: What turns one sort into another, for a message.
TURNS = {("WAS_SHAPES", "WAS_FIELD"): "draw them with draw_shapes(shapes, color=\"#ffffff\", fill=\"#ffffff\"), or use "
                                      "shape_field(shapes).inside for a matte",
         ("WAS_POINTS", "WAS_FIELD"): "draw them with draw_points(points, mark=\"circle\", color=\"#ffffff\")",
         ("WAS_FIELD", "WAS_POINTS"): "make points with scatter_points(), and thin them with density=",
         ("WAS_SHAPES", "WAS_POINTS"): "use points_on_shapes(shapes)",
         ("WAS_FIELD", "WAS_SHAPES"): "make shapes with shape(), text() or contours(field)",
         ("WAS_FIELD", "WAS_PROCEDURAL_CAMERA"): "make one with camera()"}

_SIGNS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%", ast.Pow: "**", ast.Gt: ">", ast.GtE: ">=",
          ast.Lt: "<", ast.LtE: "<="}

_PLAIN = {"abs": abs, "floor": math.floor, "round": round, "sqrt": lambda v: math.sqrt(max(0.0, v)), "sin": math.sin,
          "cos": math.cos, "exp": lambda v: math.exp(min(60.0, v)), "min": min, "max": max, "int": int, "float": float,
          "fract": lambda v: v - math.floor(v)}

#: Shapes asked for by name, as the block draws them.
SHAPES = {"hexagon": ("polygon", 6), "pentagon": ("polygon", 5), "octagon": ("polygon", 8), "triangle": ("polygon", 3),
          "square": ("rectangle", None), "box": ("rectangle", None), "pill": ("rectangle", None), "ellipse": ("circle", None)}

#: Parts of a direction or a colour, by the output of the split block that gives each.
PARTS = {"x": 0, "y": 1, "z": 2, "r": 0, "g": 1, "b": 2, "a": 3, "red": 0, "green": 1, "blue": 2, "alpha": 3}

#: Names writers give the only thing a block answers.
FIRST = ("value", "color", "colour", "field", "look", "image", "shapes", "points", "out", "output", "result")

_COLOR = re.compile(r"#[0-9a-fA-F]{3,8}\b")


class Trouble(ValueError):
    """What is wrong with a script, in words its writer can act on.

    Attributes:
        line: The line it is on, 0 where there is none.
    """

    def __init__(self, line: int, words: str):
        super().__init__(f"line {line}: {words}" if line else words)
        self.line = line


@dataclass(frozen=True)
class Ref:
    """What a step answers. ``slot`` is ``None`` until one output is named."""

    step: int
    slot: int | None = None


@dataclass(frozen=True)
class Wire:
    """Something wired into the script from outside."""

    name: str


@dataclass(frozen=True)
class Moving:
    """Words with one number in them that is worked out as the picture is drawn."""

    text: str
    value: object


@dataclass
class Step:
    """One block of a script.

    Attributes:
        block: Its node id.
        given: Its inputs by name: plain values, a :class:`Ref` or a :class:`Wire`.
        line: The line it was written on.
    """

    block: str
    given: dict
    line: int


@dataclass
class Script:
    """A script as steps.

    Attributes:
        steps: The blocks, each after all it reads.
        out: What the script answers, a :class:`Ref` or a :class:`Wire`.
        notes: Anything put right along the way.
    """

    steps: list = made_field(default_factory=list)
    out: object = None
    notes: list = made_field(default_factory=list)

    def used(self) -> list[int]:
        """The steps the answer is made from, in order."""
        found, look = set(), [self.out.step] if isinstance(self.out, Ref) else []
        while look:
            step = look.pop()
            if step not in found:
                found.add(step)
                look += [each.step for each in self.steps[step].given.values() if isinstance(each, Ref)]
        return sorted(found)


def called(title: str) -> str:
    """What a script calls the block with a display name, such as ``view_3d`` for ``Procedural 3D View``."""
    words = title.replace("Procedural ", "", 1).lower().split()
    return "_".join([*words[1:], words[0]] if words[0][0].isdigit() else words)


def _placed(root: str) -> dict:
    """The procedural node classes of a package that ComfyUI has not listed, by id."""
    home = importlib.import_module(f"{root}.nodes.procedural")
    parts = [importlib.import_module(f"{home.__name__}.{part.name}") for part in pkgutil.iter_modules(home.__path__)]
    return {found.GET_SCHEMA().node_id: found for part in parts for found in vars(part).values()
            if isinstance(found, type) and found.__module__ == part.__name__ and hasattr(found, "GET_SCHEMA")}


def blocks(classes: dict | None = None) -> dict:
    """Every block a script may call, as ``{name: node class}``.

    Args:
        classes: Node classes by id, or ``None`` for those ComfyUI holds.
    """
    if classes is None:
        import nodes

        root = __name__.partition(".modules.")[0]
        own = {name: found for name, found in nodes.NODE_CLASS_MAPPINGS.items() if found.__module__.startswith(root + ".")}
        return blocks(own or _placed(root))
    return {called(found.GET_SCHEMA().display_name): found for name, found in sorted(classes.items())
            if name.startswith(PREFIX) and name not in LEFT_OUT and HOME in f".{found.__module__}."}


def _types(socket) -> set[str]:
    """The socket types an input takes or an output gives."""
    template = getattr(socket, "template", None)
    if template is not None:
        return {each.io_type if hasattr(each, "io_type") else str(each) for each in template.allowed_types}
    return set(socket.get_io_type().split(","))


def _own(socket):
    """The widget behind an input that also takes wires."""
    return getattr(socket, "input_override", None) or socket


def _named(output) -> str:
    return str(output.display_name or output.id).lower().replace(" ", "_")


def _nearest(word: str, among) -> str:
    found = difflib.get_close_matches(word, list(among), 1, 0.55)
    return f". Did you mean `{found[0]}`?" if found else "."


def _lowered(tree, table: dict):
    """A script whose capitals make no difference, as its writer may not keep to one spelling."""
    known = {*table, *FUNCTIONS, *NAMES, "image", "mask", "beats", "audio", "color", "colour"}
    given = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    spelled = {name.lower(): name for name in (*known, *given)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in given and node.id not in known:
            node.id = spelled.get(node.id.lower(), node.id)
        elif isinstance(node, ast.keyword) and node.arg:
            node.arg = node.arg.lower()
        elif isinstance(node, ast.Attribute):
            node.attr = node.attr.lower()
    return tree


def _script_of(text: str) -> str:
    """The script itself, out of what a language model answers."""
    text = re.sub(r"(?s)<think>.*?</think>", "", str(text)).replace("\r\n", "\n")
    fenced = re.findall(r"(?ms)^[ \t]*```[a-zA-Z]*[ \t]*\n(.*?)^[ \t]*```", text)
    if fenced:
        return max(fenced, key=len)
    return re.sub(r"(?m)^[ \t]*```[a-zA-Z]*[ \t]*$", "", text)


class _Reader:
    """Walks a script and writes down its steps."""

    def __init__(self, table: dict, wires: dict):
        self.table, self.wires, self.made = table, wires, Script()
        self.env: dict = {}
        self.known: dict = {}
        self.walked = 0
        self.last = None

    # Statements

    def statements(self, body) -> None:
        """Walk statements in order."""
        for each in body:
            self.walked += 1
            if self.walked > MAX_WALKED:
                raise Trouble(each.lineno, f"the script runs to more than {MAX_WALKED} statements. Use shorter loops")
            self.statement(each)

    def statement(self, node) -> None:
        """Walk one statement."""
        line = node.lineno
        if isinstance(node, ast.Assign):
            value = self.value(node.value)
            for target in node.targets:
                self.bind(target, value, line)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            read = ast.copy_location(ast.Name(node.target.id, ast.Load()), node)
            self.bind(node.target, self.value(ast.copy_location(ast.BinOp(read, node.op, node.value), node)), line)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            self.bind(node.target, self.value(node.value), line)
        elif isinstance(node, (ast.Expr, ast.Return)):
            if node.value is not None and not isinstance(node.value, ast.Constant):
                self.last = self.value(node.value)
                if isinstance(node, ast.Return):
                    self.env["out"] = self.last
        elif isinstance(node, ast.For) and not node.orelse:
            for turn in self.turns(node.iter):
                self.bind(node.target, turn, line)
                self.statements(node.body)
        elif isinstance(node, ast.If):
            asked = self.number(node.test)
            if asked is None:
                raise Trouble(line, "`if` can only ask about plain numbers. To choose place by place write "
                                    "mix(first, second, a > 0.5)")
            self.statements(node.body if asked else node.orelse)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            raise Trouble(line, "nothing can be imported. Every block is already here by name")
        elif not isinstance(node, ast.Pass):
            raise Trouble(line, f"`{type(node).__name__.lower()}` is not part of a script. It holds lines such as "
                                f"`name = noise(scale=4)`, `for i in range(5):` and a last `out = ...`")

    def bind(self, target, value, line: int) -> None:
        """Give a value its name."""
        if isinstance(target, ast.Name):
            self.env[target.id] = value
            self.last = value
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, Ref) and value.slot is None:
                outputs = self.outputs(value)
                value = [Ref(value.step, slot) for slot in range(len(outputs))]
            if not isinstance(value, list) or len(value) < len(target.elts):
                raise Trouble(line, f"{len(target.elts)} names are given and there is not that much to share out")
            for name, each in zip(target.elts, value):
                self.bind(name, each, line)
        else:
            raise Trouble(line, "a value can only be given a plain name, as in `sky = noise()`")

    def turns(self, node) -> list:
        """What a loop goes through."""
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("range", "enumerate"):
            if node.func.id == "enumerate":
                held = self.turns(node.args[0]) if node.args else []
                return [[index, each] for index, each in enumerate(held)]
            numbers = [self.number(each) for each in node.args]
            if numbers and None not in numbers and len(numbers) <= 3 and (len(numbers) < 3 or int(numbers[2])):
                found = range(*(int(each) for each in numbers))
                if len(found) > MAX_TURNS:
                    raise Trouble(node.lineno, f"the loop turns {len(found)} times, and {MAX_TURNS} is the most. For many "
                                               f"copies use repeat() or draw_points()")
                return list(found)
        else:
            held = self.value(node)
            if isinstance(held, list) and len(held) <= MAX_TURNS:
                return held
        raise Trouble(node.lineno, "a loop goes through range(5) or a list, as in `for i in range(5):`")

    # Values

    def number(self, node):
        """A plain number, or ``None`` where it is not one."""
        try:
            return self._number(node)
        except (ZeroDivisionError, OverflowError, ValueError, TypeError):
            raise Trouble(node.lineno, f"`{ast.unparse(node)[:60]}` has no answer") from None

    def _number(self, node):
        if isinstance(node, ast.Constant):
            return node.value if type(node.value) in (int, float, bool) else None
        if isinstance(node, ast.Name):
            held = self.env.get(node.id, {"pi": math.pi, "tau": math.tau}.get(node.id))
            return held if type(held) in (int, float, bool) else None
        if isinstance(node, ast.UnaryOp):
            held = self._number(node.operand)
            return None if held is None else -held if isinstance(node.op, ast.USub) else \
                (not held) if isinstance(node.op, ast.Not) else held
        if isinstance(node, ast.BinOp):
            one, two = self._number(node.left), self._number(node.right)
            if one is None or two is None:
                return None
            if isinstance(node.op, ast.Pow) and (abs(two) > 64 or abs(one) > 1e6):
                raise OverflowError
            return {ast.Add: lambda: one + two, ast.Sub: lambda: one - two, ast.Mult: lambda: one * two, ast.Div: lambda: one / two,
                    ast.Mod: lambda: one % two, ast.Pow: lambda: float(one) ** two,
                    ast.FloorDiv: lambda: one // two}.get(type(node.op), lambda: None)()
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            one, two = self._number(node.left), self._number(node.comparators[0])
            if one is None or two is None:
                return None
            return {ast.Gt: one > two, ast.GtE: one >= two, ast.Lt: one < two, ast.LtE: one <= two, ast.Eq: one == two,
                    ast.NotEq: one != two}.get(type(node.ops[0]))
        if isinstance(node, ast.IfExp):
            asked = self._number(node.test)
            return None if asked is None else self._number(node.body if asked else node.orelse)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _PLAIN and not node.keywords:
            given = [self._number(each) for each in node.args]
            return None if None in given or not given else _PLAIN[node.func.id](*given)
        if isinstance(node, ast.Subscript):
            held = self.item(node)
            return held if type(held) in (int, float, bool) else None
        return None

    def item(self, node):
        """One of a list, read by number and starting again past its end."""
        held, index = self.value(node.value), self.number(node.slice)
        if isinstance(held, list) and index is not None and held:
            return held[int(index) % len(held)]
        raise Trouble(node.lineno, "only a list can be read by number, as in `palette[2]`")

    def value(self, node):
        """What an expression stands for."""
        line = getattr(node, "lineno", 0)
        plain = self.number(node)
        if plain is not None:
            return plain
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str) or node.value is None:
                return node.value
            raise Trouble(line, f"`{str(node.value)[:40]}` is not something a script can hold")
        if isinstance(node, (ast.List, ast.Tuple)):
            return [self.value(each) for each in node.elts]
        if isinstance(node, ast.JoinedStr):
            return self.joined(node)
        if isinstance(node, ast.Subscript):
            return self.item(node)
        if isinstance(node, ast.Name) and (node.id in self.env or node.id in self.wires):
            return self.env[node.id] if node.id in self.env else Wire(node.id)
        if isinstance(node, ast.Attribute):
            return self.output(node)
        if isinstance(node, ast.Call) and self.block_of(node):
            return self.call(node)
        return self.formula(node)

    def joined(self, node):
        """Words with numbers written into them, one of which may move."""
        made, moving = "", None
        for part in node.values:
            if isinstance(part, ast.Constant):
                made += str(part.value)
                continue
            held = self.value(part.value)
            if isinstance(held, (Ref, Wire)) and moving is None:
                how = "".join(str(each.value) for each in part.format_spec.values if isinstance(each, ast.Constant)) \
                    if part.format_spec is not None else ""
                made, moving = made + ("{value:" + how + "}" if how else "{value}"), held
            elif type(held) in (int, float, str) and part.format_spec is None:
                made += f"{held:g}" if isinstance(held, float) else str(held)
            else:
                raise Trouble(node.lineno, "only plain numbers and words, and one number that moves, can be written into text")
        return made if moving is None else Moving(made, moving)

    def outputs(self, ref: Ref) -> list:
        """The outputs of the block a reference points at."""
        block = self.made.steps[ref.step].block
        return self.known_classes[block].GET_SCHEMA().outputs

    @property
    def known_classes(self) -> dict:
        """Node classes by id."""
        if "classes" not in self.known:
            self.known["classes"] = {found.GET_SCHEMA().node_id: found for found in self.table.values()}
        return self.known["classes"]

    def output(self, node) -> Ref:
        """One named output of a block."""
        held, names = self.value(node.value), []
        if isinstance(held, Ref) and held.slot is None:
            names = [_named(each) for each in self.outputs(held)]
            if node.attr in PARTS and self.title(held) == "split":
                return Ref(held.step, PARTS[node.attr])
        if node.attr not in names and node.attr in PARTS and isinstance(held, (Ref, Wire)) and "split" in self.table \
                and "WAS_FIELD" in self.sort_of(held):
            made = self.step(self.table["split"].GET_SCHEMA().node_id, {"field": self.first(held)}, node.lineno)
            return Ref(made.step, PARTS[node.attr])
        if node.attr not in names and node.attr in FIRST and isinstance(held, (Ref, Wire)):
            return self.first(held)
        if not names:
            raise Trouble(node.lineno, f"`{ast.unparse(node.value)[:40]}` has no `.{node.attr}`. Only what a block answers has "
                                       f"outputs, as in noise().flow")
        if node.attr not in names:
            raise Trouble(node.lineno, f"{self.title(held)} has no `.{node.attr}`{_nearest(node.attr, names)} It answers "
                                       f"{', '.join('.' + name for name in names)}")
        return Ref(held.step, names.index(node.attr))

    def title(self, ref: Ref) -> str:
        """What a script calls the block a reference points at."""
        return called(self.known_classes[self.made.steps[ref.step].block].GET_SCHEMA().display_name)

    # Arithmetic

    def block_of(self, node) -> str:
        """The block a call names, or nothing where it is part of a formula."""
        name = node.func.id if isinstance(node.func, ast.Name) else ""
        return name if name in self.table or name in ("color", "colour") else ""

    def formula(self, node):
        """Arithmetic on fields, as one block."""
        text, letters = self.written(node)
        if not letters and isinstance(node, ast.Name) and text not in NAMES:
            raise Trouble(node.lineno, f"`{text}` is not known here")
        given = {letter: value for letter, value in zip(LETTERS, letters)}
        text = re.sub(r"\x00(\d+)\x00", lambda found: LETTERS[int(found[1])], text)
        text = text[1:-1] if text.startswith("(") and self.whole(text) else text
        return self.step(FORMULA, {"formula": text, **given}, node.lineno)

    @staticmethod
    def whole(text: str) -> bool:
        """Whether the first bracket closes with the last."""
        depth = 0
        for index, letter in enumerate(text):
            depth += (letter == "(") - (letter == ")")
            if not depth:
                return index == len(text) - 1
        return False

    def merged(self, node, texts: list) -> list:
        """Texts written apart, renumbered over one list of letters.

        Args:
            node: Where they stand.
            texts: ``(text, values)`` of each part.
        """
        parts, together = [], []
        for text, values in texts:
            for value in values:
                if value not in together:
                    together.append(value)
            parts.append((text, values))
        if len(together) > len(LETTERS):
            # The part that reads the most becomes a block of its own.
            most = max(range(len(parts)), key=lambda index: len(parts[index][1]))
            if len(parts[most][1]) <= 1:
                raise Trouble(node.lineno, f"one line of arithmetic reads more than {len(LETTERS)} looks. Give part of it a name first")
            text, values = parts[most]
            given = dict(zip(LETTERS, values))
            text = re.sub(r"\x00(\d+)\x00", lambda found: LETTERS[int(found[1])], text)
            parts[most] = "\x000\x00", [self.step(FORMULA, {"formula": text, **given}, node.lineno)]
            return self.merged(node, parts)
        return [re.sub(r"\x00(\d+)\x00", lambda found: f"\x00{together.index(values[int(found[1])])}\x00", text)
                for text, values in parts] + [together]

    def written(self, node) -> tuple[str, list]:
        """``(text, values)`` of a formula, values standing in it by their number."""
        line = getattr(node, "lineno", 0)
        plain = self.number(node)
        if plain is not None:
            return (repr(float(plain)) if isinstance(plain, float) else repr(int(plain))) if plain >= 0 else f"({plain!r})", []
        if isinstance(node, ast.Name):
            if node.id not in self.env and node.id not in self.wires:
                if node.id in NAMES:
                    return node.id, []
                raise Trouble(line, f"`{node.id[:40]}` has not been given a value"
                                    f"{_nearest(node.id, [*self.env, *self.wires, *NAMES, *self.table])}")
            return self.leaf(self.value(node), line)
        if isinstance(node, ast.BinOp) and type(node.op) in _SIGNS:
            one, two, values = self.merged(node, [self.written(node.left), self.written(node.right)])
            return f"({one} {_SIGNS[type(node.op)]} {two})", values
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            text, values = self.written(node.operand)
            return f"(-{text})" if isinstance(node.op, ast.USub) else text, values
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _SIGNS:
            one, two, values = self.merged(node, [self.written(node.left), self.written(node.comparators[0])])
            return f"({one} {_SIGNS[type(node.ops[0])]} {two})", values
        if isinstance(node, ast.IfExp):
            body, test, rest, values = self.merged(node, [self.written(each) for each in (node.body, node.test, node.orelse)])
            return f"({body} if {test} else {rest})", values
        if isinstance(node, ast.BoolOp):
            sign = " * " if isinstance(node.op, ast.And) else None
            *texts, values = self.merged(node, [self.written(each) for each in node.values])
            return f"({sign.join(texts)})" if sign else f"max({', '.join(texts)})", values
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not self.block_of(node):
            name = node.func.id
            if name in ("str", "int", "float") and len(node.args) == 1 and not node.keywords:
                return self.written(ast.copy_location(ast.Call(ast.Name("floor", ast.Load()), node.args, []), node)
                                    if name == "int" else node.args[0])
            if name not in FUNCTIONS:
                raise Trouble(line, f"there is no block or function called `{name[:40]}`{_nearest(name, [*self.table, *FUNCTIONS])}")
            if node.keywords:
                raise Trouble(line, f"`{name}` takes its parts in order, without names")
            *texts, values = self.merged(node, [self.written(each) for each in node.args]) if node.args else ([],)
            return f"{name}({', '.join(text[1:-1] if text.startswith('(') and self.whole(text) else text for text in texts)})", values
        if isinstance(node, (ast.Call, ast.Attribute, ast.Subscript, ast.Constant)):
            return self.leaf(self.value(node), line)
        raise Trouble(line, f"`{ast.unparse(node)[:60]}` cannot be part of a script. Use + - * / % **, comparisons, blocks and "
                            f"functions such as smooth(a, 0.2, 0.8)")

    def leaf(self, value, line: int) -> tuple[str, list]:
        """Something a formula reads."""
        if type(value) in (int, float, bool):
            return f"({value!r})" if value < 0 else repr(value), []
        if isinstance(value, str) and _COLOR.match(value.strip()):
            value = self.colour(value, line)
        if isinstance(value, (Ref, Wire)):
            value = self.drawn(value, {"WAS_FIELD"}, line)
            self.fits(value, {"WAS_FIELD", "IMAGE", "MASK", "FLOAT", "INT"}, line, "arithmetic")
            return "\x000\x00", [self.first(value)]
        raise Trouble(line, f"`{str(value)[:40]}` cannot be reckoned with")

    # Blocks

    @staticmethod
    def first(value):
        """A block's first output, where none is named."""
        return Ref(value.step, 0) if isinstance(value, Ref) and value.slot is None else value

    def colour(self, text: str, line: int) -> Ref:
        """One plain colour, or a run of them across the canvas."""
        run = len(_COLOR.findall(text)) > 1
        across = self.step(FORMULA, {"formula": "x / wide" if run else "0"}, line)
        return self.step(RAMP, {"field": across, "colors": text}, line)

    def step(self, block: str, given: dict, line: int) -> Ref:
        """Write a block down, once for the same inputs."""
        key = (block, tuple(sorted((name, repr(value)) for name, value in given.items())))
        if key in self.known and block not in OWN:
            return self.known[key]
        if len(self.made.steps) >= MAX_STEPS:
            raise Trouble(line, f"the script is made of more than {MAX_STEPS} blocks. Use repeat() or draw_points() for copies")
        self.made.steps.append(Step(block, {name: self.first(value) for name, value in given.items()}, line))
        self.known[key] = Ref(len(self.made.steps) - 1)
        return self.known[key]

    def sort_of(self, value) -> set[str]:
        """The socket types a value can be read as."""
        if isinstance(value, Wire):
            return set(self.wires[value.name])
        value = self.first(value)
        found = _types(self.outputs(value)[value.slot])
        if len(found) > 1:
            # A loop hands on whatever it was started with.
            step = self.made.steps[value.step]
            source = step.given.get("initial", step.given.get("next"))
            found = self.sort_of(source) if isinstance(source, (Ref, Wire)) else {"WAS_FIELD"}
        return found

    def drawn(self, value, accepts: set[str], line: int):
        """Shapes and points drawn plainly in white, where a look is wanted of them."""
        sorts = self.sort_of(value)
        if sorts & accepts or "WAS_FIELD" not in accepts:
            return value
        for sort, block, given in (("WAS_SHAPES", "draw_shapes", {"width": 0.0, "color": "#ffffff", "fill": self.colour("#ffffff", line)}),
                                   ("WAS_POINTS", "draw_points", {"size": 0.5, "color": "#ffffff"})):
            if sort in sorts and block in self.table:
                name = "shapes" if sort == "WAS_SHAPES" else "points"
                self.made.notes.append(f"line {line}: {name} were drawn in white, as a look was wanted")
                return self.step(self.table[block].GET_SCHEMA().node_id, {name: value, **given}, line)
        return value

    def fits(self, value, accepts: set[str], line: int, where: str) -> None:
        """Raise where something is wired to an input that cannot take it."""
        sorts = self.sort_of(value)
        if sorts & accepts:
            return
        name = f"`{value.name}`" if isinstance(value, Wire) else f"what {self.title(value)} answers"
        have, want = sorted(sorts)[0], next((each for each in SORTS if each in accepts), sorted(accepts)[0])
        more = TURNS.get((have, want), "")
        raise Trouble(line, f"{where} takes {SORTS.get(want, want)}, and {name} is {SORTS.get(have, have)}{'. ' + more if more else ''}"
                            .replace(". draw", ". Draw").replace(". make", ". Make").replace(". use", ". Use"))

    def call(self, node) -> Ref:
        """A block, its inputs checked against what it takes."""
        name, line = node.func.id, node.lineno
        if name in ("color", "colour"):
            words = self.value(node.args[0]) if len(node.args) == 1 and not node.keywords else None
            if not isinstance(words, str):
                raise Trouble(line, "color takes one colour, as in color(\"#ff8040\")")
            return self.colour(words, line)
        schema = self.table[name].GET_SCHEMA()
        sockets = {socket.id: socket for socket in schema.inputs}
        if len(node.args) > len(sockets):
            raise Trouble(line, f"{name} takes {len(sockets)} inputs, and {len(node.args)} are given: {', '.join(sockets)}")
        given = dict(zip(sockets, node.args))
        for keyword in node.keywords:
            if keyword.arg is None:
                raise Trouble(line, f"{name} takes its inputs by name, as in {name}({next(iter(sockets), '')}=...)")
            wanted = keyword.arg if keyword.arg in sockets else {"colour": "color", "colours": "colors"}.get(keyword.arg, keyword.arg)
            if wanted not in sockets:
                raise Trouble(line, f"{name} has no input `{keyword.arg[:40]}`{_nearest(keyword.arg, sockets)} It takes "
                                    f"{', '.join(sockets)}")
            if wanted in given:
                raise Trouble(line, f"`{wanted}` is given to {name} twice")
            given[wanted] = keyword.value
        held = {}
        for key, part in given.items():
            value = self.value(part)
            if name == "shape" and key == "shape" and isinstance(value, str) and value.lower() in SHAPES:
                value, sides = SHAPES[value.lower()]
                if sides and "sides" not in given:
                    held["sides"] = sides
            if name == "text" and key == "text" and not isinstance(value, (str, int, float, list)) and value is not None:
                moving = value if isinstance(value, Moving) else Moving("{value}", value)
                held["value"], value = self.taken(name, sockets["value"], moving.value, line), moving.text
            if value is not None:
                held[key] = self.taken(name, sockets[key], value, line)
        for key, socket in sockets.items():
            if key not in held and not socket.optional and getattr(_own(socket), "default", None) is None \
                    and _own(socket).get_io_type().split(",")[0] not in ("COMBO", "BOOLEAN", "FLOAT", "INT", "STRING"):
                raise Trouble(line, f"{name} needs `{key}`, {SORTS.get(sorted(_types(socket))[0], 'something')}")
        return self.step(schema.node_id, held, line)

    def taken(self, name: str, socket, value, line: int):
        """One input's value, as the block takes it."""
        where, own = f"{name}'s `{socket.id}`", _own(socket)
        accepts, widget = _types(socket), own.get_io_type().split(",")[0]
        if isinstance(value, (Ref, Wire)):
            value = self.drawn(value, accepts, line)
            self.fits(value, accepts, line, where)
            return self.first(value)
        if isinstance(value, list):
            if widget != "STRING" or any(isinstance(each, (Ref, Wire, list)) for each in value):
                raise Trouble(line, f"{where} does not take a list")
            value = ("" if socket.id == "text" else ", ").join(str(each) for each in value)
        if widget in ("FLOAT", "INT") and type(value) in (int, float, bool):
            low, high = own.min, own.max
            kept = value if low is None else max(low, value)
            kept = kept if high is None else min(high, kept)
            if kept != value:
                self.made.notes.append(f"line {line}: {where} was {value:g} and is held to {kept:g}")
            return int(round(kept)) if widget == "INT" else float(kept)
        if widget == "BOOLEAN" and type(value) in (int, float, bool):
            return bool(value)
        if widget == "COMBO":
            options = list(own.options or [])
            wanted = str(value).strip().lower().replace("_", " ")
            found = next((each for each in options if str(each).lower().replace("_", " ") == wanted), None)
            near = [each for each in options if wanted and wanted in str(each).lower()]
            found = near[0] if found is None and len(near) == 1 else found
            if found is None and len(options) > 40:
                return own.default if own.default in options else options[0]
            if found is None:
                raise Trouble(line, f"{where} is one of {', '.join(repr(str(each)) for each in options)}, and `{str(value)[:40]}` is "
                                    f"not among them")
            return found
        if widget == "STRING" and isinstance(value, (str, int, float)):
            return str(value)
        if "WAS_FIELD" in accepts:
            if isinstance(value, str) and _COLOR.search(value):
                return self.first(self.colour(value, line))
            if type(value) in (int, float, bool):
                return self.first(self.step(FORMULA, {"formula": repr(float(value)).replace("e-0", "e-")}, line))
        raise Trouble(line, f"{where} takes {SORTS.get(next((each for each in SORTS if each in accepts), ''), 'something else')}, and "
                            f"`{str(value)[:40]}` is given")


def read(text: str, table: dict, wires: dict | None = None) -> Script:
    """A script as steps.

    Args:
        text: The script, or a language model's answer with one in it.
        table: The blocks it may call, from :func:`blocks`.
        wires: The names wired in from outside, and the socket types each can be read as.

    Raises:
        Trouble: The script cannot be read, with the line and what to change.
    """
    text = _script_of(text)
    if not text.strip():
        raise Trouble(0, "the script is empty. Write one, such as `out = color_ramp(noise(), \"#102040, #ff8040\")`")
    if len(text) > MAX_CHARS:
        raise Trouble(0, f"the script runs to {len(text):,} characters, and {MAX_CHARS:,} is the most")
    try:
        tree = ast.parse(text)
    except SyntaxError as error:
        raise Trouble(error.lineno or 0, f"this cannot be read: {error.msg}. Check brackets, commas and quotes in "
                                         f"`{(error.text or '').strip()[:80]}`") from None
    except (ValueError, RecursionError, MemoryError):
        raise Trouble(0, "the script cannot be read") from None
    reader = _Reader(table, dict(wires or {}))
    try:
        reader.statements(_lowered(tree, table).body)
        out = reader.env.get("out", reader.last)
        if isinstance(out, str) and _COLOR.search(out):
            out = reader.colour(out, 0)
        if type(out) in (int, float):
            out = reader.step(FORMULA, {"formula": repr(float(out))}, 0)
        if not isinstance(out, (Ref, Wire)):
            raise Trouble(0, "the script answers nothing. End it with `out = ` and the finished look")
        out = reader.drawn(out, {"WAS_FIELD"}, 0)
        reader.fits(out, {"WAS_FIELD", "IMAGE", "MASK"}, 0, "`out`")
    except RecursionError:
        raise Trouble(0, "the script is nested too deeply. Give its parts names") from None
    reader.made.out = reader.first(out)
    return reader.made


def built(script: Script, table: dict, wires: dict | None = None):
    """What a script answers, made by its own blocks.

    Args:
        script: The script.
        table: The blocks it was read with.
        wires: What is wired in from outside, by name.

    Raises:
        Trouble: A block refuses what it is given.
    """
    classes, wires = {found.GET_SCHEMA().node_id: found for found in table.values()}, dict(wires or {})
    answers: dict[int, tuple] = {}

    def worth(value, line, takes=("WAS_FIELD",)):
        if isinstance(value, Ref):
            return answers[value.step][value.slot]
        if isinstance(value, Wire):
            held = wires.get(value.name)
            if held is None:
                raise Trouble(line, f"nothing is wired into `{value.name}`")
            if isinstance(held, Field) and "WAS_FIELD" not in takes:
                raise Trouble(line, f"`{value.name}` is a look already. Use it as it is, without picture()")
            # Pictures are handed on whole only where a block asks for one.
            return as_field(held) if torch.is_tensor(held) and not {"IMAGE", "MASK"} & set(takes) else held
        return value

    for index in script.used():
        step = script.steps[index]
        sockets = {socket.id: socket for socket in classes[step.block].GET_SCHEMA().inputs}
        given = {name: worth(value, step.line, _types(sockets[name])) for name, value in step.given.items()}
        try:
            answers[index] = tuple(classes[step.block].execute(**given).result)
        except Trouble:
            raise
        except ValueError as error:
            raise Trouble(step.line, str(error)) from None
    return worth(script.out, 0)


def laid_out(script: Script) -> dict:
    """A script as nodes for a canvas.

    Returns:
        ``nodes`` (each with ``id``, ``type``, ``values``, ``links`` as ``{input: [id, slot]}`` and ``wires`` as
        ``{input: name}``) and ``out`` as ``[id, slot]``, or the name of what is wired straight through.
    """
    made = []
    for index in script.used():
        step = script.steps[index]
        made.append({
            "id": index, "type": step.block,
            "values": {name: value for name, value in step.given.items() if not isinstance(value, (Ref, Wire))},
            "links": {name: [value.step, value.slot] for name, value in step.given.items() if isinstance(value, Ref)},
            "wires": {name: value.name for name, value in step.given.items() if isinstance(value, Wire)}})
    return {"nodes": made, "out": script.out.name if isinstance(script.out, Wire) else [script.out.step, script.out.slot]}
