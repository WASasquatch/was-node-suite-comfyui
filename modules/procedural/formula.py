"""Arithmetic on fields, written as text.

The text is parsed and walked one node at a time. Anything but numbers, the names below, arithmetic and
comparisons is refused.
"""

from __future__ import annotations

import ast
import math

import torch

from .core import COLOR, VALUE, VECTOR, Field, constant
from .fields import attribute, clock, hashed, join, math_field, position

__all__ = ["FUNCTIONS", "LETTERS", "MAX_CHARS", "MAX_PARTS", "NAMES", "formula"]

#: The names wired fields go by.
LETTERS = tuple("abcdefgh")

#: Characters one formula may run to, and parts it may be made of.
MAX_CHARS, MAX_PARTS = 2000, 400

_TWO = {ast.Add: "add", ast.Sub: "subtract", ast.Mult: "multiply", ast.Div: "divide", ast.Mod: "remainder",
        ast.Pow: "power"}

_ASKS = {ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b, ast.Lt: lambda a, b: a < b,
         ast.LtE: lambda a, b: a <= b}

#: How each comparison is written.
_SIGNS = {ast.Gt: ">", ast.GtE: ">=", ast.Lt: "<", ast.LtE: "<="}


def _each(apply, text):
    """A function of one number, on a value or on each part of a direction, and how a shader writes it."""
    def made(field):
        kind = VALUE if field.kind == COLOR else field.kind
        return Field(kind, lambda place: apply(field.at(place, kind)), (field,), plain=True,
                     op=("written", {"parts": (field,), "kind": kind, "text": text}))

    return made


def _numbers(apply, text):
    """A function of several values, and how a shader writes it."""
    def made(*fields):
        return Field(VALUE, lambda place: apply(*(each.at(place, VALUE) for each in fields)), fields, plain=True,
                     op=("written", {"parts": fields, "kind": VALUE, "text": text}))

    return made


def _share(value, low, high):
    span = high - low
    return ((value - low) / torch.where(span.abs() < 1e-8, torch.full_like(span, 1e-8), span)).clamp(0, 1)


def _smooth(value, low, high):
    share = _share(value, low, high)
    return share * share * (3 - 2 * share)


def _another(random, number):
    """A random number of the same thing, a different one for each ``number``."""
    def body(place):
        held = (random.at(place, VALUE) * 16777216).round().long()
        return hashed(held, number.at(place, VALUE).round().long().expand_as(held), seed=53)

    return Field(VALUE, body, (random, number), plain=True, op=("written", {
        "parts": (random, number), "kind": VALUE,
        "text": "hash2(ivec2(roundEven(vec2({0} * 16777216.0, {1}))), 53u)"}))


def _melt(first, second, softness):
    share = (0.5 + 0.5 * (second - first) / softness.clamp_min(1e-6)).clamp(0, 1)
    return second + (first - second) * share - softness * share * (1 - share)


def _way(x, y, z=None):
    return join(x, y, z)


def _mix(first, second, share):
    rest = math_field("subtract", constant(1.0), share)
    return math_field("add", math_field("multiply", first, rest), math_field("multiply", second, share))


def _chain(operation):
    def made(first, *others):
        for other in others:
            first = math_field(operation, first, other)
        return first

    return made


#: Functions, each with the number of parts it takes, or the fewest and the most. ``None`` takes two or more.
_FUNCTIONS = {
    "abs": (_each(torch.abs, "abs({0})"), 1),
    "floor": (_each(torch.floor, "floor({0})"), 1),
    "fract": (_each(lambda v: v - v.floor(), "fract({0})"), 1),
    "round": (_each(torch.round, "roundEven({0})"), 1),
    "sqrt": (_each(lambda v: v.clamp_min(0).sqrt(), "sqrt(max({0}, 0.0))"), 1),
    "exp": (_each(lambda v: v.clamp_max(60).exp(), "exp(min({0}, 60.0))"), 1),
    "sin": (_each(torch.sin, "sin({0})"), 1),
    "cos": (_each(torch.cos, "cos({0})"), 1),
    "atan2": (_numbers(torch.atan2, "atan2({0}, {1})"), 2),
    "clamp": (_numbers(lambda v, low, high: torch.minimum(torch.maximum(v, low), high), "min(max({0}, {1}), {2})"), 3),
    "ramp": (_numbers(_share, "share({0}, {1}, {2})"), 3),
    "smooth": (_numbers(_smooth, "smoothed({0}, {1}, {2})"), 3),
    "mix": (_mix, 3),
    "min": (_chain("minimum"), None),
    "max": (_chain("maximum"), None),
    "length": (lambda way: Field(VALUE, lambda place: way.at(place, VECTOR).norm(dim=-1, keepdim=True), (way,), plain=True,
                                  op=("length", {"field": way})), 1),
    "way": (_way, (2, 3)),
    "dot": (lambda one, other: math_field("dot", one, other), 2),
    "melt": (_numbers(_melt, "melted({0}, {1}, {2})"), 3),
    "hash": (_numbers(lambda v: hashed((v * 4096).round().long(), seed=43), "hash1(int(roundEven({0} * 4096.0)), 43u)"), 1),
    "turn": (lambda way, turns: math_field("turn", way, turns), 2),
}


def _names() -> dict:
    where, time = position(0.0, 0.0), clock()
    middle = position()
    return {
        "x": where["x"], "y": where["y"], "z": where["z"], "across": middle["x"], "down": middle["y"],
        "distance": middle["distance"], "reach": middle["reach"], "angle": middle["angle"],
        "wide": Field(VALUE, lambda place: place.xy.new_full((*place.xy.shape[:-1], 1), place.run.aspect), plain=True),
        "time": time["seconds"], "progress": time["progress"], "loop": time["loop"], "random": attribute("random")[0],
        "pi": constant(math.pi), "tau": constant(math.tau),
    }


#: Every function and name a formula knows.
FUNCTIONS, NAMES = (*_FUNCTIONS, "random"), tuple(_names())


def formula(text: str, wired: dict[str, Field] | None = None) -> Field:
    """What a formula works out to at every position.

    Args:
        text: The formula, such as ``smooth(a, 0.2, 0.8) * b``.
        wired: Fields by the letter they go by, or ``None``.

    Returns:
        A field, of the kind its parts make: a colour times a value is a colour.

    Raises:
        ValueError: The formula cannot be read, or names something that is not there.
    """
    names = {**_names(), **(wired or {})}
    text = " ".join(str(text).split())
    if not text:
        raise ValueError("the formula is empty. Write one, such as `a * 0.5 + b`")
    if len(text) > MAX_CHARS:
        raise ValueError(f"the formula runs to {len(text)} characters, and {MAX_CHARS} is the most")
    try:
        tree = ast.parse(text, mode="eval")
        parts = sum(1 for _ in ast.walk(tree))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise ValueError(f"the formula `{text[:60]}` cannot be read. Check its brackets and signs, as in "
                         f"`max(a, b) * 0.5`") from None
    if parts > MAX_PARTS:
        raise ValueError(f"the formula has {parts} parts, and {MAX_PARTS} is the most. Split it over two blocks")

    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return constant(node.value)
        if isinstance(node, ast.Name):
            if node.id in names:
                return names[node.id]
            if node.id in LETTERS:
                raise ValueError(f"the formula uses `{node.id}`, and nothing is wired into `{node.id}`")
            raise ValueError(f"the formula uses `{node.id[:20]}`, which is not a name it knows. It knows "
                             f"{', '.join((*LETTERS, *_names()))}")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            held = walk(node.operand)
            return held if isinstance(node.op, ast.UAdd) else math_field("multiply", held, constant(-1.0))
        if isinstance(node, ast.BinOp) and type(node.op) in _TWO:
            return math_field(_TWO[type(node.op)], walk(node.left), walk(node.right))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _ASKS:
            ask = _ASKS[type(node.ops[0])]
            return _numbers(lambda a, b: ask(a, b).to(a.dtype), f"float({{0}} {_SIGNS[type(node.ops[0])]} {{1}})")(walk(node.left), walk(node.comparators[0]))
        if isinstance(node, ast.IfExp):
            return _mix(walk(node.orelse), walk(node.body), _numbers(lambda v: (v > 0.5).to(v.dtype), "float({0} > 0.5)")(walk(node.test)))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "random" \
                and len(node.args) == 1 and not node.keywords:
            return _another(names["random"], walk(node.args[0]))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            made, takes = _FUNCTIONS.get(node.func.id, (None, 0))
            if made is None:
                raise ValueError(f"`{node.func.id[:20]}` is not a function here. There are {', '.join(_FUNCTIONS)}")
            given = [walk(each) for each in node.args]
            least, most = (2, MAX_PARTS) if takes is None else takes if isinstance(takes, tuple) else (takes, takes)
            if not least <= len(given) <= most:
                wanted = "two or more" if takes is None else least if least == most else f"{least} or {most}"
                raise ValueError(f"`{node.func.id}` takes {wanted} parts, and {len(given)} are written")
            return made(*given)
        raise ValueError(f"`{ast.unparse(node)[:40]}` is not something a formula can hold. Use numbers, a to h, "
                         f"+ - * / % **, comparisons and functions such as `max`")

    return walk(tree.body)
