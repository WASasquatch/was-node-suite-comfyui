"""A shader's text with its comments dropped and its ``#`` lines carried out.

Macros are written in where they are used, and the branches of ``#if`` that do not apply are left empty. Lines keep
their numbers.
"""

from __future__ import annotations

import re

__all__ = ["bare", "written_out"]

#: Words handled while macros are written in, for one shader.
MAX_STEPS = 1_000_000

#: Words after ``#`` that are read. The last four are dropped.
WORDS = {"define", "undef", "if", "ifdef", "ifndef", "else", "elif", "endif", "error",
         "version", "pragma", "extension", "line"}

#: Names every shader finds defined.
GIVEN = {"GL_ES": 1, "GL_FRAGMENT_PRECISION_HIGH": 1, "__VERSION__": 300}

_TOKEN = re.compile(r"\s+|[A-Za-z_]\w*|\.?\d(?:[eE][+-]|[\w.])*|<<|>>|<=|>=|==|!=|&&|\|\||\+\+|--|[+\-*/%&|^]=|.", re.S)
#: A line split in two, a comment, and the line ends between them. A comment never closed runs to the end.
_SPLITS = re.compile(r"\\\n|(\n)")
_REMARKS = re.compile(r"//[^\n]*|/\*(?:.*?\*/|.*)|(\n)", re.S)

_NAME = re.compile(r"[A-Za-z_]\w*\Z")

#: How tightly each sign of an ``#if`` binds.
_BINDS = {"||": 1, "&&": 2, "|": 3, "^": 4, "&": 5, "==": 6, "!=": 6, "<": 7, ">": 7, "<=": 7, ">=": 7, "<<": 8,
          ">>": 8, "+": 9, "-": 9, "*": 10, "/": 10, "%": 10}


def _late(text: str, pattern: re.Pattern, put: str) -> str:
    """The text with each match replaced, and the line ends it held moved to the end of its line."""
    out, owed, at = [], 0, 0
    for match in pattern.finditer(text):
        out.append(text[at:match.start()])
        at = match.end()
        if match[1]:
            out.append("\n" * (1 + owed))
            owed = 0
        else:
            owed += match[0].count("\n")
            out.append(put)
    out.append(text[at:])
    return "".join(out) + "\n" * owed


def bare(text: str) -> str:
    """The text with split lines joined and comments dropped."""
    return _late(_late(text, _SPLITS, ""), _REMARKS, " ")


class _Macros:
    """The macros defined so far, and the writing in of them."""

    def __init__(self):
        self.held: dict[str, tuple] = {}
        self.steps = 0

    def define(self, line: str) -> None:
        """Take one ``#define``, without its first word."""
        match = re.match(r"\s*([A-Za-z_]\w*)(\([^()]*\))?(.*)\Z", line, re.S)
        if not match:
            raise ValueError(f"the shader holds a `#define` that could not be read: `{line.strip()[:40]}`")
        names = None
        if match[2] is not None:
            names = [each.strip() for each in match[2][1:-1].split(",")] if match[2][1:-1].strip() else []
        self.held[match[1]] = (names, _TOKEN.findall(match[3].strip()))

    def written(self, text: str) -> str:
        """The text with every macro written in."""
        return "".join(token for token, _ in self._spread([(token, frozenset()) for token in _TOKEN.findall(text)]))

    def _given(self, stack):
        """The words between a macro's brackets, split at its commas, or ``None`` where no bracket follows."""
        look = len(stack) - 1
        while look >= 0 and stack[look][0].isspace():
            look -= 1
        if look < 0 or stack[look][0] != "(":
            return None
        given, depth, lines = [[]], 0, 0
        while stack:
            token, hidden = stack.pop()
            self._count()
            lines += token.count("\n")
            if token == "(":
                depth += 1
                if depth == 1:
                    continue
            elif token == ")":
                depth -= 1
                if not depth:
                    return given, hidden, lines
            elif token == "," and depth == 1:
                given.append([])
                continue
            if depth:
                given[-1].append((" " if token.isspace() else token, hidden))
        raise ValueError("a macro in the shader is used without its closing bracket")

    def _count(self) -> None:
        self.steps += 1
        if self.steps > MAX_STEPS:
            raise ValueError("the shader's macros write out to more than can be drawn. Use fewer of them inside each "
                             "other")

    def _spread(self, words: list) -> list:
        out, stack = [], words[::-1]
        while stack:
            token, hidden = stack.pop()
            self._count()
            if token not in self.held or token in hidden:
                out.append((token, hidden))
                continue
            names, body = self.held[token]
            if names is None:
                inside, lines = hidden | {token}, 0
                made = [(each, inside) for each in body]
            else:
                found = self._given(stack)
                if found is None:
                    out.append((token, hidden))
                    continue
                given, closing, lines = found
                if len(given) != len(names) and not (not names and len(given) == 1 and not any(
                        not each.isspace() for each, _ in given[0])):
                    raise ValueError(f"the macro `{token[:30]}` takes {len(names)} values and is handed {len(given)}")
                inside = (hidden & closing) | {token}
                spread = {name: self._spread(list(each)) for name, each in zip(names, given)}
                made = []
                for each in body:
                    made += spread[each] if each in spread else [(each, inside)]
            self.steps += len(made)
            self._count()
            # Spaces keep what is written in from running into its neighbours.
            stack += [("\n" * lines + " ", inside), *made[::-1], (" ", inside)]
        return out

    def true(self, line: str) -> bool:
        """Whether the condition of an ``#if`` holds."""
        def known(match):
            name = match[1] or match[2]
            return " 1 " if name in self.held or name in GIVEN else " 0 "

        line = re.sub(r"\bdefined\s*(?:\(\s*(\w+)\s*\)|([A-Za-z_]\w*))", known, line)
        words = [each for each in _TOKEN.findall(self.written(line)) if not each.isspace()]
        value, rest = _sum(words[::-1], 0)
        if rest:
            raise ValueError(f"the shader holds an `#if` that could not be read: `{line.strip()[:40]}`")
        return bool(value)


def _whole(value: int) -> int:
    """A number held to 32 bits."""
    return (int(value) + 2 ** 31) % 2 ** 32 - 2 ** 31


def _sum(words: list, floor: int):
    """``(value, words left)`` of a condition, its words last to first."""
    def wrong():
        return ValueError("the shader holds an `#if` that could not be read")

    if not words:
        raise wrong()
    first = words.pop()
    if first == "(":
        left, words = _sum(words, 0)
        if not words or words.pop() != ")":
            raise wrong()
    elif first in ("!", "-", "+", "~"):
        left, words = _sum(words, 11)
        left = {"!": int(not left), "-": -left, "+": left, "~": ~left}[first]
    elif _NAME.match(first):
        left = GIVEN.get(first, 0)
    else:
        number = re.fullmatch(r"(0[xX][0-9a-fA-F]{1,8}|\d{1,10})[uU]?", first)
        if not number:
            raise wrong()
        plain = number[1]
        left = int(plain, 16 if plain[:2].lower() == "0x" else 8 if re.fullmatch(r"0[0-7]+", plain) else 10)
    left = _whole(left)
    while words and _BINDS.get(words[-1], 0) > floor:
        sign = words.pop()
        right, words = _sum(words, _BINDS[sign])
        if sign in "/%" and not right:
            raise ValueError("the shader holds an `#if` that divides by zero")
        left = _whole({
            "||": lambda: bool(left or right), "&&": lambda: bool(left and right), "|": lambda: left | right,
            "^": lambda: left ^ right, "&": lambda: left & right, "==": lambda: left == right,
            "!=": lambda: left != right, "<": lambda: left < right, ">": lambda: left > right,
            "<=": lambda: left <= right, ">=": lambda: left >= right, "<<": lambda: left << (right & 31),
            ">>": lambda: left >> (right & 31), "+": lambda: left + right, "-": lambda: left - right,
            "*": lambda: left * right, "/": lambda: int(left / right), "%": lambda: left - right * int(left / right),
        }[sign]())
    return left, words


def written_out(text: str) -> str:
    """A shader's text with nothing left that begins with ``#``.

    Args:
        text: The text, its comments dropped by :func:`bare`.

    Raises:
        ValueError: A ``#`` line is not GLSL or cannot be read, or the macros write out to too much.
    """
    macros, out, run = _Macros(), [], []
    # One entry for each `#if` still open: whether this branch is read, whether one was, and whether those round it are.
    open_ifs: list[list] = []

    def flush():
        if run:
            out.append(macros.written("".join(run)))
            run.clear()

    for line in text.split("\n"):
        reads = not open_ifs or open_ifs[-1][0]
        match = re.match(r"\s*#\s*(\w*)(.*)\Z", line)
        if not match:
            run.append((line if reads else "") + "\n")
            continue
        flush()
        out.append("\n")
        word, rest = match[1], match[2]
        if word and word not in WORDS:
            raise ValueError(f"the shader holds `#{word[:20]}`, which is not GLSL. Shadertoy's Common tab goes above "
                             f"the rest of the text")
        if word in ("if", "ifdef", "ifndef"):
            holds = False
            if reads:
                if word == "if":
                    holds = macros.true(rest)
                else:
                    name = (re.findall(r"\w+", rest) or [""])[0]
                    holds = (name in macros.held or name in GIVEN) == (word == "ifdef")
            open_ifs.append([holds, holds, reads])
        elif word in ("elif", "else", "endif"):
            if not open_ifs:
                raise ValueError(f"the shader holds `#{word}` without an `#if` before it")
            if word == "endif":
                open_ifs.pop()
                continue
            here = open_ifs[-1]
            here[0] = here[2] and not here[1] and (word == "else" or macros.true(rest))
            here[1] = here[1] or here[0]
        elif not reads:
            continue
        elif word == "define":
            macros.define(rest)
        elif word == "undef":
            macros.held.pop(rest.strip(), None)
        elif word == "error":
            raise ValueError(f"the shader stops itself with `#error{rest[:120]}`")
    if open_ifs:
        raise ValueError("the shader holds an `#if` without its `#endif`")
    flush()
    made = "".join(out)
    if "#" in made:
        raise ValueError("the shader holds a `#` in the middle of a line, which is not GLSL")
    return made
