"""SVG markup read without an XML parser: tags, attributes and text as a tree, and cut markup closed.

No entity is declared or expanded beyond the predefined and numeric ones, and nothing is fetched.
"""

from __future__ import annotations

import dataclasses
import html
import re

__all__ = ["MAX_CHARS", "MAX_ELEMENTS", "Element", "close", "extract", "parse"]

#: Characters of markup read; the rest is left out.
MAX_CHARS = 8_000_000

#: Elements a tree holds; later ones are left out.
MAX_ELEMENTS = 500_000

_NAME = re.compile(r"<([A-Za-z_][\w:.-]*)")
_ATTRIBUTE = re.compile(r"""\s*([^\s=/>"']+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>"']+)))?""")
_CLOSING = re.compile(r"</\s*([^\s>]*)\s*>")
_SVG_OPEN = re.compile(r"<svg\b")
_PARTIAL_ENTITY = re.compile(r"&#?\w{0,12}$")


@dataclasses.dataclass
class Element:
    """One element of a parsed document.

    Attributes:
        tag: The element name without a namespace prefix, such as ``path``.
        attrs: Attribute values with entities decoded, keyed by name; ``xlink:href`` keeps its prefix.
        children: Child elements and text runs, in document order.
    """

    tag: str
    attrs: dict
    children: list

    def text(self) -> str:
        """The text directly inside this element, child elements left out."""
        return "".join(child for child in self.children if isinstance(child, str))


def _scan(markup: str):
    """Yield each piece of ``markup`` in order.

    Yields:
        ``(kind, start, end, payload)``. ``text`` carries the text; ``open`` carries
        ``(name, attrs, self_closing)``; ``close`` carries a name; ``skip`` is a comment,
        declaration or instruction; ``partial`` is an unfinished construct at the end, and is last.
    """
    position, length = 0, len(markup)
    while position < length:
        lt = markup.find("<", position)
        if lt < 0:
            yield "text", position, length, markup[position:]
            return
        if lt > position:
            yield "text", position, lt, markup[position:lt]
        for opener, closer, kind in (("<!--", "-->", "skip"), ("<![CDATA[", "]]>", "cdata"), ("<?", "?>", "skip"),
                                     ("<!", ">", "skip")):
            if markup.startswith(opener, lt):
                end = markup.find(closer, lt + len(opener))
                if end < 0:
                    yield "partial", lt, length, None
                    return
                stop = end + len(closer)
                if kind == "cdata":
                    yield "text", lt, stop, markup[lt + len(opener):end]
                else:
                    yield "skip", lt, stop, None
                position = stop
                break
        else:
            if markup.startswith("</", lt):
                match = _CLOSING.match(markup, lt)
                if match is None:
                    if markup.find(">", lt) < 0:
                        yield "partial", lt, length, None
                        return
                    position = markup.find(">", lt) + 1
                    continue
                yield "close", lt, match.end(), match.group(1).split(":")[-1]
                position = match.end()
                continue
            name = _NAME.match(markup, lt)
            if name is None:
                yield "text", lt, lt + 1, "<"
                position = lt + 1
                continue
            cursor, attrs = name.end(), {}
            while True:
                attribute = _ATTRIBUTE.match(markup, cursor)
                if attribute is None or attribute.end() == cursor:
                    break
                value = next((group for group in attribute.group(2, 3, 4) if group is not None), "")
                attrs[attribute.group(1)] = html.unescape(value)
                cursor = attribute.end()
            while cursor < length and markup[cursor].isspace():
                cursor += 1
            if markup.startswith("/>", cursor):
                yield "open", lt, cursor + 2, (name.group(1).split(":")[-1], attrs, True)
                position = cursor + 2
            elif markup.startswith(">", cursor):
                yield "open", lt, cursor + 1, (name.group(1).split(":")[-1], attrs, False)
                position = cursor + 1
            else:
                end = markup.find(">", cursor)
                if end < 0:
                    yield "partial", lt, length, None
                    return
                # A tag whose attributes do not all parse keeps the ones that did.
                single = markup[end - 1] == "/"
                yield "open", lt, end + 1, (name.group(1).split(":")[-1], attrs, single)
                position = end + 1


def parse(markup: str) -> Element | None:
    """The first ``<svg>`` element of ``markup`` and everything inside it.

    Args:
        markup: SVG text, complete or cut short; past :data:`MAX_CHARS` it is read no further.

    Returns:
        The root element, or ``None`` when there is no ``<svg>`` start tag. Elements left open at the
        end are closed where the markup stops.
    """
    root = None
    stack: list[Element] = []
    count = 0
    for kind, _start, _end, payload in _scan(markup[:MAX_CHARS]):
        if kind == "partial":
            break
        if kind == "text":
            if stack:
                stack[-1].children.append(html.unescape(payload))
            continue
        if kind == "open":
            name, attrs, single = payload
            if root is None:
                if name != "svg":
                    continue
            elif not stack:
                break
            count += 1
            if count > MAX_ELEMENTS:
                break
            element = Element(name, attrs, [])
            if root is None:
                root = element
            else:
                stack[-1].children.append(element)
            if not single:
                stack.append(element)
            continue
        if kind == "close" and stack:
            names = [element.tag for element in stack]
            if payload in names:
                while stack and stack.pop().tag != payload:
                    pass
    return root


def close(markup: str) -> tuple[str, int] | None:
    """Markup cut short, made whole: the unfinished construct at its end dropped, open elements closed.

    Args:
        markup: Text starting at an ``<svg`` start tag.

    Returns:
        ``(markup, closed)``: the whole markup and how many end tags were added, or ``None`` when the
        ``<svg>`` start tag itself is unfinished.
    """
    stack: list[str] = []
    cut = len(markup)
    opened = False
    for kind, start, _end, payload in _scan(markup):
        if kind == "partial":
            cut = start
            break
        if kind == "open":
            name, _attrs, single = payload
            opened = opened or name == "svg"
            if not single:
                stack.append(name)
        elif kind == "close" and payload in stack:
            while stack and stack.pop() != payload:
                pass
    if not opened:
        return None
    body = _PARTIAL_ENTITY.sub("", markup[:cut]) if stack else markup[:cut]
    return body + "".join(f"</{name}>" for name in reversed(stack)), len(stack)


def extract(raw: str, close_truncated: bool = True) -> tuple[str, int]:
    """The SVG in a model's answer: from the first ``<svg`` to the first ``</svg>`` after it.

    Args:
        raw: The generated text.
        close_truncated: Close markup that stops before ``</svg>`` instead of refusing it.

    Returns:
        ``(svg, closed)``: the markup and how many end tags were added to finish it, 0 when it was
        complete.

    Raises:
        ValueError: There is no ``<svg`` at all, or the markup stops early and ``close_truncated`` is
            off, or its start tag is unfinished.
    """
    found = _SVG_OPEN.search(raw)
    if found is None:
        raise ValueError("no <svg> element")
    end = raw.find("</svg>", found.start())
    if end >= 0:
        return raw[found.start():end + len("</svg>")], 0
    if not close_truncated:
        raise ValueError("the markup stops before </svg>")
    closed = close(raw[found.start():])
    if closed is None:
        raise ValueError("the <svg> start tag itself is unfinished")
    return closed
