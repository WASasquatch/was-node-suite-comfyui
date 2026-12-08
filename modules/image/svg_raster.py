"""SVG drawn to a picture, through cairosvg where it imports, otherwise with the built-in drawer here.

The built-in drawer reads paths, shapes, ``use``, text, gradients, clip paths, transforms, simple
``<style>`` rules and both fill rules, supersampled.
"""

from __future__ import annotations

import base64
import io
import math
import re

from .. import log
from . import svg_markup

__all__ = ["RENDERERS", "natural_size", "render"]

logger = log.get_logger("image.svg_raster")

#: The two ways a picture is drawn, as :func:`render` names them.
RENDERERS = ("cairosvg", "built-in")

#: Supersampled pixels the built-in drawer works on at most, and its largest supersampling factor.
SUPERSAMPLED_PIXELS = 36_000_000
MAX_SUPERSAMPLE = 4

#: Longest side of an output picture, in pixels.
MAX_SIDE = 16384

#: How deep ``use`` references are followed, and how many elements one drawing paints.
MAX_USE_DEPTH = 8
MAX_PAINTED = 400_000

#: Device pixels per straight segment a curve is broken into, and the most segments per curve.
CURVE_STEP = 2.5
MAX_CURVE_SEGMENTS = 256

#: Pixels a data URI image may decode to.
MAX_IMAGE_PIXELS = 64_000_000

_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_SEPARATORS = " \t\r\n,"
_TRANSFORM = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)")
_LENGTH = re.compile(r"\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(px|pt|pc|mm|cm|in|em|ex|%)?\s*$")
_URL = re.compile(r"url\(\s*['\"]?#([^)'\"]+)['\"]?\s*\)")
_RGB = re.compile(r"rgba?\(\s*([^)]*)\)", re.IGNORECASE)
_SIMPLE_SELECTOR = re.compile(r"^(\*|[A-Za-z][\w-]*)?((?:[.#][\w-]+)*)$")

#: Units in CSS pixels.
UNITS = {None: 1.0, "px": 1.0, "pt": 4 / 3, "pc": 16.0, "mm": 96 / 25.4, "cm": 96 / 2.54, "in": 96.0}

#: Properties a child takes from its parent unless it sets its own.
INHERITED = frozenset({
    "fill", "fill-opacity", "fill-rule", "stroke", "stroke-width", "stroke-opacity", "stroke-linecap",
    "stroke-linejoin", "color", "font-size", "font-family", "font-weight", "text-anchor", "visibility",
    "clip-rule",
})

#: Every property read, and its value before anything sets it.
INITIAL = {
    "fill": "black", "fill-opacity": "1", "fill-rule": "nonzero", "stroke": "none", "stroke-width": "1",
    "stroke-opacity": "1", "stroke-linecap": "butt", "stroke-linejoin": "miter", "color": "black",
    "font-size": "16", "font-family": "sans-serif", "font-weight": "normal", "text-anchor": "start",
    "visibility": "visible", "clip-rule": "nonzero", "opacity": "1", "display": "inline", "clip-path": "none",
    "stop-color": "black", "stop-opacity": "1",
}

#: Elements whose children are drawn in place.
CONTAINERS = frozenset({"g", "a", "switch", "svg"})

#: Elements never drawn where they stand.
UNDRAWN = frozenset({
    "defs", "symbol", "clipPath", "mask", "marker", "pattern", "linearGradient", "radialGradient", "style",
    "title", "desc", "metadata", "filter", "script", "foreignObject",
})


def render(svg: str, width: int, height: int, background=(255, 255, 255), engine: str = "auto"):
    """Draw SVG markup at a size, flattened onto a background.

    Args:
        svg: The markup.
        width: Output width in pixels.
        height: Output height in pixels.
        background: RGB the transparent parts are laid on.
        engine: ``auto`` uses cairosvg when it imports and falls back to the built-in drawer when it
            fails; ``built-in`` never tries cairosvg.

    Returns:
        ``(image, renderer)``: an RGB PIL image of exactly ``width`` by ``height``, and which of
        :data:`RENDERERS` drew it.

    Raises:
        ValueError: The size is outside 1 to :data:`MAX_SIDE`, or the markup holds no ``<svg>``.
    """
    width, height = int(width), int(height)
    if not (1 <= width <= MAX_SIDE and 1 <= height <= MAX_SIDE):
        raise ValueError(f"an SVG is drawn at 1 to {MAX_SIDE} pixels a side, not {width}x{height}")
    if engine == "auto":
        drawn = _cairo(svg, width, height, background)
        if drawn is not None:
            return drawn, "cairosvg"
    return _draw(svg, width, height, background), "built-in"


def natural_size(svg: str) -> tuple[float, float] | None:
    """The size an SVG states for itself: its ``width`` and ``height``, else its ``viewBox``.

    Args:
        svg: The markup.

    Returns:
        ``(width, height)`` in CSS pixels, or ``None`` when it states neither or holds no ``<svg>``.
    """
    root = svg_markup.parse(svg[:65536]) if svg else None
    if root is None:
        return None
    box = _numbers(root.attrs.get("viewBox"))
    width = _length(root.attrs.get("width"), box[2] if len(box) >= 4 else 0.0)
    height = _length(root.attrs.get("height"), box[3] if len(box) >= 4 else 0.0)
    if width > 0 and height > 0:
        return width, height
    if len(box) >= 4 and box[2] > 0 and box[3] > 0:
        return box[2], box[3]
    return None


def _cairo(svg: str, width: int, height: int, background):
    """The picture cairosvg draws, or ``None`` when it is not installed or refuses the markup."""
    from .. import deps

    cairosvg = deps.optional("cairosvg")
    if cairosvg is None:
        return None
    from PIL import Image

    def data_only(url, resource_type=None):
        if not str(url).startswith("data:"):
            raise ValueError("only data: addresses are read")
        from cairosvg.url import fetch

        return fetch(url, resource_type)

    try:
        png = cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=width, output_height=height,
                               url_fetcher=data_only, unsafe=False)
        drawn = Image.open(io.BytesIO(png)).convert("RGBA")
    except Exception as error:
        logger.debug("cairosvg could not draw the markup (%s); the built-in drawer draws it", error)
        return None
    if drawn.size != (width, height):
        drawn = drawn.resize((width, height), Image.Resampling.LANCZOS)
    flat = Image.new("RGB", (width, height), tuple(background))
    flat.paste(drawn, mask=drawn.getchannel("A"))
    return flat


# --- numbers, lengths, colours and transforms ---


def _numbers(text) -> list[float]:
    """Every number in a string, in order."""
    return [float(value) for value in _NUMBER.findall(str(text or ""))]


def _length(value, reference: float = 0.0, font: float = 16.0, default: float = 0.0) -> float:
    """A length in user units; a percentage is of ``reference``."""
    match = _LENGTH.match(str(value)) if value is not None else None
    if match is None:
        return default
    number, unit = float(match.group(1)), match.group(2)
    if unit == "%":
        return number * reference / 100.0
    if unit in ("em", "ex"):
        return number * font * (1.0 if unit == "em" else 0.5)
    return number * UNITS.get(unit, 1.0)


def _colour(value, current=(0, 0, 0, 1.0)):
    """``(r, g, b, alpha)`` for a CSS colour, or ``None`` for ``none`` and anything unreadable."""
    from PIL import ImageColor

    text = str(value or "").strip()
    lowered = text.lower()
    if not text or lowered in ("none", "transparent"):
        return None
    if lowered == "currentcolor":
        return current
    match = _RGB.fullmatch(text)
    if match:
        parts = [part.strip() for part in re.split(r"[,\s/]+", match.group(1).strip()) if part.strip()]
        if len(parts) < 3:
            return None
        channels = []
        for part in parts[:3]:
            number = _numbers(part)
            if not number:
                return None
            channels.append(round(number[0] * 2.55) if part.endswith("%") else round(number[0]))
        alpha = 1.0
        if len(parts) > 3:
            number = _numbers(parts[3])
            alpha = (number[0] / 100.0 if parts[3].endswith("%") else number[0]) if number else 1.0
        return (*(max(0, min(255, channel)) for channel in channels), max(0.0, min(1.0, alpha)))
    try:
        rgb = ImageColor.getrgb(text)
    except ValueError:
        return None
    alpha = rgb[3] / 255.0 if len(rgb) == 4 else 1.0
    return (rgb[0], rgb[1], rgb[2], alpha)


def _opacity(value, default: float = 1.0) -> float:
    """An opacity in 0 to 1, read from a number or a percentage."""
    numbers = _numbers(value)
    if not numbers:
        return default
    number = numbers[0] / 100.0 if str(value).strip().endswith("%") else numbers[0]
    return max(0.0, min(1.0, number))


def _multiply(a, b):
    """The affine ``(a, b, c, d, e, f)`` doing ``b`` then ``a``."""
    return (
        a[0] * b[0] + a[2] * b[1], a[1] * b[0] + a[3] * b[1],
        a[0] * b[2] + a[2] * b[3], a[1] * b[2] + a[3] * b[3],
        a[0] * b[4] + a[2] * b[5] + a[4], a[1] * b[4] + a[3] * b[5] + a[5],
    )


IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _transform(text) -> tuple:
    """The affine a ``transform`` attribute names."""
    matrix = IDENTITY
    for name, arguments in _TRANSFORM.findall(str(text or "")):
        values = _numbers(arguments)
        step = IDENTITY
        if name == "matrix" and len(values) >= 6:
            step = tuple(values[:6])
        elif name == "translate" and values:
            step = (1.0, 0.0, 0.0, 1.0, values[0], values[1] if len(values) > 1 else 0.0)
        elif name == "scale" and values:
            step = (values[0], 0.0, 0.0, values[1] if len(values) > 1 else values[0], 0.0, 0.0)
        elif name == "rotate" and values:
            angle = math.radians(values[0])
            cos, sin = math.cos(angle), math.sin(angle)
            step = (cos, sin, -sin, cos, 0.0, 0.0)
            if len(values) >= 3:
                cx, cy = values[1], values[2]
                step = _multiply((1.0, 0.0, 0.0, 1.0, cx, cy), _multiply(step, (1.0, 0.0, 0.0, 1.0, -cx, -cy)))
        elif name == "skewX" and values:
            step = (1.0, 0.0, math.tan(math.radians(values[0])), 1.0, 0.0, 0.0)
        elif name == "skewY" and values:
            step = (1.0, math.tan(math.radians(values[0])), 0.0, 1.0, 0.0, 0.0)
        matrix = _multiply(matrix, step)
    return matrix


def _scale_of(matrix) -> float:
    """How much an affine scales lengths, on average."""
    return math.sqrt(abs(matrix[0] * matrix[3] - matrix[1] * matrix[2])) or 1e-9


def _apply(matrix, x: float, y: float) -> tuple[float, float]:
    """A point through an affine."""
    return matrix[0] * x + matrix[2] * y + matrix[4], matrix[1] * x + matrix[3] * y + matrix[5]


def _viewport(attrs, width: float, height: float):
    """The affine placing a ``viewBox`` into a ``width`` by ``height`` viewport."""
    box = _numbers(attrs.get("viewBox"))
    if len(box) < 4 or box[2] <= 0 or box[3] <= 0:
        return IDENTITY, (width, height)
    minx, miny, vw, vh = box[:4]
    aspect = str(attrs.get("preserveAspectRatio") or "xMidYMid meet").split()
    if aspect and aspect[0] == "none":
        return (width / vw, 0.0, 0.0, height / vh, -minx * width / vw, -miny * height / vh), (vw, vh)
    align = aspect[0] if aspect else "xMidYMid"
    scale = (max if len(aspect) > 1 and aspect[1] == "slice" else min)(width / vw, height / vh)
    spare_x, spare_y = width - vw * scale, height - vh * scale
    x = 0.0 if "xMin" in align else spare_x if "xMax" in align else spare_x / 2
    y = 0.0 if "YMin" in align else spare_y if "YMax" in align else spare_y / 2
    return (scale, 0.0, 0.0, scale, x - minx * scale, y - miny * scale), (vw, vh)


# --- style ---


def _declarations(text) -> dict:
    """``name: value`` pairs of a CSS declaration block."""
    found = {}
    for part in str(text or "").split(";"):
        name, colon, value = part.partition(":")
        if colon and name.strip():
            found[name.strip().lower()] = value.replace("!important", "").strip()
    return found


def _stylesheet(root) -> list:
    """``(specificity, order, tag, classes, id, declarations)`` for every simple rule in ``<style>``."""
    rules = []
    order = 0
    for element in _walk(root):
        if element.tag != "style":
            continue
        for block in _uncommented(element.text()).split("}"):
            selectors, brace, body = block.partition("{")
            if not brace:
                continue
            declarations = _declarations(body)
            for selector in selectors.split(","):
                match = _SIMPLE_SELECTOR.match(selector.strip())
                if match is None or not selector.strip():
                    continue
                tag = match.group(1) if match.group(1) not in (None, "*") else None
                parts = re.findall(r"([.#])([\w-]+)", match.group(2))
                classes = frozenset(name for kind, name in parts if kind == ".")
                ids = [name for kind, name in parts if kind == "#"]
                specificity = (len(ids), len(classes), 1 if tag else 0)
                rules.append((specificity, order, tag, classes, ids[0] if ids else None, declarations))
                order += 1
    rules.sort(key=lambda rule: (rule[0], rule[1]))
    return rules


def _uncommented(css: str) -> str:
    """CSS with its ``/* */`` comments taken out."""
    kept, position = [], 0
    while True:
        start = css.find("/*", position)
        if start < 0:
            kept.append(css[position:])
            return "".join(kept)
        kept.append(css[position:start])
        end = css.find("*/", start + 2)
        if end < 0:
            return "".join(kept)
        position = end + 2


def _walk(element):
    """Every element under and including ``element``, depth first."""
    pending = [element]
    while pending:
        current = pending.pop()
        yield current
        pending.extend(reversed([child for child in current.children if not isinstance(child, str)]))


# --- path geometry ---


class _Reader:
    """Numbers and flags read in turn from path data."""

    def __init__(self, text: str):
        self.text, self.position = text, 0

    def _skip(self) -> None:
        while self.position < len(self.text) and self.text[self.position] in _SEPARATORS:
            self.position += 1

    def command(self):
        """The command letter at the cursor, consumed, or ``None`` when a number is there instead."""
        self._skip()
        if self.position < len(self.text) and self.text[self.position].isalpha() and self.text[self.position] not in "eE":
            self.position += 1
            return self.text[self.position - 1]
        return None

    def more(self) -> bool:
        """Whether a number follows."""
        self._skip()
        return self.position < len(self.text) and (self.text[self.position].isdigit()
                                                   or self.text[self.position] in "+-.")

    def number(self) -> float:
        """The number at the cursor."""
        self._skip()
        match = _NUMBER.match(self.text, self.position)
        if match is None:
            raise ValueError("expected a number")
        self.position = match.end()
        return float(match.group())

    def flag(self) -> bool:
        """An arc flag, which may be written without a separator before the next number."""
        self._skip()
        if self.position < len(self.text) and self.text[self.position] in "01":
            self.position += 1
            return self.text[self.position - 1] == "1"
        raise ValueError("expected an arc flag")

    def at_end(self) -> bool:
        """Whether only separators remain."""
        self._skip()
        return self.position >= len(self.text)


def _cubic(p0, p1, p2, p3, steps: int) -> list:
    """Points along a cubic Bezier, the first left out."""
    out = []
    for index in range(1, steps + 1):
        t = index / steps
        u = 1 - t
        a, b, c, d = u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t
        out.append((a * p0[0] + b * p1[0] + c * p2[0] + d * p3[0], a * p0[1] + b * p1[1] + c * p2[1] + d * p3[1]))
    return out


def _steps(points, scale: float) -> int:
    """Segments for a curve whose control polygon is ``points``, at ``scale`` device pixels per unit."""
    length = sum(math.dist(points[i], points[i + 1]) for i in range(len(points) - 1)) * scale
    return max(2, min(MAX_CURVE_SEGMENTS, int(length / CURVE_STEP) + 1))


def _arc(start, rx, ry, rotation, large, sweep, end, scale: float) -> list:
    """Points along an SVG elliptical arc, the first left out."""
    x1, y1 = start
    x2, y2 = end
    if (x1, y1) == (x2, y2):
        return []
    rx, ry = abs(rx), abs(ry)
    if rx == 0 or ry == 0:
        return [end]
    phi = math.radians(rotation % 360)
    cos, sin = math.cos(phi), math.sin(phi)
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    xp, yp = cos * dx + sin * dy, -sin * dx + cos * dy
    grow = xp * xp / (rx * rx) + yp * yp / (ry * ry)
    if grow > 1:
        rx, ry = rx * math.sqrt(grow), ry * math.sqrt(grow)
    numerator = rx * rx * ry * ry - rx * rx * yp * yp - ry * ry * xp * xp
    denominator = rx * rx * yp * yp + ry * ry * xp * xp
    factor = math.sqrt(max(0.0, numerator / denominator)) if denominator else 0.0
    if large == sweep:
        factor = -factor
    cxp, cyp = factor * rx * yp / ry, -factor * ry * xp / rx
    cx = cos * cxp - sin * cyp + (x1 + x2) / 2
    cy = sin * cxp + cos * cyp + (y1 + y2) / 2

    def angle(ux, uy, vx, vy):
        return math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)

    theta = angle(1, 0, (xp - cxp) / rx, (yp - cyp) / ry)
    delta = angle((xp - cxp) / rx, (yp - cyp) / ry, (-xp - cxp) / rx, (-yp - cyp) / ry)
    if not sweep and delta > 0:
        delta -= 2 * math.pi
    elif sweep and delta < 0:
        delta += 2 * math.pi
    steps = max(2, min(MAX_CURVE_SEGMENTS, int(abs(delta) * max(rx, ry) * scale / CURVE_STEP) + 1))
    out = []
    for index in range(1, steps + 1):
        t = theta + delta * index / steps
        ex, ey = rx * math.cos(t), ry * math.sin(t)
        out.append((cos * ex - sin * ey + cx, sin * ex + cos * ey + cy))
    out[-1] = end
    return out


def _path(data: str, scale: float) -> list:
    """Subpaths of path data as ``(points, closed)`` in user units; malformed data stops the read."""
    reader = _Reader(str(data or ""))
    subpaths, points = [], []
    current = start = (0.0, 0.0)
    last_control = None
    command = None

    def finish(is_closed: bool) -> None:
        nonlocal points
        if len(points) > 1:
            subpaths.append((points, is_closed))
        points = []

    try:
        while not reader.at_end():
            letter = reader.command()
            if letter is not None:
                command = letter
            elif command is None:
                break
            relative = command.islower()
            op = command.upper()
            ox, oy = current if relative else (0.0, 0.0)
            if op == "Z":
                if letter is None:
                    break
                finish(True)
                current = start
                last_control = None
                continue
            if op == "M":
                finish(False)
                current = (reader.number() + ox, reader.number() + oy)
                start = current
                points = [current]
                command = "l" if relative else "L"
                last_control = None
                continue
            if not points:
                points = [current]
            if op == "L":
                current = (reader.number() + ox, reader.number() + oy)
                points.append(current)
                last_control = None
            elif op == "H":
                current = (reader.number() + ox, current[1])
                points.append(current)
                last_control = None
            elif op == "V":
                current = (current[0], reader.number() + oy)
                points.append(current)
                last_control = None
            elif op in ("C", "S"):
                if op == "C":
                    c1 = (reader.number() + ox, reader.number() + oy)
                else:
                    c1 = (2 * current[0] - last_control[0], 2 * current[1] - last_control[1]) \
                        if last_control and last_control[2] == "C" else current
                c2 = (reader.number() + ox, reader.number() + oy)
                end = (reader.number() + ox, reader.number() + oy)
                points.extend(_cubic(current, c1, c2, end, _steps((current, c1, c2, end), scale)))
                last_control = (c2[0], c2[1], "C")
                current = end
            elif op in ("Q", "T"):
                if op == "Q":
                    control = (reader.number() + ox, reader.number() + oy)
                else:
                    control = (2 * current[0] - last_control[0], 2 * current[1] - last_control[1]) \
                        if last_control and last_control[2] == "Q" else current
                end = (reader.number() + ox, reader.number() + oy)
                c1 = (current[0] + 2 / 3 * (control[0] - current[0]), current[1] + 2 / 3 * (control[1] - current[1]))
                c2 = (end[0] + 2 / 3 * (control[0] - end[0]), end[1] + 2 / 3 * (control[1] - end[1]))
                points.extend(_cubic(current, c1, c2, end, _steps((current, control, end), scale)))
                last_control = (control[0], control[1], "Q")
                current = end
            elif op == "A":
                rx, ry, rotation = reader.number(), reader.number(), reader.number()
                large, sweep = reader.flag(), reader.flag()
                end = (reader.number() + ox, reader.number() + oy)
                points.extend(_arc(current, rx, ry, rotation, large, sweep, end, scale))
                last_control = None
                current = end
            else:
                break
    except (ValueError, TypeError, IndexError):
        pass
    finish(False)
    return subpaths


def _ellipse(cx, cy, rx, ry, scale: float) -> list:
    """An ellipse as a closed list of points."""
    steps = max(8, min(MAX_CURVE_SEGMENTS, int(2 * math.pi * max(rx, ry) * scale / CURVE_STEP) + 1))
    return [(cx + rx * math.cos(2 * math.pi * i / steps), cy + ry * math.sin(2 * math.pi * i / steps))
            for i in range(steps)]


def _rounded_rect(x, y, w, h, rx, ry, scale: float) -> list:
    """A rectangle with elliptical corners as a closed list of points."""
    rx, ry = min(rx, w / 2), min(ry, h / 2)
    steps = max(2, min(64, int(math.pi / 2 * max(rx, ry) * scale / CURVE_STEP) + 1))
    out = []
    for cx, cy, start in ((x + w - rx, y + ry, -90), (x + w - rx, y + h - ry, 0), (x + rx, y + h - ry, 90),
                          (x + rx, y + ry, 180)):
        for i in range(steps + 1):
            a = math.radians(start + 90 * i / steps)
            out.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
    return out


# --- the drawer ---


class _Drawer:
    """One drawing: the canvas, the element index, the stylesheet and the clip in force."""

    def __init__(self, root, width: int, height: int, supersample: int, background):
        from PIL import Image

        self.root = root
        self.factor = supersample
        self.size = (width * supersample, height * supersample)
        self.canvas = Image.new("RGB", self.size, tuple(background))
        self.ids = {element.attrs["id"]: element for element in _walk(root) if "id" in element.attrs}
        self.rules = _stylesheet(root)
        self.painted = 0
        self.viewbox = (float(width), float(height))

    # Styles.

    def style(self, element, parent: dict) -> dict:
        """The computed properties of ``element``, given its parent's."""
        own = {name: value for name, value in parent.items() if name in INHERITED}
        own["opacity"] = "1"
        for name in INITIAL:
            if name in element.attrs:
                own[name] = element.attrs[name]
        classes = frozenset(str(element.attrs.get("class") or "").split())
        identifier = element.attrs.get("id")
        for _specificity, _order, tag, wanted, ident, declarations in self.rules:
            if tag and tag != element.tag:
                continue
            if wanted and not wanted <= classes:
                continue
            if ident and ident != identifier:
                continue
            own.update(declarations)
        own.update(_declarations(element.attrs.get("style")))
        for name, value in list(own.items()):
            if value == "inherit":
                own[name] = parent.get(name, INITIAL.get(name, ""))
        return own

    # Painting.

    def paint(self, mask, box, paint: str, alpha: float, style: dict, matrix, bounds, clip) -> None:
        """Lay a colour or a gradient through a coverage mask whose top left sits at ``box``.

        Args:
            mask: Coverage, an ``L`` image.
            box: Where the mask's top left sits on the canvas.
            paint: The ``fill`` or ``stroke`` value.
            alpha: The paint's opacity times every enclosing group's.
            style: The element's computed properties.
            matrix: The element's user space to viewport affine.
            bounds: The element's user space bounding box, for gradients in its units.
            clip: The clip in force, or ``None``.
        """
        from PIL import Image, ImageChops

        if mask is None or alpha <= 0:
            return
        if clip is not None:
            mask = ImageChops.multiply(mask, clip.crop((box[0], box[1], box[0] + mask.width, box[1] + mask.height)))
        url = _URL.search(paint)
        image = None
        if url and url.group(1) in self.ids and self.ids[url.group(1)].tag in ("linearGradient", "radialGradient"):
            image, coverage = self.gradient(self.ids[url.group(1)], box, mask.size, self.device_matrix(matrix),
                                            bounds, style)
            if image is not None and coverage is not None:
                mask = ImageChops.multiply(mask, coverage)
        if image is None:
            if url:
                paint = paint[url.end():].strip() or "none"
            colour = _colour(paint, _colour(style.get("color")) or (0, 0, 0, 1.0))
            if colour is None:
                return
            alpha *= colour[3]
            image = Image.new("RGB", mask.size, colour[:3])
        if alpha < 1:
            mask = mask.point(lambda value: int(value * alpha + 0.5))
        self.canvas.paste(image, box, mask)

    def gradient(self, element, box, size, matrix, bounds, style):
        """``(colours, coverage)`` of a gradient over a mask's box; ``(None, None)`` when it has no stops.

        The coverage is ``None`` where every stop is opaque.
        """
        import numpy as np
        from PIL import Image

        stops, chain, seen = [], element, set()
        while chain is not None and id(chain) not in seen:
            seen.add(id(chain))
            found = [child for child in chain.children if not isinstance(child, str) and child.tag == "stop"]
            if found:
                stops = found
                break
            href = chain.attrs.get("href") or chain.attrs.get("xlink:href") or ""
            chain = self.ids.get(href.lstrip("#")) if href.startswith("#") else None
        if not stops:
            return None, None
        offsets, colours = [], []
        for stop in stops:
            props = self.style(stop, style)
            offset = _opacity(stop.attrs.get("offset", "0"), 0.0)
            offsets.append(max(offsets[-1] if offsets else 0.0, offset))
            colour = _colour(props.get("stop-color", "black")) or (0, 0, 0, 0.0)
            colours.append((*colour[:3], colour[3] * _opacity(props.get("stop-opacity", "1"))))
        attrs = dict(element.attrs)
        href = attrs.get("href") or attrs.get("xlink:href") or ""
        if href.startswith("#") and href[1:] in self.ids:
            attrs = {**self.ids[href[1:]].attrs, **attrs}
        units = attrs.get("gradientUnits", "objectBoundingBox")
        local = _transform(attrs.get("gradientTransform"))
        if units == "objectBoundingBox":
            x0, y0, x1, y1 = bounds
            local = _multiply((x1 - x0 or 1e-9, 0.0, 0.0, y1 - y0 or 1e-9, x0, y0), local)
        full = _multiply(matrix, local)
        det = full[0] * full[3] - full[1] * full[2]
        if abs(det) < 1e-12:
            return None, None
        inverse = (full[3] / det, -full[1] / det, -full[2] / det, full[0] / det,
                   (full[2] * full[5] - full[3] * full[4]) / det, (full[1] * full[4] - full[0] * full[5]) / det)
        xs = np.arange(size[0], dtype=np.float32) + box[0] + 0.5
        ys = np.arange(size[1], dtype=np.float32) + box[1] + 0.5
        gx, gy = np.meshgrid(xs, ys)
        ux = inverse[0] * gx + inverse[2] * gy + inverse[4]
        uy = inverse[1] * gx + inverse[3] * gy + inverse[5]
        fraction = units == "objectBoundingBox"
        across, down = (1.0, 1.0) if fraction else self.viewbox
        diagonal = 1.0 if fraction else math.hypot(*self.viewbox) / math.sqrt(2)
        if element.tag == "linearGradient":
            x1 = _length(attrs.get("x1", "0%"), across)
            y1 = _length(attrs.get("y1", "0%"), down)
            x2 = _length(attrs.get("x2", "100%"), across)
            y2 = _length(attrs.get("y2", "0%"), down)
            dx, dy = x2 - x1, y2 - y1
            span = dx * dx + dy * dy or 1e-9
            t = ((ux - x1) * dx + (uy - y1) * dy) / span
        else:
            cx = _length(attrs.get("cx", "50%"), across)
            cy = _length(attrs.get("cy", "50%"), down)
            r = _length(attrs.get("r", "50%"), diagonal) or 1e-9
            t = np.sqrt((ux - cx) ** 2 + (uy - cy) ** 2) / r
        t = np.clip(t, 0.0, 1.0)
        table = np.asarray(colours, dtype=np.float32)
        rgba = np.stack([np.interp(t, offsets, table[:, channel]) for channel in range(4)], axis=-1)
        rgb = Image.fromarray(np.clip(rgba[..., :3] + 0.5, 0, 255).astype(np.uint8), "RGB")
        if float(table[:, 3].min()) >= 0.999:
            return rgb, None
        return rgb, Image.fromarray(np.clip(rgba[..., 3] * 255 + 0.5, 0, 255).astype(np.uint8), "L")

    def fill(self, subpaths, rule: str):
        """A coverage mask of device space subpaths, and its top left, or ``(None, None)``."""
        import numpy as np
        from PIL import Image, ImageDraw

        shapes = [points for points in subpaths if len(points) > 2]
        if not shapes:
            return None, None
        x0 = max(0, int(math.floor(min(x for points in shapes for x, _ in points))))
        y0 = max(0, int(math.floor(min(y for points in shapes for _, y in points))))
        x1 = min(self.size[0], int(math.ceil(max(x for points in shapes for x, _ in points))) + 1)
        y1 = min(self.size[1], int(math.ceil(max(y for points in shapes for _, y in points))) + 1)
        if x1 <= x0 or y1 <= y0:
            return None, None
        if len(shapes) == 1:
            mask = Image.new("L", (x1 - x0, y1 - y0), 0)
            ImageDraw.Draw(mask).polygon([(x - x0, y - y0) for x, y in shapes[0]], fill=255)
            return mask, (x0, y0)
        winding = np.zeros((y1 - y0, x1 - x0), dtype=np.int16)
        for points in shapes:
            layer = Image.new("L", (x1 - x0, y1 - y0), 0)
            ImageDraw.Draw(layer).polygon([(x - x0, y - y0) for x, y in points], fill=1)
            area = sum(points[i][0] * points[i - 1][1] - points[i - 1][0] * points[i][1] for i in range(len(points)))
            inside = np.asarray(layer, dtype=np.int16)
            winding += inside if (rule == "evenodd" or area >= 0) else -inside
        covered = (winding % 2 == 1) if rule == "evenodd" else (winding != 0)
        return Image.fromarray(covered.astype(np.uint8) * 255, "L"), (x0, y0)

    def stroke(self, subpaths, width: float, cap: str):
        """A coverage mask of device space polylines stroked ``width`` wide, and its top left."""
        from PIL import Image, ImageDraw

        lines = [(points, closed) for points, closed in subpaths if len(points) > 1]
        if not lines or width <= 0:
            return None, None
        pad = width / 2 + 2
        x0 = max(0, int(math.floor(min(x for points, _ in lines for x, _y in points) - pad)))
        y0 = max(0, int(math.floor(min(y for points, _ in lines for _x, y in points) - pad)))
        x1 = min(self.size[0], int(math.ceil(max(x for points, _ in lines for x, _y in points) + pad)) + 1)
        y1 = min(self.size[1], int(math.ceil(max(y for points, _ in lines for _x, y in points) + pad)) + 1)
        if x1 <= x0 or y1 <= y0:
            return None, None
        mask = Image.new("L", (x1 - x0, y1 - y0), 0)
        draw = ImageDraw.Draw(mask)
        thick = max(1, int(round(width)))
        level = 255 if width >= 1 else int(255 * width + 0.5)
        for points, closed in lines:
            shifted = [(x - x0, y - y0) for x, y in points]
            if closed:
                shifted.append(shifted[0])
            draw.line(shifted, fill=level, width=thick, joint="curve")
            if cap == "round" and not closed and thick > 2:
                for x, y in (shifted[0], shifted[-1]):
                    draw.ellipse((x - width / 2, y - width / 2, x + width / 2, y + width / 2), fill=level)
        return mask, (x0, y0)

    # Elements.

    def draw(self, element, parent: dict, matrix, clip, fade: float = 1.0, depth: int = 0) -> None:
        """Draw ``element`` and what it holds.

        Args:
            element: The element.
            parent: The parent's computed properties.
            matrix: The parent's user space to viewport affine.
            clip: The clip in force, or ``None``.
            fade: Every enclosing group's opacity multiplied together.
            depth: Nesting depth, raised by 64 through each ``use``.
        """
        if self.painted >= MAX_PAINTED or element.tag in UNDRAWN or depth > MAX_USE_DEPTH * 64:
            return
        self.painted += 1
        style = self.style(element, parent)
        if style.get("display") == "none":
            return
        matrix = _multiply(matrix, _transform(element.attrs.get("transform")))
        fade *= _opacity(style.get("opacity"))
        if fade <= 0:
            return
        clip = self.clip(style.get("clip-path"), matrix, clip)
        tag = element.tag
        if tag in CONTAINERS:
            if tag == "svg" and depth > 0:
                width = _length(element.attrs.get("width", "100%"), self.viewbox[0])
                height = _length(element.attrs.get("height", "100%"), self.viewbox[1])
                offset = (1.0, 0.0, 0.0, 1.0, _length(element.attrs.get("x", "0")), _length(element.attrs.get("y", "0")))
                placed, _ = _viewport(element.attrs, width, height)
                matrix = _multiply(matrix, _multiply(offset, placed))
            for child in element.children:
                if not isinstance(child, str):
                    self.draw(child, style, matrix, clip, fade, depth + 1)
            return
        if tag == "use":
            href = element.attrs.get("href") or element.attrs.get("xlink:href") or ""
            target = self.ids.get(href.lstrip("#")) if href.startswith("#") else None
            if target is None:
                return
            shift = (1.0, 0.0, 0.0, 1.0, _length(element.attrs.get("x", "0")), _length(element.attrs.get("y", "0")))
            inner = _multiply(matrix, shift)
            targets = ([child for child in target.children if not isinstance(child, str)]
                       if target.tag == "symbol" else [target])
            for child in targets:
                self.draw(child, style, inner, clip, fade, depth + 64)
            return
        if style.get("visibility") in ("hidden", "collapse"):
            return
        if tag == "text":
            self.text(element, style, matrix, clip, fade)
            return
        if tag == "image":
            self.image(element, matrix, clip, fade)
            return
        geometry = self.geometry(element, matrix)
        if geometry is None:
            return
        subpaths, bounds = geometry
        device = [([self.device(matrix, x, y) for x, y in points], closed) for points, closed in subpaths]
        fill = str(style.get("fill", "black"))
        if fill != "none" and tag != "line":
            mask, box = self.fill([points for points, _ in device], style.get("fill-rule", "nonzero"))
            self.paint(mask, box, fill, _opacity(style.get("fill-opacity")) * fade, style, matrix, bounds, clip)
        stroke = str(style.get("stroke", "none"))
        if stroke != "none":
            width = _length(style.get("stroke-width", "1"), math.hypot(*self.viewbox) / math.sqrt(2), default=1.0)
            mask, box = self.stroke(device, width * _scale_of(matrix) * self.factor, style.get("stroke-linecap", "butt"))
            self.paint(mask, box, stroke, _opacity(style.get("stroke-opacity")) * fade, style, matrix, bounds, clip)

    def device_matrix(self, matrix):
        """The affine from user units to supersampled device pixels."""
        return _multiply((self.factor, 0.0, 0.0, self.factor, 0.0, 0.0), matrix)

    def device(self, matrix, x: float, y: float) -> tuple[float, float]:
        """A user space point in supersampled device pixels."""
        px, py = _apply(matrix, x, y)
        return px * self.factor, py * self.factor

    def geometry(self, element, matrix):
        """``(subpaths, bounds)`` in user units for a shape element, or ``None``."""
        attrs = element.attrs
        scale = _scale_of(matrix) * self.factor
        vw, vh = self.viewbox
        tag = element.tag
        if tag == "path":
            subpaths = _path(attrs.get("d", ""), scale)
        elif tag == "rect":
            x, y = _length(attrs.get("x", "0"), vw), _length(attrs.get("y", "0"), vh)
            w, h = _length(attrs.get("width", "0"), vw), _length(attrs.get("height", "0"), vh)
            if w <= 0 or h <= 0:
                return None
            rx = attrs.get("rx")
            ry = attrs.get("ry")
            rx_v = _length(rx if rx is not None else ry or "0", vw)
            ry_v = _length(ry if ry is not None else rx or "0", vh)
            if rx_v > 0 and ry_v > 0:
                subpaths = [(_rounded_rect(x, y, w, h, rx_v, ry_v, scale), True)]
            else:
                subpaths = [([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], True)]
        elif tag in ("circle", "ellipse"):
            cx, cy = _length(attrs.get("cx", "0"), vw), _length(attrs.get("cy", "0"), vh)
            if tag == "circle":
                rx = ry = _length(attrs.get("r", "0"), math.hypot(vw, vh) / math.sqrt(2))
            else:
                rx, ry = _length(attrs.get("rx", "0"), vw), _length(attrs.get("ry", "0"), vh)
            if rx <= 0 or ry <= 0:
                return None
            subpaths = [(_ellipse(cx, cy, rx, ry, scale), True)]
        elif tag == "line":
            subpaths = [([(_length(attrs.get("x1", "0"), vw), _length(attrs.get("y1", "0"), vh)),
                          (_length(attrs.get("x2", "0"), vw), _length(attrs.get("y2", "0"), vh))], False)]
        elif tag in ("polyline", "polygon"):
            values = _numbers(attrs.get("points", ""))
            points = list(zip(values[0::2], values[1::2]))
            if len(points) < 2:
                return None
            subpaths = [(points, tag == "polygon")]
        else:
            return None
        every = [point for points, _ in subpaths for point in points]
        if not every:
            return None
        xs, ys = [x for x, _ in every], [y for _, y in every]
        return subpaths, (min(xs), min(ys), max(xs), max(ys))

    def clip(self, value, matrix, current):
        """The clip in force once ``clip-path`` is applied, as a full canvas mask, or ``current``."""
        from PIL import Image, ImageChops

        match = _URL.search(str(value or ""))
        if match is None or match.group(1) not in self.ids:
            return current
        element = self.ids[match.group(1)]
        if element.tag != "clipPath":
            return current
        mask = Image.new("L", self.size, 0)
        inner = _multiply(matrix, _transform(element.attrs.get("transform")))
        for child in element.children:
            if isinstance(child, str) or child.tag in UNDRAWN:
                continue
            target = child
            local = inner
            if child.tag == "use":
                href = child.attrs.get("href") or child.attrs.get("xlink:href") or ""
                target = self.ids.get(href.lstrip("#"))
                if target is None:
                    continue
                local = _multiply(inner, (1.0, 0.0, 0.0, 1.0, _length(child.attrs.get("x", "0")),
                                          _length(child.attrs.get("y", "0"))))
            local = _multiply(local, _transform(target.attrs.get("transform")))
            geometry = self.geometry(target, local)
            if geometry is None:
                continue
            device = [[self.device(local, x, y) for x, y in points] for points, _ in geometry[0]]
            rule = self.style(target, {}).get("clip-rule", "nonzero")
            part, box = self.fill(device, rule)
            if part is not None:
                mask.paste(255, box, part)
        return mask if current is None else ImageChops.multiply(mask, current)

    def text(self, element, style, matrix, clip, fade: float) -> None:
        """Draw the text of a ``<text>`` element and its ``<tspan>`` children, upright, in one font."""
        from PIL import Image, ImageDraw, ImageFont

        x = _length(element.attrs.get("x", "0"), self.viewbox[0])
        y = _length(element.attrs.get("y", "0"), self.viewbox[1])
        runs = []
        for child in element.children:
            if isinstance(child, str):
                runs.append((child, style, None, None))
            elif child.tag == "tspan":
                cx, cy = child.attrs.get("x"), child.attrs.get("y")
                runs.append((child.text(), self.style(child, style),
                             _length(cx, self.viewbox[0]) if cx else None, _length(cy, self.viewbox[1]) if cy else None))
        cursor = None
        for text, props, rx, ry in runs:
            words = " ".join(text.split())
            colour = str(props.get("fill", "black"))
            if ry is not None:
                y = ry
            if not words or colour == "none":
                continue
            size = _length(props.get("font-size", "16"), self.viewbox[1], default=16.0)
            pixels = max(1, min(4096, int(round(size * _scale_of(matrix) * self.factor))))
            try:
                font = ImageFont.load_default(size=pixels)
                left, top, right, bottom = font.getbbox(words, anchor="ls")
            except Exception as error:
                logger.debug("text was left out: no scalable font (%s)", error)
                return
            px, py = self.device(matrix, rx if rx is not None else x, y)
            if cursor is not None and rx is None:
                px = cursor
            anchor = props.get("text-anchor", "start")
            shift = -(right - left) / 2 if anchor == "middle" else -(right - left) if anchor == "end" else 0
            box = (int(px + shift + left) - 2, int(py + top) - 2)
            mask = Image.new("L", (right - left + 4, bottom - top + 4), 0)
            ImageDraw.Draw(mask).text((2 - left, 2 - top), words, fill=255, font=font, anchor="ls")
            cursor = px + shift + right
            bounds = _bounds_of(matrix, self.factor, box, mask.size)
            self.paint(mask, box, colour, _opacity(props.get("fill-opacity")) * fade, props, matrix, bounds, clip)

    def image(self, element, matrix, clip, fade: float) -> None:
        """Draw a ``data:`` URI picture into its box, upright; any other address is not read."""
        from PIL import Image, ImageChops

        href = element.attrs.get("href") or element.attrs.get("xlink:href") or ""
        if not href.startswith("data:") or "," not in href:
            return
        header, payload = href.split(",", 1)
        try:
            data = base64.b64decode(payload) if ";base64" in header else payload.encode("latin-1")
            picture = Image.open(io.BytesIO(data))
            if picture.width * picture.height > MAX_IMAGE_PIXELS:
                return
            picture = picture.convert("RGBA")
        except Exception as error:
            logger.debug("an embedded picture could not be read (%s)", error)
            return
        x = _length(element.attrs.get("x", "0"), self.viewbox[0])
        y = _length(element.attrs.get("y", "0"), self.viewbox[1])
        w = _length(element.attrs.get("width", str(picture.width)), self.viewbox[0])
        h = _length(element.attrs.get("height", str(picture.height)), self.viewbox[1])
        left, top = self.device(matrix, x, y)
        right, bottom = self.device(matrix, x + w, y + h)
        box = (int(round(min(left, right))), int(round(min(top, bottom))))
        size = (max(1, int(round(abs(right - left)))), max(1, int(round(abs(bottom - top)))))
        if size[0] * size[1] > self.size[0] * self.size[1] * 4:
            return
        picture = picture.resize(size, Image.Resampling.LANCZOS)
        mask = picture.getchannel("A")
        if clip is not None:
            mask = ImageChops.multiply(mask, clip.crop((box[0], box[1], box[0] + size[0], box[1] + size[1])))
        if fade < 1:
            mask = mask.point(lambda value: int(value * fade + 0.5))
        self.canvas.paste(picture.convert("RGB"), box, mask)


def _bounds_of(matrix, factor: int, box, size) -> tuple:
    """The user space box a device space box covers, for a gradient filling drawn text."""
    det = matrix[0] * matrix[3] - matrix[1] * matrix[2]
    if abs(det) < 1e-12:
        return 0.0, 0.0, 1.0, 1.0
    corners = []
    for px, py in ((box[0], box[1]), (box[0] + size[0], box[1] + size[1])):
        dx, dy = px / factor - matrix[4], py / factor - matrix[5]
        corners.append(((matrix[3] * dx - matrix[2] * dy) / det, (matrix[0] * dy - matrix[1] * dx) / det))
    (x0, y0), (x1, y1) = corners
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _draw(svg: str, width: int, height: int, background):
    """The picture the built-in drawer makes of ``svg``."""
    from PIL import Image

    root = svg_markup.parse(svg)
    if root is None:
        raise ValueError("the markup holds no <svg> element")
    factor = max(1, min(MAX_SUPERSAMPLE, int(math.sqrt(SUPERSAMPLED_PIXELS / (width * height)))))
    drawer = _Drawer(root, width, height, factor, background)
    placed, viewbox = _viewport(root.attrs, float(width), float(height))
    if not _numbers(root.attrs.get("viewBox")):
        own_w = _length(root.attrs.get("width"), width, default=0.0)
        own_h = _length(root.attrs.get("height"), height, default=0.0)
        if own_w > 0 and own_h > 0:
            placed, viewbox = _viewport({"viewBox": f"0 0 {own_w} {own_h}",
                                         "preserveAspectRatio": root.attrs.get("preserveAspectRatio", "")
                                         or "xMidYMid meet"}, float(width), float(height))
    drawer.viewbox = viewbox
    drawer.draw(root, dict(INITIAL), placed, None)
    picture = drawer.canvas
    if factor > 1:
        picture = picture.resize((width, height), Image.Resampling.BOX)
    return picture
