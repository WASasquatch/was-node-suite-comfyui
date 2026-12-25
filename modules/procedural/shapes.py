"""Blocks that make and measure lines and outlines."""

from __future__ import annotations

import math
import re

import torch

from .core import VALUE, Field, Outline, Points, PointSet, Shapes, as_field, sample
from .fields import hashed, rows_for

__all__ = ["ALIGNS", "FITS", "OUTLINES", "contours", "distance", "lettering", "letters_of", "outline_of", "parse_path",
           "path", "simple", "worded"]

#: Rows a shape's outline is traced at, at least.
TRACE_ROWS = 512
#: Pixels along the longer side of a page of text, at most.
PAGE_SIDE = 16384


#: Cells and levels traced at once.
TRACE_CHUNK = 2_000_000


def crossings(values, levels, aspect: float):
    """Straight pieces where a drawn value passes each level, found in one look over the values.

    Args:
        values: ``(height, width)``.
        levels: The level, or a list of evenly spaced ones.
        aspect: Canvas width over height.

    Returns:
        ``(n, 2, 2)`` positions in canvas heights, level after level.
    """
    levels = [float(levels)] if isinstance(levels, (int, float)) else [float(level) for level in levels]
    height, width = values.shape
    if min(height, width) < 2 or not levels:
        return values.new_zeros((0, 2, 2))
    corners = values[:-1, :-1], values[:-1, 1:], values[1:, 1:], values[1:, :-1]
    least = torch.minimum(torch.minimum(corners[0], corners[1]), torch.minimum(corners[2], corners[3]))
    most = torch.maximum(torch.maximum(corners[0], corners[1]), torch.maximum(corners[2], corners[3]))
    step = (levels[-1] - levels[0]) / (len(levels) - 1) if len(levels) > 1 else 1.0
    if step == 0:
        return torch.cat([crossings(values, levels[0], aspect)] * len(levels))
    # The run of levels between a cell's lowest and highest corner, a hair wide, then checked one by one.
    ends = (least - levels[0]) / step, (most - levels[0]) / step
    first = torch.ceil((torch.minimum(*ends) - 1e-3).clamp(-1, len(levels)))
    last = torch.floor((torch.maximum(*ends) + 1e-3).clamp(-1, len(levels)))
    first, last = first.clamp_min(0), last.clamp_max(len(levels) - 1)
    many = torch.nan_to_num(last - first + 1).clamp_min(0).long()
    ys, xs = torch.nonzero(many, as_tuple=True)
    if not len(ys):
        return values.new_zeros((0, 2, 2))
    many, first = many[ys, xs], first[ys, xs].long()
    held = values.new_tensor(levels)
    lines, ranks, so_far = [], [], torch.cumsum(many, 0)
    begin = 0
    while begin < len(ys):
        done = int(so_far[begin - 1]) if begin else 0
        end = max(begin + 1, int(torch.searchsorted(so_far, done + TRACE_CHUNK, right=True)))
        cells = torch.repeat_interleave(torch.arange(begin, end, device=values.device), many[begin:end])
        starts = torch.repeat_interleave(so_far[begin:end] - many[begin:end], many[begin:end])
        which = first[cells] + torch.arange(done, done + len(cells), device=values.device) - starts
        found = _pieces([corner[ys[cells], xs[cells]] - held[which] for corner in corners], xs[cells], ys[cells], which)
        lines.append(found[0])
        ranks.append(found[1])
        begin = end
    lines, ranks = torch.cat(lines), torch.cat(ranks)
    lines = lines[torch.argsort(ranks, stable=True)]
    return (lines + 0.5) * lines.new_tensor((aspect / width, 1 / height))


def _pieces(corners, xs, ys, which):
    """The pieces crossing cells, in cells, and a rank for each: its level, then its place within the level."""
    signs = sum((corner > 0).long() << bit for bit, corner in enumerate(corners))
    crossed = (signs > 0) & (signs < 15)
    a, b, c, d, signs, xs, ys, which = (each[crossed] for each in (*corners, signs, xs, ys, which))

    def between(low, high):
        gap = low - high
        return (low / torch.where(gap.abs() < 1e-12, torch.full_like(gap, 1e-12), gap)).clamp(0, 1)

    zero, one = torch.zeros_like(a), torch.ones_like(a)
    # Crossings of the top, right, bottom and left sides of each cell.
    sides = torch.stack((torch.stack((between(a, b), zero), -1), torch.stack((one, between(b, c)), -1),
                         torch.stack((between(d, c), one), -1), torch.stack((zero, between(a, d)), -1)), 1)
    first = signs.new_tensor([-1, 3, 0, 3, 1, 3, 0, 3, 2, 0, 0, 1, 3, 0, 3, -1])
    other = signs.new_tensor([-1, 0, 1, 1, 2, 0, 2, 2, 3, 2, 1, 2, 1, 1, 0, -1])
    row = torch.arange(len(signs), device=signs.device)
    pieces = [torch.stack((sides[row, first[signs]], sides[row, other[signs]]), 1)]
    corner = torch.stack((xs, ys), -1)[:, None].float()
    places, ranks = [corner], [which * 3]
    # Opposite corners alike cross twice.
    for order, (code, start, stop) in enumerate(((5, 1, 2), (10, 2, 3)), 1):
        twice = signs == code
        if bool(twice.any()):
            pieces.append(torch.stack((sides[twice, start], sides[twice, stop]), 1))
            places.append(corner[twice])
            ranks.append(which[twice] * 3 + order)
    return torch.cat([piece + at for piece, at in zip(pieces, places)]), torch.cat(ranks)


def contours(field: Field, levels=24, low=0.0, high=1.0, detail: int = 0) -> Shapes:
    """Lines joining places of equal value. Its numbers may be fields, read at the middle of the canvas.

    Args:
        field: The value.
        levels: Lines drawn, spread evenly between ``low`` and ``high``.
        low: The lowest level.
        high: The highest level.
        detail: Rows the value is drawn at first, ``0`` for the canvas height.
    """
    given = tuple(as_field(each) for each in (levels, low, high))

    def body(run):
        count, low, high = (run.number(each) for each in given)
        count = min(1000, max(1, round(count)))
        values = run.drawn(field, detail, VALUE)[..., 0]
        step = (high - low) / count
        return Outline(crossings(values, [low + step * (index + 0.5) for index in range(count)], run.aspect))

    return Shapes(body, (field, *given))


def outline_of(inside: Field, detail: int = 0) -> Shapes:
    """The edge of a value field, as a closed shape at 0.5."""
    def body(run):
        rows = int(detail) or max(TRACE_ROWS, run.height)
        return Outline(crossings(run.drawn(inside, rows, VALUE)[..., 0], 0.5, run.aspect), inside)

    made = Shapes(body, (inside,))
    made.inside = inside
    return made


def distance(shapes: Shapes) -> tuple[Field, Field]:
    """How far each position is from shapes.

    Args:
        shapes: The shapes.

    Returns:
        ``(inside, distance)``: 1 inside and 0 outside, and canvas heights from the line,
        below 0 inside.
    """
    def inside(place):
        held = shapes.now(place.run).inside
        return place.xy.new_zeros((*place.xy.shape[:-1], 1)) if held is None else held.at(place, VALUE)

    def make(run, rows):
        lines = shapes.now(run).lines
        height, width = run.size_at(rows)
        scale = 1 / height
        far = float(height + width)
        within = shapes.now(run).inside
        side = 1.0
        if within is not None:
            side = 1 - 2 * (run.drawn(within, rows, VALUE)[..., 0] > 0.5).to(torch.float32)
        # Whole pixels standing on a line, then the nearest one along columns and rows, then its line.
        marked = torch.full((height, width), far, device=run.device)
        piece = torch.zeros((height, width), dtype=torch.long, device=run.device)
        if len(lines):
            length = (lines[:, 1] - lines[:, 0]).norm(dim=-1)
            count = max(2, math.ceil(float(length.max()) / scale * 2) + 1)
            for share in torch.linspace(0, 1, min(count, 4096), device=run.device).tolist():
                spot = lines[:, 0] + (lines[:, 1] - lines[:, 0]) * share
                x = (spot[:, 0] / run.aspect * width).long().clamp(0, width - 1)
                y = (spot[:, 1] * height).long().clamp(0, height - 1)
                marked[y, x] = 0
                piece[y, x] = torch.arange(len(lines), device=run.device)
        rows_at = torch.arange(height, device=run.device, dtype=torch.float32)[:, None]
        above = rows_at - torch.cummax(torch.where(marked == 0, rows_at, rows_at.new_tensor(-far)), 0).values
        below = -rows_at - torch.cummax(torch.where(marked == 0, -rows_at, rows_at.new_tensor(-far - height)).flip(0),
                                        0).values.flip(0)
        column = torch.minimum(above, below).clamp(max=far)
        from_row = torch.where(above <= below, rows_at - column, rows_at + column).long().clamp(0, height - 1)
        column = column ** 2
        xs = torch.arange(width, device=run.device, dtype=torch.float32)
        gaps = (xs[None] - xs[:, None]) ** 2
        step = max(1, 64_000_000 // (width * width))
        nearest = [(part[:, None] + gaps[None]).min(-1) for part in column.split(step)]
        near = torch.cat([part.values for part in nearest]).sqrt() * scale
        if len(lines):
            at = torch.cat([part.indices for part in nearest])
            line = lines[piece[torch.gather(from_row, 1, at), at]]
            spots = run.grid(rows)
            start, along = line[..., 0, :], line[..., 1, :] - line[..., 0, :]
            share = ((spots - start) * along).sum(-1) / (along * along).sum(-1).clamp_min(1e-12)
            exact = (spots - start - along * share.clamp(0, 1)[..., None]).norm(dim=-1)
            near = torch.where(near < far * scale * 0.5, exact, near)
        return (near * side)[..., None]

    def drawn(run):
        return run.once(field, 1024, lambda: make(run, 1024))

    def away(place):
        raster = drawn(place.run)
        near = sample(raster, place.xy, place.run.aspect)
        # Past the canvas, the way back to it is added.
        edge = torch.stack((place.xy[..., 0].clamp(0, place.run.aspect), place.xy[..., 1].clamp(0, 1)), -1)
        beyond = (place.xy - edge).norm(dim=-1, keepdim=True)
        return near + beyond

    field = Field(VALUE, away, (shapes,), op=("away", {"draw": drawn}))
    held = getattr(shapes, "inside", None)
    field = getattr(shapes, "gap", None) or field
    return Field(VALUE, inside, (shapes,), op=None if held is None else ("read", {"field": held})), field


#: Shapes drawn from numbers.
OUTLINES = ("circle", "rectangle", "polygon", "star")


def simple(shape: str = "circle", size=0.6, stretch=1.0, sides: int = 6, rounding=0.0, turn=0.0, center_x=0.5,
           center_y=0.5) -> Shapes:
    """One circle, rectangle, polygon or star. Every measure but ``sides`` is a number or a field.

    Args:
        shape: One of :data:`OUTLINES`.
        size: Height in canvas heights.
        stretch: Width against height.
        sides: Sides of a polygon, or points of a star.
        rounding: Corner radius of a rectangle, as a share of half its height.
        turn: Degrees turned.
        center_x: Centre across the canvas, 0 to 1.
        center_y: Centre down the canvas, 0 to 1.
    """
    given = tuple(as_field(each) for each in (size, stretch, rounding, turn, center_x, center_y))

    def gap(place):
        tall, wide, round_, angle, middle_x, middle_y = (each.at(place, VALUE)[..., 0] for each in given)
        half, wide, angle = (tall / 2).clamp_min(1e-4), wide.clamp_min(1e-4), angle * (math.pi / 180)
        cos, sin = angle.cos(), angle.sin()
        x, y = place.xy[..., 0] - middle_x * place.run.aspect, place.xy[..., 1] - middle_y
        x, y = (x * cos + y * sin) / wide, y * cos - x * sin
        if shape == "circle":
            away = (x * x + y * y).sqrt() - half
        elif shape == "rectangle":
            corner = half * round_.clamp(0, 1)
            qx, qy = (x * wide).abs() - (half * wide - corner), y.abs() - (half - corner)
            away = ((qx.clamp_min(0) ** 2 + qy.clamp_min(0) ** 2).sqrt()
                    + torch.maximum(qx, qy).clamp(max=0) - corner)
        else:
            count = max(3, int(sides))
            slice_ = math.tau / count
            angle = torch.remainder(torch.atan2(x, -y) + slice_ / 2, slice_) - slice_ / 2
            radius = (x * x + y * y).sqrt()
            if shape == "polygon":
                away = radius * angle.cos() - half * math.cos(slice_ / 2)
            else:
                px, py = radius * angle.abs().sin(), radius * angle.abs().cos()
                notch = half * 0.45
                bx, by = notch * math.sin(slice_ / 2), notch * math.cos(slice_ / 2)
                away = ((by - half) * (px - 0) - bx * (py - half)) / -(bx * bx + (by - half) ** 2).sqrt()
        return away[..., None]

    def body(place):
        return (0.5 - gap(place) / place.pixel).clamp(0, 1)

    about = {"shape": shape, "sides": max(3, int(sides)), "parts": given}
    made = outline_of(Field(VALUE, body, given, op=("outline", {**about, "edge": False})))
    # Drawn from numbers, so how far its edge is needs no measuring.
    made.gap = Field(VALUE, gap, given, op=("outline", {**about, "edge": True}))
    return made


#: Places one path may pass through, and straight pieces drawn between two of them.
MOST_STOPS, PIECES = 2000, 24


def parse_path(text: str) -> list[tuple[float, float]]:
    """Places written as ``0.1, 0.7; 0.5, 0.3``, across and down the canvas from 0 to 1.

    Raises:
        ValueError: They cannot be read, or there are too few or too many.
    """
    found = []
    for part in re.split(r"[;\n]+", str(text)[:200_000]):
        numbers = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", part)
        if not part.strip():
            continue
        if len(numbers) != 2:
            raise ValueError(f"the path holds `{part.strip()[:40]}`, and each place is two numbers, as in `0.1, 0.7; 0.5, 0.3`")
        found.append((float(numbers[0]), float(numbers[1])))
    if not 2 <= len(found) <= MOST_STOPS:
        raise ValueError(f"the path passes through {len(found)} places, and it takes from 2 to {MOST_STOPS:,}")
    return found


def path(stops=None, smooth: bool = True, closed: bool = False, points: Points | None = None) -> Shapes:
    """A line through places, straight or curved.

    Args:
        stops: ``(across, down)`` pairs from 0 to 1.
        smooth: Curve through the places rather than turn at them.
        closed: Join the last to the first, and fill what is inside.
        points: Points joined in the order of their numbers, in place of ``stops``.

    Returns:
        Lines carrying ``along``, from 0 at the start to 1 at the end.
    """
    def through(run):
        if points is not None:
            held = points.now(run)
            at = held.xy[held.attrs["id"][:, 0].argsort(stable=True)]
            if len(at) > MOST_STOPS:
                raise ValueError(f"a path joins at most {MOST_STOPS:,} points, and there are {len(at):,}. Lay out fewer")
        else:
            at = torch.tensor(stops, device=run.device, dtype=torch.float32) * torch.tensor((run.aspect, 1.0), device=run.device)
        count = len(at)
        if count < 2:
            return at.new_zeros((0, 2))
        if not smooth or count < 3:
            return torch.cat((at, at[:1])) if closed else at
        index = torch.arange(count if closed else count - 1, device=run.device)

        def stop(step):
            return at[(index + step) % count] if closed else at[(index + step).clamp(0, count - 1)]

        before, start, end, after = (stop(step)[:, None] for step in (-1, 0, 1, 2))
        t = (torch.arange(PIECES, device=run.device, dtype=torch.float32) / PIECES)[None, :, None]
        curve = 0.5 * (2 * start + (end - before) * t + (2 * before - 5 * start + 4 * end - after) * t ** 2
                       + (3 * start - before - 3 * end + after) * t ** 3)
        return torch.cat((curve.reshape(-1, 2), at[:1] if closed else at[-1:]))

    def draw(run, rows):
        import numpy as np
        from PIL import Image, ImageDraw

        height, width = run.size_at(rows)
        page = Image.new("L", (width * 2, height * 2), 0)
        at = through(run) * height * 2
        if len(at) > 2:
            ImageDraw.Draw(page).polygon([tuple(each) for each in at.tolist()], fill=255)
        page = page.resize((width, height), Image.Resampling.BOX)
        return torch.from_numpy(np.asarray(page, dtype=np.float32) / 255).to(run.device)[..., None]

    def body(run):
        at = through(run)
        lines = torch.stack((at[:-1], at[1:]), 1) if len(at) > 1 else at.new_zeros((0, 2, 2))
        far = (lines[:, 1] - lines[:, 0]).norm(dim=-1)
        ends = far.cumsum(0)
        along = (ends - far / 2) / ends[-1:].clamp_min(1e-9) if len(far) else far
        return Outline(lines, inside, {"along": along[:, None]})

    inside = None
    if closed:
        inside = Field(VALUE, lambda place: sample(place.run.once(inside, rows_for(place), lambda: draw(place.run, rows_for(place))),
                                                   place.xy, place.run.aspect, "empty"), (points,),
                       op=("raster", {"draw": lambda run: run.once(inside, run.height, lambda: draw(run, run.height)), "edge": "empty"}))
    made = Shapes(body, (points, inside))
    if closed:
        made.inside = inside
    return made


#: Where a line of text starts from.
ALIGNS = ("center", "left", "right")

#: Ways text is made to fit a width.
FITS = ("off", "shrink", "fill")

#: A number asked for inside text.
_NUMBER = re.compile(r"\{value(?::(clock|0?\d{0,2},?(?:\.\d)?[fd%]?))?\}")


def worded(text: str, number: float) -> str:
    """Text with ``{value}`` replaced by a number, as ``{value:.1f}``, ``{value:,}``, ``{value:%}`` or ``{value:clock}``."""
    def put(found):
        how = found.group(1) or ""
        if how == "clock":
            whole = max(0, int(number))
            return f"{whole // 60}:{whole % 60:02d}"
        if how.endswith("d"):
            return format(round(number), how)
        return format(number, how if how.endswith(("f", "%")) and "." in how else
                      how[:-1] + ".0" + how[-1] if how.endswith(("f", "%")) else how + ("f" if "." in how else ".0f"))

    return _NUMBER.sub(put, str(text)) if "{value" in str(text) else str(text)


class Letters:
    """Lines of text laid out on a canvas.

    Args:
        text: The words, one line per line. ``{value}`` is replaced by ``value``.
        typeface: Given a pixel size, answers a PIL font.
        size: Height of one line, in canvas heights.
        center_x: Where lines are aligned to across the canvas, 0 to 1.
        center_y: Centre down the canvas, 0 to 1.
        line_spacing: Distance between lines, against the line height.
        align: One of :data:`ALIGNS`.
        fit: One of :data:`FITS`: ``shrink`` keeps the longest line within ``width``, and ``fill`` sizes each line to it.
        width: Share of the canvas the text is fitted to.
        value: The number put in place of ``{value}``.

    The numbers may be fields, read at the middle of the canvas.
    """

    #: Pixel size letters are measured at.
    MEASURED = 256

    def __init__(self, text: str, typeface, size=0.3, center_x=0.5, center_y=0.5, line_spacing: float = 1.0,
                 align: str = "center", fit: str = "off", width=0.9, value=0.0):
        self.text, self.typeface, self.line_spacing = str(text), typeface, float(line_spacing)
        self.align, self.fit = align, fit
        self.parents = tuple(as_field(each) for each in (size, center_x, center_y, width, value))
        self.widths: dict = {}
        self.last = (None, None)

    def across(self, line: str) -> float:
        """A line's width against its height."""
        if line not in self.widths:
            if len(self.widths) > 4096:
                self.widths.clear()
            self.widths[line] = float(self.typeface(self.MEASURED).getlength(line)) / self.MEASURED
        return self.widths[line]

    def laid(self, run) -> list[tuple]:
        """``(line, size, left, middle)`` of every line in canvas heights."""
        size, center_x, center_y, width, value = (run.number(each) for each in self.parents)
        size, room = min(4.0, max(0.002, size)), max(0.01, width) * run.aspect
        lines = worded(self.text, value).split("\n")
        wide = [self.across(line) for line in lines]
        if self.fit == "fill":
            sizes = [min(4.0, room / each) if each > 1e-3 else size for each in wide]
        else:
            share = min(1.0, room / max(1e-6, size * max(wide))) if self.fit == "shrink" else 1.0
            sizes = [size * share] * len(lines)
        # Each line is set below the one before by the mean of their heights.
        middles = [0.0]
        for above, below in zip(sizes, sizes[1:]):
            middles.append(middles[-1] + (above + below) / 2 * self.line_spacing)
        lift = center_y - (middles[0] - sizes[0] / 2 + middles[-1] + sizes[-1] / 2) / 2
        back = {"center": 0.5, "left": 0.0, "right": 1.0}[self.align]
        return [(line, tall, center_x * run.aspect - each * tall * back, middle + lift)
                for line, tall, each, middle in zip(lines, sizes, wide, middles)]

    def page(self, run) -> tuple[float, float, float, float]:
        """``(left, top, width, height)`` drawn, in canvas heights: the canvas, or every line where one runs past it."""
        lines = [(tall, left, middle, self.across(line) * tall) for line, tall, left, middle in self.laid(run) if line.strip()]
        if not lines:
            return 0.0, 0.0, run.aspect, 1.0
        # Letters reach a little past their own line.
        left = min(start - tall * 0.3 for tall, start, _, _ in lines)
        right = max(start + long + tall * 0.3 for tall, start, _, long in lines)
        top = min(middle - tall * 0.8 for tall, _, middle, _ in lines)
        low = max(middle + tall * 0.8 for tall, _, middle, _ in lines)
        past = any(start < 0 or start + long > run.aspect or middle - tall * 0.4 < 0 or middle + tall * 0.4 > 1
                   for tall, start, middle, long in lines)
        return (left, top, right - left, low - top) if past else (0.0, 0.0, run.aspect, 1.0)

    def draw(self, run, rows: int):
        """``(height, width, 1)`` coverage of the page, at the detail of a canvas so many pixels high."""
        import numpy as np
        from PIL import Image, ImageDraw

        x, y, wide, high = self.page(run)
        rows = min(rows, PAGE_SIDE / max(wide, high))
        size = max(1, round(wide * rows)), max(1, round(high * rows))
        marks = [(line, max(1, round(tall * rows)), round((left - x) * rows, 3), round((middle - y) * rows, 3))
                 for line, tall, left, middle in self.laid(run) if line.strip()]
        # Text that only moves is drawn once.
        if self.last[0] != (size, marks, run.device):
            page = Image.new("L", size, 0)
            pen = ImageDraw.Draw(page)
            for line, tall, left, middle in marks:
                pen.text((left, middle), line, fill=255, font=self.typeface(tall), anchor="lm")
            self.last = (size, marks, run.device), torch.from_numpy(np.asarray(page, dtype=np.float32) / 255).to(run.device)[..., None]
        return self.last[1]


def lettering(text, typeface=None, size=0.3, center_x=0.5, center_y=0.5, line_spacing: float = 1.0) -> Shapes:
    """Text as shapes. ``text`` is :class:`Letters`, or words with the rest of what it takes."""
    laid = text if isinstance(text, Letters) else Letters(text, typeface, size, center_x, center_y, line_spacing)

    def page(run):
        return run.once(field, "page", lambda: laid.page(run))

    def body(place):
        rows = max(TRACE_ROWS, min(4096, rows_for(place)))
        x, y, wide, high = page(place.run)
        spot = torch.stack(((place.xy[..., 0] - x) / high, (place.xy[..., 1] - y) / high), -1)
        return sample(place.run.once(field, ("page", rows), lambda: laid.draw(place.run, rows)), spot, wide / high, "empty")

    def drawn(run):
        rows = max(TRACE_ROWS, min(4096, run.height))
        return run.once(field, ("page", rows), lambda: laid.draw(run, rows))

    field = Field(VALUE, body, laid.parents, op=("raster", {"draw": drawn, "edge": "empty", "page": page}))
    return outline_of(field)


def letters_of(laid: Letters) -> Points:
    """A point at the middle of every letter.

    Args:
        laid: The text.

    Returns:
        Points carrying ``letter`` (its number in Unicode), ``spacing`` (its size), ``line``, ``word`` and ``share`` (0 for
        the first letter and 1 for the last).
    """
    def body(run):
        spots, codes, sizes, rows, words, word = [], [], [], [], [], -1
        for number, (line, tall, left, middle) in enumerate(laid.laid(run)):
            apart = True
            for index, letter in enumerate(line):
                if letter.isspace():
                    apart = True
                    continue
                word, apart = word + apart, False
                end = laid.across(line[:index + 1])
                spots.append((left + (end - laid.across(letter) / 2) * tall, middle))
                codes.append(ord(letter))
                sizes.append(tall)
                rows.append(number)
                words.append(word)
        count = len(spots)
        xy = torch.tensor(spots, device=run.device, dtype=torch.float32).reshape(count, 2)

        def one(values):
            return torch.tensor(values, device=run.device, dtype=torch.float32).reshape(count, 1)

        numbers = torch.arange(count, device=run.device)
        return PointSet(xy, {"spacing": one(sizes), "letter": one(codes), "line": one(rows), "word": one(words),
                             "share": one([index / max(1, count - 1) for index in range(count)]),
                             "random": hashed(numbers, seed=5)[:, None]})

    return Points(body, laid.parents)
