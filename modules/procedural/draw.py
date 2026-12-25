"""Blocks that draw points and shapes as colour, and the drawing of a whole clip."""

from __future__ import annotations

import math

import torch

from .core import COLOR, VALUE, Field, Place, Points, Run, Shapes, encode, sample
from .fields import rows_for
from .points import place_of

__all__ = ["JOINS", "MARKS", "CLEAR", "RENDER_BYTES", "Seams", "seams_of", "finished", "frames_of", "letters", "marks", "render", "strokes"]

#: Working memory asked for each pixel of a canvas.
RENDER_BYTES = 700

#: Marks drawn at a point.
MARKS = ("circle", "square", "line", "cross", "plus", "ring", "triangle", "letters", "picture")

#: Ways marks that meet are joined.
JOINS = ("cover", "add", "in order")

#: Mark pixels worked on at once.
BATCH = 12_000_000

#: Space round a letter that carries its own size, against that size.
ROOM = 1.6

#: Largest mark, in pixels across.
WIDEST = 4096


def _coverage(mark: str, x, y, radius, thin):
    """How much of each pixel a mark covers.

    Args:
        mark: One of :data:`MARKS` drawn from numbers.
        x: Pixels right of the centre, turned with the mark.
        y: Pixels below the centre.
        radius: Half the mark's width in pixels.
        thin: Half its line width in pixels.
    """
    if mark == "circle":
        away = (x * x + y * y).sqrt() - radius
    elif mark == "square":
        away = torch.maximum(x.abs(), y.abs()) - radius
    elif mark == "ring":
        away = ((x * x + y * y).sqrt() - (radius - thin)).abs() - thin
    elif mark == "triangle":
        away = torch.maximum(y - radius * 0.5, x.abs() * 0.8660254 - y * 0.5 - radius * 0.5)
    else:
        if mark == "cross":
            x, y = (x + y) * 0.70710678, (y - x) * 0.70710678
            radius = radius * 1.25
        away = torch.maximum(x.abs() - radius, y.abs() - thin)
        if mark != "line":
            away = torch.minimum(away, torch.maximum(y.abs() - radius, x.abs() - thin))
    return (0.5 - away).clamp(0, 1)


class _Sheet:
    """Marks gathered onto one canvas.

    Marks that meet cover each other as sheets of film would, or each lies over those before it where ``ordered``.
    """

    def __init__(self, height: int, width: int, device, ordered: bool = False):
        self.height, self.width = height, width
        self.laid = [] if ordered else None
        self.paint = torch.zeros(height * width, 3, device=device)
        self.weight = torch.zeros(height * width, device=device)
        self.clear = torch.zeros(height * width, device=device)

    def add(self, column, row, cover, color, order=None):
        """Lay down pixels.

        Args:
            order: ``int64`` place in the pile of each, where the sheet is ordered.
            column: ``int64`` pixel columns.
            row: ``int64`` pixel rows.
            cover: Coverage of each pixel, 0 to 1.
            color: ``(..., 4)`` premultiplied colour.
        """
        seen = (cover > 0) & (column >= 0) & (column < self.width) & (row >= 0) & (row < self.height)
        spot = (row * self.width + column)[seen]
        cover, color = cover[seen], color[seen]
        if self.laid is not None:
            self.laid.append((spot, order.expand_as(seen)[seen], color * cover[:, None]))
            return
        self.paint.index_add_(0, spot, color[:, :3] * cover[:, None])
        alpha = color[:, 3] * cover
        self.weight.index_add_(0, spot, alpha)
        self.clear.index_add_(0, spot, torch.log1p(-alpha.clamp(0, 0.9999)))

    def picture(self, join: str):
        """``(height, width, 4)`` premultiplied colour."""
        if self.laid is not None:
            return self.piled()
        alpha = 1 - torch.exp(self.clear)
        alpha = torch.where(alpha > 0.9995, torch.ones_like(alpha), alpha)
        paint = self.paint
        if join != "add":
            paint = paint / self.weight.clamp_min(1e-6)[:, None] * alpha[:, None]
        return torch.cat((paint, alpha[:, None]), -1).reshape(self.height, self.width, 4)

    def piled(self):
        """The marks laid one over another."""
        made = torch.zeros(self.height * self.width, 4, device=self.paint.device)
        if self.laid:
            spot, order, color = (torch.cat(each) for each in zip(*self.laid))
            order = torch.argsort(spot * (int(order.max()) + 1) + order)
            spot, color = spot[order], color[order]
            clear = torch.log1p(-color[:, 3].clamp(0, 0.999999)).double()
            total = clear.cumsum(0)
            last = torch.nonzero(torch.cat((spot[1:] != spot[:-1], spot.new_ones(1, dtype=torch.bool))))[:, 0]
            pile = torch.searchsorted(last, torch.arange(len(spot), device=spot.device))
            # Each shows through all that is laid on it afterwards.
            made.index_add_(0, spot, color * torch.exp(total[last[pile]] - total).float()[:, None])
        return made.reshape(self.height, self.width, 4)


def letters(text: str, typeface, cell: int, device, room: float = 1.0):
    """Each letter of a text drawn in its own square cell.

    Args:
        text: The letters.
        typeface: Given a pixel size, answers a PIL font.
        cell: Pixels across one cell.
        device: Where the cells are placed.
        room: The cell's width against the letters' own size.

    Returns:
        ``(letters, cell, cell)`` coverage.
    """
    import numpy as np
    from PIL import Image, ImageDraw

    font = typeface(max(1, round(cell / room)))
    drawn = []
    for letter in text:
        page = Image.new("L", (cell, cell), 0)
        ImageDraw.Draw(page).text((cell / 2, cell / 2), letter, fill=255, font=font, anchor="mm")
        drawn.append(np.asarray(page, dtype=np.float32) / 255)
    return torch.from_numpy(np.stack(drawn)).to(device)


def spelled(held, text: str, choice):
    """Which letter each point draws.

    Args:
        held: The points. Those of a text carry their own ``letter``.
        text: The letters to choose from, spelled out along the points.
        choice: ``(n,)`` from 0 for the first letter to 1 for the last, or ``None``.

    Returns:
        ``(letters, which, room)``: the letters drawn, ``(n,)`` places among them, and the space round each.
    """
    if choice is None and "letter" in held.attrs:
        codes, which = held.attrs["letter"][:, 0].long().unique(return_inverse=True)
        return "".join(chr(code) for code in codes.tolist()), which, ROOM
    if not text.strip():
        raise ValueError("the letters to draw are empty. Write them in text")
    which = held.attrs["id"][:, 0].long() % len(text) if choice is None else \
        (choice.clamp(0, 1) * (len(text) - 1)).round().long()
    return text, which, 1.0


def stacked(held, join: str):
    """Points in the order their marks are laid down, the farthest first where they stand in space."""
    if join != "in order" or "depth" not in held.attrs or not len(held):
        return held
    return held.kept(held.attrs["depth"][:, 0].argsort(descending=True, stable=True))


def marks(points: Points, mark: str, size: Field, color: Field, angle: Field, thickness: Field,
          join: str = "cover", text: str = "", choice: Field | None = None, typeface=None,
          inner: Field | None = None) -> Field:
    """A mark drawn at every point.

    Args:
        points: The points.
        mark: One of :data:`MARKS`.
        size: Width of each mark, 1 filling the space between points.
        color: Colour of each mark.
        angle: Turns each mark is rotated, 1 being all the way round.
        thickness: Line width, as a share of the mark's width.
        join: One of :data:`JOINS`.
        text: The letters drawn by ``letters``.
        choice: Which letter each point draws, 0 the first and 1 the last, or ``None`` for the letters the points
            carry, or the text spelled out along them.
        typeface: Given a pixel size, answers a PIL font.
        inner: The field drawn by ``picture``, its whole canvas inside each mark.

    Returns:
        A colour field, clear between the marks.
    """
    parents = (points, size, color, angle, thickness, choice, inner)

    def make(run, rows):
        height, width = run.size_at(rows)
        sheet = _Sheet(height, width, run.device, join == "in order")
        held = stacked(points.now(run), join)
        if not len(held):
            return sheet.picture(join)
        place = place_of(run, held)
        radius = (size.at(place, VALUE)[:, 0] * held.attrs["spacing"][:, 0] * height / 2).expand(len(held))
        paint = color.at(place, COLOR).expand(len(held), 4)
        turned = (angle.at(place, VALUE)[:, 0] * math.tau).expand(len(held))
        thin = (thickness.at(place, VALUE)[:, 0].expand(len(held)) * radius).clamp_min(0.25)
        # Marks thinner than a pixel fade instead of vanishing.
        faint = (radius * 2).clamp(0, 1) ** 2
        radius = radius.clamp(0, WIDEST / 2)
        which, room = None, 1.0
        if mark == "letters":
            glyphs, which, room = spelled(held, text, None if choice is None else choice.at(place, VALUE)[:, 0].expand(len(held)))
        spread = 1.0 if mark in ("circle", "ring") else 1.42 * room
        reach = (radius.clamp_min(0.5) * spread + 1).ceil()
        bucket = torch.log2(reach).mul(2).ceil().long()
        for group in bucket.unique().tolist():
            chosen = torch.nonzero((bucket == group) & (faint > 1e-4))[:, 0]
            if not len(chosen):
                continue
            side = int(reach[chosen].max()) * 2 + 1
            sheet_of = None
            if mark == "letters":
                sheet_of = letters(glyphs, typeface, max(4, round(float(radius[chosen].max()) * 2 * room)), run.device, room)
            steps = torch.arange(side, device=run.device) - side // 2
            gy, gx = torch.meshgrid(steps, steps, indexing="ij")
            for part in chosen.split(max(1, BATCH // (side * side))):
                spot = held.xy[part] * height
                base = spot.floor()
                column = base[:, 0, None, None].long() + gx
                row = base[:, 1, None, None].long() + gy
                dx = column + 0.5 - spot[:, 0, None, None]
                dy = row + 0.5 - spot[:, 1, None, None]
                cos, sin = turned[part].cos()[:, None, None], turned[part].sin()[:, None, None]
                x, y = dx * cos + dy * sin, dy * cos - dx * sin
                r = radius[part].clamp_min(0.5)[:, None, None]
                tint = paint[part][:, None, None].expand(-1, side, side, 4)
                if mark == "letters":
                    cell = sheet_of.shape[-1]
                    u = ((x / r / room + 1) / 2 * cell - 0.5)
                    v = ((y / r / room + 1) / 2 * cell - 0.5)
                    cover = _letter_cover(sheet_of, which[part], u, v, cell)
                elif mark == "picture":
                    spots = torch.stack(((x / r + 1) / 2 * run.aspect, (y / r + 1) / 2), -1)
                    attrs = {name: values[part][:, None, None].expand(-1, side, side, -1)
                             for name, values in held.attrs.items()}
                    inside = Place(run, spots, float(1 / (2 * r).max()), attrs)
                    tint = inner.at(inside, COLOR) * tint[..., 3:] if inner is not None else tint
                    cover = _coverage("square", x, y, r, r)
                else:
                    cover = _coverage(mark, x, y, r, thin[part][:, None, None])
                sheet.add(column, row, cover * faint[part][:, None, None], tint, part[:, None, None])
        return sheet.picture(join)

    def body(place):
        rows = rows_for(place)
        return sample(place.run.once(field, rows, lambda: make(place.run, rows)), place.xy, place.run.aspect, "empty")

    field = Field(COLOR, body, parents, op=("marks", {
        "points": points, "mark": mark, "size": size, "color": color, "angle": angle, "thickness": thickness,
        "join": join, "text": text, "choice": choice, "typeface": typeface, "inner": inner,
        "draw": lambda run: run.once(field, run.height, lambda: make(run, run.height))}))
    return field


def _letter_cover(sheet, which, u, v, cell):
    u0, v0 = u.floor(), v.floor()
    fu, fv = u - u0, v - v0
    total = torch.zeros_like(u)
    for dv in (0, 1):
        for du in (0, 1):
            cu, cv = (u0 + du).long(), (v0 + dv).long()
            held = (cu >= 0) & (cu < cell) & (cv >= 0) & (cv < cell)
            value = sheet[which[:, None, None], cv.clamp(0, cell - 1), cu.clamp(0, cell - 1)] * held
            total = total + value * (fu if du else 1 - fu) * (fv if dv else 1 - fv)
    return total


def strokes(shapes: Shapes, width: Field, color: Field, fill: Field | None = None) -> Field:
    """Shapes drawn as lines whose width may vary along them.

    Args:
        shapes: The shapes.
        width: Line width in canvas heights, read along the line.
        color: Line colour, read along the line.
        fill: Colour inside closed shapes, or ``None`` for lines alone.
    """
    def make(run, rows):
        height, wide = run.size_at(rows)
        cover = torch.zeros(height * wide, device=run.device)
        paint = torch.zeros(height * wide, 3, device=run.device)
        weight = torch.zeros(height * wide, device=run.device)
        lines, carried = shapes.now(run).lines, shapes.now(run).attrs
        if len(lines):
            # A round nib is set down twice a pixel along every piece.
            counts = ((lines[:, 1] - lines[:, 0]).norm(dim=-1) * height * 2).ceil().clamp(1, 1 << 20).long()
            piece = torch.repeat_interleave(torch.arange(len(lines), device=run.device), counts)
            first = torch.cumsum(counts, 0) - counts
            share = ((torch.arange(len(piece), device=run.device) - first[piece]) + 0.5) / counts[piece]
            spots = lines[piece, 0] + (lines[piece, 1] - lines[piece, 0]) * share[:, None]
            place = Place(run, spots, 1 / height, {name: values[piece] for name, values in carried.items()})
            radius = (width.at(place, VALUE)[:, 0] * height / 2).expand(len(spots)).clamp(0, WIDEST / 2)
            tint = color.at(place, COLOR).expand(len(spots), 4)
            reach = (radius + 1).ceil()
            bucket = torch.log2(reach).mul(2).ceil().long()
            for group in bucket.unique().tolist():
                chosen = torch.nonzero((bucket == group) & (radius > 0.01))[:, 0]
                if not len(chosen):
                    continue
                side = int(reach[chosen].max()) * 2 + 1
                steps = torch.arange(side, device=run.device) - side // 2
                gy, gx = torch.meshgrid(steps, steps, indexing="ij")
                for part in chosen.split(max(1, BATCH // (side * side))):
                    spot = spots[part] * height
                    column = spot[:, 0, None, None].floor().long() + gx
                    row = spot[:, 1, None, None].floor().long() + gy
                    away = ((column + 0.5 - spot[:, 0, None, None]) ** 2
                            + (row + 0.5 - spot[:, 1, None, None]) ** 2).sqrt()
                    r = radius[part][:, None, None]
                    # A line thinner than a pixel is a faint one.
                    held = (r.clamp_min(0.5) + 0.5 - away).clamp(0, 1) * (r * 2).clamp(max=1)
                    seen = (held > 0) & (column >= 0) & (column < wide) & (row >= 0) & (row < height)
                    index = (row * wide + column)[seen]
                    held = held[seen]
                    cover.scatter_reduce_(0, index, held, "amax")
                    ink = tint[part][:, None, None].expand(-1, side, side, 4)[seen]
                    paint.index_add_(0, index, ink[:, :3] * held[:, None])
                    weight.index_add_(0, index, ink[:, 3] * held)
        rgb = paint / weight.clamp_min(1e-6)[:, None] * cover[:, None]
        return torch.cat((rgb, cover[:, None]), -1).reshape(height, wide, 4)

    def body(place):
        rows = rows_for(place)
        lines = sample(place.run.once(field, rows, lambda: make(place.run, rows)), place.xy, place.run.aspect, "empty")
        inside = shapes.now(place.run).inside if fill is not None else None
        if inside is None:
            return lines
        return lines + fill.at(place, COLOR) * inside.at(place, VALUE) * (1 - lines[..., 3:])

    field = Field(COLOR, body, (shapes, width, color, fill),
                  op=("strokes", {"shapes": shapes, "width": width, "color": color, "fill": fill}))
    return field


def frames_of(audio, fps: float) -> int:
    """Frames a clip needs to last as long as an ``AUDIO``."""
    return max(1, round(audio["waveform"].shape[-1] / audio["sample_rate"] * float(fps)))


#: Backgrounds that leave a picture's own colour alone, to be laid over something else with its mask.
CLEAR = ("clear", "none", "transparent")


def finished(field: Field, background: Field | None) -> Field:
    """A field as picture codes and its coverage, over a background or in its own full colour."""
    def body(place):
        drawn = field.at(place, COLOR)
        alpha = drawn[..., 3:].clamp(0, 1)
        if background is None:
            return torch.cat((encode(drawn[..., :3] / alpha.clamp_min(1e-4)).clamp(0, 1), alpha), -1)
        whole = drawn[..., :3] + background.at(place, COLOR)[..., :3] * (1 - alpha)
        return torch.cat((encode(whole).clamp(0, 1), alpha), -1)

    return Field(COLOR, body, (field, background), op=("finished", {"field": field, "background": background}))


class Seams:
    """How a picture drawn past its ends is melted into its own beginning, across, down and in time.

    Args:
        across: Pixels melted from side to side, 0 to leave the sides alone.
        down: Pixels melted from top to bottom.
        time: Frames melted from the end into the beginning.
    """

    def __init__(self, across: int = 0, down: int = 0, time: int = 0):
        self.across, self.down, self.time = max(0, int(across)), max(0, int(down)), max(0, int(time))

    @staticmethod
    def shares(count: int, device=None):
        """How much of the beginning shows at each step into a melt."""
        steps = (torch.arange(count, device=device, dtype=torch.float32) + 0.5) / max(1, count)
        return steps * steps * (3 - 2 * steps)

    def sides(self, drawn):
        """``(height, width, channels)`` with what runs past the sides melted in, and cut off."""
        for size, axis in ((self.across, 1), (self.down, 0)):
            if not size:
                continue
            whole = drawn.shape[axis] - size
            share = self.shares(size, drawn.device).view(*((1, -1, 1) if axis == 1 else (-1, 1, 1)))
            first, past = drawn.narrow(axis, 0, size), drawn.narrow(axis, whole, size)
            drawn = torch.cat((past + (first - past) * share, drawn.narrow(axis, size, whole - size)), axis)
        return drawn


def seams_of(width: int, height: int, frames: int, fps: float, loop: float, tile: str, blend: float) -> Seams:
    """The seams a render asks for.

    Args:
        width: Pixels across.
        height: Pixels down.
        frames: Frames in the clip.
        fps: Frames a second.
        loop: Seconds melted from the end into the beginning.
        tile: ``off``, ``across``, ``down`` or ``both``.
        blend: Share of the picture its edges are melted over.
    """
    return Seams(round(width * blend) if tile in ("across", "both") else 0,
                 round(height * blend) if tile in ("down", "both") else 0,
                 min(frames // 2, round(loop * fps)) if frames > 1 else 0)


def render(field: Field, width: int, height: int, frames: int, fps: float, background: Field, device,
           start: int = 0, store=None, step=None, seams: Seams | None = None):
    """A field drawn as finished frames.

    Args:
        field: What is drawn.
        width: Pixels across.
        height: Pixels down.
        frames: Frames in the clip.
        fps: Frames a second.
        background: Colour behind whatever is clear, or ``None`` to leave the colour as it is.
        device: Where the work runs.
        start: The first frame's number.
        store: Given a shape, answers the tensor frames are written to.
        step: Called after each frame.
        seams: How it is joined to itself, or ``None``.

    Returns:
        ``(frames, coverage)``: ``(n, height, width, 3)`` picture codes and ``(n, height, width)``.
    """
    seams = seams or Seams()
    run = Run(width + seams.across, height + seams.down, start + frames, fps, device)
    run.shaders = True
    done = finished(field, background)
    made = store or torch.zeros
    out, cover = made((frames, height, width, 3)), made((frames, height, width))
    with torch.inference_mode():
        fade = seams.shares(seams.time).tolist()
        for index in range(frames + seams.time):
            run.seek(start + index)
            drawn = seams.sides(run.shown(done))
            if index < frames:
                out[index].copy_(drawn[..., :3])
                cover[index].copy_(drawn[..., 3])
            else:
                # Past the end, the clip goes on into its own beginning.
                early, share = index - frames, fade[index - frames]
                drawn = drawn.to(out.device)
                out[early].copy_(drawn[..., :3] + (out[early] - drawn[..., :3]) * share)
                cover[early].copy_(drawn[..., 3] + (cover[early] - drawn[..., 3]) * share)
            if step is not None:
                step()
    return out, cover
