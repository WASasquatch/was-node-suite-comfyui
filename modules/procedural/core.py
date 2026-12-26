"""The data procedural nodes pass along, and the run that evaluates it.

A field answers ``(..., channels)`` at any ``x`` across, ``y`` down and ``z`` into the picture, 0 on the
canvas. Colour is linear, premultiplied RGBA.
"""

from __future__ import annotations

import functools
import itertools
import math

import torch
import torch.nn.functional as F

__all__ = [
    "CHANNELS", "COLOR", "Field", "Outline", "PointSet", "Points", "Place", "Run", "Shapes", "Slot",
    "VALUE", "VECTOR", "as_field", "constant", "convert", "decode", "encode", "picture", "sample", "way",
]

VALUE = "value"
VECTOR = "vector"
COLOR = "color"

#: Channels each kind of field carries.
CHANNELS = {VALUE: 1, VECTOR: 3, COLOR: 4}

#: Weights of linear red, green and blue in brightness.
LUMA = (0.2126, 0.7152, 0.0722)

#: Positions evaluated at once when a field is drawn over a canvas.
STRIP = 4_194_304


def decode(codes):
    """sRGB picture codes to linear light."""
    return torch.where(codes <= 0.04045, codes / 12.92, ((codes.clamp_min(0) + 0.055) / 1.055) ** 2.4)


def encode(light):
    """Linear light to sRGB picture codes."""
    return torch.where(light <= 0.0031308, light * 12.92, 1.055 * light.clamp_min(1e-8) ** (1 / 2.4) - 0.055)


def way(x, y, z=None):
    """Parts of one shape as directions ``(..., 3)``. Without ``z`` they lie flat."""
    return torch.stack((x, y, torch.zeros_like(x) if z is None else z), -1)


def convert(values, kind: str, wanted: str):
    """Values of one kind read as another.

    Args:
        values: ``(..., channels)`` of ``kind``.
        kind: The kind they are.
        wanted: The kind to answer.

    Returns:
        ``(..., channels)`` of ``wanted``. A colour reads as its brightness in picture codes, a
        direction as its length.
    """
    if kind == wanted:
        return values
    if wanted == VALUE:
        if kind == VECTOR:
            return values.norm(dim=-1, keepdim=True)
        return encode((values[..., :3] * values.new_tensor(LUMA)).sum(-1, keepdim=True))
    if wanted == VECTOR:
        return way(values[..., 0], values[..., 0] if kind == VALUE else values[..., 1])
    if kind == VECTOR:
        values = values * 0.5 + 0.5
    else:
        values = values.expand(*values.shape[:-1], 3)
    return torch.cat((decode(values), torch.ones_like(values[..., :1])), -1)


class Slot:
    """The remembered value of one loop, filled in while it runs.

    Attributes:
        initial: The field or points it starts from.
        detail: Rows a remembered field is held at, ``0`` for the canvas height.
    """

    _order = itertools.count()

    def __init__(self, initial, detail: int = 0):
        self.initial, self.detail, self.order = initial, int(detail), next(Slot._order)


class _Lazy:
    """Something evaluated during a run.

    Attributes:
        parents: What it is worked out from.
        slots: The loops it depends on.
        timed: Whether it may differ from frame to frame.
    """

    def __init__(self, body, parents=(), slots=(), timed: bool = False):
        self.body = body
        parents = self.parents = tuple(parent for parent in parents if parent is not None)
        self.slots = frozenset(slots).union(*(parent.slots for parent in parents))
        self.timed = bool(timed) or any(parent.timed for parent in parents)


class Field(_Lazy):
    """A value, direction or colour at every position and moment.

    Attributes:
        kind: :data:`VALUE`, :data:`VECTOR` or :data:`COLOR`.
        body: Given a :class:`Place`, answers ``(..., channels)``.
        even: Whether it is the same at every position of a frame.
        op: ``(name, parts)`` telling a shader how to write it, or ``None``.
    """

    def __init__(self, kind: str, body, parents=(), slots=(), timed: bool = False, plain: bool = False, op=None):
        """``plain`` marks a field worked out from its parents and the clock alone, wherever it is read."""
        super().__init__(body, parents, slots, timed)
        self.kind, self.op = kind, op
        self.even = plain and not self.slots and all(getattr(parent, "even", False) for parent in parents
                                                     if parent is not None)

    def at(self, place: "Place", kind: str | None = None):
        """The field at a set of positions.

        Args:
            place: Where to evaluate it.
            kind: The kind to answer, or ``None`` for its own.

        Returns:
            ``(..., channels)``.
        """
        held = place.memo.get(self)
        if held is None and self.even:
            held = place.memo[self] = place.run.level(self).expand(*place.xy.shape[:-1], CHANNELS[self.kind])
        elif held is None:
            held = place.memo[self] = self.body(place)
        return convert(held, self.kind, kind or self.kind)


class PointSet:
    """Points at one moment.

    Attributes:
        xy: ``(n, 2)`` positions.
        attrs: Name to ``(n, channels)``. ``id`` and ``spacing`` are always present.
    """

    def __init__(self, xy, attrs: dict | None = None):
        self.xy = xy
        self.attrs = dict(attrs or {})
        count = xy.shape[0]
        self.attrs.setdefault("id", torch.arange(count, device=xy.device, dtype=torch.float32)[:, None])
        self.attrs.setdefault("spacing", xy.new_full((count, 1), 0.02))

    def __len__(self) -> int:
        return int(self.xy.shape[0])

    def moved(self, xy) -> "PointSet":
        """The same points at other positions."""
        return PointSet(xy, self.attrs)

    def having(self, name: str, values) -> "PointSet":
        """The same points with one attribute set."""
        return PointSet(self.xy, {**self.attrs, name: values})

    def kept(self, keep) -> "PointSet":
        """The points a boolean mask or an index picks."""
        return PointSet(self.xy[keep], {name: values[keep] for name, values in self.attrs.items()})


class Points(_Lazy):
    """Points at every moment. ``body`` answers a :class:`PointSet` for a run."""

    def now(self, run: "Run") -> PointSet:
        """The points at the run's current frame."""
        return run.once(self, "points", lambda: self.body(run))


class Outline:
    """Drawn lines at one moment.

    Attributes:
        lines: ``(n, 2, 2)`` straight pieces, each a start and an end.
        inside: A value field, 1 inside the shape and 0 outside, or ``None`` for open lines.
        attrs: Name to ``(n, channels)``, what each piece carries.
    """

    def __init__(self, lines, inside: Field | None = None, attrs: dict | None = None):
        self.lines, self.inside, self.attrs = lines, inside, dict(attrs or {})


class Shapes(_Lazy):
    """Lines and outlines at every moment. ``body`` answers an :class:`Outline` for a run."""

    def now(self, run: "Run") -> Outline:
        """The outlines at the run's current frame."""
        return run.once(self, "shapes", lambda: self.body(run))


class Place:
    """Positions a field is asked about.

    Attributes:
        run: The run they belong to.
        xy: ``(..., 2)`` positions in canvas heights.
        pixel: The height of one pixel, in canvas heights.
        attrs: Attributes of the points standing at the positions, empty over a canvas.
        span: The height each position stands for, which a picture is averaged over.
        z: ``(...)`` distances into the picture, or ``None`` on the canvas itself.
        spread: ``(...)`` heights each position stands for where they differ, or ``None``.
        canvas: ``(rows, first row)`` where the positions are the canvas's own pixels, or ``None``.
        rooms: Where distances to a solid are asked for: filled in by fields made of cells with the farthest
            any answer holds.
    """

    def __init__(self, run: "Run", xy, pixel: float, attrs: dict | None = None, span: float = 0.0, z=None,
                 spread=None, rooms: list | None = None):
        self.run, self.xy, self.pixel, self.attrs = run, xy, float(pixel), attrs or {}
        self.span = max(float(span), self.pixel)
        self.z, self.spread, self.rooms, self.canvas = z, spread, rooms, None
        self.memo: dict = {}

    def moved(self, xy, z=None) -> "Place":
        """The same request at other positions, at the same depth unless ``z`` is given."""
        return Place(self.run, xy, self.pixel, self.attrs, self.span, self.z if z is None else z, self.spread,
                     self.rooms)

    def shifted(self, by) -> "Place":
        """The same request moved by ``(..., 3)``."""
        return self.moved(self.xy + by[..., :2], self.sunk(by[..., 2]))

    def sunk(self, by):
        """The depths moved by ``(...)``, ``None`` while everything stays on the canvas."""
        if self.z is None and not bool(by.any()):
            return None
        return by if self.z is None else self.z + by

    def deep(self):
        """``(...)`` distances into the picture, 0 on the canvas."""
        return torch.zeros_like(self.xy[..., 0]) if self.z is None else self.z


def _within_reach(work):
    """The function given, saying plainly when more blocks follow each other than can be drawn."""
    @functools.wraps(work)
    def tried(*given, **named):
        try:
            return work(*given, **named)
        except RecursionError:
            raise ValueError("too many procedural blocks follow each other to draw in one go. Render the first part to a "
                             "picture, and wire that picture into the rest") from None

    return tried


class Run:
    """One drawing of a graph: its canvas, its clock and what it remembers.

    Attributes:
        width: Canvas width in pixels.
        height: Canvas height in pixels.
        frames: Frames in the whole clip.
        fps: Frames a second.
        frame: The frame being drawn.
        device: Where the work runs.
        state: Each running loop's remembered value.
        version: How many times each loop's value has changed.
        kept: What simulations hold between frames.
        tables: The random numbers noise has looked up so far, by pattern.
        drawer: What draws its fields with shaders, once something has.
        shaders: Whether shaders are used.
        draft: Whether simulations may be worked out coarsely, for a small view.
        quick: Whether shaders may leave out their finest work, for a rough look.
        halt: Called before each step in time; raises to stop the run.
    """

    def __init__(self, width: int, height: int, frames: int = 1, fps: float = 24.0, device=None):
        self.width, self.height = int(width), int(height)
        self.frames, self.fps, self.frame = max(1, int(frames)), float(fps), 0
        self.device = torch.device(device or "cpu")
        self.state: dict = {}
        self.version: dict = {}
        self.kept: dict = {}
        self.draft, self.quick, self.halt = False, False, None
        self.used: set = set()
        self._memo: dict = {}
        self._memo_plain: set = set()
        self.tables: dict = {}
        self.drawer = None
        self.shaders = False

    @property
    def aspect(self) -> float:
        """Canvas width over height."""
        return self.width / self.height

    @property
    def seconds(self) -> float:
        """Time of the current frame."""
        return self.frame / self.fps

    def once(self, item, tag, make):
        """What ``make`` answers, kept until something the item depends on moves on.

        Args:
            item: The field, points or shapes it belongs to.
            tag: What is being kept, such as its size.
            make: Called with nothing where it is not held.

        Returns:
            The held answer.
        """
        stamp = (self.frame if item.timed else 0, tuple(self.version.get(slot, 0)
                                   for slot in sorted(item.slots, key=lambda slot: slot.order)))
        self.used.add(item)
        held = self._memo.get((item, tag))
        if held is None or held[0] != stamp:
            held = self._memo[(item, tag)] = (stamp, make())
        return held[1]

    def whole(self, item, make):
        """What ``make`` answers, kept for every frame of the run."""
        self.used.add(item)
        if item not in self.kept:
            self.kept[item] = make()
        return self.kept[item]

    def seek(self, frame: int) -> None:
        """Move the clock to a frame."""
        if self.halt is not None:
            self.halt()
        self.frame = int(frame)

    def forget(self) -> None:
        """Drop what is held for anything not used since :attr:`used` was last emptied."""
        self._memo = {key: held for key, held in self._memo.items() if key[0] in self.used}
        self.kept = {item: held for item, held in self.kept.items() if item in self.used}
        self.version = {slot: count for slot, count in self.version.items() if slot in self.used}

    def number(self, field: "Field") -> float:
        """A field's value at the middle of the canvas at the current frame."""
        return self.once(field, "number", lambda: float(convert(self.level(field), field.kind, VALUE)[0, 0]))

    def level(self, field: "Field"):
        """A field at the middle of the canvas at the current frame, as ``(1, channels)``."""
        def make():
            middle = torch.tensor([[self.aspect / 2, 0.5]], device=self.device)
            return field.body(Place(self, middle, 1 / self.height)).expand(1, CHANNELS[field.kind])

        return self.once(field, "level", make)

    def size_at(self, rows: int = 0) -> tuple[int, int]:
        """``(height, width)`` of the canvas drawn at a number of rows."""
        rows = int(rows) or self.height
        return rows, max(1, round(rows * self.aspect))

    def grid(self, rows: int = 0, top: int = 0, bottom: int | None = None):
        """Pixel centre positions of the canvas, or of a strip of it."""
        height, width = self.size_at(rows)
        bottom = height if bottom is None else bottom
        ys = (torch.arange(top, bottom, device=self.device, dtype=torch.float32) + 0.5) / height
        xs = (torch.arange(width, device=self.device, dtype=torch.float32) + 0.5) * (self.aspect / width)
        y, x = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack((x, y), -1)

    @_within_reach
    def drawn(self, field: Field, rows: int = 0, kind: str | None = None):
        """A field drawn over the canvas.

        Args:
            field: The field.
            rows: Canvas height to draw it at, ``0`` for the run's own.
            kind: The kind to answer, or ``None`` for its own.

        Returns:
            ``(height, width, channels)``.
        """
        height = self.size_at(rows)[0]
        if self.shaders and field not in self._memo_plain:
            from .gl import draw

            made = self.once(field, ("shaded", height), lambda: draw(self, field, height))
            if made is not None:
                return convert(made.to(self.device), field.kind, kind or field.kind)
            self._memo_plain.add(field)
        return convert(self.drawn_plainly(field, height), field.kind, kind or field.kind)

    @_within_reach
    def shown(self, field: "Field"):
        """A field drawn over the canvas once, where it was drawn."""
        if self.shaders and field not in self._memo_plain:
            from .gl import draw

            made = draw(self, field, self.height)
            if made is not None:
                return made
            self._memo_plain.add(field)
        return self.drawn_plainly(field, self.height)

    def drawn_plainly(self, field: Field, rows: int):
        """A field drawn over the canvas by PyTorch, in its own kind."""
        height, width = self.size_at(rows)

        def make():
            step = max(1, STRIP // width)
            parts = []
            for top in range(0, height, step):
                bottom = min(height, top + step)
                place = Place(self, self.grid(height, top, bottom), 1 / height)
                place.canvas = (height, top)
                part = field.at(place)
                parts.append(part.expand(bottom - top, width, CHANNELS[field.kind]))
            return parts[0] if len(parts) == 1 else torch.cat(parts)

        return self.once(field, height, make)


def sample(raster, xy, aspect: float, edge: str = "clamp", nearest: bool = False):
    """Read a drawn field at positions.

    Args:
        raster: ``(height, width, channels)`` covering the canvas.
        xy: ``(..., 2)`` positions.
        aspect: Canvas width over height.
        edge: ``clamp``, ``repeat``, ``mirror`` or ``empty`` past the borders.
        nearest: Read whole pixels instead of blending them.

    Returns:
        ``(..., channels)``.
    """
    u, v = xy[..., 0] / aspect, xy[..., 1]
    if edge == "repeat":
        u, v = u - u.floor(), v - v.floor()
    grid = torch.stack((u * 2 - 1, v * 2 - 1), -1).reshape(1, 1, -1, 2)
    padding = {"mirror": "reflection", "empty": "zeros"}.get(edge, "border")
    read = F.grid_sample(raster.permute(2, 0, 1)[None], grid, mode="nearest" if nearest else "bilinear",
                         padding_mode=padding, align_corners=False)
    return read[0, :, 0].T.reshape(*xy.shape[:-1], raster.shape[-1])


def constant(value, kind: str = VALUE) -> Field:
    """A field holding one value everywhere.

    Args:
        value: A number, or one number per channel.
        kind: The kind it is.
    """
    numbers = [float(each) for each in (value if isinstance(value, (tuple, list)) else [value])]
    return Field(kind, lambda place: place.xy.new_tensor(numbers).expand(*place.xy.shape[:-1], len(numbers)),
                 plain=True, op=("constant", {"numbers": tuple(numbers)}))


def mask_frames(mask):
    """A mask in any layout as ``(n, height, width)``."""
    if mask.ndim == 2:
        return mask[None]
    if mask.ndim == 4:
        return mask[:, 0] if mask.shape[1] == 1 else mask[..., 0]
    return mask


def colourless(frames) -> bool:
    """Whether every frame holds the same number in red, green and blue."""
    return frames.shape[-1] == 3 and all(
        torch.equal(frame[..., 0], frame[..., 1]) and torch.equal(frame[..., 0], frame[..., 2]) for frame in frames)


def picture(frames, alpha=None, edge: str = "clamp", fit: str = "cover", hold: int = 1, delay=None, grey=None) -> Field:
    """A picture or clip as a colour field.

    Args:
        frames: ``(n, height, width, 3 or 4)`` picture codes, 0 to 1 or 8-bit. Past the last frame it starts again.
        alpha: ``(n, height, width)`` coverage, or ``None``.
        edge: What lies past the borders, as in :func:`sample`.
        fit: ``cover``, ``contain`` or ``stretch`` onto the canvas.
        hold: Frames each picture of a clip stays up, counted afresh from every cut in it.
        delay: Seconds late each place sees the clip, a field, or ``None``.
        grey: The frames hold no colour and are kept as 32 bit numbers. ``None`` = look.
    """
    height, width = int(frames.shape[1]), int(frames.shape[2])
    grey = alpha is None and (colourless(frames) if grey is None else bool(grey))
    alpha = None if alpha is None else mask_frames(alpha)

    def codes(plane, run):
        read = plane.to(run.device, torch.float32)
        return read if plane.is_floating_point() else read / 255

    shown: list[int] = []

    def at(frame):
        """The picture up at a frame of the clip."""
        if hold <= 1:
            return frame
        if not shown:
            from .timeline import cuts

            starts, begin = {round(each) for each in cuts(frames, 1.0)}, 0
            for index in range(int(frames.shape[0])):
                begin = index if index in starts else begin
                shown.append(begin + (index - begin) // int(hold) * int(hold))
        return shown[frame]

    def load(run, index=None):
        if index is None:
            late = 0 if delay is None else round(run.number(delay) * run.fps)
            index = at((run.frame - late) % int(frames.shape[0]))
        held = codes(frames[index], run)
        cover = held[..., 3:4] if held.shape[-1] > 3 else torch.ones_like(held[..., :1])
        if alpha is not None:
            mask = codes(alpha[index % int(alpha.shape[0])], run)
            if tuple(mask.shape) != (height, width):
                mask = F.interpolate(mask[None, None], size=(height, width), mode="bilinear",
                                     align_corners=False)[0, 0]
            cover = cover * mask[..., None]
        levels = [torch.cat((decode(held[..., :3]) * cover, cover), -1)]
        while min(levels[-1].shape[:2]) > 1 and len(levels) < 8:
            smaller = F.avg_pool2d(levels[-1].permute(2, 0, 1)[None], 2, ceil_mode=True)
            levels.append(smaller[0].permute(1, 2, 0))
        return levels

    def body(place):
        run = place.run
        levels = run.once(field, "levels", lambda: load(run))
        x, y = place.xy[..., 0] / run.aspect - 0.5, place.xy[..., 1] - 0.5
        shape = run.aspect * height / width
        scale = 1.0
        if fit == "cover":
            x, y = (x * shape, y) if shape < 1 else (x, y / shape)
            scale = max(1.0, shape)
        elif fit == "contain":
            x, y = (x, y / shape) if shape < 1 else (x * shape, y)
            scale = min(1.0, shape)
        # A picture drawn smaller than it is reads between two smaller copies.
        depth = min(len(levels) - 1.0, math.log2(max(1.0, place.span * height / scale)))
        spots = torch.stack((x + 0.5, y + 0.5), -1)
        if delay is not None and not delay.even:
            # Places that see different moments each read their own picture.
            late = (delay.at(place, VALUE)[..., 0] * run.fps).round().long().expand(place.xy.shape[:-1])
            made = place.xy.new_zeros((*place.xy.shape[:-1], 4))
            for moment in late.unique().tolist():
                here = late == moment
                one = load(run, at((run.frame - moment) % int(frames.shape[0])))[0]
                made[here] = sample(one, spots[here], 1.0, edge)
            return made
        fine = sample(levels[int(depth)], spots, 1.0, edge)
        if depth == int(depth):
            return fine
        return fine + (sample(levels[int(depth) + 1], spots, 1.0, edge) - fine) * (depth - int(depth))

    field = Field(COLOR, body, (delay,), timed=int(frames.shape[0]) > 1 or (alpha is not None and int(alpha.shape[0]) > 1),
                  op=("picture", {"levels": lambda run: run.once(field, "levels", lambda: load(run)), "edge": edge,
                                  "fit": fit, "tall": height, "shape": height / width, "delay": delay, "grey": grey}))
    return field


def as_field(value, default=0.0) -> Field:
    """Anything a procedural input takes, as a field.

    Args:
        value: A field, a number, an ``IMAGE``, a ``MASK`` or ``None``.
        default: Used where ``value`` is ``None``.

    Returns:
        The field. A picture with no colour in it, such as a depth map, is a value.
    """
    if value is None:
        value = default
    if isinstance(value, Field):
        return value
    if not isinstance(value, torch.Tensor):
        return constant(value)
    if value.ndim == 4 and value.shape[-1] in (3, 4):
        if not colourless(value):
            return picture(value, grey=False)
        grey = picture(value, grey=True)
    else:
        grey = picture(mask_frames(value)[..., None].expand(-1, -1, -1, 3), grey=True)
    return Field(VALUE, lambda place: grey.at(place, VALUE), (grey,), op=("read", {"field": grey}))
