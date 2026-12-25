"""Solids, a camera and what it sees of any field in space.

One unit is one canvas height, ``x`` across, ``y`` down and ``z`` ahead of the canvas. A solid is
the distance to its surface, below 0 inside.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .core import COLOR, STRIP, VALUE, VECTOR, Field, Place, Points, constant, sample, way
from .fields import hashed

__all__ = ["JOINS", "SOLIDS", "TILES", "VOLUMES", "WRAPS", "Camera", "Lighting", "joined", "seen", "solid", "through", "travelling",
           "wrap"]

#: Solids made from numbers.
SOLIDS = ("ball", "box", "tube", "square tube", "pillar", "ring", "ground", "slab")

#: Ways two solids are joined.
JOINS = ("join", "cut", "overlap")

#: Ways a flat field is laid over space.
WRAPS = ("tube", "square tube", "ball", "ground", "position")

#: Ways a flat field covers more than one canvas.
TILES = ("endless", "mirror", "repeat")

#: Ways a field is seen through.
VOLUMES = ("cloud", "sheets")

#: Farthest anything is looked for, in canvas heights.
FAR = 60.0

#: Pixels to a side of the squares a view is first measured in, and how far past the canvas they reach.
COARSE, PAST = 8, 0.15


def solid(shape: str = "ball", size=0.6, stretch=1.0, thickness=0.2, rounding=0.0, x=0.0, y=0.0, z=0.0,
          hollow: bool = False) -> Field:
    """The distance to one solid. Every measure is a field.

    Args:
        shape: One of :data:`SOLIDS`.
        size: Height, or width for a ball, a tube, a pillar and a ring.
        stretch: Width against height of a box and a square tube.
        thickness: Depth of a box and a slab, and how thick a ring is.
        rounding: Canvas heights the edges of a box and a square tube are rounded by.
        x: Centre right of the middle of the canvas.
        y: Centre below the middle of the canvas, and the height of the ground.
        z: Centre into the picture.
        hollow: Swap inside and outside, leaving a room.
    """
    given = (size, stretch, thickness, rounding, x, y, z)

    def body(place):
        tall, wide, thick, round_, right, below, ahead = (each.at(place, VALUE)[..., 0] for each in given)
        half = tall / 2
        px, py = place.xy[..., 0] - place.run.aspect / 2 - right, place.xy[..., 1] - 0.5 - below
        pz = place.deep() - ahead

        def corners(*parts):
            """The distance to a box given how far each side is behind."""
            sides = torch.stack([part + round_ for part in parts], -1)
            return sides.clamp_min(0).norm(dim=-1) + sides.amax(-1).clamp(max=0) - round_

        if shape == "ball":
            away = (px * px + py * py + pz * pz).sqrt() - half
        elif shape == "box":
            away = corners(px.abs() - half * wide, py.abs() - half, pz.abs() - thick / 2)
        elif shape == "tube":
            away = (px * px + py * py).sqrt() - half
        elif shape == "square tube":
            away = corners(px.abs() - half * wide, py.abs() - half)
        elif shape == "pillar":
            away = (px * px + pz * pz).sqrt() - half
        elif shape == "ring":
            away = (((px * px + py * py).sqrt() - half) ** 2 + pz * pz).sqrt() - thick / 2
        elif shape == "ground":
            away = -py
        else:
            away = pz.abs() - thick / 2
        return (-away if hollow else away)[..., None]

    return Field(VALUE, body, given, op=("solid", {"shape": shape, "parts": given, "hollow": hollow}))


def joined(a: Field, b: Field, how: str = "join", softness: Field | None = None) -> tuple[Field, Field]:
    """Two solids as one.

    Args:
        a: The first solid.
        b: The second solid.
        how: One of :data:`JOINS`. ``cut`` takes the second out of the first.
        softness: Canvas heights they melt together over.

    Returns:
        ``(solid, share)``, the share being 0 on the first and 1 on the second.
    """
    softness = constant(0.0) if softness is None else softness

    def both(place):
        first, second = a.at(place, VALUE), b.at(place, VALUE)
        soft = softness.at(place, VALUE).clamp_min(1e-6)
        sign = 1.0 if how == "join" else -1.0
        first, second = first * sign, second * (sign if how != "cut" else 1.0)
        share = (0.5 + 0.5 * (first - second) / soft).clamp(0, 1)
        melted = first + (second - first) * share - soft * share * (1 - share)
        return melted * sign, share

    parents = (a, b, softness)
    return Field(VALUE, lambda place: both(place)[0], parents, op=("joined", {"a": a, "b": b, "how": how, "softness": softness, "which": 0})), Field(VALUE, lambda place: both(place)[1], parents, op=("joined", {"a": a, "b": b, "how": how, "softness": softness, "which": 1}))


def _folded(values):
    """Values reflected back and forth between 0 and 1."""
    return 1 - (values % 2 - 1).abs()


def wrap(field: Field, onto: str = "tube", tile: str = "mirror", around: int = 4, length: Field | None = None,
         where: Field | None = None) -> Field:
    """A flat field laid over space, as paper round a tube.

    Args:
        field: What is laid.
        onto: One of :data:`WRAPS`. ``position`` lays it by ``where`` alone.
        tile: One of :data:`TILES`. ``endless`` reads the field at ever farther positions.
        around: Canvases round a tube or a ball.
        length: Canvas heights one canvas covers along the way.
        where: Positions read instead of the space's own, measured from the middle of the canvas.

    Returns:
        A field of the same kind.
    """
    length = constant(1.0) if length is None else length

    def laid(place):
        if where is None:
            x, y, z = place.xy[..., 0] - place.run.aspect / 2, place.xy[..., 1] - 0.5, place.deep()
        else:
            x, y, z = where.at(place, VECTOR).unbind(-1)
        long = length.at(place, VALUE)[..., 0].clamp_min(1e-3)
        if onto == "tube":
            return (torch.atan2(y, x) / math.tau + 0.5) * around, z / long, long
        if onto == "square tube":
            wide, tall = x.abs(), y.abs()
            most = torch.maximum(wide, tall).clamp_min(1e-6)
            side = torch.where(wide > tall, torch.where(x > 0, 0.0, 2.0), torch.where(y > 0, 1.0, 3.0))
            along = torch.where(wide > tall, torch.where(x > 0, y, -y), torch.where(y > 0, -x, x))
            return (side + along / most * 0.5 + 0.5) * around / 4, z / long, long
        if onto == "ball":
            far = (x * x + y * y + z * z).sqrt().clamp_min(1e-6)
            return ((torch.atan2(x, z) / math.tau + 0.5) * around,
                    (torch.asin((y / far).clamp(-1, 1)) / math.pi + 0.5) * max(1, around // 2), long)
        return x / long, (z if onto == "ground" else y) / long, long

    def pyramid(run):
        # A tile is the whole canvas; wider ones are squeezed so it meets itself.
        levels = [run.drawn(field, max(run.height, 720)).permute(2, 0, 1)[None]]
        while min(levels[-1].shape[-2:]) > 4:
            levels.append(F.avg_pool2d(levels[-1], 2, ceil_mode=True))
        return levels

    def body(place):
        u, v, long = laid(place)
        spread = place.spread if place.spread is not None else torch.full_like(u, place.pixel)
        if tile == "endless":
            return field.at(Place(place.run, torch.stack((u, v), -1), place.pixel, place.attrs, place.span, None,
                                  None if place.spread is None else spread / long))
        levels = place.run.once(made, "tiles", lambda: pyramid(place.run))
        mirrored = tile == "mirror"
        u, v = (_folded(u), _folded(v)) if mirrored else (u - u.floor(), v - v.floor())
        grid = torch.stack((u, v), -1).reshape(1, 1, -1, 2) * 2 - 1
        fine = torch.log2((spread / long * levels[0].shape[-2]).clamp_min(1)).reshape(-1).clamp(0, len(levels) - 1.001)
        out = None
        for index, level in enumerate(levels):
            share = (1 - (fine - index).abs()).clamp_min(0)
            if not bool((share > 0).any()):
                continue
            read = F.grid_sample(level, grid, mode="bilinear", padding_mode="reflection" if mirrored else "border",
                                 align_corners=False)[0, :, 0].T * share[:, None]
            out = read if out is None else out + read
        return out.reshape(*u.shape, -1)

    made = Field(field.kind, body, (field, length, where), op=("wrap", {"field": field, "onto": onto, "tile": tile, "around": around, "length": length, "where": where}))
    return made


@dataclass
class Camera:
    """Where a view is taken from. Its fields are read at the middle of the canvas.

    Attributes:
        x: Canvas heights right of the way.
        y: Canvas heights below the way.
        z: Distance travelled along it.
        pan: Degrees turned to the right.
        tilt: Degrees turned upwards.
        roll: Degrees rolled clockwise.
        path: Where the way runs, a direction read at each ``z``, or ``None`` for a straight one.
        lens: How wide the camera sees; 1 sees one unit across at a distance of one.
    """

    x: Field
    y: Field
    z: Field
    pan: Field
    tilt: Field
    roll: Field
    path: Field | None = None
    lens: Field | None = None

    def __post_init__(self):
        self.key = Field(VALUE, None, self.parents)

    @property
    def parents(self) -> tuple:
        """The fields it depends on."""
        return self.x, self.y, self.z, self.pan, self.tilt, self.roll, self.path, self.lens

    def way(self, run, z):
        """``(..., 2)`` middles of the way at distances along it."""
        if self.path is None:
            return z.new_zeros((*z.shape, 2))
        flat = z.reshape(-1)
        middle = torch.stack((torch.full_like(flat, run.aspect / 2), torch.full_like(flat, 0.5)), -1)
        return self.path.at(Place(run, middle, 1 / run.height, z=flat), VECTOR)[:, :2].reshape(*z.shape, 2)

    def now(self, run):
        """``(where, forward, right, down, lens)`` at the run's frame."""
        return run.once(self.key, "now", lambda: self._now(run))

    def _now(self, run):
        x, y, z, pan, tilt, roll = (run.number(each) for each in (self.x, self.y, self.z, self.pan, self.tilt, self.roll))
        ahead = torch.tensor([z, z + 1.6], device=run.device, dtype=torch.float32)
        at, there = self.way(run, ahead)
        where = torch.stack((at[0] + x, at[1] + y, ahead[0]))
        forward = F.normalize(torch.cat((there - at, at.new_tensor([1.6]))), dim=0)
        right = F.normalize(torch.linalg.cross(at.new_tensor([0.0, 1.0, 0.0]), forward), dim=0)
        down = torch.linalg.cross(forward, right)
        for degrees, sort in ((pan, "pan"), (tilt, "tilt"), (roll, "roll")):
            cos, sin = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
            if sort == "pan":
                forward, right = forward * cos + right * sin, right * cos - forward * sin
            elif sort == "tilt":
                forward, down = forward * cos - down * sin, down * cos + forward * sin
            else:
                right, down = right * cos + down * sin, down * cos - right * sin
        lens = 1.2 if self.lens is None else max(0.02, run.number(self.lens))
        return where, forward, right, down, lens

    def rays(self, run, xy):
        """``(where, rays, lens)``: the way each canvas position looks, 1 long along the view."""
        where, forward, right, down, lens = self.now(run)
        across, below = (xy[..., 0] - run.aspect / 2) * lens, (xy[..., 1] - 0.5) * lens
        return where, forward + across[..., None] * right + below[..., None] * down, lens

    def asked(self, run, spot, pixel, spread=None, rooms=None, attrs=None) -> Place:
        """Positions ``(..., 3)`` of the bent space as the straight one fields are built in."""
        flat = spot[..., :2] - self.way(run, spot[..., 2]) if self.path is not None else spot[..., :2]
        xy = flat + flat.new_tensor([run.aspect / 2, 0.5])
        span = float(spread.median()) if spread is not None and spread.numel() else 0.0
        return Place(run, xy, pixel, attrs, span, spot[..., 2], spread, rooms)

    def direction(self) -> Field:
        """The way each canvas position looks, 1 long."""
        return Field(VECTOR, lambda place: F.normalize(self.rays(place.run, place.xy)[1], dim=-1), self.parents, op=("looking", {"held": self}))


def _distance(held: Camera, field: Field, run, spot, pixel, spread=None):
    """The distance to a solid at positions, and how far a step may go whatever it says."""
    rooms: list = []
    away = field.at(held.asked(run, spot, pixel, spread, rooms), VALUE)[..., 0]
    room = None
    for each in rooms:
        if each.shape == away.shape:
            room = each if room is None else torch.minimum(room, each)
    return away, room


def _steepness(held: Camera, field: Field, run, reach: float) -> float:
    """How many times faster than a true distance a solid's values change in the space in view, at least 1."""
    count = 6000
    number = torch.arange(count, device=run.device)
    xy = torch.stack((hashed(number, seed=81) * run.aspect, hashed(number, seed=82)), -1)
    where, ray, _ = held.rays(run, xy)
    spot = where + F.normalize(ray, dim=-1) * (hashed(number, seed=83) ** 1.5 * min(reach, 16.0))[:, None]
    step = 0.004
    ends = torch.cat([spot] + [spot + spot.new_tensor([step if each == axis else 0.0 for each in range(3)])
                               for axis in range(3)])
    away = _distance(held, field, run, ends, 1 / run.height)[0].reshape(4, count)
    slope = ((away[1:] - away[0]) / step).norm(dim=0)
    near = slope[away[0].abs() < 0.6]
    return min(5.0, max(1.0, float(torch.quantile(near, 0.97)))) if len(near) > 40 else 1.0


def _starts(held: Camera, field: Field, run, reach: float, care: float):
    """How far each square of the view is known to be empty, as ``(rows, columns)``, and the steepness."""
    rows = max(8, math.ceil(run.height / COARSE * (1 + 2 * PAST)))
    columns = max(8, math.ceil(rows * run.aspect))
    v, u = torch.meshgrid((torch.arange(rows, device=run.device) + 0.5) / rows,
                          (torch.arange(columns, device=run.device) + 0.5) / columns, indexing="ij")
    grow = 1 + 2 * PAST
    xy = torch.stack((((u - 0.5) * grow + 0.5) * run.aspect, (v - 0.5) * grow + 0.5), -1).reshape(-1, 2)
    where, ray, lens = held.rays(run, xy)
    ray = F.normalize(ray, dim=-1)
    wide = 0.75 * grow / rows * lens
    far = torch.zeros(len(xy), device=run.device)
    going = torch.arange(len(xy), device=run.device)
    steepness = _steepness(held, field, run, reach)
    # Stopping short is safe: the squares are only known to be empty for less far.
    for _ in range(20):
        away, room = _distance(held, field, run, where + ray[going] * far[going, None], 1 / run.height)
        free = away / steepness - wide * far[going]
        step = (free * care / (1 + wide)).clamp_min(0)
        if room is not None:
            step = torch.minimum(step, room)
        far[going] = far[going] + step
        going = going[(free > 0.004) & (far[going] < reach)]
        if not len(going):
            break
    return far.reshape(rows, columns), steepness


def _met(held: Camera, field: Field, view: Field, place, steps: int, care: float, reach: float):
    """Where each position's line of sight meets a solid, held by frame under ``view``.

    Returns:
        ``(where, rays, distance, seen, lens)``, one row for each position.
    """
    run = place.run
    xy = place.xy.reshape(-1, 2)
    where, ray, lens = held.rays(run, xy)
    ray = F.normalize(ray, dim=-1)
    coarse, steepness = run.once(view, "starts", lambda: _starts(held, field, run, reach, care))
    grow = 1 + 2 * PAST
    u, v = (xy[:, 0] / run.aspect - 0.5) / grow + 0.5, (xy[:, 1] - 0.5) / grow + 0.5
    rows, columns = coarse.shape
    inside = (u >= 0) & (u < 1) & (v >= 0) & (v < 1)
    column, row = (u * columns).long().clamp(0, columns - 1), (v * rows).long().clamp(0, rows - 1)
    far = torch.where(inside, coarse[row, column], torch.zeros_like(u))
    last_far, last_away = far.clone(), torch.full_like(far, -1.0)
    seen = torch.zeros(len(xy), dtype=torch.bool, device=run.device)
    going = torch.nonzero(far < reach)[:, 0]
    longer = 1.45 if steepness < 1.1 else 1.0
    for number in range(max(8, int(steps))):
        if not len(going):
            break
        here = far[going]
        away, room = _distance(held, field, run, where + ray[going] * here[:, None], place.pixel,
                               here * place.pixel * lens)
        before, gone = last_away[going], here - last_far[going]
        away = away / steepness
        close = away < 0.0008 + here * place.pixel * lens * 0.5
        # A field steeper than a distance is walked more slowly.
        steep = torch.where((before > 0) & (gone > 1e-6), (before - away) / gone.clamp_min(1e-6), torch.ones_like(gone))
        # Steps are longer than the distance, and taken back where the two spheres of empty space do not touch.
        step = away * torch.where(steep > 1.02, care / steep.clamp(1, 8), torch.full_like(away, longer))
        missed = (before > 0) & (gone > before + away.clamp_min(0))
        if room is not None:
            step = torch.minimum(step, room)
        # A line of sight set off from inside goes back and starts again.
        back = (away < 0) & (before <= 0) & (here > 0.02) if number < 12 else torch.zeros_like(close)
        back = back & ~missed
        close = close & ~missed
        close, step = close & ~back, torch.where(back, -here * 0.25 - 0.01, step.clamp_min(1e-4))
        crossed = close & (away < 0) & (before > 0)
        meet = last_far[going] + gone * before / (before - away).clamp_min(1e-6)
        next_ = torch.where(crossed, meet, torch.where(close, here, here + step)).clamp_min(0)
        far[going] = torch.where(missed, last_far[going] + before * care, next_)
        last_far[going] = torch.where(missed, last_far[going], here)
        last_away[going] = torch.where(missed, torch.full_like(away, -1e-9), away)
        seen[going[close]] = True
        going = going[~close & (far[going] < reach)]
        if number > 40 and len(going) < len(xy) // 1000:
            break
    for _ in range(2):
        hit = torch.nonzero(seen)[:, 0]
        if len(hit):
            away, _ = _distance(held, field, run, where + ray[hit] * far[hit, None], place.pixel,
                                far[hit] * place.pixel * lens)
            far[hit] = (far[hit] + (away / steepness).clamp(-0.05, 0.05) * 0.8).clamp_min(1e-4)
    # What is still travelling is taken where it got to, if that is at the surface.
    seen[going[(far[going] < reach) & (last_away[going] < 4 * place.pixel * lens * far[going])]] = True
    return where, ray, far, seen, lens


@dataclass
class Lighting:
    """What lights a solid. Without any of these it is lit softly from the camera.

    Attributes:
        lamp: The way to the lamp, a direction read where the light falls, or ``None`` for the camera.
        shadow: How dark shadows are, 0 for none.
        roughness: 0 like a mirror to 1 like chalk, read where the light falls, or ``None`` for no shine at all.
        metal: 0 for plastic, stone or skin and 1 for bare metal, read where the light falls.
        sky: What stands all around, a colour field read at directions 1 long, seen past the solid and in it.
    """

    lamp: Field | None = None
    shadow: float = 0.0
    roughness: Field | None = None
    metal: Field | None = None
    sky: Field | None = None

    @property
    def shiny(self) -> bool:
        """Whether it shines as well as being lit."""
        return self.roughness is not None or self.metal is not None or self.sky is not None

    @property
    def plain(self) -> bool:
        """Whether there is nothing here but the light from the camera."""
        return self.lamp is None and not self.shiny

    @property
    def parents(self) -> tuple:
        """The fields it depends on."""
        return self.lamp, self.roughness, self.metal, self.sky


def _studio(way_):
    """How bright a plain studio is in a direction, where no sky is given."""
    up = ((-way_[..., 1] + 0.25) / 1.1).clamp(0, 1)
    box = ((0.2 - (way_[..., 0] - 0.45).abs()) / 0.08).clamp(0, 1) * ((-way_[..., 1] - 0.15) / 0.1).clamp(0, 1)
    return 0.10 + 0.55 * up * up * (3 - 2 * up) + 1.6 * box


def _around(lights: Lighting, run, ways, spread, pixel):
    """``(n, 3)`` light arriving from directions ``(n, 3)``, softened over ``spread``."""
    if lights.sky is None:
        return _studio(ways)[:, None].expand(-1, 3)
    xy = ways[:, :2] + ways.new_tensor([run.aspect / 2, 0.5])
    return lights.sky.at(Place(run, xy, pixel, None, 0.0, ways[:, 2], spread), COLOR)[..., :3].expand(len(ways), 3)


def _shadowed(held: Camera, field: Field, run, spot, lamp, steep, pixel):
    """How much of a lamp reaches places on a solid, its shadows softer the farther they fall."""
    clear, far = torch.ones(len(spot), device=spot.device), torch.full((len(spot),), 0.03, device=spot.device)
    going = torch.arange(len(spot), device=spot.device)
    for _ in range(40):
        away, room = _distance(held, field, run, spot[going] + lamp[going] * far[going, None], pixel, far[going] * 0.02)
        away = away / steep
        clear[going] = torch.minimum(clear[going], (10 * away / far[going]).clamp(0, 1))
        step = away.clamp(0.02, 0.45)
        far[going] = far[going] + (step if room is None else torch.minimum(step, room))
        going = going[(clear[going] > 0.01) & (far[going] < 9)]
        if not len(going):
            break
    return clear * clear * (3 - 2 * clear)


def seen(held: Camera, field: Field, surface: Field | None = None, fade: Field | None = None, shade: float = 0.6,
         crevices: float = 0.0, steps: int = 200, care: float = 0.85, samples: int = 1,
         lights: Lighting | None = None) -> dict[str, Field]:
    """What a camera sees of a solid.

    Args:
        held: The camera.
        field: The solid.
        surface: What it is made of, read where it is met, or ``None`` for white.
        fade: Canvas heights away at which it is half gone.
        shade: How much darker a side seen edge on is.
        crevices: How much darker corners and hollows are.
        steps: Most steps taken along a line of sight.
        care: Share of the distance to the solid gone in one step.
        samples: Lines of sight to a pixel, each way.
        lights: What lights it, or ``None`` for the camera alone.

    Returns:
        ``color`` (clear where nothing is met and there is no sky), ``depth``, ``light``, ``position`` (from the middle of the canvas)
        and ``facing`` (the way the surface points) fields.
    """
    fade = constant(6.0) if fade is None else fade
    lights = Lighting() if lights is None else lights
    parents = (*held.parents, field, surface, fade, *lights.parents)
    token, view = object(), Field(VALUE, None, (*held.parents, field, fade))
    given = {"held": held, "field": field, "surface": surface, "fade": fade, "shade": shade, "crevices": crevices,
             "steps": steps, "care": care, "samples": samples, "lights": lights, "token": token}

    def hit(place):
        if token not in place.memo:
            place.memo[token] = place.run.once(view, ("met", place.canvas), lambda: met_at(place)) if place.canvas \
                else met_at(place)
        return place.memo[token]

    def met_at(place):
        run, shape = place.run, place.xy.shape[:-1]
        gone = max(0.05, run.number(fade))
        reach = min(FAR, gone * 3.6)
        where, ray, far, met, lens = _met(held, field, view, place, steps, care, reach)
        spot = where + ray * far[:, None]
        spread = place.pixel * lens * far
        normal, lit = torch.zeros_like(spot), torch.zeros_like(far)
        lamps, falls, opened = -ray, torch.zeros_like(far), torch.ones_like(far)
        some = torch.nonzero(met)[:, 0]
        if len(some):
            near, size = spot[some], (spread[some] * 0.75).clamp_min(0.0015)
            here, _ = _distance(held, field, run, near, place.pixel, spread[some])
            slopes = []
            for axis in range(3):
                moved = near.clone()
                moved[:, axis] += size
                slopes.append((_distance(held, field, run, moved, place.pixel, spread[some])[0] - here) / size)
            pointing = F.normalize(torch.stack(slopes, -1), dim=-1)
            facing = -(pointing * ray[some]).sum(-1).clamp(-1, 0)
            light, free = (1 - shade) + shade * facing, torch.ones_like(facing)
            if crevices > 0:
                shut = torch.zeros_like(facing)
                for index, out in enumerate((0.03, 0.09, 0.2)):
                    room, _ = _distance(held, field, run, near + pointing * out, place.pixel, spread[some] + out * 0.5)
                    shut = shut + (1 - room / out).clamp(0, 1) * (0.5, 0.3, 0.2)[index]
                free = 1 - crevices * shut
            if lights.lamp is not None:
                asked = held.asked(run, near, place.pixel, spread[some])
                lamp = F.normalize(lights.lamp.at(asked, VECTOR).expand(len(some), 3) + 1e-9, dim=-1)
                fall = (pointing * lamp).sum(-1).clamp(0, 1)
                if lights.shadow > 0:
                    steep = run.once(view, "starts", lambda: _starts(held, field, run, reach, care))[1]
                    fall = fall * (1 - lights.shadow * (1 - _shadowed(held, field, run, near + pointing * 0.004, lamp, steep,
                                                                      place.pixel)))
                light, lamps[some], falls[some] = (1 - shade) + shade * fall, lamp, fall
            opened[some] = free
            normal[some], lit[some] = pointing, light * free
        near = torch.exp(-math.log(2) * (far.clamp_min(0) / gone) ** 1.5) * met
        tilted = spread / (-(normal * ray).sum(-1)).clamp_min(0.12).sqrt()
        return {"depth": torch.where(met, far, torch.full_like(far, FAR)).reshape(shape),
                "near": near, "light": lit, "spot": spot, "normal": normal, "met": met, "spread": tilted,
                "shape": shape, "ray": ray, "lamp": lamps, "fall": falls, "open": opened}

    def painted(place):
        found = hit(place)
        paint = torch.zeros((len(found["met"]), 4), device=place.run.device)
        some = torch.nonzero(found["met"])[:, 0]
        if len(some):
            asked = held.asked(place.run, found["spot"][some], place.pixel, found["spread"][some])
            read = asked.xy.new_ones((len(some), 4)) if surface is None else surface.at(asked, COLOR)
            shown = shone(place.run, found, some, asked, read) if lights.shiny else read[..., :3] * found["light"][some, None]
            read = torch.cat((shown, read[..., 3:].expand(len(some), 1)), -1)
            paint[some] = read * found["near"][some, None]
        if lights.sky is not None:
            back = _around(lights, place.run, found["ray"], None, place.pixel)
            paint = torch.cat((paint[:, :3] + back * (1 - paint[:, 3:].clamp(0, 1)), torch.ones_like(paint[:, 3:])), -1)
        return paint.reshape(*found["shape"], 4)

    def shone(run, found, some, asked, look):
        """Light off a surface that shines: a lamp, all that stands around, and the colour beneath."""
        count, ray, normal = len(some), found["ray"][some], found["normal"][some]
        rough = 0.55 if lights.roughness is None else lights.roughness.at(asked, VALUE)[..., 0].expand(count).clamp(0.04, 1)
        rough = rough if torch.is_tensor(rough) else torch.full((count,), rough, device=run.device)
        metal = torch.zeros(count, device=run.device) if lights.metal is None else \
            lights.metal.at(asked, VALUE)[..., 0].expand(count).clamp(0, 1)
        colour, free, lamp = look[..., :3].expand(count, 3), found["open"][some], found["lamp"][some]
        towards = -(normal * ray).sum(-1).clamp(-1, -1e-3)
        fall = found["fall"][some] if lights.lamp is not None else towards
        first = 0.04 + (colour - 0.04) * metal[:, None]
        half = F.normalize(lamp - ray, dim=-1)
        across, edge = (normal * half).sum(-1).clamp(0, 1), (1 + (half * ray).sum(-1).clamp(-1, 0)) ** 5
        sharp = rough ** 4
        spread = sharp / ((across * across * (sharp - 1) + 1) ** 2).clamp_min(1e-7)
        hidden = rough * rough / 2
        hidden = 0.25 / ((fall * (1 - hidden) + hidden) * (towards * (1 - hidden) + hidden))
        spark = (spread * hidden * fall * shade)[:, None] * (first + (1 - first) * edge[:, None])
        mirrored = ray + normal * (2 * towards)[:, None]
        rim = first + ((1 - rough)[:, None].maximum(first) - first) * ((1 - towards) ** 5)[:, None]
        around = _around(lights, run, mirrored, rough * 0.9, 1 / run.height) * rim * free[:, None]
        under = colour * ((1 - metal) * ((1 - shade) + shade * fall) * free)[:, None]
        return under + spark.clamp(0, 40) + around

    def smoothed(place, one):
        """What ``one`` answers over every line of sight to a pixel, averaged."""
        if samples <= 1:
            return one(place)
        steps = [(index + 0.5) / samples - 0.5 for index in range(samples)]
        by = place.xy.new_tensor([(across, down) for down in steps for across in steps]) * place.pixel
        by, total = by.view(-1, *[1] * (place.xy.ndim - 1), 2), None
        # Looks are taken together, as many as memory allows.
        for some in by.split(max(1, STRIP // max(1, place.xy[..., 0].numel()))):
            part = one(Place(place.run, place.xy[None] + some, place.pixel, None, place.span)).sum(0)
            total = part if total is None else total + part
        return total / len(by)

    def position(place):
        found = hit(place)
        asked = held.asked(place.run, found["spot"], place.pixel)
        return way(asked.xy[..., 0] - place.run.aspect / 2, asked.xy[..., 1] - 0.5, asked.z).reshape(*found["shape"], 3)

    return {
        "color": Field(COLOR, lambda place: smoothed(place, painted), parents, op=("seen", {**given, "which": "color"})),
        "depth": Field(VALUE, lambda place: hit(place)["depth"][..., None], parents, op=("seen", {**given, "which": "depth"})),
        "light": Field(VALUE, lambda place: smoothed(place, lambda each: (hit(each)["light"] * hit(each)["near"])
                                                     .reshape(*hit(each)["shape"], 1)), parents, op=("seen", {**given, "which": "light"})),
        "position": Field(VECTOR, position, parents, op=("seen", {**given, "which": "position"})),
        "facing": Field(VECTOR, lambda place: smoothed(place, lambda each: hit(each)["normal"].reshape(*hit(each)["shape"], 3)),
                        parents, op=("seen", {**given, "which": "facing"})),
    }


def through(held: Camera, field: Field, how: str = "cloud", gap: float = 0.25, density: Field | None = None,
            fade: Field | None = None) -> dict[str, Field]:
    """What a camera sees looking through a coloured field, its coverage being how thick it is.

    Args:
        held: The camera.
        field: What fills the space.
        how: One of :data:`VOLUMES`. ``sheets`` hangs flat slices across the way, each read with its own ``random``.
        gap: Canvas heights between the slices looked at.
        density: How thick a cloud is.
        fade: Canvas heights away at which it is half gone.

    Returns:
        ``color`` and ``depth`` fields.
    """
    fade, density = constant(6.0) if fade is None else fade, constant(1.0) if density is None else density
    parents, token = (*held.parents, field, fade, density), object()
    gap = max(0.01, float(gap))
    given = {"held": held, "field": field, "how": how, "gap": gap, "density": density, "fade": fade, "token": token}

    def looked(place):
        if token in place.memo:
            return place.memo[token]
        run, shape = place.run, place.xy.shape[:-1]
        where, forward, _, _, _ = held.now(run)
        where, ray, lens = held.rays(run, place.xy.reshape(-1, 2))
        gone, thick = max(0.05, run.number(fade)), max(0.0, run.number(density))
        sheets, total = how == "sheets", len(ray)
        ahead = 1.0 if float(forward[2]) >= 0 else -1.0
        along = float(where[2]) * ahead if sheets else float((where * forward).sum())
        first = math.floor(along / gap) + 1
        color, clear = ray.new_zeros((total, 4)), ray.new_ones(total)
        depth = ray.new_full((total,), FAR)
        for number in range(first, first + max(1, min(192, math.ceil(gone * 2.2 / gap)))):
            open_ = torch.nonzero(clear > 0.004)[:, 0]
            if not len(open_):
                break
            left = number * gap - along
            if sheets:
                lean = ray[open_, 2] * ahead
                open_, lean = open_[lean > 1e-3], lean[lean > 1e-3]
                if not len(open_):
                    break
                far = left / lean
            else:
                far = torch.full((len(open_),), left, device=run.device)
            spot = where + ray[open_] * far[:, None]
            if sheets:
                spot[:, 2] = number * gap * ahead
            attrs = None
            if sheets:
                cell = torch.tensor([number], device=run.device)
                attrs = {"random": hashed(cell, seed=71).expand(len(open_))[:, None],
                         "id": cell.float().expand(len(open_))[:, None]}
            asked = held.asked(run, spot, place.pixel, far * place.pixel * lens, attrs=attrs)
            paint = field.at(asked, COLOR).expand(len(open_), 4)
            # A slice comes out of the distance, and dissolves as the camera goes through it.
            bright = math.exp(-math.log(2) * (left / gone) ** 1.5) * min(1.0, left / ((0.12 if sheets else 1.0) * gap))
            if not sheets:
                cover = paint[:, 3:]
                paint = paint / cover.clamp_min(1e-6) * (1 - torch.exp(-cover.clamp_min(0) * thick * gap * 4))
            paint, through_ = paint * bright, clear[open_]
            color[open_] = color[open_] + paint * through_[:, None]
            left_ = through_ * (1 - paint[:, 3].clamp(0, 1))
            reached = open_[(left_ < 0.5) & (through_ >= 0.5)]
            depth[reached] = far[(left_ < 0.5) & (through_ >= 0.5)]
            clear[open_] = left_
        place.memo[token] = color.reshape(*shape, 4), depth.reshape(*shape, 1)
        return place.memo[token]

    return {"color": Field(COLOR, lambda place: looked(place)[0], parents, op=("through", {**given, "which": "color"})),
            "depth": Field(VALUE, lambda place: looked(place)[1], parents, op=("through", {**given, "which": "depth"}))}


def travelling(held: Camera, points: Points, reach: float = 12.0, spread: Field | None = None,
               depth: Field | None = None, again: bool = True, shuffle: bool = True,
               behind: Field | None = None) -> Points:
    """Points hung in space, as a camera sees them.

    Args:
        held: The camera.
        points: The points. Where each stands on the canvas is where it hangs across the way.
        reach: Canvas heights ahead that are filled with them.
        spread: How far apart they hang against their places on the canvas.
        depth: Distance along the way of each, or ``None`` to scatter them.
        again: Bring each back ahead once it is passed.
        shuffle: Bring it back somewhere else.
        behind: Depth of what stands in the space; points beyond it are hidden.

    Returns:
        The points as seen, their spacing smaller with distance. ``depth`` is how far each is and
        ``near`` runs from 0 at the reach to 1 at the camera.
    """
    spread = constant(1.0) if spread is None else spread

    def body(run):
        given = points.now(run)
        if not len(given):
            return given
        where, forward, right, down, lens = held.now(run)
        number = given.attrs["id"][:, 0].long()
        at = Place(run, given.xy, 1 / run.height, given.attrs)
        start = hashed(number, seed=61) * reach if depth is None else \
            depth.at(at, VALUE)[..., 0].expand(len(given)).clone()
        off = given.xy - given.xy.new_tensor([run.aspect / 2, 0.5])
        z = start
        if again:
            ahead = (start - where[2]) % reach
            z = where[2] + ahead
            if shuffle:
                lap = ((z - start) / reach).round().long()
                shift = torch.stack((hashed(number, lap, seed=62) * run.aspect, hashed(number, lap, seed=63)), -1)
                size = off.new_tensor([run.aspect, 1.0])
                off = torch.where((lap != 0)[:, None], (off + shift + size / 2) % size - size / 2, off)
        off = off * spread.at(at, VALUE)
        spot = torch.cat((held.way(run, z) + off, z[:, None]), -1) - where
        away = spot @ forward
        shown = away > 0.08
        away = away.clamp_min(0.08)
        flat = torch.stack((spot @ right, spot @ down), -1) / away[:, None] / lens
        xy = flat + flat.new_tensor([run.aspect / 2, 0.5])
        made = given.moved(xy).having("spacing", given.attrs["spacing"] / away[:, None] / lens)
        made = made.having("depth", away[:, None]).having("near", (1 - away / reach).clamp(0, 1)[:, None])
        inside = shown & (xy[:, 0] > -0.5) & (xy[:, 0] < run.aspect + 0.5) & (xy[:, 1] > -0.5) & (xy[:, 1] < 1.5)
        made = made.kept(inside)
        if behind is not None and len(made):
            wall = sample(run.drawn(behind, kind=VALUE), made.xy, run.aspect, nearest=True)[..., 0]
            made = made.kept(made.attrs["depth"][:, 0] < wall)
        return made

    return Points(body, (points, *held.parents, spread, depth, behind))
