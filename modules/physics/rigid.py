"""Solid things that fall, hit, stack and break.

Contacts are points on one body read in another's distance field, solved as soft constraints in small steps, after Catto,
*Solver2D* (2024), and Macklin, *Small Steps in Physics Simulation* (2019).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from ..mesh import clean, topology
from ..mesh.boolean import _Boxes, _touching, openings
from .near import Near

__all__ = ["Settings", "Shapes", "World"]

#: Points a body is felt at.
POINTS = 160

#: Contacts kept between two bodies.
KEPT = 6

#: Cells of all distance fields together.
CELLS = 4_000_000

#: Steps the solver takes between two searches for contacts.
SMALL = 6

#: Searches for contacts a second.
LOOKS = 60.0

#: Seconds a body has to be still before it is taken as at rest.
STILL = 0.4


@dataclass
class Settings:
    """How things behave. Lengths are in metres.

    Attributes:
        gravity: Metres a second squared, downwards.
        friction: How they grip, 0 to 1 and above.
        bounce: How much of a hit comes back, 0 to 1.
        damping: How quickly spinning and drifting die away, 0 to 1.
        strength: Metres a second of a hit that breaks what was joined at the start, 0 for nothing joined.
        floor: Height of the ground, or ``None``.
    """

    gravity: float = 9.81
    friction: float = 0.6
    bounce: float = 0.15
    damping: float = 0.05
    strength: float = 0.0
    floor: float | None = 0.0


class Shapes:
    """Every different solid once: its mass, its points and the distance field round it.

    Attributes:
        middles: ``(S, 3)`` centre of mass of each, in the places given.
        turns: ``(S, 3, 3)`` its own axes, as columns.
        volumes: ``(S,)``.
        inertias: ``(S, 3)`` about its own axes, for a density of one.
        points: ``(S, M, 3)`` places on its skin, about its own middle and axes.
        ways: ``(S, M, 3)`` the way out at each.
        reaches: ``(S,)`` how far its skin is from its middle at most.
    """

    def __init__(self, solids: list, device, step=None):
        """Measure the solids.

        Args:
            solids: ``(vertices, faces)`` for each.
            device: Where the fields are kept.
            step: Called between them.
        """
        count = len(solids)
        self.device, self.count = device, count
        self.middles, self.turns = torch.zeros((count, 3), dtype=torch.float64), torch.eye(3, dtype=torch.float64).repeat(count, 1, 1)
        self.volumes, self.inertias = torch.zeros(count, dtype=torch.float64), torch.zeros((count, 3), dtype=torch.float64)
        local, self.closed = [], []
        for index, (vertices, faces) in enumerate(solids):
            vertices, faces = vertices.to(device).double(), faces.to(device).long()
            names, spots = clean.position_ids(vertices.float())
            closed = openings(names[faces], len(spots)) == 0
            volume, middle, spread = _mass(vertices, faces, closed)
            sizes, axes = torch.linalg.eigh(spread)
            if float(torch.linalg.det(axes)) < 0:
                axes = axes * axes.new_tensor((1, 1, -1))
            sizes = sizes.clamp_min(float(sizes.max()) * 1e-6 + 1e-30)
            self.middles[index], self.turns[index], self.volumes[index] = middle, axes, volume
            # What turns easily about an axis is what lies near it.
            self.inertias[index] = (sizes.sum() - sizes).clamp_min(1e-30)
            self.closed.append(closed)
            local.append((((vertices - middle.to(device)) @ axes.to(device)).float(), faces))
            if step is not None and index % 16 == 0:
                step()
        self.low = torch.stack([each[0].amin(0) for each in local])
        self.high = torch.stack([each[0].amax(0) for each in local])
        self.reaches = torch.stack([each[0].norm(dim=-1).amax() for each in local])
        self._points(local, step)
        self._field(local, step)

    def _points(self, local, step) -> None:
        """Points spread over each skin, its corners first."""
        crowd = 1024
        places, ways = torch.zeros((self.count, crowd, 3), device=self.device), torch.zeros((self.count, crowd, 3), device=self.device)
        draw = torch.Generator().manual_seed(17)
        for index, (vertices, faces) in enumerate(local):
            corner = vertices[faces]
            square = torch.linalg.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
            size = square.norm(dim=-1)
            names, spots = clean.position_ids(vertices)
            round_ = topology.vertex_normals(spots, names[faces]).float()
            # The farthest corners in many directions, then some of the others.
            aims = torch.nn.functional.normalize(torch.randn(128, 3, generator=draw), dim=-1).to(self.device)
            far = torch.unique((spots @ aims.T).argmax(0))
            rest = torch.randperm(len(spots), generator=draw)[:384 - len(far)].to(self.device)
            chosen = torch.cat((far, rest))[:384]
            rim, rim_ways = _sharp(spots, names[faces], 256, draw)
            many = crowd - len(chosen) - len(rim)
            face = torch.multinomial(size.double().cpu().clamp_min(1e-300), many, True, generator=draw).to(self.device)
            root = torch.rand(many, 2, generator=draw).to(self.device)
            first = root[:, :1].sqrt()
            weight = torch.cat((1 - first, first * (1 - root[:, 1:]), first * root[:, 1:]), -1)
            places[index] = torch.cat((spots[chosen], rim, (corner[face] * weight[..., None]).sum(1)))
            ways[index] = torch.cat((round_[chosen], rim_ways, torch.nn.functional.normalize(square[face], dim=-1)))
            if step is not None and index % 16 == 0:
                step()
        # Each next point is the one farthest from all before it.
        rows = torch.arange(self.count, device=self.device)
        pick = places.norm(dim=-1).argmax(-1)
        away, picked = torch.full((self.count, crowd), torch.inf, device=self.device), []
        for _ in range(POINTS):
            picked.append(pick)
            away = torch.minimum(away, (places - places[rows, pick][:, None]).square().sum(-1))
            pick = away.argmax(-1)
        picked = torch.stack(picked, 1)
        self.points, self.ways = (torch.gather(each, 1, picked[..., None].expand(-1, -1, 3)) for each in (places, ways))

    def _field(self, local, step) -> None:
        """Distances to each skin on a grid round it, below 0 inside."""
        self.cells = cells = int(max(13, min(57, (CELLS / max(1, self.count)) ** (1 / 3)))) // 2 * 2 + 1
        span = self.high - self.low
        room = span.amax(-1, keepdim=True) * 0.12 + 1e-6
        self.low, self.high = self.low - room, self.high + room
        self.size = (self.high - self.low) / (cells - 1)
        line = torch.arange(cells, device=self.device, dtype=torch.float32)
        grid = torch.stack(torch.meshgrid(line, line, line, indexing="ij"), -1).reshape(-1, 3)
        half = grid.long().remainder(2).sum(-1) == 0
        self.field = torch.empty((self.count, cells ** 3), device=self.device)
        # Many solids are laid out side by side and asked together.
        begin, block = 0, max(1, 2_000_000 // cells ** 3)
        while begin < self.count:
            these = range(begin, min(self.count, begin + block))
            wide = float((self.high - self.low)[begin:begin + block].amax()) * 3
            side = math.ceil(len(these) ** (1 / 3))
            spots = torch.tensor([(at // (side * side), at // side % side, at % side) for at in range(len(these))], device=self.device) * wide
            vertices, faces, so_far = [], [], 0
            for at, index in enumerate(these):
                vertices.append(local[index][0] + spots[at])
                faces.append(local[index][1] + so_far)
                so_far += len(local[index][0])
            near = Near(torch.cat(vertices), torch.cat(faces))
            places = torch.stack([self.low[index] + grid * self.size[index] + spots[at] for at, index in enumerate(these)])

            def asked(chosen, reach):
                spot, out, far, _, _ = near.everywhere(chosen, reach)
                return torch.where(((chosen - spot) * out).sum(-1) >= 0, far, -far)

            # Every other place first. Those between are asked only near the skin and drawn from the others elsewhere.
            coarse = asked(places[:, half].reshape(-1, 3), math.inf).reshape(len(these), 1, (cells + 1) // 2, (cells + 1) // 2, (cells + 1) // 2)
            signed = torch.nn.functional.interpolate(coarse, size=(cells,) * 3, mode="trilinear", align_corners=True).reshape(len(these), -1)
            step_size = self.size[begin:begin + len(these)].norm(dim=-1)[:, None]
            band = (signed.abs() < 2.5 * step_size) & ~half
            reach = (signed.abs() + 1.5 * step_size)[band]
            exact = asked(places[band], reach)
            signed[band] = torch.where(torch.isfinite(exact), exact, signed[band])
            for at, index in enumerate(these):
                if not self.closed[index]:
                    # An open skin has no inside: it is felt as a thin shell.
                    signed[at] = signed[at].abs() - 0.01 * float((self.high - self.low)[index].amax())
            self.field[begin:begin + len(these)] = signed
            begin += len(these)
            if step is not None:
                step()

    def read(self, shape: torch.Tensor, places: torch.Tensor):
        """``(distance, the way it grows)`` at places given about each solid's own middle and axes, infinite off its grid."""
        cells = self.cells
        at = (places - self.low[shape]) / self.size[shape]
        on = ((at >= 0) & (at <= cells - 1)).all(-1)
        base = at.floor().clamp(0, cells - 2)
        x, y, z = (at - base).clamp(0, 1).unbind(-1)
        i, j, k = base.long().unbind(-1)
        first = ((shape * cells + i) * cells + j) * cells + k
        flat = self.field.reshape(-1)
        a, b, c, d = flat[first], flat[first + 1], flat[first + cells], flat[first + cells + 1]
        e, f, g, h = (flat[first + cells * cells + more] for more in (0, 1, cells, cells + 1))
        ab, cd, ef, gh = a + (b - a) * z, c + (d - c) * z, e + (f - e) * z, g + (h - g) * z
        low, high = ab + (cd - ab) * y, ef + (gh - ef) * y
        far = low + (high - low) * x
        grow = torch.stack((high - low, (cd - ab) + ((gh - ef) - (cd - ab)) * x,
                            ((b - a) * (1 - y) + (d - c) * y) * (1 - x) + ((f - e) * (1 - y) + (h - g) * y) * x), -1) / self.size[shape]
        return torch.where(on, far, torch.inf), torch.nn.functional.normalize(grow, dim=-1)


def _sharp(places, faces, count: int, draw):
    """``(places, ways out)`` spread along the edges a solid folds sharply at, none where it has none."""
    edges = topology.edge_topology(faces, len(places))
    _, both = edges.manifold_face_pairs()
    normals = topology.face_normals(places.double(), faces).float()
    folds = (normals[both[:, 0]] * normals[both[:, 1]]).sum(-1) < 0.8
    if not bool(folds.any()):
        return places[:0], places[:0]
    rows, both = edges.manifold_face_pairs()[0][folds], both[folds]
    ends = places[edges.edges[rows]]
    long = (ends[:, 0] - ends[:, 1]).norm(dim=-1)
    pick = torch.multinomial(long.double().cpu().clamp_min(1e-300), count, True, generator=draw).to(places.device)
    share = torch.rand(count, 1, generator=draw).to(places.device)
    out = torch.nn.functional.normalize(normals[both[pick, 0]] + normals[both[pick, 1]], dim=-1)
    return ends[pick, 0] * (1 - share) + ends[pick, 1] * share, out


def _mass(vertices, faces, closed: bool):
    """``(volume, middle, (3, 3) spread about it)`` of a solid of density one, or of its skin where it is open."""
    corner = vertices[faces]
    if closed:
        a, b, c = corner.unbind(1)
        size = (a * torch.linalg.cross(b, c)).sum(-1) / 6
        volume = float(size.sum())
        if volume > 1e-18:
            middle = ((a + b + c) * size[:, None]).sum(0) / 4 / volume
            a, b, c = a - middle, b - middle, c - middle
            size = (a * torch.linalg.cross(b, c)).sum(-1) / 6
            whole = a + b + c
            spread = sum(((each * size[:, None]).T @ each) for each in (whole, a, b, c)) / 20
            return volume, middle.cpu(), ((spread + spread.T) / 2).cpu()
    size = torch.linalg.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]).norm(dim=-1) / 2
    total = size.sum().clamp_min(1e-18)
    centre = corner.mean(1)
    middle = (centre * size[:, None]).sum(0) / total
    thick = float((vertices.amax(0) - vertices.amin(0)).amax()) * 0.02
    spread = ((centre - middle) * size[:, None]).T @ (centre - middle) * thick
    return float(total) * thick, middle.cpu(), ((spread + spread.T) / 2).cpu()


def _turned(turns, ways):
    """Each way turned by its own matrix."""
    return np.einsum("nij,nj->ni", turns, ways)


def _cross(a, b):
    """The cross product, row by row."""
    return np.stack((a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), -1)


def _rotation(turn):
    """``(N, 3, 3)`` the turn about each vector by its length."""
    angle = np.sqrt((turn * turn).sum(-1))
    safe = np.where(angle > 1e-12, angle, 1.0)
    x, y, z = (turn / safe[:, None]).T
    s, c = np.sin(angle), np.cos(angle)
    v = 1 - c
    made = np.stack((c + x * x * v, x * y * v - z * s, x * z * v + y * s, y * x * v + z * s, c + y * y * v, y * z * v - x * s,
                     z * x * v - y * s, z * y * v + x * s, c + z * z * v), -1)
    return made.reshape(-1, 3, 3)


class World:
    """Bodies, what holds them together and what they fall on.

    Attributes:
        places: ``(B, 3)`` where each body's middle is.
        turns: ``(B, 3, 3)`` how each lies.
    """

    def __init__(self, shapes: Shapes, shape: torch.Tensor, places: torch.Tensor, turns: torch.Tensor, sizes: torch.Tensor, settings: Settings, over=None):
        """Set the bodies up.

        Args:
            shapes: The different solids.
            shape: ``(B,)`` which of them each body is.
            places: ``(B, 3)`` where their middles are.
            turns: ``(B, 3, 3)`` how their own axes lie.
            sizes: ``(B,)`` how much larger than the solid each is.
            settings: How they behave.
            over: Answers ``(vertices, faces)`` of what stands still or moves by itself at a time in seconds, or ``None``.
        """
        self.shapes, self.settings, self.device = shapes, settings, shapes.device
        self.shape, self.sizes = shape.to(self.device), sizes.to(self.device).float()
        self.body_places, self.body_turns = places.double().numpy().copy(), turns.double().numpy().copy()
        self.count = len(self.body_places)
        scale = sizes.double().numpy()
        self.masses = np.maximum(shapes.volumes.numpy()[shape.cpu().numpy()] * scale ** 3, 1e-15)
        self.inertias = shapes.inertias.numpy()[shape.cpu().numpy()] * scale[:, None] ** 5
        self.reach = (shapes.reaches[self.shape] * self.sizes).cpu().numpy().astype(np.float64)
        self.typical = float(np.median(self.reach))
        # A little of each field is given up, so what was cut apart is not wedged by the coarseness of the grid.
        self.skin = (shapes.size.amin(-1)[self.shape] * self.sizes * 0.35).clamp_max(float(self.typical) * 0.02)
        self.over, self.clock, self.last = over, 0.0, {}
        self.before = None if over is None else over(0.0)
        self.under = None if self.before is None else Near(*self.before)
        self.known = None
        self.group = np.arange(self.count)
        self.bonds = np.zeros((0, 2), dtype=np.int64)
        self.draw = np.random.default_rng(7)
        self.speeds = np.zeros((self.count, 6))
        self._gathered(self.speeds)
        if settings.strength > 0:
            self._joined()

    def start(self, speeds) -> None:
        """Set every body going: ``(B, 6)``, metres a second and turns in radians a second."""
        self._gathered(speeds)

    # -----------------------------------------------------------------------------------------
    # Groups of bodies that move as one

    def _gathered(self, body_speeds) -> None:
        """Take every group of joined bodies as one, moving as its members did together."""
        names, self.group = np.unique(self.group, return_inverse=True)
        many = len(names)
        mass = np.bincount(self.group, self.masses, many)
        middle = np.stack([np.bincount(self.group, self.masses * self.body_places[:, axis], many) for axis in range(3)], -1) / mass[:, None]
        off = self.body_places - middle[self.group]
        own = np.einsum("nij,nj,nkj->nik", self.body_turns, self.inertias, self.body_turns)
        square = (off * off).sum(-1)
        whole = own + self.masses[:, None, None] * (square[:, None, None] * np.eye(3) - off[:, :, None] * off[:, None, :])
        inertia = np.zeros((many, 3, 3))
        np.add.at(inertia, self.group, whole)
        speeds = np.zeros((many + 1, 6))
        for axis in range(3):
            speeds[:many, axis] = np.bincount(self.group, self.masses * body_speeds[:, axis], many) / mass
        spin = _cross(off, body_speeds[:, :3] - speeds[self.group, :3]) * self.masses[:, None] + np.einsum("nij,nj->ni", own, body_speeds[:, 3:])
        total = np.zeros((many, 3))
        np.add.at(total, self.group, spin)
        # Turning against the group's own axes, which stay as they are while it moves.
        self.at, self.lie = middle, np.tile(np.eye(3), (many, 1, 1))
        self.resist = np.linalg.inv(inertia)
        speeds[:many, 3:] = np.einsum("nij,nj->ni", self.resist, total)
        self.V = speeds
        self.light = np.concatenate((1 / mass, [0.0]))
        self.member_at, self.member_lie = off, self.body_turns.copy()
        self.still = np.zeros(many)
        self.asleep = np.zeros(many + 1, dtype=bool)

    def _spread(self) -> None:
        """Where every body is, from where its group is."""
        turn = self.lie[self.group]
        self.body_places = self.at[self.group] + _turned(turn, self.member_at)
        self.body_turns = np.einsum("nij,njk->nik", turn, self.member_lie)

    def _body_speeds(self):
        """``(B, 6)`` how every body moves and turns."""
        speeds = self.V[self.group].copy()
        speeds[:, :3] += _cross(speeds[:, 3:], self.body_places - self.at[self.group])
        return speeds

    def _joined(self) -> None:
        """Join every two bodies that touch at the start."""
        found = self._search(0.0, touching=True)
        if found is None or not len(found["one"]):
            return
        real = found["one"] >= 0
        pairs = np.stack((found["one"][real], found["two"][real]), -1)
        self.bonds = np.unique(pairs, axis=0)
        self._regrouped(self._body_speeds())
        self.whole = np.bincount(self.group, self.masses)[self.group]

    def _regrouped(self, body_speeds) -> None:
        """Find which bodies still hang together."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        joined = coo_matrix((np.ones(len(self.bonds)), (self.bonds[:, 0], self.bonds[:, 1])), shape=(self.count, self.count))
        _, self.group = connected_components(joined, directed=False)
        self._gathered(body_speeds)

    def _broken(self, found, speed) -> bool:
        """Part what was hit too hard. Answers whether anything gave."""
        # What is left of something is harder to break the smaller it is.
        limits = np.concatenate((self.settings.strength * (self.whole / np.bincount(self.group, self.masses)[self.group]) ** (1 / 3), [np.inf]))
        limits[:-1][np.bincount(self.group)[self.group] < 2] = np.inf
        limit = np.minimum(limits[found["one"]], limits[found["two"]])
        hard = np.nonzero(speed > limit)[0]
        if not len(hard):
            return False
        part, seen = np.zeros(self.count, dtype=np.int64), set()
        for index in hard[np.argsort(-speed[hard])]:
            for body in (found["one"][index], found["two"][index]):
                if body < 0 or self.group[body] in seen or not np.isfinite(limits[body]):
                    continue
                seen.add(self.group[body])
                # The harder the hit, the more chunks, small round the hit and large away from it.
                members = np.nonzero(self.group == self.group[body])[0]
                many = min(len(members), 1 + math.ceil(2 * (speed[index] / limits[body]) ** 2))
                off = np.sqrt(((self.body_places[members] - found["spot"][index]) ** 2).sum(-1))
                chance = 1 / (off + 0.35 * off.mean()) ** 3
                middles = self.draw.choice(len(members), many, False, chance / chance.sum())
                apart = np.sqrt(((self.body_places[members][:, None] - self.body_places[members[middles]][None]) ** 2).sum(-1))
                part[members] = (apart / (off[middles] + 0.35 * off.mean())).argmin(-1) + 1
        gone = part[self.bonds[:, 0]] != part[self.bonds[:, 1]]
        if not gone.any():
            return False
        speeds = self._body_speeds()
        self.bonds = self.bonds[~gone]
        self._regrouped(speeds)
        return True

    # -----------------------------------------------------------------------------------------
    # Contacts

    def _search(self, dt: float, touching: bool = False):
        """Every contact as numpy columns, or ``None``."""
        shapes, device = self.shapes, self.device
        places = torch.from_numpy(self.body_places).to(device).float()
        turns = torch.from_numpy(self.body_turns).to(device).float()
        speeds = self._body_speeds()
        quick = np.sqrt((speeds[:, :3] ** 2).sum(-1)) + np.sqrt((speeds[:, 3:] ** 2).sum(-1)) * self.reach
        margin = torch.from_numpy(self.reach * 0.015 + quick * dt * 1.2).to(device).float()
        if touching:
            margin = torch.maximum(shapes.size.amax(-1)[self.shape] * self.sizes * 0.6, margin * 0 + self.typical * 0.01)
        spots = torch.einsum("bij,bmj->bmi", turns, shapes.points[self.shape] * self.sizes[:, None, None]) + places[:, None]
        outs = torch.einsum("bij,bmj->bmi", turns, shapes.ways[self.shape])
        low, high = spots.amin(1) - margin[:, None], spots.amax(1) + margin[:, None]
        group = torch.from_numpy(self.group).to(device)
        boxes = _Boxes(low, high)
        one, two = _touching(boxes, boxes)
        awake = torch.from_numpy(~self.asleep[self.group]).to(device)
        real = (one < two) & ((group[one] != group[two]) | touching) & (awake[one] | awake[two])
        one, two = one[real], two[real]
        columns, total = [], 0
        points = torch.arange(POINTS, device=device)
        for of, against, side in ((one, two, 1.0), (two, one, -1.0)):
            if not len(of):
                continue
            for some in torch.arange(len(of), device=device).split(max(1, 4_000_000 // POINTS)):
                a, b = of[some], against[some]
                near = ((spots[a] >= low[b][:, None]) & (spots[a] <= high[b][:, None])).all(-1)
                pair, point = torch.nonzero(near, as_tuple=True)
                body, other = a[pair], b[pair]
                spot = spots[body, point]
                own = torch.einsum("nji,nj->ni", turns[other], spot - places[other]) / self.sizes[other][:, None]
                far, grow = shapes.read(self.shape[other], own)
                far = far * self.sizes[other] + self.skin[other]
                hit = far < torch.maximum(margin[body], margin[other])
                if not bool(hit.any()):
                    continue
                pair, point, body, other, spot, far = (each[hit] for each in (pair, point, body, other, spot, far))
                way = torch.einsum("nij,nj->ni", turns[other], grow[hit])
                agrees = -(way * outs[body, point]).sum(-1)
                # Rows of the pair are always first against second, the way out running from the first to the second.
                columns.append((some[pair], body if side > 0 else other, other if side > 0 else body,
                                spot - way * (far / 2)[:, None], way * -side, far, agrees, body * POINTS + point, torch.zeros_like(spot)))
        total = len(one)
        settings = self.settings
        flat, flat_way = spots.reshape(-1, 3), outs.reshape(-1, 3)
        owner = torch.arange(self.count, device=device).repeat_interleave(POINTS)
        if settings.floor is not None and not touching:
            far = flat[:, 1] - float(settings.floor)
            hit = (far < margin[owner]) & awake[owner]
            if bool(hit.any()):
                body, spot = owner[hit], flat[hit]
                way = torch.zeros_like(spot)
                way[:, 1] = 1
                columns.append((total + body, torch.full_like(body, -1), body, spot, way, far[hit], torch.ones_like(far[hit]), torch.nonzero(hit).squeeze(1), torch.zeros_like(spot)))
        total += self.count
        if self.under is not None and not touching:
            near = torch.from_numpy(self.reach * 0.05).to(flat)[owner]
            if self.drift is not None:
                near = near + float(self.drift.norm(dim=-1).max()) * dt * 1.2
            arm = flat - places[owner]
            path = (torch.from_numpy(speeds[:, :3]).to(flat)[owner] + torch.linalg.cross(torch.from_numpy(speeds[:, 3:]).to(flat)[owner], arm)) * dt * 1.2
            spot, out, far, face, weights = self.under.nearest(flat, self.typical * 1.5, near, self.known, path)
            found = torch.isfinite(far)
            self.known = face, weights, found
            far = torch.where(((flat - spot) * out).sum(-1) >= 0, far, -far)
            hit = found & (far < margin[owner]) & awake[owner]
            if bool(hit.any()):
                drift = torch.zeros_like(flat[hit]) if self.drift is None else (self.drift[self.under.faces[face[hit]]] * weights[hit][..., None]).sum(1)
                body = owner[hit]
                columns.append((total + body, torch.full_like(body, -1), body, spot[hit], out[hit], far[hit], -(out[hit] * flat_way[hit]).sum(-1),
                                self.count * POINTS + torch.nonzero(hit).squeeze(1), drift))
        total += self.count
        if not columns:
            return None
        pair, first, second, spot, way, far, agrees, name, drift = (torch.cat(each) for each in zip(*columns))
        rows = self._chosen(pair, spot, way, far, agrees)
        made = {"pair": pair[rows], "one": first[rows], "two": second[rows], "spot": spot[rows], "way": way[rows], "far": far[rows], "name": name[rows], "drift": drift[rows]}
        return {key: value.cpu().numpy().astype(np.float64 if value.is_floating_point() else np.int64) for key, value in made.items()}

    def _chosen(self, pair, spot, way, far, agrees):
        """The few contacts of each pair that say most: the deepest, then those farthest from each other."""
        device = pair.device
        _, pair = torch.unique(pair, return_inverse=True)
        total = int(pair.max()) + 1
        # A contact whose two skins do not face each other counts only where none that do is as deep.
        faces = agrees > 0.8
        deepest = torch.full((total,), torch.inf, device=device).scatter_reduce_(0, pair, torch.where(faces, far, torch.inf), "amin")
        mean = torch.zeros((total, 3), device=device).index_add_(0, pair, way * faces[:, None])
        along = (torch.nn.functional.normalize(mean, dim=-1)[pair] * way).sum(-1) > 0.97
        real = faces | along | (far < torch.where(torch.isfinite(deepest[pair]), deepest[pair] - self.typical * 0.03, torch.inf))
        rows = torch.nonzero(real).squeeze(1)
        pair, spot, far = pair[rows], spot[rows], far[rows]
        score, away, taken = -far, torch.full((len(rows),), torch.inf, device=device), []
        wide = self.typical * 0.12
        for _ in range(KEPT):
            best = torch.full((total,), -torch.inf, device=device).scatter_reduce_(0, pair, score, "amax")
            wins = torch.nonzero((score == best[pair]) & torch.isfinite(score)).squeeze(1)
            if not len(wins):
                break
            pick = torch.full((total,), -1, dtype=torch.int64, device=device)
            pick[pair[wins]] = wins
            held = pick[pair]
            taken.append(pick[pick >= 0])
            away = torch.where(held >= 0, torch.minimum(away, (spot - spot[held.clamp_min(0)]).norm(dim=-1)), away)
            score = torch.where((held >= 0) & (away > wide), away - far.clamp_min(0) * 3, -torch.inf)
        return rows[torch.cat(taken)]

    # -----------------------------------------------------------------------------------------
    # Moving on

    def moved(self, seconds: float, step=None) -> None:
        """Go on by some seconds.

        Args:
            seconds: How long.
            step: Called between searches for contacts.
        """
        looks = max(1, math.ceil(seconds * LOOKS - 1e-6))
        for _ in range(looks):
            self._look(seconds / looks)
            if step is not None:
                step()

    def waited(self, until: float) -> None:
        """Let time pass up to ``until`` seconds with every body where it is."""
        self.clock = float(until)
        if self.over is not None:
            now = self.over(self.clock)
            if now[0] is not self.before[0]:
                self.before = now
                self.under.stand(now[0])

    @property
    def resting(self) -> bool:
        """Whether nothing moves any more."""
        return bool(self.asleep[:-1].all())

    def _look(self, dt: float) -> None:
        self.drift = None
        self.clock += dt
        if self.over is not None:
            now = self.over(self.clock)
            if now[0] is not self.before[0]:
                self.drift = (now[0] - self.before[0]) / dt
                self.under.stand(self.before[0])
                self.before = now
                self.asleep[:] = False
        found = self._search(dt)
        if found is not None and len(self.bonds):
            speed = -self._closing(found)
            if self._broken(found, np.where(found["far"] < speed * dt * 1.5, speed, 0.0)):
                found = self._search(dt)
        self._solved(found, dt)
        self._spread()

    def _closing(self, found):
        """How fast the two sides of each contact part, below 0 where they meet."""
        one, two = (np.where(found[side] >= 0, self.group[found[side]], len(self.at)) for side in ("one", "two"))
        at = np.concatenate((self.at, np.zeros((1, 3))))
        speeds = [self.V[each][:, :3] + _cross(self.V[each][:, 3:], found["spot"] - at[each]) for each in (one, two)]
        return ((speeds[1] - np.where((found["one"] < 0)[:, None], found["drift"], speeds[0])) * found["way"]).sum(-1)

    def _solved(self, found, dt: float) -> None:
        """Move every group through one stretch of time, its contacts pushing back."""
        settings, many = self.settings, len(self.at)
        h, V = dt / SMALL, self.V
        resist = np.concatenate((np.einsum("nij,njk,nlk->nil", self.lie, self.resist, self.lie), np.zeros((1, 3, 3))))
        light = np.where(self.asleep, 0.0, self.light)
        resist[self.asleep] = 0
        gone = np.zeros_like(V)
        fall = np.zeros_like(V)
        fall[:many, 1] = -settings.gravity * h
        fall[self.asleep] = 0
        keep = math.exp(-h * settings.damping * 4)
        rows = None if found is None or not len(found["pair"]) else self._rows(found, resist, light, h)
        if rows is not None:
            batches, a, b, ja, jb, ma, mb, mass, start, target, push = rows
            # Contacts give like stiff springs well past the point of swinging.
            often = min(60.0, 0.25 / h) * math.tau
            one = 2 * 10.0 + h * often
            two = h * often * one
            bias_rate, mass_share, push_share = often / one, two / (1 + two), 1 / (1 + two)
            grip = settings.friction
            before = self._along(a, b, ja, jb, V, 0) - target[:, 0]
        for _ in range(SMALL):
            V += fall
            if rows is not None:
                # Every small step begins with the pushes the last one ended with.
                for batch in batches:
                    V[a[batch]] += np.einsum("nw,nwk->nk", push[batch], ma[batch])
                    V[b[batch]] += np.einsum("nw,nwk->nk", push[batch], mb[batch])
                V[many] = 0
                for soft in (True, False):
                    if not soft:
                        gone += V * h
                    for batch in batches:
                        i, j = a[batch], b[batch]
                        A, B = V[i], V[j]
                        jan, jbn, held = ja[batch, 0], jb[batch, 0], push[batch, 0]
                        apart = start[batch] + np.einsum("ij,ij->i", jan, gone[i]) + np.einsum("ij,ij->i", jbn, gone[j])
                        speed = np.einsum("ij,ij->i", jan, A) + np.einsum("ij,ij->i", jbn, B) - target[batch, 0]
                        inside = apart <= 0
                        if soft:
                            bias = np.where(inside, np.maximum(bias_rate * apart, -3.0), apart / h)
                            share, back = np.where(inside, mass_share, 1.0), np.where(inside, push_share, 0.0)
                            new = np.maximum(held - mass[batch, 0] * share * (speed + bias) - back * held, 0.0)
                        else:
                            new = np.maximum(held - mass[batch, 0] * (speed + np.where(inside, 0.0, apart / h)), 0.0)
                        more = (new - held)[:, None]
                        push[batch, 0] = new
                        A += ma[batch, 0] * more
                        B += mb[batch, 0] * more
                        sides = push[batch, 1:].copy()
                        for way in (1, 2):
                            speed = np.einsum("ij,ij->i", ja[batch, way], A) + np.einsum("ij,ij->i", jb[batch, way], B) - target[batch, way]
                            push[batch, way] -= mass[batch, way] * speed
                        long = np.sqrt((push[batch, 1:] ** 2).sum(-1))
                        push[batch, 1:] *= np.minimum(1.0, grip * new / np.maximum(long, 1e-300))[:, None]
                        for way in (1, 2):
                            more = (push[batch, way] - sides[:, way - 1])[:, None]
                            A += ma[batch, way] * more
                            B += mb[batch, way] * more
                        V[i], V[j] = A, B
                        V[many] = 0
            else:
                gone += V * h
            V[:many, 3:] *= keep
        if rows is not None:
            if settings.bounce > 0:
                slow = 0.25 + 2 * settings.gravity * dt
                for batch in batches:
                    speed = self._along(a[batch], b[batch], ja[batch], jb[batch], V, 0) - target[batch, 0]
                    want = np.where((before[batch] < -slow) & (push[batch, 0] > 0), -settings.bounce * before[batch], 0.0)
                    more = np.where(want > 0, np.maximum(push[batch, 0] - mass[batch, 0] * (speed - want), 0.0) - push[batch, 0], 0.0)
                    push[batch, 0] += more
                    self._pushed(V, a[batch], b[batch], ma[batch, 0], mb[batch, 0], more)
            order = np.argsort(self.names)
            self.last = self.names[order], push[order]
        else:
            self.last = {}
        self.at = self.at + gone[:many, :3]
        self.lie = np.einsum("nij,njk->nik", _rotation(gone[:many, 3:]), self.lie)
        self._rested(found, dt)

    @staticmethod
    def _along(a, b, ja, jb, V, way: int):
        """How fast each contact opens along one of its three ways."""
        return np.einsum("ij,ij->i", ja[:, way], V[a]) + np.einsum("ij,ij->i", jb[:, way], V[b])

    @staticmethod
    def _pushed(V, a, b, ma, mb, push) -> None:
        """Give each side of some contacts a push. No body is in two of them."""
        V[a] += ma * push[:, None]
        V[b] += mb * push[:, None]
        V[-1] = 0

    def _rows(self, found, resist, light, h: float):
        """Contacts in batches where no group is in two, with what each needs to be solved."""
        many = len(self.at)
        one, two = (np.where(found[side] >= 0, self.group[found[side]], many) for side in ("one", "two"))
        # Numbers for the pairs, those against what stands still last.
        pair, which = found["pair"], np.zeros(len(one), dtype=np.int64)
        order = np.argsort(pair, kind="stable")
        starts = np.nonzero(np.concatenate(([True], np.diff(pair[order]) != 0)))[0]
        length = np.diff(np.concatenate((starts, [len(order)])))
        which[order] = np.arange(len(order)) - np.repeat(starts, length)
        heads = order[starts]
        first, second = one[heads].tolist(), two[heads].tolist()
        used, shade = [0] * (many + 1), [0] * len(heads)
        solid = np.where((one[heads] == many) | self.asleep[one[heads]] | self.asleep[two[heads]], 1, 0)
        for index in np.argsort(solid, kind="stable").tolist():
            a, b = first[index], second[index]
            busy = used[b] if a == many else used[a] | used[b]
            free = ~busy & (busy + 1)
            shade[index] = free.bit_length() - 1
            used[b] |= free
            if a != many:
                used[a] |= free
        shade = np.repeat(np.array(shade), length)
        late = np.repeat(solid, length)
        colour = np.zeros(len(one), dtype=np.int64)
        colour[order] = (late * 4096 + shade) * KEPT * 2
        batch = colour + which
        sort = np.argsort(batch, kind="stable")
        a, b, way, spot, far, drift = one[sort], two[sort], found["way"][sort], found["spot"][sort], found["far"][sort], found["drift"][sort]
        edges = np.nonzero(np.concatenate(([True], np.diff(batch[sort]) != 0, [True])))[0]
        batches = [slice(begin, end) for begin, end in zip(edges[:-1].tolist(), edges[1:].tolist())]
        flat = np.where((np.abs(way[:, 0]) < 0.7)[:, None], np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
        along = _cross(way, flat)
        along /= np.sqrt((along * along).sum(-1, keepdims=True))
        across = _cross(way, along)
        at = np.concatenate((self.at, np.zeros((1, 3))))
        arm_a, arm_b = spot - at[a], spot - at[b]
        ways = np.stack((way, along, across), 1)
        count = len(a)
        ja, jb, ma, mb = (np.zeros((count, 3, 6)) for _ in range(4))
        mass = np.zeros((count, 3))
        for index in range(3):
            line = ways[:, index]
            turn_a, turn_b = _cross(arm_a, line), _cross(arm_b, line)
            ja[:, index, :3], ja[:, index, 3:] = -line, -turn_a
            jb[:, index, :3], jb[:, index, 3:] = line, turn_b
            ma[:, index, :3], ma[:, index, 3:] = -line * light[a][:, None], -_turned(resist[a], turn_a)
            mb[:, index, :3], mb[:, index, 3:] = line * light[b][:, None], _turned(resist[b], turn_b)
            give = np.einsum("ij,ij->i", ja[:, index], ma[:, index]) + np.einsum("ij,ij->i", jb[:, index], mb[:, index])
            mass[:, index] = np.where(give > 1e-300, 1 / np.maximum(give, 1e-300), 0.0)
        ja[a == many] = 0
        target = np.einsum("nij,nj->ni", ways, drift)
        # A contact seen before begins with the push it ended with, turned to its ways now.
        self.names = found["name"][sort] * (self.count + 1) + found["one"][sort] + 1
        push = np.zeros((count, 3))
        if len(self.last):
            names, old = self.last
            spot_ = np.minimum(np.searchsorted(names, self.names), len(names) - 1)
            same = names[spot_] == self.names
            push[same] = old[spot_[same]]
            push[:, 1:] = 0
        return batches, a, b, ja, jb, ma, mb, mass, far + self.typical * 0.002, target, push

    def _rested(self, found, dt: float) -> None:
        """Let what has lain still for a while rest, and wake what is hit."""
        many, V = len(self.at), self.V
        reach = np.zeros(many)
        np.maximum.at(reach, self.group, self.reach)
        speed = np.sqrt((V[:many, :3] ** 2).sum(-1)) + np.sqrt((V[:many, 3:] ** 2).sum(-1)) * reach
        limit = 0.02 + 0.12 * math.sqrt(max(self.settings.gravity, 0.0) * self.typical) * 0.25
        self.still = np.where(speed < limit, self.still + dt, 0.0)
        # What nothing holds falls, however slowly it moves at first.
        borne = np.zeros(many, dtype=bool)
        if found is not None:
            one, two = (np.where(found[side] >= 0, self.group[found[side]], many) for side in ("one", "two"))
            real = one < many
            borne[two] = True
            borne[one[real]] = True
            # A neighbour that moves keeps both awake.
            quick = np.concatenate((speed, [0.0])) > limit * 3
            wake = np.zeros(many + 1, dtype=bool)
            wake[one[quick[two]]] = True
            wake[two[quick[one]]] = True
            self.asleep |= False
            self.asleep[wake] = False
            self.still[wake[:many]] = 0
            borne |= self.asleep[:many]
        else:
            borne |= self.asleep[:many]
        if self.settings.gravity == 0:
            borne[:] = True
        # Nothing rolls for ever on what it touches.
        spin = np.sqrt((V[:many, 3:] ** 2).sum(-1))
        slower = self.settings.damping * 0.6 * abs(self.settings.gravity) / np.maximum(reach, 1e-6) * dt
        V[:many, 3:] *= np.where(borne, np.maximum(spin - slower, 0) / np.maximum(spin, 1e-12), 1.0)[:, None]
        rests = borne & (self.still > STILL)
        self.asleep[:many] |= rests
        self.asleep[many] = False
        V[self.asleep] = 0
