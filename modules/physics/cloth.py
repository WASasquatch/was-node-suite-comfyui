"""Cloth: sheets that hang, drape over things and blow in the wind.

Extended position based dynamics in small steps, after Macklin, Müller and Chentanez, *XPBD* (2016), and Macklin and
others, *Small Steps in Physics Simulation* (2019).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from ..mesh import clean, topology
from ..mesh.boolean import _Boxes, _touching
from .near import Near

__all__ = ["Fabric", "Sheet", "simulated"]

#: Groups of threads that share no corner, at most, before the rest are pulled on together.
MOST_GROUPS = 48

#: How much of its strength against being pulled a thread has against being pushed.
SLACK = 0.25


@dataclass
class Fabric:
    """What a sheet is made of. Lengths are in metres.

    Attributes:
        stretch: How far it gives under its own weight, 0 for not at all.
        bend: How stiffly it folds, 0 to 1.
        thickness: How far it keeps from what it lies on.
        friction: How it grips what it lies on, 0 to 1.
        damping: How quickly it comes to rest, 0 to 1.
        gravity: Metres a second squared, downwards.
        wind: ``(3,)`` the wind, in metres a second.
        gusts: How much the wind swells and dies, 0 to 1.
        weight: Kilograms a square metre, which is how little wind moves it.
        itself: Keep it from passing through itself.
    """

    stretch: float = 0.0
    bend: float = 0.2
    thickness: float = 0.006
    friction: float = 0.4
    damping: float = 0.1
    gravity: float = 9.81
    wind: tuple = (0.0, 0.0, 0.0)
    gusts: float = 0.5
    weight: float = 0.2
    itself: bool = True


def _groups(pairs: torch.Tensor, count: int) -> list[torch.Tensor]:
    """Threads in groups where no two share a corner."""
    left, groups = pairs, []
    index = torch.arange(len(pairs), device=pairs.device)
    draw = torch.Generator().manual_seed(3)
    while len(left) and len(groups) < MOST_GROUPS:
        # Each round, a thread goes in when it was drawn before all others at both its corners.
        taken = torch.zeros(len(left), dtype=torch.bool, device=pairs.device)
        busy = torch.zeros(count, dtype=torch.bool, device=pairs.device)
        for _ in range(8):
            open_ = ~taken & ~busy[left].any(-1)
            if not bool(open_.any()):
                break
            rank = torch.rand(len(left), generator=draw).to(pairs.device)
            rank = torch.where(open_, rank, 2.0)
            least = torch.full((count,), 3.0, device=pairs.device).scatter_reduce_(0, left.reshape(-1), rank.repeat_interleave(2), "amin")
            wins = open_ & (rank <= least[left[:, 0]]) & (rank <= least[left[:, 1]])
            taken |= wins
            busy[left[wins].reshape(-1)] = True
        groups.append(index[taken])
        left, index = left[~taken], index[~taken]
    if len(left):
        groups.append(index)
    return groups


class Sheet:
    """A sheet's corners, threads and folds.

    Attributes:
        places: ``(N, 3)`` float32 places at the start, corners standing together shared.
        names: ``(V,)`` which of them each vertex given is.
        held: ``(N,)`` bool, corners that are pinned.
    """

    def __init__(self, vertices: torch.Tensor, faces: torch.Tensor, pinned: torch.Tensor, device, fullness: float = 1.0):
        self.names, self.places = clean.position_ids(vertices.to(device).float())
        self.faces = self.names[faces.to(device)]
        solid = (self.faces[:, 0] != self.faces[:, 1]) & (self.faces[:, 1] != self.faces[:, 2]) & (self.faces[:, 2] != self.faces[:, 0])
        self.faces = self.faces[solid]
        count = len(self.places)
        self.held = torch.zeros(count, dtype=torch.bool, device=device)
        self.held[self.names[pinned.to(device)]] = True
        edges = topology.edge_topology(self.faces, count)
        ends = torch.unique(torch.cat((self.faces[:, [0, 1]], self.faces[:, [1, 2]], self.faces[:, [2, 0]])).sort(-1).values, dim=0)
        # A fold is held open by the two corners across from its edge.
        _, both = edges.manifold_face_pairs()
        pair = torch.cat((self.faces[both[:, 0]], self.faces[both[:, 1]]), -1)
        other = (pair[:, :3, None] != pair[:, None, 3:]).all(-1), (pair[:, 3:, None] != pair[:, None, :3]).all(-1)
        fine = (other[0].sum(-1) == 1) & (other[1].sum(-1) == 1)
        folds = torch.stack((pair[:, :3][other[0]] if bool(fine.all()) else pair[fine][:, :3][other[0][fine]],
                             pair[:, 3:][other[1]] if bool(fine.all()) else pair[fine][:, 3:][other[1][fine]]), -1)
        self.threads, self.folds = ends, folds
        self.lengths, self.spans = ((self.places[each[:, 0]] - self.places[each[:, 1]]).norm(dim=-1) * fullness for each in (ends, folds))
        self.thread_groups, self.fold_groups = _groups(ends, count), _groups(folds, count)
        area = topology.face_areas(self.places.double(), self.faces).float()
        self.mass = torch.zeros(count, device=device).index_add_(0, self.faces.reshape(-1), area.repeat_interleave(3) / 3).clamp_min(1e-9)
        self.apart = float(self.lengths.mean()) if len(ends) else 0.0
        self.reach = self._reach()

    def _reach(self):
        """``(nearest pin, how far it is along the sheet)`` for every corner, or ``None`` with no pins."""
        if not bool(self.held.any()):
            return None
        import numpy
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra

        a, b = (self.threads[:, index].cpu().numpy() for index in (0, 1))
        long, count = self.lengths.cpu().numpy(), len(self.places)
        graph = coo_matrix((numpy.concatenate((long, long)), (numpy.concatenate((a, b)), numpy.concatenate((b, a)))), shape=(count, count)).tocsr()
        pins = torch.nonzero(self.held).squeeze(1).cpu().numpy()
        far, _, source = dijkstra(graph, directed=False, indices=pins, return_predecessors=True, min_only=True)
        far = torch.from_numpy(far).float()
        reached = torch.isfinite(far)
        source = torch.from_numpy(numpy.where(source < 0, 0, source)).long()
        return source.to(self.places.device), torch.where(reached, far, 1e9).to(self.places.device)


def simulated(sheet: Sheet, fabric: Fabric, frames: int, rate: float, over=None, pins=None, steps: int = 0, settle: int = 0, step=None,
              floor: float | None = None):
    """Where a sheet is from moment to moment.

    Args:
        sheet: The sheet.
        fabric: What it is made of.
        frames: Moments answered, the first the sheet as it was made or as it settled.
        rate: Moments a second.
        over: Answers ``(vertices, faces)`` of what it lies on at a moment, or ``None``. Moments before the first are below 0.
        pins: Answers ``(N, 3)`` places its pinned corners are held at for a moment, or ``None`` for where they were.
        steps: Small steps to a moment, 0 for as many as its size needs.
        settle: Moments it is let hang before the first.
        step: Called with the moments done.
        floor: Height of the ground, or ``None`` for none.

    Yields:
        ``(N, 3)`` places for each moment.
    """
    device, places = sheet.places.device, sheet.places.clone()
    # A sheet that is perfectly flat has no side to fold to until it is given one.
    out = topology.vertex_normals(places, sheet.faces).float()
    uneven = torch.rand(len(places), 1, generator=torch.Generator().manual_seed(11)).to(device) * 2 - 1
    places = torch.where(sheet.held[:, None], places, places + out * uneven * min(sheet.apart * 0.1, 0.002))
    # A pull reaches one thread farther in a step, so a sheet of more threads takes more of them.
    across = float((places.amax(0) - places.amin(0)).amax()) / max(sheet.apart, 1e-6)
    steps = int(steps) or max(8, min(120, math.ceil((8 + 0.24 * across) * 30 / max(1.0, rate))))
    dt = 1 / rate / steps
    speed = torch.zeros_like(places)
    loose = torch.where(sheet.held, 0.0, 1 / sheet.mass)
    down = places.new_tensor((0.0, -float(fabric.gravity), 0.0))
    wind = places.new_tensor(tuple(float(each) for each in fabric.wind))
    keep = (1 - float(fabric.damping) * 0.9) ** (1 / (rate * steps) * 6)
    soft_thread = float(fabric.stretch) * 1e-3 / dt ** 2
    soft_fold = (10 ** (-1.5 - 5.5 * float(fabric.bend))) / dt ** 2
    blows = bool(wind.any())

    def rounds(pairs, long, groups, soft, slack):
        """What each group of threads needs to be pulled on together."""
        made = []
        for index, group in enumerate(groups):
            a, b = pairs[group].unbind(-1)
            # The last group of many holds the threads that share corners after all.
            share = (0.25 if index >= MOST_GROUPS else 1.0) / (loose[a] + loose[b] + soft).clamp_min(1e-9)
            made.append((a, b, long[group][:, None], (loose[a] * share)[:, None], (loose[b] * share)[:, None], slack))
        return made

    pulls = rounds(sheet.threads, sheet.lengths, sheet.thread_groups, soft_thread, SLACK) + rounds(sheet.folds, sheet.spans, sheet.fold_groups, soft_fold, 1.0)
    near_pairs = None
    before = None if over is None else over(-int(settle))
    under = None if before is None else Near(*before)
    moved, asked, room, spot, face, weights = None, None, None, None, None, None
    reach, small = max(0.12, fabric.thickness * 4), max(0.02, fabric.thickness * 3)

    for moment in range(-int(settle), int(frames)):
        if moment > -int(settle):
            clock = (moment + settle) / rate
            if over is not None:
                after = over(moment)
                was, moved = before[0], None
                if after[0] is not was:
                    moved, before, asked = after[0] - was, after, None
                    most_moved = float(moved.norm(dim=-1).max())
            target = None if pins is None else pins(moment)
            start = places.clone()
            for part in range(steps):
                if under is not None:
                    if asked is not None:
                        gone = (places - asked if drift is None else places - asked - drift * ((part - asked_at) / steps)).norm(dim=-1)
                        gone = gone if moved is None else gone + ~near * most_moved * ((part - asked_at) / steps)
                    # Nearest places hold until a corner has gone a share of the way it was off.
                    if asked is None or bool((gone > room).any()):
                        if moved is not None:
                            under.stand(was + moved * (part / steps))
                        held = None if spot is None else (face, weights, near)
                        spot, out, far_off, face, weights = under.nearest(places, reach, small, held)
                        inside = torch.isfinite(far_off) & (((places - spot) * out).sum(-1) < 0)
                        if held is not None:
                            # What slipped in goes back out where it came in, not at whatever side is nearest now.
                            back = inside & held[2] & outside
                            face, weights = torch.where(back, held[0], face), torch.where(back[:, None], held[1], weights)
                            spot = torch.where(back[:, None], under.at(face, weights), spot)
                            out = torch.where(back[:, None], torch.nn.functional.normalize(under.outward(face, weights), dim=-1), out)
                            inside &= ~back
                        outside = ~inside
                        drift = None if moved is None else (moved[under.faces[face]] * weights[..., None]).sum(1)
                        near, asked, asked_at = torch.isfinite(far_off), places.clone(), part
                        room = torch.where(near, (far_off * 0.35).clamp_min(max(0.004, fabric.thickness)), small - fabric.thickness)
                if fabric.itself and part % max(1, steps // 2) == 0:
                    near_pairs = _close(sheet, places, fabric.thickness * 1.6)
                force = down
                if blows:
                    corner = places[sheet.faces]
                    square = torch.linalg.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]) / 2
                    swell = 1 + fabric.gusts * (0.6 * math.sin(clock * 2.3 + part * dt * 2.3) + 0.4 * math.sin(clock * 5.1 + 1.3))
                    ripple = 1 + fabric.gusts * 0.5 * torch.sin(corner[:, 0, 0] * 9 + corner[:, 0, 1] * 7 + clock * 6)
                    blown = wind * swell - speed[sheet.faces].mean(1)
                    press = square * ((blown * square).sum(-1) / square.norm(dim=-1).clamp_min(1e-12) * 0.6 * ripple)[:, None]
                    lift = torch.zeros_like(places).index_add_(0, sheet.faces.reshape(-1), press.repeat_interleave(3, 0) / 3)
                    force = down + lift / (sheet.mass * fabric.weight)[:, None] * 1.2
                last = places.clone()
                speed = (speed + force * dt) * keep
                most = 0.4 * max(sheet.apart, 0.004) / dt
                fast = speed.norm(dim=-1, keepdim=True)
                speed = speed * (most / fast.clamp_min(1e-9)).clamp_max(1)
                places = places + speed * dt * (~sheet.held)[:, None]
                if target is not None:
                    share = (part + 1) / steps
                    places = torch.where(sheet.held[:, None], start + (target - start) * share, places)
                for a, b, long, own, other, slack in pulls:
                    way = places[a] - places[b]
                    gap = 1 - long / torch.linalg.vector_norm(way, dim=-1, keepdim=True).clamp_min(1e-9)
                    way *= gap if slack == 1 else torch.maximum(gap, gap * slack)
                    places.index_add_(0, a, way * own, alpha=-1)
                    places.index_add_(0, b, way * other)
                if sheet.reach is not None:
                    # No corner hangs farther from its pin than the sheet is long, which many small pulls take long to say.
                    pin, long = sheet.reach
                    way = places - places[pin]
                    far = way.norm(dim=-1)
                    over_ = (far > long * (1.01 + fabric.stretch * 0.1)) & ~sheet.held
                    places = torch.where(over_[:, None], places[pin] + way * (long * (1.01 + fabric.stretch * 0.1) / far.clamp_min(1e-9))[:, None], places)
                if near_pairs is not None and len(near_pairs):
                    a, b = near_pairs.unbind(-1)
                    way = places[a] - places[b]
                    far = way.norm(dim=-1).clamp_min(1e-9)
                    deep = (fabric.thickness * 1.2 - far).clamp_min(0)
                    # Shared out among all that press on a corner, so a crowd pushes no harder than one.
                    many = torch.zeros(len(places), device=device).index_add_(0, a, (deep > 0).float()).index_add_(0, b, (deep > 0).float())
                    push = way / far[:, None] * (deep * 0.5)[:, None]
                    apart = torch.zeros_like(places).index_add_(0, a, push).index_add_(0, b, push, alpha=-1)
                    places = places + apart / many.clamp_min(1)[:, None] * (~sheet.held)[:, None]
                if under is not None:
                    at = spot if drift is None else spot + drift * ((part + 1 - asked_at) / steps)
                    deep = fabric.thickness - ((places - at) * out).sum(-1)
                    hit = near & (deep > 0) & ~sheet.held
                    slid = places - last - (0 if drift is None else drift / steps)
                    slid = slid - out * (slid * out).sum(-1, keepdim=True)
                    grip = (fabric.friction * 2 * deep.clamp_min(0) / slid.norm(dim=-1).clamp_min(1e-9)).clamp_max(1)
                    places = torch.where(hit[:, None], places + out * deep[:, None] - slid * grip[:, None], places)
                if floor is not None:
                    deep = floor + fabric.thickness - places[:, 1]
                    slid = (places - last) * places.new_tensor((1.0, 0.0, 1.0))
                    grip = (fabric.friction * 2 * deep.clamp_min(0) / slid.norm(dim=-1).clamp_min(1e-9)).clamp_max(1)
                    landed = places - slid * grip[:, None]
                    landed[:, 1] = floor + fabric.thickness
                    places = torch.where(((deep > 0) & ~sheet.held)[:, None], landed, places)
                speed = (places - last) / dt
        if step is not None:
            step(moment + settle + 1)
        if moment >= 0:
            yield places.clone()


def _close(sheet: Sheet, places, reach: float):
    """Pairs of corners that come near each other without being neighbours."""
    boxes = _Boxes(places - reach / 2, places + reach / 2)
    one, two = _touching(boxes, boxes)
    apart = (one < two) & ((sheet.places[one] - sheet.places[two]).norm(dim=-1) > max(reach * 1.2, sheet.apart * 1.6))
    return torch.stack((one[apart], two[apart]), -1)
