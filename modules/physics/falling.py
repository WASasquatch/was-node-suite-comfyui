"""A model's parts as bodies, and what became of them put back into it."""

from __future__ import annotations

import torch

from ..character.turns import quaternion_of
from ..mesh import clean, topology
from ..mesh.shatter import KEY
from ..model3d.instances import placed
from ..model3d.scene import Animation, Channel, Skeleton

__all__ = ["Falling", "gathered"]

#: Most triangles copies may come to once each has a bone of its own.
MOST = 30_000_000


class Falling:
    """Bodies made of a model's parts.

    Attributes:
        solids: ``(vertices, faces)`` of every different solid.
        shapes: Which of them each body is.
        frames: ``(4, 4)`` where each body's solid stands, or ``None`` for as it is.
        members: ``(part, triangles or None, copy or None)`` for each body: what it is made of.
    """

    def __init__(self):
        self.solids, self.shapes, self.frames, self.members, self.names = [], [], [], [], []

    @property
    def count(self) -> int:
        """Number of bodies."""
        return len(self.shapes)

    def add(self, vertices, faces, name: str, members, frames=(None,)) -> None:
        """One solid, and a body for every place it stands at."""
        self.solids.append((vertices, faces))
        for copy, frame in enumerate(frames):
            self.shapes.append(len(self.solids) - 1)
            self.frames.append(frame)
            self.members.append([(part, chosen, None if frame is None else copy) for part, chosen in members])
            self.names.append(name if frame is None else f"{name} {copy + 1}")

    def standing(self, shapes):
        """``(shape, places, turns, sizes)`` of every body, about its solid's own middle and axes."""
        shape = torch.tensor(self.shapes)
        eye = torch.eye(4, dtype=torch.float64)
        frame = torch.stack([eye if each is None else each.double() for each in self.frames])
        sizes = torch.linalg.det(frame[:, :3, :3]).clamp_min(1e-30) ** (1 / 3)
        turns = frame[:, :3, :3] / sizes[:, None, None]
        places = torch.einsum("nij,nj->ni", frame[:, :3, :3], shapes.middles[shape]) + frame[:, :3, 3]
        return shape, places, turns @ shapes.turns[shape], sizes

    def lowest(self) -> float:
        """Height of the lowest corner of any body."""
        found = []
        for index, frame in zip(self.shapes, self.frames):
            vertices = self.solids[index][0].double()
            found.append(float(vertices[:, 1].min()) if frame is None else float((vertices @ frame[1, :3].double()).min() + frame[1, 3]))
        return min(found)

    def notes(self, shapes) -> list[str]:
        """What to know about solids that are not closed."""
        open_ = [name for name, index in zip(self.names, self.shapes) if not shapes.closed[index]]
        return [f"not closed, taken as thin shells: {', '.join(open_[:6])}" + (f" and {len(open_) - 6} more" if len(open_) > 6 else "")] if open_ else []

    def _moves(self, first, now) -> torch.Tensor:
        """``(B, 4, 4)`` how each body has moved since the start of its fall."""
        places, turns = (torch.from_numpy(each) for each in now)
        old, before = (torch.from_numpy(each) for each in first)
        whole = torch.eye(4, dtype=torch.float64).repeat(self.count, 1, 1)
        whole[:, :3, :3] = turns @ before.transpose(1, 2)
        whole[:, :3, 3] = places - torch.einsum("nij,nj->ni", whole[:, :3, :3], old)
        return whole

    def settled(self, model, first, now) -> None:
        """Leave every body where it came to rest, changed in place."""
        moves = self._moves(first, now)
        moved: dict[int, list] = {}
        for body, members in enumerate(self.members):
            for part, chosen, copy in members:
                moved.setdefault(part, []).append((body, chosen, copy))
        for index, rows in moved.items():
            part = model.parts[index]
            part.joints = part.weights = None
            if part.instances is not None:
                order = torch.tensor([body for body, _, _ in sorted(rows, key=lambda each: each[2])])
                part.instances = (moves[order] @ part.instances.double()).float()
                continue
            owner = torch.full((part.vertex_count,), rows[0][0], dtype=torch.int64)
            for body, chosen, _ in rows:
                if chosen is not None:
                    owner[part.faces.long()[chosen].reshape(-1)] = body
            _shift(part, moves[owner])

    def animated(self, model, first, track, rate: float, clip, others) -> None:
        """Give every body a bone and the bones their fall, changed in place.

        Args:
            model: The model.
            first: ``(places, turns)`` before anything was lifted or let go.
            track: ``(places, turns)`` of every moment.
            rate: Moments a second.
            clip: The motion the rest of the model has meanwhile, or ``None``.
            others: Parts that do not fall.

        Raises:
            ValueError: The copies come to too many triangles.
        """
        total = sum(model.parts[part].triangle_count for members in self.members for part, _, copy in members if copy is not None)
        if total > MOST:
            raise ValueError(f"these copies come to {total / 1e6:,.0f} million triangles once each moves by itself, over the {MOST / 1e6:,.0f} million "
                             "allowed. Scatter fewer, thin what is scattered with Mesh Decimate, or choose `settled`")
        skeleton = model.skeleton
        begin = 0 if skeleton is None else skeleton.count
        rest = torch.eye(4, dtype=torch.float64).repeat(self.count, 1, 1)
        rest[:, :3, 3] = torch.from_numpy(first[0])
        taken = set() if skeleton is None else set(skeleton.names)
        names = []
        for number, name in enumerate(self.names):
            name = name if name not in taken else f"{name} body {number + 1}"
            taken.add(name)
            names.append(name)
        bones = Skeleton(names, torch.full((self.count,), -1, dtype=torch.int64), rest.float(), torch.linalg.inv(rest).float())
        if skeleton is not None:
            bones = Skeleton([*skeleton.names, *names], torch.cat((skeleton.parents, bones.parents)), torch.cat((skeleton.rest, bones.rest)),
                             torch.cat((skeleton.inverse_bind, bones.inverse_bind)), skeleton.humanoid)
        owners: dict[int, torch.Tensor] = {}
        for body, members in enumerate(self.members):
            for index, chosen, copy in members:
                part = model.parts[index]
                size = part.vertex_count
                if index not in owners:
                    owners[index] = torch.zeros(size if copy is None else size * len(part.instances), dtype=torch.int64)
                if copy is not None:
                    owners[index][copy * size:(copy + 1) * size] = body
                elif chosen is None:
                    owners[index][:] = body
                else:
                    owners[index][part.faces.long()[chosen].reshape(-1)] = body
        for index, owner in owners.items():
            if model.parts[index].instances is not None:
                model.parts[index] = placed(model.parts[index], model.parts[index].instances)
            part = model.parts[index]
            part.joints = torch.zeros((part.vertex_count, 4), dtype=torch.int64)
            part.weights = torch.zeros((part.vertex_count, 4))
            part.joints[:, 0], part.weights[:, 0] = owner + begin, 1.0
        model.skeleton = bones
        places = torch.stack([torch.from_numpy(each[0]) for each in track])
        before = torch.from_numpy(first[1]).transpose(1, 2)
        turns = torch.stack([quaternion_of(torch.from_numpy(each[1]) @ before) for each in track])
        sign = torch.where((turns[1:] * turns[:-1]).sum(-1) < 0, -1.0, 1.0).double().cumprod(0)
        turns = torch.cat((turns[:1], turns[1:] * sign[..., None]))
        times = torch.arange(len(track), dtype=torch.float64) / rate
        channels = []
        for body in range(self.count):
            for path, values in (("translation", places[:, body]), ("rotation", turns[:, body])):
                # Keys along a stretch where nothing changes say nothing.
                change = (values[1:] - values[:-1]).abs().amax(-1) > 1e-7
                keep = torch.ones(len(values), dtype=torch.bool)
                keep[1:-1] = change[1:] | change[:-1]
                channels.append(Channel(begin + body, path, times[keep].float(), values[keep].float()))
        if clip is not None:
            clip.channels = [*clip.channels, *channels]
            model.animations.sort(key=lambda each: each is not clip)
        else:
            model.animations.insert(0, Animation("fall", channels))


def _shift(part, moves) -> None:
    """Move every vertex of a part by its own matrix."""
    turn = moves[:, :3, :3]
    part.vertices = (torch.einsum("nij,nj->ni", turn, part.vertices.double()) + moves[:, :3, 3]).float()
    if part.normals is not None:
        part.normals = torch.einsum("nij,nj->ni", turn, part.normals.double()).float()
    if part.tangents is not None:
        part.tangents = torch.cat((torch.einsum("nij,nj->ni", turn, part.tangents[:, :3].double()).float(), part.tangents[:, 3:].float()), -1)
    for morph in part.morphs.values():
        morph.positions = torch.einsum("nij,nj->ni", turn, morph.positions.double()).float()
        if morph.normals is not None:
            morph.normals = torch.einsum("nij,nj->ni", turn, morph.normals.double()).float()


def gathered(model, chosen: list[int], loose: bool = False) -> Falling:
    """The bodies in some parts of a model.

    Args:
        model: The model. A part copied unevenly is changed to triangles of its own.
        chosen: The parts.
        loose: Take what does not touch within a part as bodies of its own.
    """
    made = Falling()
    pieces: dict = {}
    for index in chosen:
        part = model.parts[index]
        name = part.name or f"part {index}"
        if part.instances is not None and KEY in part.extras:
            count = len(part.instances)
            part = model.parts[index] = placed(part, part.instances)
            each = part.triangle_count // count
            for copy in range(count):
                pieces.setdefault((part.extras[KEY], copy), []).append((index, torch.arange(copy * each, (copy + 1) * each)))
            continue
        if part.instances is not None:
            frames = part.instances.double()
            turn = frames[:, :3, :3]
            size = turn.norm(dim=1)
            even = bool(((size - size.mean(-1, keepdim=True)).abs() < 0.01 * size.mean(-1, keepdim=True)).all()) and bool((torch.linalg.det(turn) > 0).all())
            if even:
                made.add(part.vertices, part.faces, name, [(index, None)], list(frames))
                continue
            count = len(part.instances)
            part = model.parts[index] = placed(part, part.instances)
            each = part.triangle_count // count
            for copy in range(count):
                rows = torch.arange(copy * each, (copy + 1) * each)
                made.add(part.vertices, part.faces.long()[rows], f"{name} {copy + 1}", [(index, rows)])
            continue
        if KEY in part.extras:
            pieces.setdefault((part.extras[KEY], 0), []).append((index, None))
            continue
        if loose:
            names, spots = clean.position_ids(part.vertices)
            faces = names[part.faces.long()]
            group = topology.union_find(len(spots), torch.cat((faces[:, 0], faces[:, 1])), torch.cat((faces[:, 1], faces[:, 2])))
            owner = group[faces[:, 0]]
            shells = owner.unique().tolist()
            if len(shells) > 1:
                for number, shell in enumerate(shells):
                    rows = torch.nonzero(owner == shell).squeeze(1)
                    made.add(part.vertices, part.faces.long()[rows], f"{name} {number + 1}", [(index, rows)])
                continue
        made.add(part.vertices, part.faces, name, [(index, None)])
    for members in pieces.values():
        vertices, faces, so_far = [], [], 0
        for index, rows in members:
            part = model.parts[index]
            vertices.append(part.vertices)
            faces.append((part.faces.long() if rows is None else part.faces.long()[rows]) + so_far)
            so_far += part.vertex_count
        made.add(torch.cat(vertices), torch.cat(faces), model.parts[members[0][0]].name or "piece", members)
    # Only corners a solid uses count towards its size.
    for at, (vertices, faces) in enumerate(made.solids):
        used, index = torch.unique(faces.long(), return_inverse=True)
        made.solids[at] = vertices[used], index.reshape(-1, 3)
    return made
