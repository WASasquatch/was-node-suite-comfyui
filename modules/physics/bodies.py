"""What moving things are made of: a model's triangles from moment to moment."""

from __future__ import annotations

__all__ = ["Bodies", "Followed", "Together"]

import torch

from ..character.motion import matrices_at
from ..mesh.bvh import TriangleBVH
from ..model3d.instances import placed


class Bodies:
    """Parts of a model, posed by a clip.

    Attributes:
        faces: ``(F, 3)`` corners of every part's triangles.
        moves: Whether any of them is moved by the clip.
    """

    def __init__(self, model, chosen: list[int], animation, times: torch.Tensor, device, lead: float = 0.0):
        self.device, vertices, faces, joints, weights = device, [], [], [], []
        so_far, wide = 0, max([1, *(model.parts[index].joints.shape[1] for index in chosen if model.parts[index].joints is not None)])
        for index in chosen:
            part = model.parts[index]
            part = part if part.instances is None else placed(part, part.instances)
            count = part.vertex_count
            bones, shares = torch.zeros((count, wide), dtype=torch.int64), torch.zeros((count, wide))
            if part.joints is not None and part.weights is not None and model.skeleton is not None:
                # The first number is kept for what no bone moves.
                bones[:, :part.joints.shape[1]] = part.joints.long().clamp(0, model.skeleton.count - 1) + 1
                shares[:, :part.weights.shape[1]] = part.weights.float()
                shares = shares / shares.sum(-1, keepdim=True).clamp_min(1e-9)
            else:
                shares[:, 0] = 1
            vertices.append(part.vertices.float())
            faces.append(part.faces.long() + so_far)
            joints.append(bones)
            weights.append(shares)
            so_far += count
        empty = not chosen
        self.vertices = torch.zeros((0, 3), device=device) if empty else torch.cat(vertices).to(device)
        self.faces = torch.zeros((0, 3), dtype=torch.int64, device=device) if empty else torch.cat(faces).to(device)
        self.joints = None if empty else torch.cat(joints).to(device)
        self.weights = None if empty else torch.cat(weights).to(device)
        self.moves = False
        if model.skeleton is not None and not empty and bool((self.joints > 0).any()):
            whole = matrices_at(model.skeleton, animation, times, lead) @ model.skeleton.inverse_bind.double()
            still = torch.eye(4, dtype=torch.float64).expand(len(times), 1, 4, 4)
            self.skins = torch.cat((still, whole), 1).float().to(device)
            self.moves = len(times) > 1 and bool((self.skins - self.skins[:1]).abs().amax() > 1e-6)
        else:
            self.joints = None
        self._first = None

    def at(self, moment: int) -> torch.Tensor:
        """``(V, 3)`` where every corner is, the same tensor each time where nothing moves."""
        if self.joints is None:
            return self.vertices
        if not self.moves:
            moment = 0
            if self._first is not None:
                return self._first
        skins = self.skins[min(moment, len(self.skins) - 1)]
        moved = torch.zeros_like(self.vertices)
        for column in range(self.joints.shape[1]):
            skin = skins[self.joints[:, column]]
            moved += (torch.einsum("nij,nj->ni", skin[:, :3, :3], self.vertices) + skin[:, :3, 3]) * self.weights[:, column, None]
        if not self.moves:
            self._first = moved
        return moved


class Together:
    """Several models' bodies as one.

    Attributes:
        faces: ``(F, 3)`` corners of every triangle.
        moves: Whether any of them moves.
    """

    def __init__(self, several: list[Bodies]):
        self.several = [each for each in several if len(each.faces)]
        self.moves = any(each.moves for each in self.several)
        faces, so_far = [], 0
        for each in self.several:
            faces.append(each.faces + so_far)
            so_far += len(each.vertices)
        self.faces = torch.cat(faces) if faces else torch.zeros((0, 3), dtype=torch.int64)
        self._first = None

    def at(self, moment: int) -> torch.Tensor:
        """``(V, 3)`` where every corner is, the same tensor each time where nothing moves."""
        if self._first is None or self.moves:
            self._first = self.several[0].at(moment) if len(self.several) == 1 else torch.cat([each.at(moment) for each in self.several])
        return self._first


class Followed:
    """Places moved by the bones that move the nearest spot of a body, neighbours alike.

    Attributes:
        far: ``(N,)`` how far each was from it.
    """

    def __init__(self, places: torch.Tensor, bodies: Bodies):
        self.skins = bodies.skins
        vertices, count = bodies.at(0), bodies.skins.shape[1]
        self.far, face, share, _ = TriangleBVH(vertices, bodies.faces, device=vertices.device).closest_point(places)
        corner = bodies.faces[face.clamp_min(0)]
        own = torch.zeros((len(places), count), device=places.device)
        own.scatter_add_(1, bodies.joints[corner].flatten(1), (bodies.weights[corner] * share[..., None]).flatten(1))
        # Where the nearest spot jumps from one limb to another, the places between are moved by both.
        width = max(0.03, float(self.far.median()))
        self.weights = torch.cat([torch.softmax(-(torch.cdist(some, places) / width) ** 2 / 2, -1) @ own for some in places.split(2048)])
        first = self._skin(0).double()
        self.places = torch.linalg.solve(first[:, :3, :3], places.double() - first[:, :3, 3]).float()

    def _skin(self, moment: int) -> torch.Tensor:
        """``(N, 4, 4)`` how each place is moved."""
        return torch.einsum("nj,jab->nab", self.weights, self.skins[min(moment, len(self.skins) - 1)])

    def at(self, moment: int) -> torch.Tensor:
        """``(N, 3)`` where the places have gone."""
        skin = self._skin(moment)
        return torch.einsum("nij,nj->ni", skin[:, :3, :3], self.places) + skin[:, :3, 3]
