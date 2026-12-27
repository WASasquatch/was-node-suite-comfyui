"""The nearest place on a mesh, and which side of it something is."""

from __future__ import annotations

import math

import torch

from ..mesh import clean, topology
from ..mesh.boolean import _Boxes, _touching
from ..mesh.bvh import TriangleBVH, closest_point_on_triangles

__all__ = ["Near"]

#: Pairs of a point and a triangle compared at once.
AT_ONCE = 2_000_000


class Near:
    """Triangles asked for the nearest place to each of many points.

    Attributes:
        faces: ``(F, 3)`` corners.
        vertices: ``(V, 3)`` where they stand now.
    """

    def __init__(self, vertices: torch.Tensor, faces: torch.Tensor):
        self.faces, self.names = faces, clean.position_ids(vertices)[0]
        self.first = torch.zeros(int(self.names.max()) + 1 if len(self.names) else 0, dtype=torch.int64, device=vertices.device)
        self.first[self.names] = torch.arange(len(self.names), device=vertices.device)
        self.sides = topology.edge_topology(self.names[faces], len(self.first)).face_edges
        self.stand(vertices)

    def stand(self, vertices: torch.Tensor) -> None:
        """Take them as they stand now."""
        self.vertices, corner = vertices, vertices[self.faces]
        self.corners = corner.unbind(1)
        self.normals = torch.nn.functional.normalize(torch.linalg.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]), dim=-1)
        self.round = topology.vertex_normals(vertices[self.first], self.names[self.faces]).float()[self.names]
        count = int(self.sides.max()) + 1 if len(self.sides) else 0
        self.edges = torch.zeros((count, 3), device=vertices.device).index_add_(0, self.sides.reshape(-1), self.normals.float().repeat_interleave(3, 0))
        self.boxes = _Boxes(corner.amin(1), corner.amax(1))

    def everywhere(self, places: torch.Tensor, reach: float | torch.Tensor = math.inf):
        """``(place, way out, how far, triangle, weights)`` of the nearest triangle, wherever it is."""
        far, face, weights, spot = TriangleBVH(self.vertices, self.faces, device=places.device).closest_point(places, max_distance=reach)
        return self._told(places, spot, far, face.clamp_min(0), weights)

    def nearest(self, places: torch.Tensor, reach: float, small, last=None, path: torch.Tensor | None = None):
        """The nearest triangle, the distance infinite where none is near.

        Args:
            places: ``(N, 3)`` where to ask.
            reach: How far to look from inside it, and everywhere the first time.
            small: How far to look otherwise, one number or ``(N,)``.
            last: ``(triangles, weights, found)`` from the time before.
            path: ``(N, 3)`` where each is going, looked along as well.

        Returns:
            ``(place, way out, how far, triangle, weights)``. The way out points away from the triangles' front, inside or out.
        """
        if last is None:
            return self.everywhere(places, reach)
        face, weights, found = last
        way = places - self.at(face, weights)
        deep = found & ((way * self.outward(face, weights)).sum(-1) < 0)
        small = torch.as_tensor(small, dtype=places.dtype, device=places.device)
        most = torch.where(deep, torch.maximum(way.norm(dim=-1) * 1.001 + 1e-5, small).clamp_max(reach), small)
        low, high = places - most[:, None], places + most[:, None]
        if path is not None:
            low, high = torch.minimum(low, low + path), torch.maximum(high, high + path)
            most = most + path.norm(dim=-1)
        point, triangle = _touching(_Boxes(low, high), self.boxes)
        found = [closest_point_on_triangles(places[some], *(each[others] for each in self.corners))
                 for some, others in zip(point.split(AT_ONCE), triangle.split(AT_ONCE))]
        square, share = (torch.cat(each) for each in zip(*found)) if found else (places.new_zeros(0), places.new_zeros((0, 3)))
        least = torch.full((len(places),), math.inf, device=places.device).scatter_reduce_(0, point, square, "amin")
        wins = torch.nonzero(square == least[point]).squeeze(1)
        pick = torch.full_like(face, -1)
        pick[point[wins]] = wins
        some = pick >= 0
        face, weights = torch.zeros_like(face), torch.zeros_like(weights)
        face[some], weights[some] = triangle[pick[some]], share[pick[some]]
        far = least.sqrt()
        return self._told(places, self.at(face, weights), torch.where(far <= most, far, math.inf), face, weights)

    def _told(self, places, spot, far, face, weights):
        """The answer with the way out added."""
        way = places - spot
        side = torch.where((way * self.outward(face, weights)).sum(-1) >= 0, 1.0, -1.0)
        clear = (far > 1e-5) & torch.isfinite(far)
        out = torch.where(clear[:, None], way / torch.where(clear, far, 1.0)[:, None] * side[:, None], self.normals[face])
        return spot, out, far, face, weights

    def at(self, face: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """The place in a triangle ``weights`` name."""
        return sum(each[face] * weights[:, index, None] for index, each in enumerate(self.corners))

    def outward(self, face: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Which way is out there: the triangle's own, or on an edge or a corner that of every triangle which meets there."""
        none = weights < 1e-4
        many = none.sum(-1)
        # The side across from corner 0 is the one from corner 1 to corner 2.
        edge = self.edges[self.sides[face, (none.long().argmax(-1) + 1) % 3]]
        corner = self.round[self.faces[face, weights.argmax(-1)]]
        return torch.where((many == 0)[:, None], self.normals[face], torch.where((many == 1)[:, None], edge, corner))
