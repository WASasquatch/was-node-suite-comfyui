"""New geometry while it is put together, and the model parts it becomes.

Places are float64 and shared by every triangle that meets there. Directions and texture coordinates are held by each
triangle's own corners.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import clean

__all__ = ["Built", "creased", "ends", "joined", "part", "volume"]


@dataclass
class Built:
    """Triangles on shared places.

    Attributes:
        places: ``(P, 3)`` float64 places.
        faces: ``(F, 3)`` int64 places of each triangle, counter-clockwise seen from outside.
        normals: ``(F, 3, 3)`` direction at each corner.
        uvs: ``(F, 3, 2)`` texture coordinates at each corner.
        kinds: ``(F,)`` int64, which part of the shape a triangle belongs to.
    """

    places: torch.Tensor
    faces: torch.Tensor
    normals: torch.Tensor
    uvs: torch.Tensor
    kinds: torch.Tensor

    def moved(self, places) -> Built:
        """The same triangles standing at other places."""
        return Built(places, self.faces, self.normals, self.uvs, self.kinds)


def creased(places: torch.Tensor, faces: torch.Tensor, angle: float) -> torch.Tensor:
    """The direction at each corner, smooth over folds below ``angle`` degrees.

    Returns:
        ``(F, 3, 3)`` float64 unit directions.
    """
    if not len(faces):
        return places.new_zeros((0, 3, 3))
    surface = clean.Surface(places, faces, topo=torch.arange(len(places), device=places.device), positions=places)
    turned, _ = clean.recompute_normals(surface, angle, by_area=True)
    return turned.attributes["normals"].double()[turned.faces]


def joined(pieces: list[Built]) -> Built:
    """Several pieces as one, places standing at the same spot shared."""
    places, faces, so_far = [], [], 0
    for piece in pieces:
        places.append(piece.places)
        faces.append(piece.faces + so_far)
        so_far += len(piece.places)
    places, faces = torch.cat(places), torch.cat(faces)
    spots, index = torch.unique(places, dim=0, return_inverse=True)
    faces = index[faces]
    whole = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])
    normals, uvs, kinds = (torch.cat([getattr(piece, name) for piece in pieces])[whole] for name in ("normals", "uvs", "kinds"))
    return Built(spots, faces[whole], normals, uvs, kinds)


def ends(built: Built) -> int:
    """How many edges only one triangle has."""
    edges = torch.cat([built.faces[:, [0, 1]], built.faces[:, [1, 2]], built.faces[:, [2, 0]]]).sort(-1).values
    return int((torch.unique(edges, dim=0, return_counts=True)[1] == 1).sum()) if len(edges) else 0


def volume(built: Built) -> float:
    """The space inside, in cubic units, below 0 where the triangles face inwards."""
    a, b, c = (built.places[built.faces[:, index]] for index in range(3))
    return float((a * torch.linalg.cross(b, c)).sum() / 6)


def part(built: Built, name: str, material, chosen=None, label: str = ""):
    """Triangles as a part of a model, corners that agree sharing one vertex.

    Args:
        built: The triangles.
        name: What the part is called.
        material: Its material.
        chosen: ``(F,)`` bool, the triangles taken, or ``None`` for all of them.
        label: The part's role.
    """
    from ..model3d.scene import Part

    faces, normals, uvs = built.faces, built.normals, built.uvs
    if chosen is not None:
        faces, normals, uvs = faces[chosen], normals[chosen], uvs[chosen]
    corner = faces.reshape(-1)
    normals, uvs = normals.reshape(-1, 3), uvs.reshape(-1, 2)
    keys = torch.cat((corner[:, None], (normals * 4096).round().long(), (uvs * 1048576).round().long()), -1)
    found, index = torch.unique(keys, dim=0, return_inverse=True)
    first = torch.full((len(found),), len(corner), dtype=torch.int64, device=corner.device)
    first.scatter_reduce_(0, index, torch.arange(len(corner), device=corner.device), "amin")
    return Part(name=name, vertices=built.places[corner[first]].float().cpu(), faces=index.reshape(-1, 3).cpu(), material=material,
                label=label, normals=normals[first].float().cpu(), uvs=uvs[first].float().cpu())
