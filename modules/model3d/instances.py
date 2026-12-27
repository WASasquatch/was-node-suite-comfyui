"""Parts drawn many times: the places they stand at, and turning those into triangles."""

from __future__ import annotations

__all__ = ["MOST", "normal_matrix", "placed", "realised"]

from dataclasses import replace

import torch

from .scene import Model3D, MorphTarget, Part

#: Triangles copies may come to once each has its own.
MOST = 60_000_000


def normal_matrix(matrices: torch.Tensor) -> torch.Tensor:
    """``(I, 3, 3)`` what turns directions along with ``(I, 4, 4)`` places."""
    return torch.linalg.inv(matrices[:, :3, :3]).transpose(1, 2)


def placed(part: Part, matrices: torch.Tensor) -> Part:
    """A part's triangles once at every place.

    Args:
        part: The part, its own places left out of account.
        matrices: ``(I, 4, 4)`` places.

    Returns:
        One static part holding every copy.
    """
    matrices = matrices.double()
    many, count = len(matrices), part.vertex_count
    turn, move = matrices[:, :3, :3].transpose(1, 2), matrices[:, None, :3, 3]
    vertices = (torch.matmul(part.vertices.double()[None], turn) + move).float().reshape(-1, 3)
    faces = (part.faces.long()[None] + torch.arange(many)[:, None, None] * count)
    mirrored = torch.linalg.det(matrices[:, :3, :3]) < 0
    faces = torch.where(mirrored[:, None, None], faces.flip(-1), faces).reshape(-1, 3)
    ways = normal_matrix(matrices).transpose(1, 2)

    def turned(values, by):
        return torch.nn.functional.normalize(torch.matmul(values[:, :3].double()[None], by), dim=-1).float()

    def repeated(values):
        return None if values is None else values.repeat(many, *([1] * (values.ndim - 1)))

    normals = None if part.normals is None else turned(part.normals, ways).reshape(-1, 3)
    tangents = None
    if part.tangents is not None:
        side = part.tangents[:, 3:].float()[None] * torch.where(mirrored, -1.0, 1.0)[:, None, None]
        tangents = torch.cat((turned(part.tangents, turn), side), -1).reshape(-1, 4)
    morphs = {name: MorphTarget(torch.matmul(morph.positions.double()[None], turn).float().reshape(-1, 3)) for name, morph in part.morphs.items()}
    return replace(part, vertices=vertices, faces=faces, polygons=None, uvs=repeated(part.uvs), normals=normals, tangents=tangents,
                   colors=repeated(part.colors), joints=None, weights=None, morphs=morphs, instances=None)


def realised(model: Model3D) -> Model3D:
    """A model whose copies are triangles of their own, changed in place.

    Raises:
        ValueError: They would come to more than :data:`MOST` triangles.
    """
    total = sum(part.triangle_count * (1 if part.instances is None else len(part.instances)) for part in model.parts)
    if total > MOST and any(part.instances is not None for part in model.parts):
        raise ValueError(f"these copies come to {total / 1e6:,.0f} million triangles once each has its own, over the {MOST / 1e6:,.0f} million "
                         "this can hold. Scatter fewer, or lower the triangles of what is scattered with Mesh Decimate. Three Load Model "
                         "draws them without this")
    for index, part in enumerate(model.parts):
        if part.instances is not None:
            model.parts[index] = placed(part, part.instances)
    return model
