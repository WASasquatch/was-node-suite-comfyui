"""What the pose panel is given to draw, and the turns it writes."""

from __future__ import annotations

import re

import torch

from . import bones
from .turns import euler

__all__ = ["joints", "parsed"]

#: One line of turns: a bone and three numbers.
LINE = re.compile(r"^\s*([A-Za-z]{2,40})\s*[:=]\s*(-?[\d.]{1,12})\s*,\s*(-?[\d.]{1,12})\s*,\s*(-?[\d.]{1,12})\s*$")


def parsed(text, most: int) -> dict[str, torch.Tensor]:
    """The turns written on a node.

    Args:
        text: One bone a line, as ``leftUpperArm: 0, 0, -60``.
        most: Letters it may run to.

    Returns:
        Bone name to ``(4,)`` turn.

    Raises:
        ValueError: A line cannot be read or names no bone.
    """
    text = str(text or "")
    if len(text) > most:
        raise ValueError(f"the turns run to {len(text):,} letters, and {most:,} is the most")
    known = {bone.lower(): bone for bone in bones.TPOSE_DIRECTIONS}
    known.update({bone.lower(): bone for bone in ("leftEye", "rightEye", "jaw")})
    found = {}
    for line in re.split(r"[\n;]", text):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        read = LINE.match(line)
        bone = known.get(read.group(1).lower()) if read else None
        if bone is None:
            raise ValueError(f"'{line.strip()[:60]}' is not a turn. Write a bone and three angles, as `leftUpperArm: 0, 0, -60`. The bones are "
                             + ", ".join(sorted(known.values())[:60]))
        try:
            found[bone] = euler([float(read.group(index)) for index in (2, 3, 4)])
        except ValueError:
            raise ValueError(f"'{line.strip()[:60]}' holds a number that cannot be read") from None
    return found


def joints(model, held: dict[str, int], base=None) -> dict:
    """The figure's joints as they stand before the pose, for the panel to draw.

    Args:
        model: The figure.
        held: The joint each humanoid bone is.
        base: ``(turns, places)`` of the moment the pose starts from, or ``None`` for the rest pose.

    Returns:
        A text for a run result, holding ``[bone, bone above, x, y, z]`` rows.
    """
    import json

    from ..interface import run_result

    places = model.skeleton.heads() if base is None else base[1][0].float()
    parents, of, rows = model.skeleton.parents.tolist(), {joint: bone for bone, joint in held.items()}, []
    for bone, joint in held.items():
        above = parents[joint]
        while above >= 0 and above not in of:
            above = parents[above]
        rows.append([bone, of.get(above, ""), *(round(float(each), 4) for each in places[joint])])
    return run_result.body("joints", json.dumps(rows, separators=(",", ":")))
