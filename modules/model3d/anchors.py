"""Named places on a model that other models are stood on.

An anchor is a frame: its y axis points out of the surface, or along the bone it names, and it may follow a joint.
"""

from __future__ import annotations

__all__ = ["GRIPS", "KEY", "MOST", "add", "facing", "find", "gripped", "merged", "moved", "names", "on_bone"]

import torch

from .scene import Model3D

#: Where a model keeps its anchors, by name, each ``{"joint": index or -1, "matrix": 16 numbers}``.
KEY = "was_anchors"

#: The names a hand's hold is found under, and the side each is on.
GRIPS = {"leftgrip": "left", "rightgrip": "right"}

#: Anchors one model may hold.
MOST = 256


def names(model: Model3D) -> list[str]:
    """The names of the anchors a model holds."""
    held = model.extras.get(KEY)
    return list(held) if isinstance(held, dict) else []


def add(model: Model3D, name: str, joint: int, matrix: torch.Tensor) -> None:
    """Name a place on a model.

    Raises:
        ValueError: The model holds as many as it may.
    """
    held = dict(model.extras.get(KEY) or {})
    if name not in held and len(held) >= MOST:
        raise ValueError(f"the model already holds {MOST} anchors")
    held[name] = {"joint": int(joint), "matrix": [float(each) for each in matrix.double().reshape(-1).tolist()]}
    model.extras[KEY] = held


def moved(model: Model3D, matrix: torch.Tensor) -> None:
    """Take a model's anchors along with it, their size left alone."""
    for each in (model.extras.get(KEY) or {}).values():
        place = matrix.double() @ torch.tensor(each["matrix"], dtype=torch.float64).reshape(4, 4)
        place[:3, :3] = torch.nn.functional.normalize(place[:3, :3], dim=0)
        each["matrix"] = place.reshape(-1).tolist()


def merged(model: Model3D, other: Model3D, remap: list[int]) -> None:
    """Take over another model's anchors, a name already taken kept as it is."""
    held = dict(model.extras.get(KEY) or {})
    for name, each in (other.extras.get(KEY) or {}).items():
        joint = int(each.get("joint", -1))
        if name not in held and len(held) < MOST:
            held[name] = {**each, "joint": remap[joint] if 0 <= joint < len(remap) else -1}
    if held:
        model.extras[KEY] = held


def facing(place: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A frame standing at a place with its y axis pointing ``out`` and its z axis as near up, or front, as it goes."""
    out = torch.nn.functional.normalize(out.double(), dim=0)
    lead = torch.tensor((0.0, 1.0, 0.0) if abs(float(out[1])) < 0.9 else (0.0, 0.0, 1.0), dtype=torch.float64)
    z = torch.nn.functional.normalize(lead - out * (lead * out).sum(), dim=0)
    frame = torch.eye(4, dtype=torch.float64)
    frame[:3, 0], frame[:3, 1], frame[:3, 2], frame[:3, 3] = torch.linalg.cross(out, z), out, z, place.double()
    return frame


def _joint(model: Model3D, name: str) -> int:
    """The joint a bone name means: a humanoid name, a joint's own name, or the only one that holds the words.

    Raises:
        ValueError: None or several do.
    """
    skeleton = model.skeleton
    if skeleton is None or not skeleton.count:
        raise ValueError(f"the model has no skeleton, so it has no bone called '{name[:60]}'. Leave the bone empty to pick a place on the surface, "
                         "or give the model bones with Character Rig")
    wanted = "".join(name.lower().split())
    for held, joint in skeleton.humanoid.items():
        if held.lower() == wanted:
            return int(joint)
    said = ["".join(each.lower().split()) for each in skeleton.names]
    if wanted in said:
        return said.index(wanted)
    found = [index for index, each in enumerate(said) if wanted in each]
    if len(found) != 1:
        offered = [skeleton.names[index] for index in found] or [*skeleton.humanoid, *skeleton.names]
        raise ValueError(f"{'several bones hold' if found else 'no bone is called'} '{name[:60]}'. {'They are' if found else 'Some there are'}: "
                         + ", ".join(offered[:24]))
    return found[0]


def on_bone(model: Model3D, name: str, along: float) -> tuple[int, torch.Tensor, torch.Tensor]:
    """A place on a bone.

    Args:
        model: The model.
        name: The bone.
        along: 0 at the joint it turns on, 1 at the next one.

    Returns:
        ``(joint, place, way)``: ``way`` points down the bone.
    """
    joint = _joint(model, name)
    heads = model.skeleton.heads().double()
    below = [index for index in range(model.skeleton.count) if int(model.skeleton.parents[index]) == joint]
    start = heads[joint]
    if below:
        # The next joint is the one the bone runs on to, the farthest where it branches.
        end = heads[max(below, key=lambda index: float((heads[index] - start).norm()))]
    else:
        parent = int(model.skeleton.parents[joint])
        end = start + (start - heads[parent]) * 0.5 if parent >= 0 else start + torch.tensor((0.0, 0.1, 0.0), dtype=torch.float64)
    way = end - start
    if float(way.norm()) < 1e-9:
        way = torch.tensor((0.0, 0.1, 0.0), dtype=torch.float64)
    return joint, start + way * float(along), torch.nn.functional.normalize(way, dim=0)


def gripped(model: Model3D, side: str) -> tuple[int, torch.Tensor]:
    """The hand's joint and a frame in the curl of its fingers: y out past the thumb, z the way the hand points.

    Args:
        model: A figure with fingers.
        side: ``"left"`` or ``"right"``.

    Raises:
        ValueError: The figure has no fingers there.
    """
    skeleton = model.skeleton
    bones = {} if skeleton is None else skeleton.humanoid
    fingers = [[bones.get(f"{side}{finger}{joint}") for joint in ("Proximal", "Intermediate", "Distal")] for finger in ("Index", "Middle", "Ring", "Little")]
    fingers = [each for each in fingers if None not in each]
    hand = bones.get(f"{side}Hand")
    if hand is None or len(fingers) < 2:
        raise ValueError(f"this figure's {side} hand has no fingers to hold with. Character Mannequin and Character Rig make some; or give the bone `{side}Hand`")
    heads, unit = skeleton.heads().double(), lambda way: torch.nn.functional.normalize(way, dim=0)
    knuckles = heads[[each[0] for each in fingers]]
    along = unit(knuckles.mean(0) - heads[hand])
    up = knuckles[0] - knuckles[-1]
    up = unit(up - along * (up * along).sum())
    middles = []
    for first, second, third in fingers:
        a, b, c = heads[first], heads[second], heads[third]
        long = float((b - a).norm() + (c - b).norm())
        inside = (a + c) / 2 - b
        inside = inside - up * (inside * up).sum()
        if float(inside.norm()) < 0.04 * long:
            # Nearly straight: under the finger, on the side the palm is.
            inside = torch.linalg.cross(up, along) * (1.0 if side == "right" else -1.0)
        # The middle of the round thing all three joints would lie on, no thicker than fingers close round.
        half = float((c - a).norm()) / 2
        rise = float(((a + c) / 2 - b).norm())
        reach = min(max((half * half + rise * rise) / max(2 * rise, 1e-9), 0.30 * long), 0.62 * long)
        middles.append(b + unit(inside) * reach)
    frame = torch.eye(4, dtype=torch.float64)
    frame[:3, 0], frame[:3, 1], frame[:3, 2] = torch.linalg.cross(up, along), up, along
    frame[:3, 3] = torch.stack(middles).mean(0)
    return int(hand), frame


def find(model: Model3D, name: str) -> tuple[int, torch.Tensor]:
    """The joint, or -1, and ``(4, 4)`` frame of an anchor, of a hand's grip, or of a bone.

    Raises:
        ValueError: Nothing has that name.
    """
    name = str(name or "").strip()
    held = model.extras.get(KEY) or {}
    if name in held:
        return int(held[name]["joint"]), torch.tensor(held[name]["matrix"], dtype=torch.float64).reshape(4, 4)
    if model.skeleton is None or not model.skeleton.count:
        offered = ", ".join(names(model)[:24])
        raise ValueError(f"the model has no anchor called '{name[:60]}'. " + (f"It has {offered}" if offered else "Add one with Mesh Anchor"))
    side = GRIPS.get("".join(name.lower().split()))
    if side:
        return gripped(model, side)
    joint, place, way = on_bone(model, name, 0.0)
    return joint, facing(place, way)
