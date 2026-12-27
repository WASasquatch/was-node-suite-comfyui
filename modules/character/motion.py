"""Turning a figure's joints: poses, clips moved from one skeleton to another, and feet kept on the ground.

A bone's turn is measured in the model's own axes. Moments are rows: ``(T, J, 4)`` turns and ``(T, J, 3)`` places.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch

from ..model3d.scene import Animation, Channel, Model3D, Skeleton
from . import bones
from .turns import NONE, between, blended, matrix_of, product, quaternion_of, turned, undone

__all__ = ["Moves", "animated", "baked", "clip", "figure", "frames_at", "in_place", "levelled", "looped", "matrices_at", "mirrored", "planted", "posed", "retarget",
           "rotations", "steadied"]

#: Legs as upper joint, knee and ankle.
LEGS = (("leftUpperLeg", "leftLowerLeg", "leftFoot"), ("rightUpperLeg", "rightLowerLeg", "rightFoot"))

#: How slow, in leg lengths a second, and how low, in leg lengths above its lowest, a foot is where it stands.
STILL, LOW = 0.55, 0.07

#: Bones whose joints lie where each figure's body has them. How far they turn is carried over, never which way they point.
OWN_REST = frozenset(("hips", "spine", "chest", "upperChest", "neck", "head", "leftShoulder", "rightShoulder"))

#: Limbs that may be left out of a motion, and how the names of their bones begin.
STILL_LIMBS = {"nothing": (), "right arm": ("rightUpperArm", "rightLowerArm", "rightHand"), "left arm": ("leftUpperArm", "leftLowerArm", "leftHand"),
               "both arms": ("rightUpperArm", "rightLowerArm", "rightHand", "leftUpperArm", "leftLowerArm", "leftHand"), "head": ("neck", "head")}
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")

#: The bone each runs on to.
CHAIN = {"hips": "spine", "spine": "chest", "chest": "upperChest", "upperChest": "neck", "neck": "head"}
for _side in ("left", "right"):
    for _one, _two in (("Shoulder", "UpperArm"), ("UpperArm", "LowerArm"), ("LowerArm", "Hand"), ("Hand", "MiddleProximal"),
                       ("UpperLeg", "LowerLeg"), ("LowerLeg", "Foot"), ("Foot", "Toes")):
        CHAIN[_side + _one] = _side + _two
    for _finger in ("Thumb", "Index", "Middle", "Ring", "Little"):
        _joints = ("Metacarpal", "Proximal", "Distal") if _finger == "Thumb" else ("Proximal", "Intermediate", "Distal")
        for _one, _two in zip(_joints, _joints[1:]):
            CHAIN[_side + _finger + _one] = _side + _finger + _two


@dataclass
class Moves:
    """A figure's motion.

    Attributes:
        turns: ``(T, J, 4)`` how each joint is turned.
        root: ``(T, 3)`` where the hips are.
        rate: Moments a second.
        held: The joint each humanoid bone is.
        shared: How many bones the clip it came from had as well.
        contacts: ``(T,)`` bool for each ankle, where it stands still.
    """

    turns: torch.Tensor
    root: torch.Tensor
    rate: float
    held: dict
    shared: int
    contacts: dict


def figure(skeleton: Skeleton) -> dict[str, int]:
    """The joint each humanoid bone is, named in the file or worked out.

    Raises:
        ValueError: The skeleton is not a figure's.
    """
    held = {bone: int(joint) for bone, joint in skeleton.humanoid.items() if 0 <= int(joint) < skeleton.count}
    if "hips" not in held or "leftUpperLeg" not in held:
        held = {**bones.guess_humanoid(skeleton.names, skeleton.parents, skeleton.heads()), **held}
    missing = [bone for bone in ("hips", "leftUpperLeg", "rightUpperLeg", "leftUpperArm", "rightUpperArm") if bone not in held]
    if missing:
        raise ValueError(f"this skeleton is not a figure that can be moved: no {', '.join(missing)} was found among its {skeleton.count} "
                         "joints. Character Rig gives a figure a skeleton that works")
    return held


def _tree(skeleton: Skeleton) -> list[int]:
    return [int(parent) for parent in skeleton.parents.tolist()]


def _under(parents: list[int], joint: int, over: int) -> bool:
    """Whether a joint is another, or hangs from it."""
    while joint >= 0:
        if joint == over:
            return True
        joint = parents[joint]
    return False


def _plain(matrices: torch.Tensor) -> torch.Tensor:
    """The turns in ``(..., 3, 3)`` matrices that may also stretch."""
    held = matrices.double()
    return quaternion_of(held / held.norm(dim=-2, keepdim=True).clamp_min(1e-12))


def rotations(skeleton: Skeleton) -> torch.Tensor:
    """``(J, 4)`` how each joint is turned at rest, in the model's axes."""
    return _plain(skeleton.rest[:, :3, :3])


def _keyed(channel: Channel, times: torch.Tensor) -> torch.Tensor:
    """A channel's values at times, held before its first key and after its last."""
    keys, values, kind = channel.times.double(), channel.values.double(), channel.interpolation
    if kind == "CUBICSPLINE":
        values = values.reshape(len(keys), 3, -1)
    if len(keys) == 1:
        return (values[:, 1] if kind == "CUBICSPLINE" else values).expand(len(times), -1)
    high = torch.searchsorted(keys.contiguous(), times.contiguous(), right=True).clamp(1, len(keys) - 1)
    low = high - 1
    gap = (keys[high] - keys[low]).clamp_min(1e-9)[:, None]
    share = ((times - keys[low])[:, None] / gap).clamp(0, 1)
    if kind == "STEP":
        return torch.where(share >= 1, values[high], values[low])
    if kind == "CUBICSPLINE":
        two, three = share ** 2, share ** 3
        made = ((2 * three - 3 * two + 1) * values[low, 1] + gap * (three - 2 * two + share) * values[low, 2]
                + (3 * two - 2 * three) * values[high, 1] + gap * (three - two) * values[high, 0])
        return torch.nn.functional.normalize(made, dim=-1) if channel.path == "rotation" else made
    if channel.path == "rotation":
        return blended(values[low], values[high], share)
    return values[low] + (values[high] - values[low]) * share


def clip(model: Model3D, name: str) -> Animation:
    """A clip by its name, part of it or its number, the first where nothing is asked for.

    Raises:
        ValueError: There are none, or none is called that.
    """
    held = [each for each in model.animations if each.channels]
    if not held:
        raise ValueError("this model holds no motion. Load a .bvh, .fbx, .glb or .vrma file that does")
    wanted = str(name or "").strip().lower()
    if not wanted:
        return held[0]
    if wanted.isdigit() and int(wanted) < len(held):
        return held[int(wanted)]
    found = [each for each in held if each.name.lower() == wanted] or [each for each in held if wanted in each.name.lower()]
    if not found:
        raise ValueError(f"no clip is called '{str(name)[:60]}'. There are " + ", ".join(each.name or "(no name)" for each in held[:24]))
    return found[0]


def frames_at(skeleton: Skeleton, animation: Animation, times: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Where every joint is at some moments of a clip.

    Args:
        skeleton: The skeleton the clip belongs to.
        animation: The clip.
        times: ``(T,)`` seconds.

    Returns:
        ``(turns, places)``.
    """
    return _joints_at(skeleton, animation, times)[:2]


def matrices_at(skeleton: Skeleton, animation: Animation | None, times: torch.Tensor, lead: float = 0.0) -> torch.Tensor:
    """Every joint at some moments of a clip, or as it rests where there is none.

    Args:
        skeleton: The skeleton the clip belongs to.
        animation: The clip, or ``None``.
        times: ``(T,)`` seconds. Before 0 the figure goes from its rest pose into the first of the clip, on the spot.
        lead: Seconds that takes.

    Returns:
        ``(T, J, 4, 4)``.
    """
    if animation is None:
        return skeleton.rest.double().expand(len(times), -1, -1, -1)
    share = (1 + times.double() / max(lead, 1e-9)).clamp(0, 1)
    turns, places, sizes = _joints_at(skeleton, animation, times.clamp_min(0), share * share * (3 - 2 * share))
    early = times < 0
    if bool(early.any()):
        hips = skeleton.humanoid.get("hips", 0)
        begun = _joints_at(skeleton, animation, times[:1] * 0)[1][:, hips]
        places[early] += (begun - places[early][:, hips])[:, None]
    whole = torch.eye(4, dtype=torch.float64).repeat(len(times), skeleton.count, 1, 1)
    whole[..., :3, :3] = matrix_of(turns) * sizes[..., None, :]
    whole[..., :3, 3] = places
    return whole


def _joints_at(skeleton: Skeleton, animation: Animation, times: torch.Tensor, share: torch.Tensor | None = None):
    """``(turns, places, sizes)`` of every joint at some moments, ``share`` of the way there from the rest pose."""
    times = times.double()
    local = skeleton.local_rest().double()
    count, many = skeleton.count, len(times)
    turns = _plain(local[:, :3, :3]).expand(many, -1, -1).clone()
    moves = local[:, :3, 3].expand(many, -1, -1).clone()
    sizes = local[:, :3, :3].norm(dim=1).expand(many, -1, -1).clone()
    into = {"rotation": turns, "translation": moves, "scale": sizes}
    for channel in animation.channels:
        if 0 <= channel.joint < count and len(channel.times) and channel.path in into:
            into[channel.path][:, channel.joint] = _keyed(channel, times)
    turns = torch.nn.functional.normalize(turns, dim=-1)
    if share is not None:
        turns = blended(_plain(local[:, :3, :3]).expand_as(turns), turns, share[:, None, None])
        moves = local[:, :3, 3] + (moves - local[:, :3, 3]) * share[:, None, None]
        sizes = local[:, :3, :3].norm(dim=1) + (sizes - local[:, :3, :3].norm(dim=1)) * share[:, None, None]
    world, places, grown = [], [], []
    for joint, parent in enumerate(_tree(skeleton)):
        if parent < 0:
            world.append(turns[:, joint])
            places.append(moves[:, joint])
            grown.append(sizes[:, joint])
        else:
            world.append(product(world[parent], turns[:, joint]))
            places.append(places[parent] + turned(world[parent], moves[:, joint] * grown[parent]))
            grown.append(grown[parent] * sizes[:, joint])
    return torch.stack(world, 1), torch.stack(places, 1), torch.stack(grown, 1)


def _squared(skeleton: Skeleton, held: dict[str, int]) -> torch.Tensor:
    """The turn that stands a figure upright facing +Z, its left along +X, as ``(4,)``."""
    heads = skeleton.heads().double()
    left = heads[held["leftUpperLeg"]] - heads[held["rightUpperLeg"]] + heads[held["leftUpperArm"]] - heads[held["rightUpperArm"]]
    up = heads[[held["leftUpperArm"], held["rightUpperArm"]]].mean(0) - heads[[held["leftUpperLeg"], held["rightUpperLeg"]]].mean(0)
    # Told by the nearest of the axes, so a figure that only leans is left as it is.
    left, up = (torch.nn.functional.one_hot(each.abs().argmax(), 3).double() * each[each.abs().argmax()].sign() for each in (left, up))
    if float((left * up).sum().abs()) > 0.5:
        return torch.tensor(NONE, dtype=torch.float64)
    return quaternion_of(torch.stack((left, up, torch.linalg.cross(left, up))))


def _directions(skeleton: Skeleton, held: dict[str, int]) -> dict[str, torch.Tensor]:
    """Which way each humanoid bone runs at rest."""
    heads, parents, found = skeleton.heads().double(), _tree(skeleton), {}
    for bone, joint in held.items():
        after = CHAIN.get(bone)
        while after is not None and after not in held:
            after = CHAIN.get(after)
        below = [index for index, parent in enumerate(parents) if parent == joint]
        if after is not None:
            way = heads[held[after]] - heads[joint]
        elif below:
            way = heads[below].mean(0) - heads[joint]
        else:
            way = heads[joint] - heads[parents[joint]] if parents[joint] >= 0 else heads.new_zeros(3)
        if float(way.norm()) > 1e-9:
            found[bone] = way / way.norm()
    return found


def _to_tpose(skeleton: Skeleton, held: dict[str, int], square: torch.Tensor) -> dict[str, torch.Tensor]:
    """The turn that takes each humanoid bone from its rest, stood square, to the T-pose."""
    ways, made = {bone: turned(square, way) for bone, way in _directions(skeleton, held).items()}, {}
    for bone in held:
        made[bone] = torch.tensor(NONE, dtype=torch.float64)
        wanted = torch.tensor(bones.TPOSE_DIRECTIONS.get(bone, (0.0, 0.0, 0.0)), dtype=torch.float64)
        way = ways.get(bone)
        if way is None or float(wanted.norm()) < 0.5 or bone in OWN_REST:
            continue
        if bone in bones.HEADING_ONLY:
            # A foot slopes as its owner's shape has it. Only where it points is compared.
            way, wanted = way * way.new_tensor((1.0, 0.0, 1.0)), wanted * wanted.new_tensor((1.0, 0.0, 1.0))
            if float(way.norm()) < 1e-6:
                continue
        made[bone] = between(way, wanted)
    return made


def _bones_long(skeleton: Skeleton, held: dict[str, int], leg) -> tuple[float, float]:
    heads = skeleton.heads().double()
    upper, knee, ankle = (heads[held[bone]] for bone in leg)
    return float((upper - knee).norm()), float((knee - ankle).norm())


def _leg(skeleton: Skeleton, held: dict[str, int]) -> float:
    """How long a leg is."""
    found = [sum(_bones_long(skeleton, held, leg)) for leg in LEGS if all(bone in held for bone in leg)]
    if not found:
        raise ValueError("the skeleton has no whole leg, so its size cannot be compared")
    return sum(found) / len(found)


def _world(skeleton: Skeleton, turns: torch.Tensor, root: torch.Tensor, hips: int) -> torch.Tensor:
    """``(T, J, 3)`` where joints are, from how each is turned and where the hips are."""
    heads, parents, many = skeleton.heads().double(), _tree(skeleton), len(turns)
    delta = product(turns, undone(rotations(skeleton)).expand_as(turns))
    places: list = [None] * skeleton.count
    for joint, parent in enumerate(parents):
        if joint == hips:
            places[joint] = root
        elif parent < 0:
            places[joint] = heads[joint].expand(many, 3)
        else:
            places[joint] = places[parent] + turned(delta[:, parent], (heads[joint] - heads[parent]).expand(many, 3))
    return torch.stack(places, 1)


def planted(skeleton: Skeleton, held: dict[str, int], turns: torch.Tensor, root: torch.Tensor, targets: dict[str, torch.Tensor],
            share: dict[str, torch.Tensor], feet: dict[str, torch.Tensor] | None = None) -> None:
    """Bend legs until ankles come to where they should be.

    Args:
        skeleton: The skeleton.
        held: Its humanoid bones.
        turns: How each joint is turned, changed in place.
        root: Where the hips are.
        targets: ``(T, 3)`` for each ankle's bone name.
        share: ``(T,)`` how much each is held to its target.
        feet: ``(T, 4)`` how each foot is to be turned, or ``None`` to keep each as it was.
    """
    parents, many = _tree(skeleton), len(turns)
    rest = rotations(skeleton)[held["hips"]].expand(many, 4)
    unit = torch.nn.functional.normalize
    for upper, knee, ankle in LEGS:
        if ankle not in targets or any(bone not in held for bone in (upper, knee, ankle)):
            continue
        a, b, c = held[upper], held[knee], held[ankle]
        places = _world(skeleton, turns, root, held["hips"])
        hip, bend, end = places[:, a], places[:, b], places[:, c]
        thigh, shin = (bend - hip).norm(dim=-1), (end - bend).norm(dim=-1)
        way = end + (targets[ankle] - end) * share[ankle][:, None] - hip
        far = way.norm(dim=-1)
        reach = torch.minimum(torch.maximum(far, (thigh - shin).abs() * 1.001 + 1e-6), (thigh + shin) * 0.9995)
        way = way / far.clamp_min(1e-9)[:, None]
        # The knee stays on the side it was.
        out = bend - hip - way * ((bend - hip) * way).sum(-1, keepdim=True)
        ahead = turned(product(turns[:, held["hips"]], undone(rest)), way.new_tensor((0.0, 0.0, 1.0)).expand(many, 3))
        ahead = ahead - way * (ahead * way).sum(-1, keepdim=True)
        ahead = unit(ahead, dim=-1)
        # Barely bent, or bent the wrong way, it goes in front.
        straight = torch.maximum(1 - out.norm(dim=-1) / (thigh * 0.12), 1 + (unit(out, dim=-1) * ahead).sum(-1) * 4).clamp(0, 1)[:, None]
        out = unit(unit(out, dim=-1) * (1 - straight) + ahead * straight, dim=-1)
        cos = ((thigh ** 2 + reach ** 2 - shin ** 2) / (2 * thigh * reach)).clamp(-1, 1)
        new_bend = hip + way * (thigh * cos)[:, None] + out * (thigh * (1 - cos * cos).clamp_min(0).sqrt())[:, None]
        new_end = hip + way * reach[:, None]
        first = between(bend - hip, new_bend - hip)
        second = product(between(turned(first, end - bend), new_end - new_bend), first)
        lay = turns[:, c].clone()
        if feet is not None and ankle in feet:
            lay = blended(lay, feet[ankle], share[ankle][:, None])
        for joint in range(skeleton.count):
            if _under(parents, joint, a):
                turns[:, joint] = product(second if _under(parents, joint, b) else first, turns[:, joint])
        # The foot and its toes lie as they did, or as they are told to.
        back = product(lay, undone(turns[:, c]))
        for joint in range(skeleton.count):
            if _under(parents, joint, c):
                turns[:, joint] = product(back, turns[:, joint])


def _filled(skeleton: Skeleton, given: dict[int, torch.Tensor], many: int) -> torch.Tensor:
    """Every joint's turn from those given, the rest carried along by their parent."""
    rest, parents = rotations(skeleton), _tree(skeleton)
    made: list = [None] * skeleton.count
    for joint, parent in enumerate(parents):
        own = rest[joint].expand(many, 4)
        if joint in given:
            made[joint] = given[joint]
        elif parent < 0:
            made[joint] = own
        else:
            made[joint] = product(product(made[parent], undone(rest[parent]).expand(many, 4)), own)
    return torch.stack(made, 1)


def _opening(skeleton: Skeleton, animation: Animation, leg: float) -> float:
    """When a clip really starts: after its first pose where that is a T-pose set before the motion."""
    keys = max((channel.times for channel in animation.channels), key=len).double()
    if len(keys) < 8:
        return 0.0
    _, places = frames_at(skeleton, animation, keys[:8])
    moved = (places[1:] - places[:-1]).norm(dim=-1).amax(-1)
    return float(keys[1]) if float(moved[0]) > max(0.1 * leg, 8 * float(moved[1:].amax())) else 0.0


def _stood(skeleton: Skeleton, animation: Animation) -> Skeleton:
    """A skeleton at rest in the first pose of its clip."""
    first = min(float(channel.times[0]) for channel in animation.channels if len(channel.times))
    rest = matrices_at(skeleton, animation, torch.tensor([first], dtype=torch.float64))[0].float()
    return replace(skeleton, rest=rest)


def retarget(source: Model3D, animation: Animation, target: Model3D, rate: float = 30.0, start: float = 0.0, end: float = 0.0,
             speed: float = 1.0, mirror: bool = False, step=None, still: str = "nothing") -> Moves:
    """A clip of one figure as another would make it.

    Args:
        source: The model the clip belongs to.
        animation: The clip.
        target: The figure it is given to, at rest.
        rate: Frames a second it is read and written at.
        start: Seconds left off its beginning.
        end: The second it stops at, 0 for its end.
        speed: How fast it plays.
        mirror: Swap left and right.
        step: Called between portions of work.
        still: The limb of `STILL_LIMBS` that keeps the pose it rests in, carried by the body.

    Raises:
        ValueError: Either skeleton is not a figure's, or nothing is left of the clip.
    """
    if target.skeleton is None or not target.skeleton.count:
        raise ValueError("the character has no skeleton. Run it through Character Rig first")
    if source.skeleton is None or not source.skeleton.count:
        raise ValueError("the motion has no skeleton. Load a .bvh, .fbx, .glb or .vrma file made for a figure")
    of, to = figure(source.skeleton), figure(target.skeleton)
    last = min(end, animation.duration) if end > 0 else animation.duration
    opening = _opening(source.skeleton, animation, _leg(source.skeleton, of))
    start = max(float(start), opening)
    # The pose set before the motion is how the performer stands: feet flat, head level.
    stood = _stood(source.skeleton, animation) if opening > 0 else source.skeleton
    long = last - start
    if long <= 0:
        raise ValueError(f"nothing is left of the clip between {start:g} and {last:g} seconds. It runs for {animation.duration:.2f}")
    many = max(2, round(long / speed * rate) + 1)
    times = start + torch.arange(many, dtype=torch.float64) / (many - 1) * long
    turns, places = frames_at(source.skeleton, animation, times)
    if step is not None:
        step()
    square_of, square_to = _squared(stood, of), _squared(target.skeleton, to)
    turns, places = product(square_of.expand_as(turns), turns), turned(square_of, places)
    rest_of, rest_to = (product(square.expand(each.count, 4), rotations(each))
                        for square, each in ((square_of, stood), (square_to, target.skeleton)))
    stand_of, stand_to = _to_tpose(stood, of, square_of), _to_tpose(target.skeleton, to, square_to)
    # What the source did from the T-pose, done to the target from the same.
    given = {bone: product(turns[:, of[bone]], undone(product(stand_of[bone], rest_of[of[bone]])).expand(many, 4)) for bone in to if bone in of}
    for side in ("left", "right"):
        # A lone thumb or mitten stands for no fingers. The figure's own stay as they are.
        captured = sum(side + finger + "Proximal" in of and side + finger + "Intermediate" in of for finger in FINGERS[1:])
        if captured < 3:
            given = {bone: turn for bone, turn in given.items() if not bone.startswith(tuple(side + finger for finger in FINGERS))}
    shared, leg = len(given), _leg(source.skeleton, of)
    size = _leg(target.skeleton, to) / max(leg, 1e-9)
    travel = (places[:, of["hips"]] - turned(square_of, stood.heads().double()[of["hips"]])) * size
    # A clip that starts elsewhere starts here.
    travel = travel - travel[:1] * travel.new_tensor((1.0, 0.0, 1.0))
    contacts = {}
    for _, _, ankle in LEGS:
        if ankle in of:
            spot = places[:, of[ankle]]
            pace = torch.zeros(many, dtype=torch.float64)
            if many > 2:
                pace[1:-1] = (spot[2:] - spot[:-2]).norm(dim=-1) * (rate / 2)
                pace[0], pace[-1] = pace[1], pace[-2]
            contacts[ankle] = (pace < STILL * leg) & (spot[:, 1] < spot[:, 1].amin() + LOW * leg)
    if mirror:
        given = {bone: turn for bone, turn in mirrored(given).items() if bone in to}
        travel = travel * travel.new_tensor((-1.0, 1.0, 1.0))
        contacts = {bones.mirror(ankle): value for ankle, value in contacts.items()}
    back = undone(square_to)
    known = {to[bone]: product(back.expand(many, 4), product(turn, product(stand_to[bone], rest_to[to[bone]]).expand(many, 4)))
             for bone, turn in given.items()}
    kept = STILL_LIMBS[still]
    sides = {bone[:-4] for bone in kept if bone.endswith("Hand")}
    for bone in given:
        if bone in kept or any(bone.startswith(side + finger) for side in sides for finger in FINGERS):
            known.pop(to[bone], None)
    root = target.skeleton.heads().double()[to["hips"]] + turned(back, travel)
    return Moves(_filled(target.skeleton, known, many), root, float(rate), to, shared, contacts)


def _smoothed(values: torch.Tensor, reach: int) -> torch.Tensor:
    """``(T,)`` numbers eased over ``reach`` moments either side."""
    if reach < 1 or len(values) < 3:
        return values
    weight = torch.hann_window(2 * reach + 3, periodic=False, dtype=values.dtype)[1:-1]
    held = torch.nn.functional.pad(values[None, None], (reach, reach), mode="replicate")
    return torch.nn.functional.conv1d(held, (weight / weight.sum())[None, None])[0, 0]


#: Degrees a standing foot may be tipped forward or back and still lie flat.
TIPPED = 14.0


def _flat(skeleton: Skeleton, lay: torch.Tensor, joint: int) -> torch.Tensor:
    """How a foot lies with its sole on level ground: never on its edge, and flat unless its heel or toes are up."""
    many, up = len(lay), lay.new_tensor((0.0, 1.0, 0.0)).expand(len(lay), 3)
    gone = product(lay, undone(rotations(skeleton)[joint]).expand(many, 4))
    ahead = turned(gone, lay.new_tensor((0.0, 0.0, 1.0)).expand(many, 3)) * lay.new_tensor((1.0, 0.0, 1.0))
    side = torch.linalg.cross(up, torch.nn.functional.normalize(ahead, dim=-1))
    top = turned(gone, up)
    level = torch.nn.functional.normalize(top - side * (top * side).sum(-1, keepdim=True), dim=-1)
    tipped = torch.rad2deg((level * up).sum(-1, keepdim=True).clamp(-1, 1).arccos())
    share = (1 - tipped / TIPPED).clamp(0, 1).sqrt()
    return product(between(top, level + (up - level) * share), lay)


def steadied(target: Model3D, moves: Moves, floor: bool = True) -> int:
    """Hold feet that slide where they should stand, the hips let down where a leg cannot reach.

    Args:
        target: The figure.
        moves: Its motion, changed in place.
        floor: Stand the feet at the height they had at rest.

    Returns:
        How many times a foot was planted.
    """
    skeleton, held = target.skeleton, moves.held
    heads, up = skeleton.heads().double(), torch.tensor((0.0, 1.0, 0.0), dtype=torch.float64)
    ankles = [leg[2] for leg in LEGS if all(bone in held for bone in leg) and leg[2] in moves.contacts]
    places = _world(skeleton, moves.turns, moves.root, held["hips"])
    if floor:
        off = [places[moves.contacts[ankle], held[ankle], 1] - heads[held[ankle], 1] for ankle in ankles]
        off = torch.cat(off) if off else places.new_zeros(0)
        if len(off):
            moves.root = moves.root - off.median() * up
            places = _world(skeleton, moves.turns, moves.root, held["hips"])
    reach = max(1, round(moves.rate * 0.1))
    targets, share, stood = {}, {}, 0
    for ankle in ankles:
        spot, on = places[:, held[ankle]], moves.contacts[ankle].tolist()
        goal, grip, at = spot.clone(), torch.zeros(len(on), dtype=torch.float64), 0
        while at < len(on):
            stop = at
            while stop < len(on) and on[stop]:
                stop += 1
            if stop - at >= max(2, round(moves.rate * 0.08)):
                middle = spot[at:stop].median(0).values
                if floor:
                    middle[1] = heads[held[ankle], 1]
                goal[max(0, at - reach):stop + reach] = middle
                grip[at:stop] = 1
                stood += 1
            at = max(stop, at + 1)
        targets[ankle], share[ankle] = goal, _smoothed(grip, reach)
    drop = torch.zeros(len(moves.turns), dtype=torch.float64)
    for leg in LEGS:
        if leg[2] in targets:
            long, ankle = sum(_bones_long(skeleton, held, leg)) * 0.998, leg[2]
            goal = places[:, held[ankle]] + (targets[ankle] - places[:, held[ankle]]) * share[ankle][:, None]
            gap = places[:, held[leg[0]]] - goal
            most = (long ** 2 - gap[:, [0, 2]].square().sum(-1)).clamp_min(0).sqrt()
            drop = torch.maximum(drop, (gap[:, 1] - most).clamp_min(0))
    moves.root = moves.root - _smoothed(drop, reach)[:, None] * up
    planted(skeleton, held, moves.turns, moves.root, targets, share, {ankle: _flat(skeleton, moves.turns[:, held[ankle]], held[ankle]) for ankle in targets})
    return stood


#: Degrees a head may lean all through a motion and still be taken for one that should be level.
LEANING = 40.0


def levelled(target: Model3D, moves: Moves) -> float:
    """Take out the lean a head keeps all through a motion, its movement left in.

    Args:
        target: The figure.
        moves: Its motion, changed in place.

    Returns:
        Degrees the head was lifted, 0 where it was level or the figure is not upright.
    """
    skeleton, held, many = target.skeleton, moves.held, len(moves.turns)
    if "head" not in held or many < 2:
        return 0.0
    rest = rotations(skeleton)
    gone = lambda bone: product(moves.turns[:, held[bone]], undone(rest[held[bone]]).expand(many, 4))
    ahead = turned(gone("hips"), moves.turns.new_tensor((0.0, 0.0, 1.0)).expand(many, 3))
    yaw = torch.atan2(ahead[:, 0], ahead[:, 2]) / 2
    none = torch.zeros_like(yaw)
    facing = torch.stack((none, yaw.sin(), none, yaw.cos()), -1)
    up = moves.turns.new_tensor((0.0, 1.0, 0.0))

    def usual(bone: str) -> torch.Tensor:
        """Where the bone's own up usually points, seen from the way the figure faces."""
        middle = turned(undone(facing), turned(gone(bone), up.expand(many, 3))).median(0).values
        return middle / middle.norm().clamp_min(1e-9)

    lean = usual("head")
    angle = math.degrees(math.acos(min(1.0, max(-1.0, float(lean[1])))))
    if angle > LEANING:
        return 0.0
    taken = {"head": lean}
    if "neck" in held:
        # A neck runs forward by nature. Only its lean to the side is taken out.
        side = usual("neck")
        taken["neck"] = torch.stack((side[0], side[1], side.new_zeros(())))
    parents = _tree(skeleton)
    for bone in ("neck", "head"):
        if bone not in taken:
            continue
        back = product(facing, product(between(taken[bone][None], up[None]).expand(many, 4), undone(facing)))
        for joint in range(skeleton.count):
            if _under(parents, joint, held[bone]) and not (bone == "neck" and _under(parents, joint, held["head"])):
                moves.turns[:, joint] = product(back, moves.turns[:, joint])
    return angle


def mirrored(pose: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A pose with left and right swapped."""
    flip = torch.tensor((1.0, -1.0, -1.0, 1.0), dtype=torch.float64)
    return {bones.mirror(bone): turn * flip for bone, turn in pose.items()}


def looped(moves: Moves, frames: int) -> None:
    """Ease the end of a motion into its beginning over a number of frames."""
    turns, root = moves.turns, moves.root
    frames = min(int(frames), len(turns) // 2)
    if frames < 1:
        return
    share = torch.arange(1, frames + 1, dtype=torch.float64) / frames
    share = share * share * (3 - 2 * share)
    gap = product(turns[:1], undone(turns[-1:]))
    none = gap.new_tensor(NONE).expand(frames, turns.shape[1], 4)
    turns[-frames:] = product(blended(none, gap.expand(frames, -1, -1), share[:, None, None]), turns[-frames:])
    root[-frames:] += (root[:1] - root[-1:]) * root.new_tensor((0.0, 1.0, 0.0)) * share[:, None]


def in_place(moves: Moves) -> None:
    """Take the steady travel out of a motion, its sway and bounce left in."""
    root = moves.root
    share = torch.linspace(0, 1, len(root), dtype=torch.float64)[:, None]
    moves.root = root - (root[-1:] - root[:1]) * root.new_tensor((1.0, 0.0, 1.0)) * share


def animated(target: Model3D, moves: Moves, name: str) -> Animation:
    """A motion as a clip of the figure's own joints."""
    skeleton, turns = target.skeleton, moves.turns
    parents, times = _tree(skeleton), (torch.arange(len(turns), dtype=torch.float64) / moves.rate).float()
    hips, local = moves.held["hips"], _plain(skeleton.local_rest()[:, :3, :3])
    channels = []
    for joint, parent in enumerate(parents):
        own = turns[:, joint] if parent < 0 else product(undone(turns[:, parent]), turns[:, joint])
        # Neighbouring keys lie on the same side, so nothing between them goes the long way round.
        sign = torch.where((own[1:] * own[:-1]).sum(-1) < 0, -1.0, 1.0).double().cumprod(0)
        own = torch.cat((own[:1], own[1:] * sign[:, None]))
        if float(product(undone(local[joint]).expand_as(own), own)[:, :3].abs().amax()) > 1e-6:
            channels.append(Channel(joint, "rotation", times.clone(), own.float()))
    move, parent = moves.root, parents[hips]
    if parent >= 0:
        places = _world(skeleton, turns, moves.root, hips)
        size = float(skeleton.rest[parent, :3, 0].double().norm())
        move = turned(undone(turns[:, parent]), moves.root - places[:, parent]) / max(size, 1e-12)
    channels.append(Channel(hips, "translation", times.clone(), move.float()))
    return Animation(name, channels)


def posed(model: Model3D, pose: dict[str, torch.Tensor], move=(0.0, 0.0, 0.0), plant: bool = True, base=None) -> tuple[torch.Tensor, torch.Tensor]:
    """How a figure's joints are turned in a pose.

    Args:
        model: The figure.
        pose: Bone name to ``(4,)`` turn, x to the figure's left, y up and z ahead, on top of its parent's.
        move: Metres the hips are moved.
        plant: Keep the feet where they stood, the legs bending as they must. A leg turned by the pose is left alone.
        base: ``(turns, places)`` of one moment of a clip the pose is laid on, or ``None`` for the rest pose.

    Returns:
        ``(turns, root)``: ``(1, J, 4)`` and ``(1, 3)``.
    """
    skeleton = model.skeleton
    held, parents = figure(skeleton), _tree(skeleton)
    turns = rotations(skeleton)[None].clone() if base is None else base[0].clone()
    root = skeleton.heads().double()[held["hips"]][None].clone() if base is None else base[1][:, held["hips"]].clone()
    before = _world(skeleton, turns, root, held["hips"])
    feet = {leg[2]: turns[:, held[leg[2]]].clone() for leg in LEGS if leg[2] in held}
    square = _squared(skeleton, held)
    by = {held[bone]: product(undone(square), product(torch.nn.functional.normalize(turn.double(), dim=0), square))[None]
          for bone, turn in pose.items() if bone in held}
    carried: list = [None] * skeleton.count
    for joint, parent in enumerate(parents):
        above = turns.new_tensor([NONE]) if parent < 0 else carried[parent]
        carried[joint] = product(above, by[joint]) if joint in by else above
        turns[:, joint] = product(carried[joint], turns[:, joint])
    root = root + turned(undone(square), torch.tensor([list(move)], dtype=torch.float64))
    if plant:
        free = {ankle: before[:, held[ankle]] for upper, knee, ankle in LEGS
                if all(bone in held for bone in (upper, knee, ankle)) and held[upper] not in by and held[knee] not in by}
        planted(skeleton, held, turns, root, free, {ankle: torch.ones(1, dtype=torch.float64) for ankle in free}, feet)
    return turns, root


def baked(model: Model3D, turns: torch.Tensor, root: torch.Tensor) -> None:
    """Stand a figure in one pose for good, still rigged.

    Args:
        model: The figure, changed in place.
        turns: ``(1, J, 4)`` how each joint is turned.
        root: ``(1, 3)`` where the hips are.
    """
    from ..model3d.anchors import KEY
    from ..model3d.merge import bake_rest

    skeleton = model.skeleton
    before = skeleton.rest.double()
    rest = torch.eye(4, dtype=torch.float64).repeat(skeleton.count, 1, 1)
    rest[:, :3, :3] = matrix_of(turns[0]) * before[:, :3, :3].norm(dim=1, keepdim=True)
    rest[:, :3, 3] = _world(skeleton, turns, root, figure(skeleton)["hips"])[0]
    skeleton.rest = rest.float()
    # Anchors go with the bones they follow.
    for each in (model.extras.get(KEY) or {}).values():
        joint = int(each["joint"])
        if 0 <= joint < len(before):
            place = rest[joint] @ torch.linalg.inv(before[joint]) @ torch.tensor(each["matrix"], dtype=torch.float64).reshape(4, 4)
            each["matrix"] = place.reshape(-1).tolist()
    bake_rest(model)
