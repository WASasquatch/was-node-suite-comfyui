"""A whole human figure, shaped by sex, age and build, with a VRM skeleton, skin weights and a face that moves.

It faces +Z with its left on +X, its feet at 0. The data is MakeHuman's, CC0.
"""

from __future__ import annotations

__all__ = ["FACES", "HANDS", "HOLDS", "POSES", "made"]

import math
import os
from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch

from ..model3d.scene import Expression, Material, Model3D, MorphTarget, Part, Polygons, Skeleton

#: How the figure can stand at rest: degrees each arm hangs below level and is bent at the elbow, None for the way it is modelled.
POSES = {"A-pose": None, "T-pose": (0.0, 0.0), "arms down": (78.0, 18.0)}

#: How far each finger is bent at its three joints, how far the thumb is laid across the palm and bent, and how far fingers are drawn together, in degrees.
HANDS = {"relaxed": (16.0, 24.0, 14.0, 10.0, 12.0, 0.5), "open": (0.0, 0.0, 0.0, 0.0, 0.0, 0.0), "gripping": (44.0, 50.0, 32.0, 40.0, 20.0, 0.7), "fist": (76.0, 94.0, 48.0, 58.0, 42.0, 0.9)}

#: Hands that differ from each other: the left one, then the right.
HOLDS = {"right holds": ("relaxed", "gripping"), "left holds": ("gripping", "relaxed")}

#: The ages shapes exist for, in years.
AGES = ((25.0, "young"), (80.0, "old"))

#: What each expression is made of, by the names of the shapes and how much of each. The first five are the vowels VRM names; those called
#: ``viseme_`` are the consonants, under the names game and headset avatars give them.
FACES = {
    "aa": {"mouth-open": 0.48, "mouth-part-later": 0.16},
    "ih": {"mouth-open": 0.29, "mouth-part-later": 0.29, "mouth-retraction": 0.15},
    "ou": {"mouth-open": 0.07, "mouth-pursing": 0.83, "mouth-protusion": 0.12},
    "ee": {"mouth-open": 0.44, "mouth-part-later": 0.25, "mouth-retraction": 0.41},
    "oh": {"mouth-open": 0.19, "mouth-pursing": 0.80, "mouth-protusion": 0.08},
    "viseme_PP": {"mouth-compression": 0.15},
    "viseme_FF": {"mouth-elevation": 0.48, "mouth-compression": 0.05},
    "viseme_TH": {"mouth-open": 0.21, "mouth-parling": 0.10},
    "viseme_DD": {"mouth-open": 0.13, "mouth-parling": 0.40, "mouth-part-later": 0.10},
    "viseme_kk": {"mouth-open": 0.41, "mouth-parling": 0.33},
    "viseme_CH": {"mouth-open": 0.02, "mouth-pursing": 0.50, "mouth-protusion": 0.25, "mouth-part-later": 0.13},
    "viseme_SS": {"mouth-part-later": 0.35, "mouth-retraction": 0.05},
    "viseme_nn": {"mouth-open": 0.16, "mouth-parling": 0.29},
    "viseme_RR": {"mouth-open": 0.06, "mouth-pursing": 0.75, "mouth-protusion": 0.14},
    "blinkLeft": {"eye-left-closure": 1.0},
    "blinkRight": {"eye-right-closure": 1.0},
    "blink": {"eye-left-closure": 1.0, "eye-right-closure": 1.0},
    "happy": {"mouth-corner-puller": 0.9, "mouth-elevation": 0.2, "eye-left-closure": 0.2, "eye-right-closure": 0.2},
    "sad": {"mouth-depression": 0.8, "eyebrows-left-inner-up": 1.0, "eyebrows-right-inner-up": 1.0, "eye-left-closure": 0.2, "eye-right-closure": 0.2},
    "angry": {"mouth-compression": 0.7, "eyebrows-left-down": 1.0, "eyebrows-right-down": 1.0},
    "surprised": {"mouth-open": 0.45, "eyebrows-left-up": 1.0, "eyebrows-right-up": 1.0},
}

#: How the mouth rests, by the same names: lips closed.
CLOSED = {"mouth-compression": 0.21}

#: The parts, by kind: name, label and share of the figure's colour.
PARTS = (("body", "body"), ("eyes", "eyes"), ("teeth", "teeth"), ("tongue", "tongue"), ("mouth", "mouth"))

#: Metres the upper teeth reach below the line of the lips, the lower ones stay behind them, and the tongue lies back of those and below
#: their edge, on a figure 1.8 m tall.
TEETH, BITE, TONGUE = 0.0022, 0.0012, (0.006, 0.0025)

#: What the tip of the tongue does for a sound: metres forward and up.
TIPS = {"viseme_TH": (0.015, 0.0150), "viseme_DD": (0.004, 0.010), "viseme_nn": (0.004, 0.011), "viseme_SS": (-0.004, 0.0), "viseme_RR": (-0.003, 0.006),
        "viseme_CH": (-0.004, 0.001), "ee": (0.002, 0.004), "ih": (0.001, 0.003)}


@lru_cache(maxsize=1)
def _data() -> dict:
    with np.load(os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "figure", "figure.npz")) as held:
        return {name: held[name] for name in held.files}


def _shares(at: float, stops) -> list[tuple[str, float]]:
    """The two names a number lies between and how much of each."""
    at = min(max(at, stops[0][0]), stops[-1][0])
    for (low, one), (high, two) in zip(stops, stops[1:]):
        if at <= high:
            share = (at - low) / (high - low)
            return [(name, part) for name, part in ((one, 1 - share), (two, share)) if part > 1e-6]
    return [(stops[-1][1], 1.0)]


def _shaped(sex: float, age: float, muscle: float, weight: float) -> tuple[np.ndarray, dict]:
    """Every place of the figure in decimetres, and the shapes by name."""
    data = _data()
    find = {str(name): index for index, name in enumerate(data["labels"])}
    shape = lambda name: data["shapes"][find[name]].astype(np.float64) * float(data["sizes"][find[name]])
    places = data["places"].astype(np.float64).copy()
    for who, a in _shares(sex, ((0.0, "female"), (1.0, "male"))):
        for old, b in _shares(age, AGES):
            places += shape(f"{who}-{old}") * (a * b)
            for strong, c in _shares(muscle, ((0.0, "minmuscle"), (0.5, "averagemuscle"), (1.0, "maxmuscle"))):
                for heavy, d in _shares(weight, ((0.0, "minweight"), (0.5, "averageweight"), (1.0, "maxweight"))):
                    places += shape(f"{who}-{old}-{strong}-{heavy}") * (a * b * c * d)
    # The chest is drawn as smooth as its surroundings.
    plain, near, many = data["plain"].astype(np.int64), data["round"].astype(np.int64), data["rounds"].astype(np.float64)[:, None]
    for _ in range(240):
        places[plain] = (places[near].sum(1) - places[plain] * (near.shape[1] - many)) / many
    for part, share in CLOSED.items():
        places += shape(f"face-{part}") * share
    faces = {name: sum(shape(f"face-{part}") * share for part, share in parts.items()) for name, parts in FACES.items()}
    return places, faces


def _handed(heads: torch.Tensor, names: list[str], hands: tuple) -> dict:
    """The turns that close both hands, given as names from `HANDS`: bone name to ``(4,)``."""
    from .turns import product

    given = {}
    unit = lambda way: way / way.norm().clamp_min(1e-9)
    about = lambda axis, angle: torch.cat((axis * math.sin(math.radians(angle) / 2), axis.new_tensor([math.cos(math.radians(angle) / 2)])))
    for side, sign, held in (("left", 1.0, hands[0]), ("right", -1.0, hands[1])):
        first, second, third, across, thumb, close = HANDS[held]
        if held == "open":
            continue
        at = lambda bone: heads[names.index(side + bone)]
        along = unit(at("MiddleProximal") - at("Hand"))
        wide = unit(at("IndexProximal") - at("LittleProximal"))
        wide = unit(wide - along * (wide * along).sum())
        # Out of the back of the hand.
        back = unit(torch.linalg.cross(wide, along)) * sign
        for finger in ("Index", "Middle", "Ring", "Little"):
            own = unit(at(finger + "Intermediate") - at(finger + "Proximal"))
            flat = unit(own - back * (own * back).sum())
            # Every finger bends about a hinge of its own.
            axis = unit(torch.linalg.cross(back, flat))
            apart = math.degrees(math.atan2(float((torch.linalg.cross(flat, along) * back).sum()), float((flat * along).sum()))) * close
            given[f"{side}{finger}Proximal"] = product(about(back, apart), about(axis, first))
            given[f"{side}{finger}Intermediate"], given[f"{side}{finger}Distal"] = about(axis, second), about(axis, third)
        given[f"{side}ThumbMetacarpal"] = about(along * sign, across)
        for bone in ("Proximal", "Distal"):
            given[f"{side}Thumb{bone}"] = about(back, thumb * sign)
    return given


def _armed(heads: torch.Tensor, names: list[str], down: float, bend: float) -> dict:
    """The turns that hang both arms ``down`` degrees below level, bent forward at the elbow, the palms down or in: bone name to ``(4,)``."""
    from .turns import between, product, turned, undone

    given = {}
    for side, sign in (("left", 1.0), ("right", -1.0)):
        at = lambda bone: heads[names.index(side + bone)]
        low, fold = math.radians(down), math.radians(bend)
        upper = heads.new_tensor((sign * math.cos(low), -math.sin(low), 0.0))
        lower = upper * math.cos(fold) + heads.new_tensor((0.0, 0.0, math.sin(fold)))
        above = heads.new_tensor((0.0, 0.0, 0.0, 1.0))
        for bone, tip, way in (("UpperArm", "LowerArm", upper), ("LowerArm", "Hand", lower), ("Hand", "MiddleProximal", lower)):
            along = at(tip) - at(bone)
            whole = product(between(turned(above, along), way), above)
            if bone != "UpperArm":
                # The knuckles of the palm run front to back, half of the way there at the elbow and the rest at the wrist.
                knuckles = turned(whole, at("IndexProximal") - at("LittleProximal"))
                knuckles = knuckles - way * (knuckles * way).sum()
                ahead = heads.new_tensor((0.0, 0.0, 1.0)) - way * way[2]
                angle = torch.atan2((torch.linalg.cross(knuckles, ahead) * way).sum(), (knuckles * ahead).sum()) / (2 if bone == "LowerArm" else 1)
                whole = product(torch.cat((way * torch.sin(angle / 2), torch.cos(angle / 2)[None])), whole)
            given[side + bone] = product(undone(above), whole)
            above = whole
    return given


def _jaws(opens: np.ndarray, teeth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The upper teeth and the lower ones, which go with the jaw."""
    moved = np.linalg.norm(opens[teeth], axis=1)
    return teeth[moved < 0.05 * moved.max()], teeth[moved >= 0.05 * moved.max()]


def _seated(places: np.ndarray, opens: np.ndarray, body: np.ndarray, teeth: np.ndarray, tongue: np.ndarray, metre: float) -> None:
    """Set the teeth to the line of the lips, the upper ones showing a little under it, and the tongue behind the lower ones."""
    front = places[teeth, 2].max()
    drop = -opens[body, 1]
    ahead = (np.abs(places[body, 0]) < 0.004 * metre) & (places[body, 2] > front - 0.002 * metre) & (np.abs(places[body, 1] - places[teeth, 1].mean()) < 0.03 * metre)
    # The lower lip goes with the jaw, the upper one does not.
    lower_lip = body[ahead & (drop > 0.6 * drop[ahead].max())]
    upper_lip = body[ahead & (drop < 0.3 * drop[ahead].max())]
    line = (places[lower_lip, 1].max() + places[upper_lip, 1].min()) / 2
    upper, lower = _jaws(opens, teeth)
    top, edge = places[upper, 1].max(), places[upper, 1].min()
    wanted = line - TEETH * metre
    # The front teeth reach down, the back ones less and less.
    share = np.clip((places[upper, 2] - front + 0.032 * metre) / (0.024 * metre), 0, 1)
    ends = edge + (wanted - edge) * (0.35 + 0.65 * share)
    places[upper, 1] = top - (top - places[upper, 1]) * (top - ends) / (top - edge)
    # The lower row is levelled from the front teeth to the back ones.
    deep = (places[lower, 2].max() - places[lower, 2]) / metre
    first, last = places[lower[deep < 0.004], 1].max(), places[lower[deep > 0.028], 1].max()
    places[lower, 1] += wanted + 0.0006 * metre - (first + (last - first) * np.clip(deep / 0.030, 0, 1))
    places[lower, 2] -= BITE * metre
    tip = tongue[places[tongue, 2] > places[tongue, 2].max() - 0.012 * metre]
    places[tongue, 1] += wanted - TONGUE[1] * metre - places[tip, 1].max()
    places[tongue, 2] += places[lower, 2].max() - TONGUE[0] * metre - places[tongue, 2].max()


def _tongued(places: np.ndarray, faces: dict, teeth: np.ndarray, tongue: np.ndarray, metre: float) -> None:
    """Carry the tongue with the lower teeth in every shape of the face, flatter the farther they drop, and move it for its own sounds."""
    deep = places[tongue, 2]
    tip = ((deep - deep.min()) / max(float(np.ptp(deep)), 1e-9)) ** 2
    lower = _jaws(faces["aa"], teeth)[1]
    before = places[lower].copy()
    about = before.mean(0)
    for name, moved in faces.items():
        after = before + moved[lower]
        # The turn and the way that carry the lower teeth best.
        u, _, v = np.linalg.svd((before - about).T @ (after - after.mean(0)))
        turn = v.T @ np.diag((1.0, 1.0, np.sign(np.linalg.det(v.T @ u.T)))) @ u.T
        carried = (places[tongue] - about) @ turn.T + after.mean(0)
        # Its own height, from its lowest place up the way the jaw now faces.
        tall = (carried @ turn[:, 1]) - (carried @ turn[:, 1]).min()
        drop = max(0.0, float(before[:, 1].mean() - after[:, 1].mean()))
        flat = 1.0 / (1.0 + 2.2 * drop / max(float(np.ptp(places[tongue, 1])), 1e-9))
        carried -= (tall * (1 - flat))[:, None] * turn[:, 1]
        ahead, up = TIPS.get(name, (0.0, 0.0))
        # The tip moves, the root stays.
        carried += (tip * metre)[:, None] * (ahead * turn[:, 2] + up * turn[:, 1])
        moved[tongue] = carried - places[tongue]


def _bitten(part: Part, coarse: Part, metre: float) -> None:
    """Stretch both rows of teeth back to the edges they had before their surface was smoothed."""
    def rows(of: Part):
        moved = of.morphs["aa"].positions.norm(dim=1)
        lower = moved > 0.05 * moved.max()
        front = of.vertices[:, 2] > of.vertices[:, 2][lower].max() - 0.003 * metre
        return lower, of.vertices[~lower & front, 1].min(), of.vertices[lower & front, 1].max()

    (_, upper_was, lower_was), (lower, upper_is, lower_is) = rows(coarse), rows(part)
    places = part.vertices.clone()
    for row, was, now, root in ((~lower, upper_was, upper_is, places[~lower, 1].max()), (lower, lower_was, lower_is, places[lower, 1].min())):
        places[row, 1] = root + (places[row, 1] - root) * (was - root) / (now - root)
    part.vertices = places


def _deep(spots: torch.Tensor, metre: float) -> torch.Tensor:
    """How far in the mouth teeth or a tongue lie, back from the front and round to the sides."""
    return (float(spots[:, 2].max()) - spots[:, 2] + 1.2 * (spots[:, 0].abs() - 0.012 * metre).clamp_min(0)) / metre


def _shaded(spots: torch.Tensor, metre: float) -> torch.Tensor:
    """``(N, 4)`` vertex colours of teeth or a tongue, darker the farther in the mouth they lie."""
    deep = _deep(spots, metre)
    light = (1 - deep / 0.026).clamp(0, 1) ** 1.6 * 0.97 + 0.03
    return torch.cat((light[:, None].expand(-1, 3), torch.ones(len(spots), 1)), 1)


def _material(name: str, color: Material) -> Material:
    if name == "mouth":
        return Material(name=name, base_color=(0.055, 0.014, 0.013, 1.0), roughness=0.75, metallic=0.0, double_sided=True)
    if name == "body":
        # Skin folds past itself at the armpit of a raised arm, where its other side shows.
        return replace(color, double_sided=True)
    look = {"eyes": ((0.86, 0.85, 0.83, 1.0), 0.18), "teeth": ((0.80, 0.76, 0.68, 1.0), 0.30), "tongue": ((0.26, 0.075, 0.07, 1.0), 0.5)}[name]
    return Material(name=name, base_color=look[0], roughness=look[1], metallic=0.0)


def made(sex: float = 1.0, age: float = 25.0, muscle: float = 0.6, weight: float = 0.5, height: float = 1.8, pose: str = "A-pose", hands: str = "relaxed", detail: int = 1,
         material: Material | None = None, face: bool = True, name: str = "figure") -> Model3D:
    """A figure.

    Args:
        sex: 0 for a woman's build, 1 for a man's.
        age: Years, 18 to 90.
        muscle: 0 to 1.
        weight: 0 to 1.
        height: Metres from sole to crown.
        pose: One of `POSES`.
        hands: One of `HANDS` or `HOLDS`.
        detail: Times its surface is smoothed and split in four.
        material: What its skin is.
        face: Give it teeth, a tongue and expressions.
        name: What the body part is called.

    Raises:
        ValueError: The pose or the hands are not among those named.
    """
    from ..mesh import topology
    from ..mesh.subdivide import subdivide_part

    if pose not in POSES:
        raise ValueError(f"`{str(pose)[:40]}` is not one of {', '.join(POSES)}")
    if hands not in HANDS and hands not in HOLDS:
        raise ValueError(f"`{str(hands)[:40]}` is not one of {', '.join((*HANDS, *HOLDS))}")
    data = _data()
    places, faces = _shaped(float(sex), float(age), float(muscle), float(weight))
    corner = data["corner"].astype(np.int64)
    body = np.unique(corner[data["quads"][data["kinds"] == 0].astype(np.int64)])
    low, high = places[body, 1].min(), places[body, 1].max()
    size = float(height) / (high - low)
    middle = np.asarray([0.0, low, places[body, 2].mean()])
    places = (places - middle) * size
    heads, at = [], 0
    for many in data["spots"].tolist():
        heads.append(places[data["spot"][at:at + many].astype(np.int64)].mean(0))
        at += many
    rest = torch.eye(4).repeat(len(heads), 1, 1)
    rest[:, :3, 3] = torch.tensor(np.stack(heads), dtype=torch.float32)
    names = [str(each) for each in data["names"]]
    skeleton = Skeleton(names=names, parents=torch.tensor(data["parents"].astype(np.int64)), rest=rest, inverse_bind=torch.linalg.inv(rest),
                        humanoid={each: index for index, each in enumerate(names)})
    model = Model3D(skeleton=skeleton)
    if face:
        teeth, tongue = (np.unique(corner[data["quads"][data["kinds"] == kind].astype(np.int64)]) for kind in (2, 3))
        faces = {each: moved * size for each, moved in faces.items()}
        _seated(places, faces["aa"], body, teeth, tongue, float(height) / 1.8)
        _tongued(places, faces, teeth, tongue, float(height) / 1.8)
    kinds = data["kinds"].copy()
    if face:
        # Teeth far back are part of the dark of the mouth.
        rows = np.flatnonzero(kinds == 2)
        held = corner[data["quads"][rows].astype(np.int64)]
        kinds[rows[_deep(torch.tensor(places[held.reshape(-1)]), float(height) / 1.8).reshape(held.shape).mean(1).numpy() > 0.024]] = 4
    weights = data["weights"].astype(np.float32)
    weights /= weights.sum(1, keepdims=True)
    for kind, (called, label) in enumerate(PARTS):
        if kind in (2, 3) and not face:
            continue
        quads = data["quads"][kinds == kind].astype(np.int64)
        used, quads = np.unique(quads, return_inverse=True)
        quads, of = torch.tensor(quads.reshape(-1, 4)), corner[used]
        spots = torch.tensor(places[of], dtype=torch.float32)
        faces3 = torch.stack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]), 1).reshape(-1, 3)
        weld = torch.tensor(np.unique(of, return_inverse=True)[1].reshape(-1))
        welded = torch.zeros(int(weld.max()) + 1, 3).index_copy_(0, weld, spots)
        part = Part(name=name if kind == 0 else called, vertices=spots, faces=faces3, label=label,
                    material=_material(called, material or Material(name=name, base_color=(0.5, 0.5, 0.5, 1.0), roughness=0.55, metallic=0.0)),
                    polygons=Polygons(torch.full((len(quads),), 4), quads.reshape(-1), torch.arange(len(quads)).repeat_interleave(2)),
                    uvs=torch.tensor(data["uv"][used] * [1, -1] + [0, 1], dtype=torch.float32),
                    normals=topology.vertex_normals(welded, weld[faces3])[weld],
                    joints=torch.tensor(data["joints"][of].astype(np.int64)), weights=torch.tensor(weights[of]),
                    colors=_shaded(spots, float(height) / 1.8) if kind in (2, 3) else None)
        if face:
            for each, moved in faces.items():
                moved = torch.tensor(moved[of], dtype=torch.float32)
                if float(moved.abs().max()) > 1e-5:
                    part.morphs[each] = MorphTarget(moved)
        if detail > 0:
            coarse, part = part, subdivide_part(part, skeleton.count, "catmull_clark", int(detail), 180.0)
            if kind == 2:
                _bitten(part, coarse, float(height) / 1.8)
        model.parts.append(part)
    if face:
        for each in FACES:
            binds = [(index, each, 1.0) for index, part in enumerate(model.parts) if each in part.morphs]
            model.expressions[each] = Expression(name=each, binds=binds)
        between = rest[[names.index("leftEye"), names.index("rightEye")], :3, 3].mean(0) - rest[names.index("head"), :3, 3]
        from .rig import LOOK_RANGES
        model.extras["vrm_look_at"] = {"type": "bone", "offsetFromHeadBone": between.tolist(), **{key: dict(value) for key, value in LOOK_RANGES.items()}}
    from . import motion
    given = _handed(rest[:, :3, 3].double(), names, HOLDS.get(hands, (hands, hands)))
    if POSES[pose] is not None:
        given.update(_armed(rest[:, :3, 3].double(), names, *POSES[pose]))
    if given:
        motion.baked(model, *motion.posed(model, given, plant=False))
    return model
