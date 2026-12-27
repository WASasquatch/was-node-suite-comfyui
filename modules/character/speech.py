"""Mouth shapes over time from the sounds of speech, and the figure that wears them.

A mouth is the fourteen shapes of :data:`MOUTH`, nine consonants and five vowels, each 0 to 1. All at 0 is closed lips.
"""

from __future__ import annotations

import math
import random
import re
from functools import lru_cache
from pathlib import Path

import torch

from ..model3d.scene import Animation, Channel, Expression, Model3D

__all__ = ["MOUTH", "blinking", "headed", "loudness", "mouth", "nodding", "picture", "read", "shapes", "worn", "written"]

#: The shapes, in the order curves are kept in, by the names avatars for games and headsets give them.
MOUTH = ("PP", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "RR", "aa", "E", "ih", "oh", "ou")

#: How far each shape opens the lips and how far it draws the corners in, as shares of ``aa`` and of ``oh``.
SIZES = {"PP": (-0.20, 0.27), "FF": (0.18, 0.17), "TH": (0.32, 0.13), "DD": (0.48, 0.03), "kk": (0.90, 0.0), "CH": (0.47, 0.55), "SS": (0.45, 0.10),
         "nn": (0.36, 0.03), "RR": (0.23, 0.86), "aa": (1.0, 0.12), "E": (1.02, -0.12), "ih": (0.73, 0.12), "oh": (0.44, 1.0), "ou": (0.29, 0.98)}

#: How people's mouths go about each kind of sound, as measured on speakers: the shapes it is made of, how hard it pulls against the sounds
#: beside it, seconds it sets out ahead and lingers, seconds it comes after the sound is heard, and the share of the sound it is held.
KINDS = {
    "PP": ({"PP": 1.0}, 2.92, 0.040, 0.043, -0.053, 0.23),
    "FF": ({"FF": 1.0}, 2.90, 0.054, 0.050, -0.029, 0.28),
    "TH": ({"TH": 1.0}, 1.25, 0.077, 0.064, -0.018, 0.38),
    "DD": ({"DD": 1.0}, 0.39, 0.073, 0.053, -0.017, 0.21),
    "kk": ({"kk": 1.0}, 0.37, 0.059, 0.073, -0.028, 0.67),
    "CH": ({"CH": 1.0}, 1.55, 0.067, 0.143, -0.034, 0.39),
    "SS": ({"SS": 1.0}, 1.59, 0.094, 0.057, 0.011, 0.14),
    "nn": ({"nn": 1.0}, 0.39, 0.084, 0.057, -0.059, 0.37),
    "ll": ({"nn": 0.6, "DD": 0.2, "oh": 0.3}, 0.61, 0.065, 0.069, -0.027, 0.37),
    "RR": ({"RR": 1.0}, 2.21, 0.069, 0.054, -0.026, 0.12),
    "ww": ({"ou": 1.0, "PP": 0.6}, 2.76, 0.050, 0.060, -0.028, 0.55),
    "jj": ({"ih": 0.75}, 1.31, 0.065, 0.113, 0.000, 0.54),
    "aa": ({"aa": 1.0}, 0.84, 0.089, 0.063, 0.021, 0.38),
    "ae": ({"aa": 0.75, "E": 0.5}, 0.66, 0.070, 0.058, -0.022, 0.58),
    "uh": ({"aa": 0.75, "oh": 0.35}, 0.55, 0.113, 0.128, -0.012, 0.64),
    "ax": ({"ih": 0.6, "oh": 0.3, "aa": 0.1}, 0.54, 0.177, 0.067, -0.047, 0.42),
    "E": ({"E": 1.0}, 0.61, 0.140, 0.047, 0.017, 0.50),
    "ih": ({"ih": 1.0}, 0.59, 0.189, 0.057, -0.026, 0.42),
    "ii": ({"ih": 1.05}, 0.76, 0.183, 0.065, 0.009, 0.38),
    "oh": ({"oh": 1.0}, 2.40, 0.058, 0.059, 0.002, 0.49),
    "uu": ({"ou": 0.7}, 0.47, 0.050, 0.077, 0.020, 0.47),
    "ou": ({"ou": 1.0}, 2.31, 0.074, 0.056, 0.014, 0.39),
}

#: The kind each sound of the phonetic alphabet is of.
SOUNDS = {letter: kind for kind, letters in {
    "PP": "pbm", "FF": "fv\u028b\u0278\u03b2", "TH": "\u03b8\u00f0", "DD": "td\u027e\u0288\u0256",
    "kk": "k\u0261g\u014bx\u0263q\u03c7c\u025f\u00e7X\u0274", "CH": "\u0283\u0292\u0282\u0290\u0255\u0291SZ", "SS": "sz", "nn": "n\u0272\u0273N",
    "ll": "l\u026b\u026d\u028e\u026c", "RR": "\u0279r\u027b\u027d\u0281", "ww": "w", "jj": "j\u029d", "aa": "a\u0251\u0250", "ae": "\u00e6",
    "uh": "\u028c\u025c\u025d", "ax": "\u0259\u025a\u0275", "E": "\u025beE", "ih": "\u026a\u0268\u1d7b", "ii": "i", "oh": "o\u0254\u0252",
    "uu": "\u028a\u0289\u026f", "ou": "uy\u00f8\u0153"}.items() for letter in letters}

#: The font sounds are written in, which holds the phonetic alphabet.
FONT = Path(__file__).parent.parent / "data" / "fonts" / "dejavu" / "DejaVuSans.ttf"

#: What else a sound may be written with. Breath, glottal stops and marks move no lips.
MARKS = re.compile("[^" + re.escape("".join(SOUNDS)) + "]")

#: How hard closed lips pull where nothing is said, how steeply every pull fades, and how far lips open in the quietest talk and in the loudest.
REST, STEEP, QUIET, LOUD = 0.032, 1.08, 0.97, 1.40

#: How long lips that meet stay together, as a share of the time they take to come and go.
TOUCH = 1.0

#: The shapes under the names avatars are made with, everything but letters left out, tried in turn.
CALLED = {
    **{name: ((f"viseme{name.lower()}",), (f"vrcv{name.lower()}",)) for name in MOUTH[:9]},
    "aa": (("visemeaa",), ("vrcvaa",), ("aa",), ("fclmtha",), ("mtha",), ("mouthopen",), ("a",), ("\u3042",)),
    "ih": (("visemei",), ("visemeih",), ("vrcvih",), ("ih",), ("fclmthi",), ("mthi",), ("i",), ("\u3044",)),
    "ou": (("visemeu",), ("visemeou",), ("vrcvou",), ("ou",), ("fclmthu",), ("mthu",), ("u",), ("\u3046",)),
    "E": (("visemee",), ("vrcve",), ("ee",), ("fclmthe",), ("mthe",), ("e",), ("\u3048",)),
    "oh": (("visemeo",), ("visemeoh",), ("vrcvoh",), ("oh",), ("fclmtho",), ("mtho",), ("o",), ("\u304a",)),
    "blink": (("blink",), ("blinkleft", "blinkright"), ("eyeblinkleft", "eyeblinkright"), ("eyeblinkl", "eyeblinkr"), ("eyesclosed",), ("fcleyeclose",),
              ("vrcblink",), ("\u307e\u3070\u305f\u304d",)),
}

#: What a face without a consonant makes of it from its vowels, and one without a vowel from ``aa``.
STANDS = {
    "FF": {"ih": 0.15}, "TH": {"ih": 0.40}, "DD": {"ih": 0.55}, "kk": {"aa": 0.45, "ih": 0.45}, "CH": {"ou": 0.55, "ih": 0.25}, "SS": {"ih": 0.45}, "nn": {"ih": 0.45},
    "RR": {"ou": 0.80}, "E": {"aa": 0.95}, "ih": {"aa": 0.65}, "oh": {"aa": 0.50}, "ou": {"aa": 0.25},
}

#: The shapes of a face made for ARKit, as the blend shapes that make them.
ARKIT = {
    "PP": {"mouthPress": 0.25, "mouthRollLower": 0.10, "mouthRollUpper": 0.08},
    "FF": {"jawOpen": 0.10, "mouthRollLower": 0.30, "mouthUpperUp": 0.17},
    "TH": {"jawOpen": 0.15, "mouthLowerDown": 0.15, "mouthUpperUp": 0.04, "tongueOut": 0.25},
    "DD": {"jawOpen": 0.08, "mouthLowerDown": 0.35, "mouthUpperUp": 0.15},
    "kk": {"jawOpen": 0.24, "mouthLowerDown": 0.45, "mouthUpperUp": 0.10},
    "CH": {"jawOpen": 0.12, "mouthFunnel": 0.45},
    "SS": {"jawOpen": 0.08, "mouthLowerDown": 0.35, "mouthUpperUp": 0.14, "mouthStretch": 0.20},
    "nn": {"jawOpen": 0.10, "mouthLowerDown": 0.18, "mouthUpperUp": 0.06},
    "RR": {"jawOpen": 0.13, "mouthFunnel": 0.25, "mouthPucker": 0.42},
    "aa": {"jawOpen": 0.36, "mouthLowerDown": 0.12, "mouthUpperUp": 0.05},
    "E": {"jawOpen": 0.37, "mouthLowerDown": 0.16, "mouthUpperUp": 0.08, "mouthStretch": 0.40},
    "ih": {"jawOpen": 0.26, "mouthLowerDown": 0.14, "mouthUpperUp": 0.08, "mouthStretch": 0.18},
    "oh": {"jawOpen": 0.19, "mouthFunnel": 0.30, "mouthPucker": 0.50},
    "ou": {"jawOpen": 0.15, "mouthFunnel": 0.15, "mouthPucker": 0.62},
}


@lru_cache(maxsize=1024)
def _phones(sound: str) -> tuple:
    """The sounds one written symbol is made of, a glide or a pair giving two: names of :data:`KINDS`."""
    plain = MARKS.sub("", sound.replace("t\u0283", "\u0283").replace("d\u0292", "\u0292").replace("ts", "s").replace("dz", "z"))
    out = []
    for letter in plain:
        if not out or SOUNDS[letter] != out[-1]:
            out.append(SOUNDS[letter])
    return tuple(out)


def written(sounds) -> str:
    """Sounds as text, one a line: the second and the sound."""
    return "\n".join(f"{each[0]:.3f} {each[1]}" for each in sounds)


def read(text: str) -> list[tuple[float, str, float]]:
    """Sounds back from :func:`written`, in order.

    Raises:
        ValueError: A line is not a second and a sound.
    """
    out = []
    for number, line in enumerate(str(text).splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        try:
            at = float(parts[0])
        except ValueError:
            at = math.nan
        if len(parts) != 2 or not math.isfinite(at) or at < 0:
            raise ValueError(f"line {number} of `sounds` is not a second and a sound, as `0.46 w`: {line.strip()[:40]!r}")
        out.append((at, parts[1][:16], 1.0))
    return sorted(out)


def loudness(waveform: torch.Tensor, rate: int, seconds: float, fps: float) -> torch.Tensor:
    """``(frames,)`` how loud a recording is at each frame, 1 for its loud speech."""
    wave = waveform.detach().float().cpu().mean(0)
    frames = max(1, math.ceil(seconds * fps) + 1)
    hop = max(1, round(rate / 100))
    power = wave[:len(wave) // hop * hop].reshape(-1, hop).square().mean(-1).sqrt() if len(wave) >= hop else torch.zeros(1)
    power = torch.nn.functional.avg_pool1d(power[None, None], 5, 1, 2, count_include_pad=False)[0, 0]
    full = float(power.quantile(0.9)) or 1.0
    at = (torch.arange(frames) / fps * rate / hop).clamp_max(len(power) - 1)
    low = at.floor().long()
    high = (low + 1).clamp_max(len(power) - 1)
    return ((power[low] + (power[high] - power[low]) * (at - low)) / full).clamp(0, 1.2)


def shapes(sounds, seconds: float, fps: float, loud: torch.Tensor | None = None, strength: float = 1.0, smooth: float = 1.0, lead: float = 0.0) -> torch.Tensor:
    """The mouth at every frame.

    Args:
        sounds: ``(second, sound, sureness)`` in order.
        seconds: How long it goes on.
        fps: Frames a second.
        loud: What :func:`loudness` answers, or ``None`` for speech of one loudness.
        strength: How far the mouth opens, 1 for as people do.
        smooth: How far shapes run into each other, 1 for talk.
        lead: Seconds the lips go ahead of where people have them.

    Returns:
        ``(frames, 14)`` of :data:`MOUTH`.
    """
    frames = max(1, math.ceil(seconds * fps) + 1)
    phones = []
    for index, (at, sound, *_) in enumerate(sounds):
        made = _phones(sound)
        ahead = sounds[index + 1][0] - at if index + 1 < len(sounds) else 0.25
        for number, kind in enumerate(made):
            # A glide moves from its first shape to its next before the following sound.
            phones.append((at + number * min(0.10, ahead * 0.5 / max(1, len(made) - 1)), kind))
    out, total = torch.zeros((frames, len(MOUTH)), dtype=torch.float64), torch.full((frames,), REST, dtype=torch.float64)
    # Lips that meet each other, and a lip that meets the teeth.
    meets = {name: torch.zeros(frames, dtype=torch.float64) for name in ("PP", "FF")}
    give = max(0.2, float(smooth))
    for index, (at, kind) in enumerate(phones):
        made, force, before, after, late, held = KINDS[kind]
        long = min(max((phones[index + 1][0] if index + 1 < len(phones) else at + 0.25) - at, 0.0), 0.35)
        begin = at + late - lead
        end = begin + held * long
        first, last = max(0, math.floor((begin - 1.5 * give) * fps)), min(frames, math.ceil((end + 1.5 * give) * fps) + 1)
        if first >= last:
            continue
        times = torch.arange(first, last, dtype=torch.float64) / fps
        off = (begin - times).clamp_min(0) / (before * give) + (times - end).clamp_min(0) / (after * give)
        # Lips that meet are seen to, however few frames there are.
        nearest = round((begin + end) / 2 * fps) - first
        if kind in meets:
            if 0 <= nearest < len(off):
                off[nearest] = 0
            meets[kind][first:last] = torch.maximum(meets[kind][first:last], torch.exp(-((off / TOUCH) ** 2)))
        pull = force * torch.exp(-(off ** STEEP))
        total[first:last] += pull
        for name, share in made.items():
            out[first:last, MOUTH.index(name)] += pull * share
    out = out / total[:, None]
    level = torch.ones(frames, dtype=torch.float64)
    if loud is not None:
        level = loud[:frames].double()
        level = torch.cat((level, level.new_zeros(frames - len(level))))
    closed = out[:, 0].clone()
    opened = out * (QUIET + (LOUD - QUIET) * level)[:, None]
    # Lips pressed together take back what the sounds beside them open.
    opens = opened @ torch.tensor([max(0.0, SIZES[name][0]) for name in MOUTH], dtype=torch.float64)
    opened *= ((opens + SIZES["PP"][0] * closed).clamp_min(0) / opens.clamp_min(1e-9))[:, None] * float(strength)
    bitten = meets["FF"] * (1 - meets["PP"])
    opened *= (1 - torch.maximum(meets["PP"], bitten))[:, None]
    opened[:, 0] = torch.maximum(closed * (1 - bitten), meets["PP"])
    opened[:, 1] = torch.maximum(opened[:, 1], bitten)
    return opened.clamp(0, 1).float()


def blinking(seconds: float, fps: float, seed: int) -> torch.Tensor:
    """``(frames,)`` how far the eyes are shut, a blink every few seconds."""
    draw = random.Random(int(seed))
    frames = max(1, math.ceil(seconds * fps) + 1)
    times = torch.arange(frames, dtype=torch.float32) / fps
    out = torch.zeros(frames)
    at = draw.uniform(0.6, 2.5)
    while at < seconds:
        down, up = 0.07, 0.15
        lid = torch.where(times < at, 1 - (at - times) / down, 1 - (times - at) / up).clamp(0, 1)
        lid[min(frames - 1, round(at * fps))] = 1.0
        out = torch.maximum(out, lid * lid * (3 - 2 * lid))
        # Now and then two in a row.
        at += draw.uniform(0.3, 0.42) if draw.random() < 0.12 else draw.uniform(1.8, 5.5)
    return out


def nodding(seconds: float, fps: float, loud: torch.Tensor, seed: int) -> torch.Tensor:
    """``(frames, 3)`` degrees a speaker's head tips forward, turns and leans, dipping on what is said loudest."""
    draw = random.Random(int(seed) + 1)
    frames = max(1, math.ceil(seconds * fps) + 1)
    times = torch.arange(frames, dtype=torch.float64) / fps
    level = torch.cat((loud[:frames].double(), torch.zeros(max(0, frames - len(loud)), dtype=torch.float64)))
    reach = lambda span: max(1, round(span * fps / 2))
    eased = lambda values, span: torch.nn.functional.avg_pool1d(torch.nn.functional.pad(values[None, None], (reach(span),) * 2, mode="replicate"), 2 * reach(span) + 1, 1)[0, 0]
    # A stress stands out from the second round it.
    stress = eased(eased(level, 0.18), 0.12) - eased(level, 1.2)
    out = torch.zeros((frames, 3), dtype=torch.float64)
    for column, wide in enumerate((1.3, 2.4, 1.1)):
        for slow in (0.13, 0.29, 0.47):
            out[:, column] += wide / 2 * torch.sin(2 * math.pi * (slow * draw.uniform(0.85, 1.15) * times + draw.random()))
    out[:, 0] += 6.0 * stress
    # It sets out from where it rests, and comes back.
    return (out * (times / 0.4).clamp(0, 1)[:, None] * ((times[-1] - times) / 0.4).clamp(0, 1)[:, None]).float()


def headed(model: Model3D, animation: Animation, degrees: torch.Tensor, fps: float) -> bool:
    """Lay the movement of :func:`nodding` on a motion's head and neck. False where the figure has neither."""
    from .motion import _keyed, figure, rotations
    from .turns import product, undone

    skeleton = model.skeleton
    held = figure(skeleton) if skeleton is not None else {}
    moved = False
    frames = max(len(degrees), math.ceil(animation.duration * fps) + 1)
    times = torch.arange(frames, dtype=torch.float32) / fps
    half = torch.deg2rad(torch.cat((degrees, degrees.new_zeros((frames - len(degrees), 3))))).double() / 2
    for bone, share in (("neck", 0.4), ("head", 0.6)):
        if bone not in held:
            continue
        joint, world = held[bone], rotations(skeleton)
        parent = int(skeleton.parents[joint])
        above = world[parent] if parent >= 0 else world.new_tensor((0.0, 0.0, 0.0, 1.0))
        turn = world.new_tensor((0.0, 0.0, 0.0, 1.0)).expand(frames, 4)
        for axis in range(3):
            step = torch.zeros((frames, 4), dtype=torch.float64)
            step[:, axis], step[:, 3] = torch.sin(half[:, axis] * share), torch.cos(half[:, axis] * share)
            turn = product(step, turn)
        track = next((each for each in animation.channels if each.joint == joint and each.path == "rotation"), None)
        own = _keyed(track, times.double()).double() if track is not None else product(undone(above), world[joint]).expand(frames, 4)
        values = product(product(undone(above), product(turn, above)), own)
        if track is not None:
            animation.channels.remove(track)
        animation.channels.append(Channel(joint=joint, path="rotation", times=times, values=torch.nn.functional.normalize(values, dim=-1).float()))
        moved = True
    return moved


def _bare(name: str) -> str:
    return re.sub(r"[\W_\d]+", "", str(name)).lower()


def _named(model: Model3D) -> dict[str, list]:
    """What moves for every name a face knows, its expressions before its shape keys: bare name to binds."""
    out = {}
    for name, held in model.expressions.items():
        if held.binds:
            out.setdefault(_bare(name), list(held.binds))
    keys = {}
    for index, part in enumerate(model.parts):
        for key in part.morphs:
            # Some tools write the mesh's name and a dot before the shape's.
            for spelled in dict.fromkeys((_bare(key), _bare(str(key).rsplit(".", 1)[-1]))):
                keys.setdefault(spelled, []).append((index, key, 1.0))
    return {**keys, **out}


def mouth(model: Model3D) -> tuple[str, dict[str, Expression]]:
    """What a figure can make of the shapes of :data:`MOUTH` and ``blink``, whoever made it.

    Returns:
        What its face is: ``visemes``, ``ARKit``, ``vowels``, or ``""`` for one that cannot speak. And its shapes by name.
    """
    named, found = _named(model), {}

    def binds(way):
        return [bind for name in way for bind in named[name]] if all(name in named for name in way) else []

    for name, ways in CALLED.items():
        held = next((each for each in map(binds, ways) if each), None)
        if held:
            found[name] = held
    blink = found.pop("blink", None)
    kind = "visemes" if sum(name in found for name in MOUTH[:9]) >= 6 and "aa" in found else "vowels" if "aa" in found else ""
    if kind != "visemes" and "jawopen" in named and ("mouthfunnel" in named or "mouthpucker" in named):
        kind, found = "ARKit", {}
        for name, parts in ARKIT.items():
            held = []
            for part, share in parts.items():
                low = part.lower()
                both = binds((low,)) or binds((f"{low}left", f"{low}right")) or binds((f"{low}l", f"{low}r"))
                held += [(index, key, weight * share) for index, key, weight in both]
            found[name] = held
    elif kind:
        if kind == "vowels" and "oh" in found:
            # An o drawn as wide as an a is eased.
            found["oh"] = [(index, key, weight * 0.65) for index, key, weight in found["oh"]]
        for name in (*MOUTH[9:], *MOUTH[:9]):
            if name not in found:
                found[name] = [(index, key, weight * share) for part, share in STANDS.get(name, {}).items() for index, key, weight in found.get(part, ())]
    elif "jawopen" in named:
        kind = "vowels"
        found = {name: [(index, key, weight * 0.35 * SIZES[name][0]) for index, key, weight in named["jawopen"]] for name in MOUTH[1:]}
    if blink:
        found["blink"] = blink
    return kind, {name: Expression(name=name, binds=held) for name, held in found.items() if held}


def _between(times: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, stepped: bool) -> torch.Tensor:
    """A track read at other times."""
    high = torch.searchsorted(keys, times).clamp(0, len(keys) - 1)
    low = (high - 1).clamp_min(0)
    if stepped:
        return values[torch.where(keys[high] <= times, high, low)]
    share = ((times - keys[low]) / (keys[high] - keys[low]).clamp_min(1e-9)).clamp(0, 1)
    return values[low] + (values[high] - values[low]) * share[:, None]


def worn(model: Model3D, face: dict[str, Expression], curves: dict[str, torch.Tensor], fps: float, called: str) -> int:
    """Play shapes on a figure's face along with one of its motions.

    Args:
        model: The figure, changed in place.
        face: The shapes :func:`mouth` found.
        curves: ``(frames,)`` of each of them.
        fps: Frames a second.
        called: The motion it goes with, or the name of a new one.

    Returns:
        How many parts it plays on.
    """
    by_part = {}
    for name, curve in curves.items():
        for index, key, weight in face[name].binds if name in face else ():
            if key in model.parts[index].morphs:
                by_part.setdefault(index, []).append((list(model.parts[index].morphs).index(key), float(weight), curve))
    tracks = list(model.extras.get("morph_animations") or [])
    frames = len(next(iter(curves.values())))
    times = torch.arange(frames, dtype=torch.float32) / fps
    for index, moves in by_part.items():
        many = len(model.parts[index].morphs)
        values = torch.zeros((frames, many))
        for track in list(tracks):
            if track.get("animation") != called or index not in (track.get("parts") or []):
                continue
            # What the part did already goes on, but for the shapes set here.
            if track["values"].shape[-1] == many and track.get("interpolation") != "CUBICSPLINE":
                values = _between(times, track["times"].float(), track["values"].float(), track.get("interpolation") == "STEP")
                values[:, [column for column, _, _ in moves]] = 0
            others = [part for part in track["parts"] if part != index]
            tracks.remove(track)
            if others:
                tracks.append({**track, "parts": others})
        for column, weight, curve in moves:
            values[:, column] += curve * weight
        tracks.append({"animation": called, "times": times, "values": values.clamp(0, 1), "interpolation": "LINEAR", "parts": [index]})
    model.extras["morph_animations"] = tracks
    return len(by_part)


def picture(waveform: torch.Tensor | None, rate: int, sounds, curves: torch.Tensor, blink: torch.Tensor | None, fps: float, width: int = 960,
            height: int = 800) -> torch.Tensor:
    """The recording, its sounds and the mouth over time, as ``(1, height, width, 3)``."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    from ..audio.synth.notes import INKS

    page = Image.new("RGB", (width, height), (24, 26, 31))
    draw, small = ImageDraw.Draw(page), ImageFont.truetype(str(FONT), 24)
    long = max((len(curves) - 1) / fps, 1e-6)
    across = lambda second: 10 + second / long * (width - 20)
    if waveform is not None:
        wave = waveform.detach().float().cpu().mean(0)
        columns = width - 20
        edges = torch.linspace(0, min(len(wave), long * rate), columns + 1).long().tolist()
        full = float(wave.abs().max()) or 1.0
        for column in range(columns):
            piece = wave[edges[column]:max(edges[column] + 1, edges[column + 1])]
            if len(piece):
                draw.line((10 + column, 105 - 90 * float(piece.max()) / full, 10 + column, 105 - 90 * float(piece.min()) / full), fill=(86, 104, 140))
    last = -99.0
    for at, sound, *_ in sounds:
        x = across(at)
        draw.line((x, 208, x, 222), fill=(120, 126, 140))
        if x - last >= 25:
            draw.text((x, 226), sound, fill=(225, 228, 236), font=small, anchor="ma")
            last = x
    top, low = 280, height - 54
    for share in (0.0, 0.5, 1.0):
        draw.line((10, low - share * (low - top), width - 10, low - share * (low - top)), fill=(50, 54, 64))
    of = lambda column: (curves.double() @ torch.tensor([SIZES[name][column] for name in MOUTH], dtype=torch.float64)).clamp(0, 1)
    rows = [("open", of(0)), ("round", of(1)), ("shut", curves[:, 0])] + ([("blink", blink)] if blink is not None else [])
    for index, (name, curve) in enumerate(rows):
        ink = INKS[index % len(INKS)]
        draw.line([(across(frame / fps), low - float(value) * (low - top)) for frame, value in enumerate(curve.tolist())], fill=ink, width=3)
        draw.text((14 + index * 124, height - 40), name, fill=ink, font=small)
    draw.text((width - 12, height - 40), f"{long:.1f} s", fill=(150, 155, 168), font=small, anchor="ra")
    return torch.from_numpy(np.asarray(page, np.float32) / 255)[None]
