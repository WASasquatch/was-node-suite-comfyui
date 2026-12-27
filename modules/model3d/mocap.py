"""Reading Biovision BVH motion as a skeleton with one clip."""

from __future__ import annotations

__all__ = ["BvhError", "read"]

import numpy as np
import torch

from .scene import Animation, Channel, Model3D, Skeleton

#: Largest file read, and the most joints and numbers one may hold.
MOST_BYTES, MOST_JOINTS, MOST_NUMBERS = 256 * 1024 * 1024, 4096, 80_000_000

AXES = {"X": 0, "Y": 1, "Z": 2}


class BvhError(ValueError):
    """A BVH file that cannot be read."""


def _float(word: bytes) -> float:
    try:
        value = float(word)
    except ValueError:
        value = float("nan")
    if not np.isfinite(value):
        raise BvhError(f"the BVH file holds {word[:24]!r} where a number belongs. Export it again")
    return value


def _hierarchy(words: list[bytes]):
    """``(names, parents, offsets, channels, next)`` of the joints before ``MOTION``."""
    names, parents, offsets, channels, stack = [], [], [], [], []
    at, ended = 1, 0
    while at < len(words):
        word = words[at].upper()
        if word == b"MOTION":
            if stack:
                raise BvhError("the BVH file's joints are not closed before its motion starts")
            return names, parents, offsets, channels, at + 1
        if word in (b"ROOT", b"JOINT"):
            start, at = at + 1, at + 1
            while at < len(words) and words[at] != b"{":
                at += 1
            if len(names) >= MOST_JOINTS:
                raise BvhError(f"the BVH file has more than {MOST_JOINTS:,} joints")
            names.append(b" ".join(words[start:at]).decode("utf-8", "replace")[:120] or f"joint {len(names)}")
            parents.append(stack[-1] if stack else -1)
            offsets.append((0.0, 0.0, 0.0))
            channels.append(())
            stack.append(len(names) - 1)
            at += 1
        elif word == b"END":
            # The tip of a chain: no joint of its own.
            while at < len(words) and words[at] != b"{":
                at += 1
            ended += 1
            stack.append(-2)
            at += 1
        elif word == b"OFFSET":
            values = [_float(each) for each in words[at + 1:at + 4]]
            if len(values) < 3 or not stack:
                raise BvhError("the BVH file has an offset outside a joint, or a short one")
            if stack[-1] >= 0:
                offsets[stack[-1]] = tuple(values)
            at += 4
        elif word == b"CHANNELS":
            many = int(_float(words[at + 1])) if at + 1 < len(words) else -1
            held = [each.decode("ascii", "replace").lower() for each in words[at + 2:at + 2 + max(0, many)]]
            if not 0 <= many <= 9 or len(held) != many or not stack or stack[-1] < 0:
                raise BvhError("the BVH file lists a joint's channels wrongly")
            channels[stack[-1]] = tuple(held)
            at += 2 + many
        elif word == b"}":
            if not stack:
                raise BvhError("the BVH file closes more joints than it opens")
            stack.pop()
            at += 1
        else:
            raise BvhError(f"the BVH file has {words[at][:24]!r} where a joint belongs")
    raise BvhError("the BVH file has joints but no motion")


def _axis_turns(degrees: np.ndarray, axis: int) -> np.ndarray:
    half = np.radians(degrees) / 2
    made = np.zeros((len(degrees), 4))
    made[:, axis], made[:, 3] = np.sin(half), np.cos(half)
    return made


def _product(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a.T
    bx, by, bz, bw = b.T
    return np.stack((aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz), -1)


def read(data: bytes, base_dir: str | None = None, name: str = "") -> Model3D:
    """A BVH file as a model with a skeleton, one clip and no parts.

    Args:
        data: The file's bytes.
        base_dir: Not used.
        name: File name, which the clip is called by.

    Raises:
        BvhError: The file is damaged or too large.
    """
    if len(data) > MOST_BYTES:
        raise BvhError(f"the BVH file is over {MOST_BYTES // (1024 * 1024)} MB")
    words = data.split()
    if not words or words[0].upper() != b"HIERARCHY":
        raise BvhError("this is not a BVH file")
    names, parents, offsets, channels, at = _hierarchy(words)
    if not names:
        raise BvhError("the BVH file has no joints")
    if len(words) < at + 5 or words[at].upper() != b"FRAMES:" or words[at + 2].upper() != b"FRAME" or words[at + 3].upper() != b"TIME:":
        raise BvhError("the BVH file does not say how many frames it has and how long each lasts")
    frames, step = int(_float(words[at + 1])), _float(words[at + 4])
    wide = sum(len(each) for each in channels)
    if frames < 1 or wide < 1 or not 1e-5 < step < 100:
        raise BvhError("the BVH file holds no motion")
    if frames * wide > MOST_NUMBERS:
        raise BvhError(f"the BVH file holds {frames * wide:,} numbers, over the {MOST_NUMBERS:,} this reads. Cut it shorter")
    held = words[at + 5:at + 5 + frames * wide]
    frames = len(held) // wide
    if frames < 1:
        raise BvhError("the BVH file ends before its first frame")
    try:
        values = np.array(held[:frames * wide], dtype=np.float64).reshape(frames, wide)
    except ValueError:
        raise BvhError("the BVH file holds words among its motion's numbers. Export it again") from None
    if not np.isfinite(values).all():
        raise BvhError("the BVH file's motion holds numbers that are not finite. Export it again")
    times, column, made = torch.arange(frames, dtype=torch.float64) * step, 0, []
    offsets = np.array(offsets)
    for joint, kinds in enumerate(channels):
        turn, move = None, None
        for kind in kinds:
            axis = AXES.get(kind[:1].upper())
            track = values[:, column]
            column += 1
            if axis is None:
                continue
            if kind.endswith("rotation"):
                spin = _axis_turns(track, axis)
                turn = spin if turn is None else _product(turn, spin)
            elif kind.endswith("position"):
                move = np.repeat(offsets[joint][None], frames, 0) if move is None else move
                move[:, axis] = track
        if turn is not None:
            made.append(Channel(joint, "rotation", times.float(), torch.from_numpy(turn).float()))
        if move is not None:
            made.append(Channel(joint, "translation", times.float(), torch.from_numpy(move).float()))
    places = np.zeros((len(names), 3))
    for joint, parent in enumerate(parents):
        places[joint] = offsets[joint] + (places[parent] if parent >= 0 else 0)
    rest = torch.eye(4).repeat(len(names), 1, 1)
    rest[:, :3, 3] = torch.from_numpy(places).float()
    skeleton = Skeleton(names, torch.tensor(parents, dtype=torch.int64), rest, torch.linalg.inv(rest))
    stem = str(name or "motion").rsplit(".", 1)[0][:120] or "motion"
    return Model3D(skeleton=skeleton, animations=[Animation(stem, made)])
