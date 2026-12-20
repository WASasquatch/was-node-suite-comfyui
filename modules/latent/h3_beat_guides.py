"""MiniMax H3 guide frames placed on beat keys, each with a RAMP anchor setting its strength, reach and mask.

Pictures are ``[B, H, W, C]``; frames are video frames of the clip being made, from 0.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["PICKS", "Placed", "anchors", "clip_shape", "place"]

#: Pixel frames each latent frame of an H3 video covers, cycling every five latent frames.
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)

#: How each key's picture is chosen from the batch.
PICKS = ("cycle", "frame at key", "random")

#: Frames per second of a MiniMax H3 clip.
CLIP_FPS = 24.0


@dataclass
class Placed:
    """What was placed.

    Attributes:
        frames: The clip frame of each guide.
        pictures: The picture of each guide, ``[1, height, width, 3]``.
        ordinals: Each guide's number among the conditioning's keyframes, from 1.
        labels: The key each guide came from.
        strengths: The strength of each guide's key, ``0`` to ``1``.
    """

    frames: list[int]
    pictures: list
    ordinals: list[int]
    labels: list[str]
    strengths: list[float]


def clip_shape(latent: dict) -> tuple[int, int, int]:
    """``(frames, width, height)`` of the clip a MiniMax H3 AV latent makes.

    Raises:
        ValueError: The latent is not a MiniMax H3 AV latent.
    """
    samples = latent.get("samples") if isinstance(latent, dict) else None
    tensors = getattr(samples, "tensors", None)
    if not getattr(samples, "is_nested", False) or not tensors or tensors[0].ndim != 5 or tensors[0].shape[1] != 24:
        raise ValueError(
            "MiniMax H3 Beat Guide Frames takes the MiniMax H3 AV latent the sampler will fill: wire the latent output "
            "of the node that made the clip's empty latent"
        )
    video = tensors[0]
    frames = sum(FRAME_PER_TOKEN[k % 5] for k in range(int(video.shape[2])))
    return frames, int(video.shape[4]) * 16, int(video.shape[3]) * 16


def place(positive, vae, latent: dict, images, keys, start_frame: int = 0, shift_frames: int = 0,
          pick: str = "cycle", seed: int = 0) -> tuple[list, Placed]:
    """Positive conditioning with one guide frame per beat key that falls inside the clip.

    Args:
        positive: The positive conditioning.
        vae: The H3 video VAE.
        latent: The clip's MiniMax H3 AV latent.
        images: Pictures to place, ``[B, H, W, C]``.
        keys: Beat keys.
        start_frame: Frame of the beat map the clip's first frame is, at the keys' frame rate.
        shift_frames: Clip frames every guide moves, negative for earlier.
        pick: An entry of :data:`PICKS`.
        seed: Seed of the ``random`` pick.

    Returns:
        ``(positive, placed)``.

    Raises:
        ValueError: No key falls inside the clip, or the latent is not an H3 AV latent.
    """
    import random

    import node_helpers

    from . import h3_conditioning, h3_keyframes

    frames, width, height = clip_shape(latent)
    existing = list(positive[0][1].get("minimax_keyframes", [])) if positive else []
    taken = {int(kf.get("resolved_frame_index", -1)) for kf in existing if isinstance(kf, dict)}
    first = sum(1 for kf in existing if isinstance(kf, dict) and kf.get("latent") is not None)
    order = random.Random(int(seed))
    placed = Placed([], [], [], [], [])
    scale = CLIP_FPS / max(float(keys.fps), 1e-6)
    strengths = list(keys.strengths) or [1.0] * len(keys.frames)
    keyframes = list(existing)
    count = int(images.shape[0])
    for key_frame, label, key_strength in zip(keys.frames, keys.labels, strengths):
        frame = int(round((int(key_frame) - int(start_frame)) * scale)) + int(shift_frames)
        if frame < 0 or frame >= frames or frame in taken:
            continue
        if pick == "frame at key":
            index = min(frame, count - 1)
        elif pick == "random":
            index = order.randrange(count)
        else:
            index = len(placed.frames) % count
        picture = h3_conditioning.covered(images[index:index + 1], width, height)
        block = {"resolved_frame_index": frame, "latent": vae.encode(picture)}
        # A guide on a canvas with an odd latent side is padded to the grid the video is packed on.
        fitted_blocks, _ = h3_keyframes.fit([block], height // 16, width // 16)
        keyframes.append(fitted_blocks[0])
        taken.add(frame)
        placed.frames.append(frame)
        placed.pictures.append(picture)
        placed.ordinals.append(first + len(placed.frames))
        placed.labels.append(label)
        placed.strengths.append(float(key_strength))
    if not placed.frames:
        span = f"{int(start_frame)} to {int(start_frame) + int(frames / scale) - 1}"
        raise ValueError(
            f"none of the {len(keys.frames)} beat keys falls inside this clip, which covers frames {span} of the beat "
            f"map. Set start_frame to where the clip starts in the song, or key a different stretch on Beat Keys"
        )
    positive = node_helpers.conditioning_set_values(positive, {"minimax_keyframes": keyframes})
    return positive, placed


def anchors(placed: Placed, frames: int, strength: float, late_strength: float, outside_strength: float,
            reach: int, feather: int, mask=None, hit_strengths=None) -> list[dict]:
    """One RAMP anchor per guide: its strength within ``reach`` frames of it, ``outside_strength`` beyond.

    Args:
        placed: From :func:`place`.
        frames: Frames in the clip.
        strength: Strength near the guide at the first step.
        late_strength: Strength near the guide at the last step.
        outside_strength: Strength beyond the reach and outside the mask.
        reach: Frames either side of the guide its strength applies over, ``0`` for the whole clip.
        feather: Frames the reach's edges ramp over.
        mask: ``[B, H, W]`` masks taken in turn, one per guide; a batch longer than the guides is read at each
            guide's clip frame, the last plane holding past its end. None for no mask.
        hit_strengths: Each guide's key strength, ``0`` to ``1``, scaling its strength, or None.

    Returns:
        Anchor dicts for H3 Apply RAMP.
    """
    out = []
    span = max(1, int(frames))
    per_frame = mask is not None and mask.dim() == 3 and int(mask.shape[0]) > len(placed.frames)
    for n, (frame, ordinal) in enumerate(zip(placed.frames, placed.ordinals)):
        scale = 1.0 if hit_strengths is None else float(hit_strengths[n])
        if reach > 0:
            start, end = max(0.0, (frame - reach) / span), min(1.0, (frame + reach + 1) / span)
        else:
            start, end = 0.0, 1.0
        guide_mask = None
        if per_frame:
            guide_mask = mask[max(0, min(int(mask.shape[0]) - 1, int(frame)))].detach().cpu()
        elif mask is not None:
            guide_mask = mask[n % mask.shape[0]] if mask.dim() == 3 else mask
            guide_mask = guide_mask.detach().cpu()
        out.append({
            "reference": "Guide",
            "index": int(ordinal),
            "guide_frame": int(frame),
            "strength": float(strength) * scale,
            "late_strength": float(late_strength) * scale,
            "binding": 1.0,
            "body": "latent",
            "clip_start": float(start),
            "clip_end": float(end),
            "outside_strength": float(outside_strength),
            "mask": guide_mask,
            "window_feather": float(feather) / span,
        })
    return out
