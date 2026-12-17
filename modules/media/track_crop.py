"""A fixed-size window that follows a masked subject through a clip, and the way back.

Frames are ``(frames, height, width, channels)`` in 0 to 1. A window is its centre and
height in frame pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

__all__ = [
    "Track",
    "face_points",
    "crop_frames",
    "crop_one",
    "detail",
    "native",
    "register",
    "scaled",
    "shifted",
    "paste_frames",
    "plan",
    "soft_alpha",
]

#: Smallest share of a frame a mask must cover to place the window on it.
MIN_COVER = 0.00002

#: Smallest window height, in frame pixels.
MIN_SIDE = 8.0

#: Largest window height, in frame sides; past the frame the edge pixels repeat.
MAX_FRAMES = 3.0

#: Side of the plane a mask is measured on.
MEASURE_SIDE = 512

#: Shrink factor past which a picture is first reduced by area before it is resampled.
REDUCE_FROM = 1.5

#: Blur used to register two crops, as a divisor of the crop's short side.
ALIGN_BLUR = 96.0

#: Least phase correlation peak that counts as a match.
ALIGN_PEAK = 0.02

#: Share of the subject's weight left outside its box on each side, so stray pixels do not stretch it.
EXTENT_TAIL = 0.02

#: Height, in pixels, of the crop consecutive frames are registered on to follow the subject.
FOLLOW_SIDE = 192

#: Largest move between two frames the registration reads, as a share of the window.
FOLLOW_REACH = 0.25

#: Blur of the subject's mask before it weights the registration, as a share of the crop's height.
FOLLOW_SOFTEN = 0.03

#: Height, in pixels, of the crop a face's landmarks are looked for in.
RIG_PROBE = 320

#: Size of the window landmarks are looked for in, against the subject's window.
RIG_PROBE_GROW = 1.6

#: Least confidence a face must reach to place the rig.
RIG_SCORE = 0.5

#: Least mask weight under a face's landmarks for it to belong to the subject.
RIG_MASK = 0.25

#: Frames the rig must be found on before it steers the window.
RIG_LEAST = 3


@dataclass
class Track:
    """Where the window sits on every frame of a clip.

    Attributes:
        frame: ``(height, width)`` of the clip.
        size: ``(height, width)`` of the crop.
        centres: ``(x, y)`` window centre per frame, in frame pixels.
        sides: Window height per frame, in frame pixels.
        found: Whether the mask held the subject on each frame.
        reference: Index of the frame where the subject is largest.
        angles: Window turn per frame in radians, clockwise on screen, or None for upright.
    """

    frame: tuple
    size: tuple
    centres: list
    sides: list
    found: list
    reference: int = 0
    angles: list | None = None

    @property
    def count(self) -> int:
        """Frames the track covers."""
        return len(self.sides)

    def scale(self, index: int) -> float:
        """Frame pixels per crop pixel on one frame."""
        return float(self.sides[index]) / float(self.size[0])

    def angle(self, index: int) -> float:
        """The window's turn on one frame, in radians."""
        return float(self.angles[index]) if self.angles else 0.0

    def box(self, index: int) -> tuple:
        """``(left, top, right, bottom)`` holding the window on one frame, in frame pixels."""
        x, y = self.centres[index]
        height = float(self.sides[index])
        width = height * self.size[1] / self.size[0]
        cos, sin = abs(math.cos(self.angle(index))), abs(math.sin(self.angle(index)))
        across, down = width * cos + height * sin, width * sin + height * cos
        return x - across / 2.0, y - down / 2.0, x + across / 2.0, y + down / 2.0


def _interpolated(values: list, known: list) -> list:
    """Values at unknown positions drawn linearly between known ones, ends held."""
    marks = [index for index, ok in enumerate(known) if ok]
    out = list(values)
    for index in range(len(values)):
        if known[index]:
            continue
        before = [mark for mark in marks if mark < index]
        after = [mark for mark in marks if mark > index]
        if before and after:
            a, b = before[-1], after[0]
            share = (index - a) / (b - a)
            out[index] = values[a] * (1.0 - share) + values[b] * share
        else:
            out[index] = values[before[-1] if before else after[0]]
    return out


def _quantile(profile: torch.Tensor, share: float, cell: float) -> float:
    """Where a share of a 1-D weight profile has been passed, in pixels, linearly interpolated."""
    total = float(profile.sum())
    running = torch.cumsum(profile, 0) / max(total, 1e-12)
    above = int(torch.searchsorted(running, torch.tensor(share, dtype=running.dtype)))
    above = min(max(above, 0), int(profile.shape[0]) - 1)
    before = float(running[above - 1]) if above > 0 else 0.0
    step = float(running[above]) - before
    part = 0.0 if step <= 1e-12 else (share - before) / step
    return (above + min(max(part, 0.0), 1.0)) * cell


def _weighted_smooth(values: list, weights: list, sigma: float) -> list:
    """A Gaussian-smoothed copy of ``values`` in which each value counts by its weight."""
    from ..image import camera_motion

    if sigma <= 0:
        return list(values)
    top = camera_motion.smooth([v * w for v, w in zip(values, weights)], sigma)
    bottom = camera_motion.smooth([float(w) for w in weights], sigma)
    return [t / b if b > 1e-6 else v for t, b, v in zip(top, bottom, values)]


def _measure(masks: torch.Tensor, count: int, frame: tuple, aspect: float, margin: float) -> tuple:
    """Per frame, the subject's box centre and the window height holding it, from its mask."""
    height, width = frame
    factor = min(1.0, MEASURE_SIDE / max(height, width))
    small = (max(8, round(height * factor)), max(8, round(width * factor)))
    cell_y, cell_x = height / small[0], width / small[1]
    centres_x, centres_y, sides, found = [], [], [], []
    for index in range(count):
        plane = masks[min(index, int(masks.shape[0]) - 1)].float().cpu()
        if tuple(plane.shape[-2:]) != (height, width):
            plane = F.interpolate(plane.view(1, 1, *plane.shape[-2:]), size=(height, width), mode="bilinear", align_corners=False)[0, 0]
        plane = F.interpolate(plane.view(1, 1, height, width), size=small, mode="area")[0, 0].clamp(0.0, 1.0)
        if float(plane.sum()) < MIN_COVER * small[0] * small[1]:
            centres_x.append(0.0)
            centres_y.append(0.0)
            sides.append(0.0)
            found.append(False)
            continue
        across, down = plane.sum(0), plane.sum(1)
        left, right = _quantile(across, EXTENT_TAIL, cell_x), _quantile(across, 1.0 - EXTENT_TAIL, cell_x)
        top, bottom = _quantile(down, EXTENT_TAIL, cell_y), _quantile(down, 1.0 - EXTENT_TAIL, cell_y)
        centres_x.append(0.5 * (left + right))
        centres_y.append(0.5 * (top + bottom))
        tall = max(bottom - top, (right - left) / aspect, cell_y)
        sides.append(math.log(max(MIN_SIDE, margin * tall)))
        found.append(True)
    return centres_x, centres_y, sides, found


def _motion(frames, masks, track: Track, device) -> list:
    """Per pair of frames, how far the subject's pixels moved, in frame pixels, or None where unclear."""
    rows = FOLLOW_SIDE
    cols = max(16, int(round(rows * track.size[1] / track.size[0])))
    probe = Track(frame=track.frame, size=(rows, cols), centres=track.centres, sides=track.sides,
                  found=track.found, reference=0)
    from ..image import develop

    soften = max(1.0, FOLLOW_SOFTEN * rows)

    def weight_on(frame_index, window_index):
        plane = masks[min(frame_index, int(masks.shape[0]) - 1)].float().unsqueeze(-1)
        cut = crop_one(plane, probe, window_index, device)[0][..., 0]
        return develop.soft_blur(cut.view(1, 1, rows, cols), soften)[0, 0]

    moves = []
    for index in range(track.count - 1):
        if not (track.found[index] and track.found[index + 1]):
            moves.append(None)
            continue
        previous = crop_one(frames[index][..., :3], probe, index, device)[0]
        following = crop_one(frames[index + 1][..., :3], probe, index, device)[0]
        dy, dx, clear = register(following, previous, weight_on(index, index), FOLLOW_REACH * min(rows, cols),
                                 report=True, floor=0.0, moving_weight=weight_on(index + 1, index))
        scale = probe.scale(index)
        moves.append((-dx * scale, -dy * scale) if clear else None)
    return moves


def face_points(frames, masks, track: Track, detector, device) -> list:
    """Per frame, the five landmarks of the face lying inside the subject, in frame pixels.

    Args:
        frames: ``(frames, height, width, channels)`` of the clip.
        masks: ``(frames, height, width)`` subject mask, or one frame for all.
        track: A window that holds the subject on every frame.
        detector: A loaded YuNet detector.
        device: Where to cut the probe windows.

    Returns:
        One ``(5, 2)`` array per frame, right eye, left eye, nose tip, right and left mouth
        corners, or None where no face of the subject was found.
    """
    import numpy as np

    from ..model import yunet

    rows = RIG_PROBE
    cols = max(32, int(round(rows * track.size[1] / track.size[0])))
    probe = Track(frame=track.frame, size=(rows, cols), centres=track.centres,
                  sides=[side * RIG_PROBE_GROW for side in track.sides], found=track.found)
    points = []
    for index in range(track.count):
        if not track.found[index]:
            points.append(None)
            continue
        picture = crop_one(frames[index][..., :3], probe, index, device)[0]
        pixels = (picture * 255.0).round().to(torch.uint8).cpu().numpy()
        plane = masks[min(index, int(masks.shape[0]) - 1)].float().unsqueeze(-1)
        weight = crop_one(plane, probe, index, device)[0][..., 0].cpu().numpy()
        best, best_score = None, 0.0
        for row in yunet.detect(detector, pixels, score_threshold=RIG_SCORE, landmarks=True):
            marks = row[5:15].reshape(5, 2)
            middle_x, middle_y = marks.mean(axis=0)
            cover = float(weight[int(min(max(middle_y, 0), rows - 1)), int(min(max(middle_x, 0), cols - 1))])
            if cover >= RIG_MASK and float(row[4]) * cover > best_score:
                best, best_score = marks, float(row[4]) * cover
        if best is None:
            points.append(None)
            continue
        scale = probe.scale(index)
        x, y = probe.centres[index]
        points.append(np.stack([x + (best[:, 0] - cols / 2.0) * scale, y + (best[:, 1] - rows / 2.0) * scale], 1))
    return points


def _rig(points) -> tuple:
    """``(x, y, side, angle)`` of a face from its five landmarks, as face crops are aligned."""
    eyes = (points[0] + points[1]) / 2.0
    mouth = (points[3] + points[4]) / 2.0
    across = points[1] - points[0]
    down = mouth - eyes
    axis_x, axis_y = across[0] + down[1], across[1] - down[0]
    side = 2.0 * max(math.hypot(*across) * 2.0, math.hypot(*down) * 1.8)
    return float(eyes[0] + 0.1 * down[0]), float(eyes[1] + 0.1 * down[1]), side, math.atan2(axis_y, axis_x)


def _median(values: list) -> float:
    """The middle of a list of floats."""
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else 0.5 * (ordered[middle - 1] + ordered[middle])


def plan(masks: torch.Tensor, count: int, frame: tuple, size: tuple, margin: float, smoothing: float,
         frames=None, device=None, detector=None) -> Track:
    """Place the window on every frame from the subject's mask, locked to its pixels when frames are given.

    Args:
        masks: ``(frames, height, width)`` subject mask, or one frame for all.
        count: Frames in the clip.
        frame: ``(height, width)`` of the clip.
        size: ``(height, width)`` of the crop.
        margin: Window height against the height of the subject's box, fitted to the crop's shape.
        smoothing: Gaussian sigma, in frames, over which the path is held to the mask and the size is smoothed.
        frames: ``(frames, height, width, channels)`` of the clip, to follow the subject's pixels, or None.
        device: Where to register frames.
        detector: A loaded YuNet detector, to hold the window on the subject's face rig and turn it with
            the head; needs ``frames``. None = the mask alone.

    Returns:
        The :class:`Track`.

    Raises:
        ValueError: No frame's mask holds the subject.
    """
    from ..image import camera_motion

    height, width = frame
    aspect = size[1] / size[0]
    centres_x, centres_y, sides, found = _measure(masks, count, frame, aspect, margin)
    if not any(found):
        raise ValueError("no frame's mask holds the subject")
    raw_x, raw_y = _interpolated(centres_x, found), _interpolated(centres_y, found)
    logs = camera_motion.smooth(_interpolated(sides, found), smoothing)
    tallest = MAX_FRAMES * max(float(height), float(width) / aspect)
    heights = [min(tallest, max(MIN_SIDE, math.exp(value))) for value in logs]
    weights = [1.0 if ok else 0.0 for ok in found]
    path_x = _weighted_smooth(raw_x, weights, smoothing)
    path_y = _weighted_smooth(raw_y, weights, smoothing)
    angles = None
    if detector is not None and frames is not None:
        rough = Track(frame=(int(height), int(width)), size=(int(size[0]), int(size[1])),
                      centres=list(zip(path_x, path_y)), sides=heights, found=found)
        rigs = [None if marks is None else _rig(marks)
                for marks in face_points(frames, masks, rough, detector, device or torch.device("cpu"))]
        both = [index for index in range(count) if rigs[index] is not None and found[index]]
        if len(both) >= RIG_LEAST:
            ratio = _median([math.exp(sides[index]) / rigs[index][2] for index in both])
            shift_x = _median([(raw_x[index] - rigs[index][0]) / rigs[index][2] for index in both])
            shift_y = _median([(raw_y[index] - rigs[index][1]) / rigs[index][2] for index in both])
            known = [rig is not None or ok for rig, ok in zip(rigs, found)]
            sides = [math.log(max(MIN_SIDE, ratio * rig[2])) if rig is not None else value
                     for rig, value in zip(rigs, sides)]
            for index, rig in enumerate(rigs):
                if rig is not None:
                    centres_x[index], centres_y[index] = rig[0], rig[1]
                elif found[index]:
                    face = math.exp(sides[index]) / ratio
                    centres_x[index] -= shift_x * face
                    centres_y[index] -= shift_y * face
            raw_x, raw_y = _interpolated(centres_x, known), _interpolated(centres_y, known)
            turns = [rig[3] if rig is not None else 0.0 for rig in rigs]
            angles = camera_motion.smooth(_interpolated(turns, [rig is not None for rig in rigs]), smoothing)
            logs = camera_motion.smooth(_interpolated(sides, known), smoothing)
            heights = [min(tallest, max(MIN_SIDE, math.exp(value))) for value in logs]
            weights = [1.0 if rig is not None else (0.25 if ok else 0.0) for rig, ok in zip(rigs, found)]
            path_x = _weighted_smooth(raw_x, weights, smoothing)
            path_y = _weighted_smooth(raw_y, weights, smoothing)
            found = known
    if frames is not None and count > 1:
        rough = Track(frame=(int(height), int(width)), size=(int(size[0]), int(size[1])),
                      centres=list(zip(path_x, path_y)), sides=heights, found=found)
        moves = _motion(frames, masks, rough, device if device is not None else torch.device("cpu"))
        follow_x, follow_y = [raw_x[0]], [raw_y[0]]
        for index, move in enumerate(moves):
            if move is None:
                move = (path_x[index + 1] - path_x[index], path_y[index + 1] - path_y[index])
            follow_x.append(follow_x[-1] + move[0])
            follow_y.append(follow_y[-1] + move[1])
        pull_x = _weighted_smooth([r - f for r, f in zip(raw_x, follow_x)], weights, smoothing)
        pull_y = _weighted_smooth([r - f for r, f in zip(raw_y, follow_y)], weights, smoothing)
        path_x = [f + p for f, p in zip(follow_x, pull_x)]
        path_y = [f + p for f, p in zip(follow_y, pull_y)]
    measured = [math.exp(value) if ok else 0.0 for value, ok in zip(sides, found)]
    reference = max(range(count), key=lambda index: measured[index])
    return Track(
        frame=(int(height), int(width)),
        size=(int(size[0]), int(size[1])),
        centres=list(zip(path_x, path_y)),
        sides=heights,
        found=found,
        reference=reference,
        angles=angles,
    )


def _reduced(picture: torch.Tensor, factor: float) -> torch.Tensor:
    """A ``(1, channels, height, width)`` picture reduced by area when ``factor`` is large."""
    if factor < REDUCE_FROM:
        return picture
    step = int(factor)
    height, width = int(picture.shape[-2]), int(picture.shape[-1])
    return F.interpolate(picture, size=(max(1, height // step), max(1, width // step)), mode="area")


def _grid(xs: torch.Tensor, ys: torch.Tensor, width: float, height: float) -> torch.Tensor:
    """A ``grid_sample`` grid from pixel-centre coordinates in a picture of the given size."""
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([2.0 * xx / width - 1.0, 2.0 * yy / height - 1.0], -1).unsqueeze(0)


def crop_one(picture: torch.Tensor, track: Track, index: int, device) -> tuple:
    """Cut the window of one frame out of a picture, resampled to the crop size.

    Args:
        picture: ``(height, width, channels)``, the frame or a plane laid over it.
        track: The window's track.
        index: The frame the window is taken from.
        device: Where to work.

    Returns:
        ``(crop, inside)``: ``(crop height, crop width, channels)`` and
        ``(crop height, crop width)``, 1 where the window lies inside the frame.
    """
    crop_h, crop_w = track.size
    height, width = track.frame
    planes = picture.to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
    if tuple(planes.shape[-2:]) != (height, width):
        planes = F.interpolate(planes, size=(height, width), mode="bilinear", align_corners=False)
    scale = track.scale(index)
    x, y = track.centres[index]
    us = (torch.arange(crop_w, device=device, dtype=torch.float32) + 0.5 - crop_w / 2.0) * scale
    vs = (torch.arange(crop_h, device=device, dtype=torch.float32) + 0.5 - crop_h / 2.0) * scale
    vv, uu = torch.meshgrid(vs, us, indexing="ij")
    cos, sin = math.cos(track.angle(index)), math.sin(track.angle(index))
    xx, yy = x + uu * cos - vv * sin, y + uu * sin + vv * cos
    grid = torch.stack([2.0 * xx / width - 1.0, 2.0 * yy / height - 1.0], -1).unsqueeze(0)
    mode = "bicubic" if scale < REDUCE_FROM else "bilinear"
    cut = F.grid_sample(_reduced(planes, scale), grid, mode=mode, padding_mode="border", align_corners=False)
    inside = (xx >= 0) & (xx <= width) & (yy >= 0) & (yy <= height)
    return cut[0].permute(1, 2, 0).clamp(0.0, 1.0), inside.float()


def crop_frames(frames: torch.Tensor, track: Track, indices, device) -> tuple:
    """Cut the window out of some frames of a clip.

    Args:
        frames: ``(frames, height, width, channels)`` of the whole clip.
        track: The window's track.
        indices: Frame indices to cut.
        device: Where to work.

    Returns:
        ``(crops, inside)``: ``(n, crop height, crop width, channels)`` and
        ``(n, crop height, crop width)``, 1 where the window lies inside the frame.
    """
    cuts = [crop_one(frames[index], track, index, device) for index in indices]
    return torch.stack([cut for cut, _ in cuts]), torch.stack([inside for _, inside in cuts])


def detail(crop: torch.Tensor, mask: torch.Tensor) -> float:
    """Fine detail of the subject in one crop: Laplacian energy of its luma inside the mask.

    Args:
        crop: ``(height, width, channels)`` in 0 to 1.
        mask: ``(height, width)`` subject mask in crop space.

    Returns:
        Mean squared Laplacian over the subject, 0 where the mask is empty.
    """
    weight = mask.to(crop.device, torch.float32).clamp(0.0, 1.0)
    covered = float(weight.sum())
    if covered < 16.0:
        return 0.0
    luma = (crop[..., :3].float() * torch.tensor([0.2126, 0.7152, 0.0722], device=crop.device)).sum(-1)
    kernel = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=crop.device).view(1, 1, 3, 3)
    edges = F.conv2d(luma.view(1, 1, *luma.shape), kernel, padding=1)[0, 0]
    inner = -F.max_pool2d(-weight.view(1, 1, *weight.shape), 5, stride=1, padding=2)[0, 0]
    return float((edges.pow(2) * inner).sum()) / max(1.0, float(inner.sum()))


def scaled(track: Track, frame: tuple) -> Track:
    """The same track on a clip enlarged or reduced uniformly to ``frame``.

    Args:
        track: The window's track.
        frame: ``(height, width)`` of the other clip.

    Returns:
        A :class:`Track` on ``frame``, its crop size unchanged.
    """
    ratio = frame[1] / track.frame[1]
    return Track(
        frame=(int(frame[0]), int(frame[1])), size=track.size,
        centres=[(x * ratio, y * ratio) for x, y in track.centres],
        sides=[side * ratio for side in track.sides], found=list(track.found), reference=track.reference,
        angles=list(track.angles) if track.angles else None,
    )


def register(moving: torch.Tensor, fixed: torch.Tensor, weight: torch.Tensor, limit: float, report: bool = False,
             floor: float = 0.25, moving_weight=None) -> tuple:
    """The shift that lays ``moving`` over ``fixed``, by phase correlation of their blurred luma.

    Args:
        moving: ``(height, width, channels)`` picture to shift.
        fixed: ``(height, width, channels)`` picture it should land on.
        weight: ``(height, width)`` where to compare, 0 to 1.
        limit: Largest shift allowed on either axis, in pixels.
        report: Whether to also answer if a clear peak was found.
        floor: Weight everything outside ``weight`` still carries, 0 to 1.
        moving_weight: ``(height, width)`` where to compare on ``moving``, or None for ``weight``.

    Returns:
        ``(dy, dx)`` in pixels, subpixel; ``(0, 0)`` when no clear peak lies within ``limit``.
        With ``report``, ``(dy, dx, clear)``.
    """
    from ..image import develop

    height, width = int(moving.shape[0]), int(moving.shape[1])
    coefficients = torch.tensor([0.2126, 0.7152, 0.0722], device=moving.device)
    sigma = max(1.0, min(height, width) / ALIGN_BLUR)
    planes = []
    for picture in (fixed, moving):
        luma = (picture[..., :3].float() * coefficients).sum(-1)
        planes.append(develop.soft_blur(luma.view(1, 1, height, width), sigma)[0, 0])
    hann = torch.hann_window(height, device=moving.device).view(-1, 1) * torch.hann_window(width, device=moving.device).view(1, -1)
    windows = [
        hann * (floor + (1.0 - floor) * plane_weight.to(moving.device, torch.float32))
        for plane_weight in (weight, weight if moving_weight is None else moving_weight)
    ]
    spectra = [
        torch.fft.rfft2((plane - (plane * window).sum() / window.sum().clamp(min=1e-6)) * window)
        for plane, window in zip(planes, windows)
    ]
    cross = spectra[0] * spectra[1].conj()
    surface = torch.fft.irfft2(cross / (cross.abs() + 1e-9), s=(height, width))
    surface = torch.fft.fftshift(surface)
    centre_y, centre_x = height // 2, width // 2
    reach = int(min(limit, centre_y - 1, centre_x - 1))
    local = surface[centre_y - reach:centre_y + reach + 1, centre_x - reach:centre_x + reach + 1]
    peak = int(torch.argmax(local))
    row, col = divmod(peak, int(local.shape[1]))
    if float(local[row, col]) < ALIGN_PEAK:
        return (0.0, 0.0, False) if report else (0.0, 0.0)

    def offset(values, at):
        if at <= 0 or at >= len(values) - 1:
            return 0.0
        left, middle, right = (float(values[at + step]) for step in (-1, 0, 1))
        bend = left - 2.0 * middle + right
        return 0.0 if abs(bend) < 1e-9 else 0.5 * (left - right) / bend

    dy = row - reach + offset(local[:, col], row)
    dx = col - reach + offset(local[row, :], col)
    return (float(dy), float(dx), True) if report else (float(dy), float(dx))


def shifted(picture: torch.Tensor, dy: float, dx: float) -> torch.Tensor:
    """A ``(height, width, channels)`` picture moved by ``(dy, dx)`` pixels, edges repeated."""
    height, width = int(picture.shape[0]), int(picture.shape[1])
    xs = torch.arange(width, device=picture.device, dtype=torch.float32) + 0.5 - dx
    ys = torch.arange(height, device=picture.device, dtype=torch.float32) + 0.5 - dy
    planes = picture.float().permute(2, 0, 1).unsqueeze(0)
    moved = F.grid_sample(planes, _grid(xs, ys, width, height), mode="bicubic", padding_mode="border", align_corners=False)
    return moved[0].permute(1, 2, 0).clamp(0.0, 1.0)


def native(track: Track, index: int, limit: int) -> Track:
    """A one-frame track whose crop is the window at the frame's own pixel size, up to ``limit``.

    Args:
        track: The window's track.
        index: The frame.
        limit: Longest side of the crop.

    Returns:
        A :class:`Track` holding only ``index``, its crop at least the track's size.
    """
    crop_h, crop_w = track.size
    grow = max(1.0, min(track.scale(index), limit / max(crop_h, crop_w)))
    size = (max(crop_h, int(round(crop_h * grow / 8)) * 8), max(crop_w, int(round(crop_w * grow / 8)) * 8))
    return Track(
        frame=track.frame, size=size, centres=[track.centres[index]], sides=[track.sides[index]],
        found=[track.found[index]], reference=0, angles=[track.angle(index)],
    )


def soft_alpha(masks, count: int, size: tuple, grow: float, feather: float, device) -> torch.Tensor:
    """How much of each crop is laid back, in crop pixels: grown, feathered, faded at the edge.

    Args:
        masks: ``(frames, h, w)`` subject mask in crop space, one for all, or ``None`` for an
            ellipse filling the crop.
        count: Frames.
        size: ``(height, width)`` of the crop.
        grow: Pixels the mask is grown by before feathering; negative shrinks it.
        feather: Gaussian sigma of the edge, in crop pixels.
        device: Where to work.

    Returns:
        ``(frames, height, width)`` in 0 to 1.
    """
    from ..image import develop

    crop_h, crop_w = size
    if masks is None:
        ys = (torch.arange(crop_h, device=device, dtype=torch.float32) + 0.5) / crop_h * 2.0 - 1.0
        xs = (torch.arange(crop_w, device=device, dtype=torch.float32) + 0.5) / crop_w * 2.0 - 1.0
        plane = ((ys.view(-1, 1) ** 2 + xs.view(1, -1) ** 2) <= 0.8 ** 2).float()
        planes = plane.expand(count, crop_h, crop_w).clone()
    else:
        planes = masks.to(device=device, dtype=torch.float32)
        if tuple(planes.shape[-2:]) != (crop_h, crop_w):
            planes = F.interpolate(planes.unsqueeze(1), size=(crop_h, crop_w), mode="bilinear", align_corners=False)[:, 0]
        if int(planes.shape[0]) < count:
            planes = torch.cat([planes, planes[-1:].expand(count - int(planes.shape[0]), crop_h, crop_w)])
        planes = planes[:count]
    reach = int(round(abs(grow)))
    if reach:
        pool = 2 * reach + 1
        if grow > 0:
            planes = F.max_pool2d(planes.unsqueeze(1), pool, stride=1, padding=reach)[:, 0]
        else:
            planes = -F.max_pool2d(-planes.unsqueeze(1), pool, stride=1, padding=reach)[:, 0]
    if feather > 0:
        planes = develop.soft_blur(planes.unsqueeze(1), float(feather))[:, 0]
    edge = max(1.0, 2.0 * float(feather))
    ys = torch.arange(crop_h, device=device, dtype=torch.float32) + 0.5
    xs = torch.arange(crop_w, device=device, dtype=torch.float32) + 0.5
    fade_y = torch.minimum(ys, crop_h - ys).clamp(max=edge) / edge
    fade_x = torch.minimum(xs, crop_w - xs).clamp(max=edge) / edge
    return (planes.clamp(0.0, 1.0) * fade_y.view(-1, 1) * fade_x.view(1, -1)).clamp(0.0, 1.0)


def paste_frames(frames: torch.Tensor, crops: torch.Tensor, alpha: torch.Tensor, track: Track, indices, device) -> None:
    """Lay crops back onto their frames in place, through their alpha.

    Args:
        frames: ``(frames, height, width, channels)``, written in place.
        crops: ``(n, crop height, crop width, channels)`` for ``indices``.
        alpha: ``(n, crop height, crop width)`` in 0 to 1.
        track: The window's track.
        indices: Frame indices the crops belong to.
        device: Where to work.
    """
    crop_h, crop_w = track.size
    height, width = track.frame
    channels = int(frames.shape[-1])
    for slot, index in enumerate(indices):
        weight = alpha[slot]
        if float(weight.max()) <= 0.0:
            continue
        left, top, right, bottom = track.box(index)
        x0, y0 = max(0, int(math.floor(left)) - 1), max(0, int(math.floor(top)) - 1)
        x1, y1 = min(width, int(math.ceil(right)) + 1), min(height, int(math.ceil(bottom)) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        scale = track.scale(index)
        x, y = track.centres[index]
        dxs = torch.arange(x0, x1, device=device, dtype=torch.float32) + 0.5 - x
        dys = torch.arange(y0, y1, device=device, dtype=torch.float32) + 0.5 - y
        dy, dx = torch.meshgrid(dys, dxs, indexing="ij")
        cos, sin = math.cos(track.angle(index)), math.sin(track.angle(index))
        us = (dx * cos + dy * sin) / scale + crop_w / 2.0
        vs = (-dx * sin + dy * cos) / scale + crop_h / 2.0
        grid = torch.stack([2.0 * us / crop_w - 1.0, 2.0 * vs / crop_h - 1.0], -1).unsqueeze(0)
        picture = crops[slot].to(device=device, dtype=torch.float32)[..., :channels].permute(2, 0, 1).unsqueeze(0)
        cover = weight.to(device=device, dtype=torch.float32).view(1, 1, crop_h, crop_w)
        shrink = 1.0 / scale
        laid = F.grid_sample(_reduced(picture, shrink), grid, mode="bicubic" if shrink < REDUCE_FROM else "bilinear",
                             padding_mode="border", align_corners=False)[0].permute(1, 2, 0).clamp(0.0, 1.0)
        amount = F.grid_sample(_reduced(cover, shrink), grid, mode="bilinear", padding_mode="zeros",
                               align_corners=False)[0, 0].clamp(0.0, 1.0).unsqueeze(-1)
        region = frames[index, y0:y1, x0:x1]
        mixed = region.to(device=device, dtype=torch.float32) * (1.0 - amount) + laid * amount
        region.copy_(mixed.to(region.device, region.dtype))
