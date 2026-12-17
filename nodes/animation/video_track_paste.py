"""Lay crops cut by Video Track Crop back into the clip they came from."""

from __future__ import annotations

import math

from comfy_api.latest import io

from ...modules import log
from ...modules.compat.types import MOTION_MODEL, VIDEO_TRACK, YUNET_MODEL

logger = log.get_logger("nodes.video_track_paste")

NODE_NAME = "Video Track Paste"

#: What both sides of the comparison on the node are written under in the temp folder.
PREFIX = "was.track_paste"

#: Magnification, as a multiple of keep_original, at which a frame takes the crop in full.
FULL_AT = 1.5

#: Blur the colour match reads light and colour through, as a share of the crop's short side.
LIGHT_SCALE = 0.125

#: Largest shift the alignment makes, as a share of the crop's short side.
ALIGN_REACH = 0.1

#: Gaussian sigma, in frames, the alignment shifts are smoothed over.
ALIGN_SMOOTHING = 1.0

#: Gaussian sigma, in frames, the face alignment is smoothed over.
FACE_SMOOTHING = 2.0

#: Least confidence a face must reach to align by its landmarks.
FACE_SCORE = 0.5

#: Scale change a face alignment may make; one outside it is a wrong match and is not used.
FACE_SCALE_RANGE = (0.8, 1.25)

#: Long side, in pixels, the flow that bends a crop onto the original is measured at.
BEND_SIDE = 384

#: Longest bend, as a share of the crop's short side.
BEND_REACH = 0.08

#: Blur of the bend, as a share of the crop's short side, so it moves shapes and not texture.
BEND_SOFTEN = 0.02

#: Gaussian sigma, in frames, the bends are smoothed over, and how far either side they are read.
BEND_SMOOTHING = 1.0
BEND_RADIUS = 3


class VideoTrackPaste(io.ComfyNode):
    """Lay restored crops back over the subject they were cut from, frame by frame."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASVideoTrackPaste",
            display_name=NODE_NAME,
            search_aliases=[
                "WASVideoTrackPaste", NODE_NAME,
                "face paste video",
                "uncrop",
                "face restore",
                "composite crop",
            ],
            category="WAS Suite/Animation",
            is_output_node=True,
            is_input_list=True,
            description=(
                "Lay crops cut by Video Track Crop back into the clip they came from, such as restored "
                "faces, each through its soft mask at the size and place it was cut. Every subject of a "
                "list lands in the one clip. Frames where the original was already as sharp keep their own."
            ),
            inputs=[
                io.Video.Input(
                    "video",
                    tooltip="The clip the crops were cut from, or an upscaled copy of it, such as 2x, where the crops land with more pixels.",
                ),
                io.Image.Input(
                    "crops",
                    tooltip=(
                        "The crops to lay back, one per frame from the first, at any size of the same shape: the "
                        "restored or edited crops. A list of them, one per subject, lands in order, the last on top."
                    ),
                ),
                VIDEO_TRACK.Input("track", tooltip="Video Track Crop's track, or a list of them in the same order as the crops."),
                io.Mask.Input(
                    "masks",
                    optional=True,
                    tooltip="What of each crop is laid back: Video Track Crop's masks. Empty = an ellipse filling the crop.",
                ),
                io.Float.Input(
                    "grow",
                    default=12.0,
                    min=-128.0,
                    max=128.0,
                    step=1.0,
                    tooltip="Pixels of the crop the mask is grown by before its edge is softened: 12 = past the hairline; 0 = as cut; -8 = inside it.",
                ),
                io.Float.Input(
                    "feather",
                    default=12.0,
                    min=0.0,
                    max=128.0,
                    step=0.5,
                    tooltip="Softness of the edge in pixels of the crop: 12 = a soft join; 0 = hard.",
                ),
                io.Boolean.Input(
                    "color_match",
                    default=True,
                    tooltip="`true` = each crop takes the original's colour and light, blurred over an eighth of the crop, and keeps all its own features; `false` = laid back as it is.",
                ),
                io.Boolean.Input(
                    "align",
                    default=True,
                    tooltip=(
                        "`true` = each crop is shifted onto the original crop before it is laid back, "
                        "so a restored face that drifted lands on the face; `false` = laid back where it is."
                    ),
                ),
                io.Float.Input(
                    "keep_original",
                    default=1.0,
                    min=0.0,
                    max=8.0,
                    step=0.05,
                    tooltip=(
                        "Magnification at or below which a frame keeps its own subject, fading to the "
                        "crop in full by 1.5 times it: 1 = wherever the frame held as many pixels as "
                        "the crop; 0 = every frame takes the crop."
                    ),
                ),
                YUNET_MODEL.Input(
                    "face_model",
                    optional=True,
                    tooltip=(
                        "YuNet Track Model Loader, for faces: with `align`, each restored face is moved, sized and "
                        "turned so its eyes, nose and mouth land on the original's. Empty = shifted only."
                    ),
                ),
                MOTION_MODEL.Input(
                    "motion_model",
                    optional=True,
                    tooltip=(
                        "Video Motion Model Loader's SEA-RAFT: with `align`, each crop is bent onto the "
                        "original's shapes, so a jaw, a hand or a sleeve drawn a little off lands on it "
                        "instead of doubling. Empty = moved as a whole."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(display_name="images", tooltip="The clip's frames with the crops laid back."),
                io.Video.Output(display_name="video", tooltip="The same as a clip, with the source's frame rate and sound."),
            ],
        )

    @classmethod
    def execute(cls, video, crops, track, masks=None, grow=(12.0,), feather=(12.0,), color_match=(True,),
                align=(True,), keep_original=(1.0,), face_model=None, motion_model=None) -> io.NodeOutput:
        """Lay every subject's crops back and write both sides for the comparison on the node.

        Raises:
            ValueError: A track was made from a clip of another shape or length, more crops arrive
                than a track has frames, or the crops and tracks do not pair up.
            MemoryError: Neither free memory nor a scratch drive can hold the result.
        """
        import comfy.model_management

        from ...modules.image import scratch
        from ...modules.media import clip as clips

        if not video or not crops or not track:
            raise ValueError(f"{NODE_NAME} needs a clip, crops and a track.")
        if len(crops) != len(track):
            raise ValueError(
                f"{NODE_NAME} received {len(crops)} set(s) of crops and {len(track)} track(s). Wire the crops "
                f"made from each track, one set per subject, in the same order."
            )
        source = clips.open_clip(video[0], NODE_NAME)
        frames = source.frames
        count = int(frames.shape[0])
        device = comfy.model_management.get_torch_device()
        advice = "A shorter clip also fits it."
        out = scratch.allocate(tuple(frames[..., :3].shape), frames.dtype, NODE_NAME, advice)
        out.copy_(frames[..., :3])
        laid_total = kept_total = 0
        for subject in range(len(crops)):
            settings = {
                "grow": float(_at(grow, subject)),
                "feather": float(_at(feather, subject)),
                "color_match": bool(_at(color_match, subject)),
                "align": bool(_at(align, subject)),
                "keep_original": float(_at(keep_original, subject)),
            }
            subject_masks = _at(masks, subject) if masks else None
            detector = _at(face_model, subject) if face_model else None
            network = _at(motion_model, subject) if motion_model else None
            laid, kept = _lay(out, frames, crops[subject], track[subject], subject_masks, settings, device, detector,
                              network)
            laid_total += laid
            kept_total += kept
        logger.info(
            "track paste: %d subject(s), %d crop(s) laid back, %d kept their own", len(crops), laid_total - kept_total,
            kept_total,
        )
        answer = clips.rebuild(source, out)
        return io.NodeOutput(
            out, answer, ui=clips.compare(clips.rebuild(source, frames[..., :3], audio=None), answer, PREFIX)
        )


def _at(values, index):
    """The value of a list input for one subject, the last one standing in for any past its end."""
    if not isinstance(values, (list, tuple)):
        return values
    return values[min(index, len(values) - 1)]


def _lay(out, frames, crops, track, masks, settings, device, detector=None, network=None) -> tuple:
    """Lay one subject's crops onto ``out`` in place; answers ``(crops laid, frames that kept their own)``."""
    import torch

    from ...modules.image.develop import smoothstep, soft_blur
    from ...modules.media import track_crop

    count, frame_h, frame_w = (int(v) for v in frames.shape[:3])
    aspect = track.frame[1] / track.frame[0]
    same_shape = abs(frame_w / frame_h - aspect) <= 0.01 * aspect
    if not same_shape or track.count != count:
        raise ValueError(
            f"The track was made from a {track.frame[1]}x{track.frame[0]} clip of {track.count} "
            f"frame(s), and this clip is {frame_w}x{frame_h} with {count}. Wire the same clip, "
            f"or an enlarged copy of it, into Video Track Crop and Video Track Paste."
        )
    if tuple(track.frame) != (frame_h, frame_w):
        track = track_crop.scaled(track, (frame_h, frame_w))
    laid = int(crops.shape[0])
    if laid > count:
        raise ValueError(f"{laid} crops arrived for a clip of {count} frame(s). Pass one crop per frame.")
    crop_h, crop_w = track.size
    alpha = track_crop.soft_alpha(masks, laid, track.size, settings["grow"], settings["feather"], device)
    floor = settings["keep_original"]
    align = settings["align"]
    shares, moves = [], []
    for index in range(laid):
        magnify = 1.0 / track.scale(index)
        share = 1.0 if floor <= 0.0 else float(smoothstep(floor, floor * FULL_AT, torch.tensor(magnify)))
        shares.append(share)
        move = (0.0, 0.0, 0.0, 0.0)
        if align and share > 0.0:
            crop = _fitted(crops[index, ..., :3], track.size, device)
            original, _inside = track_crop.crop_one(frames[index, ..., :3], track, index, device)
            fitted = _face_fit(crop, original, detector) if detector is not None else None
            if fitted is None:
                dy, dx = track_crop.register(crop, original, alpha[index], ALIGN_REACH * min(crop_h, crop_w))
                fitted = (0.0, 0.0, dx, dy)
            move = fitted
        moves.append(move)
    if align:
        from ...modules.image import camera_motion

        sigma = FACE_SMOOTHING if detector is not None else ALIGN_SMOOTHING
        moves = list(zip(*(camera_motion.smooth([move[part] for move in moves], sigma) for part in range(4))))
    bends = None
    if align and network is not None:
        bends = _bends(frames, crops, track, moves, shares, network, device)
    kept = 0
    for index in range(laid):
        share = shares[index]
        if share <= 0.0:
            kept += 1
            continue
        crop = _fitted(crops[index, ..., :3], track.size, device)
        if align:
            crop = _moved(crop, *moves[index])
        if bends is not None and bends[index] is not None:
            crop = _bent(crop, bends[index])
        if settings["color_match"]:
            original, _inside = track_crop.crop_one(frames[index, ..., :3], track, index, device)
            sigma = LIGHT_SCALE * min(crop_h, crop_w)
            made = crop.permute(2, 0, 1)[None]
            light = soft_blur(original.permute(2, 0, 1)[None], sigma) - soft_blur(made, sigma)
            crop = (made + light)[0].permute(1, 2, 0).clamp(0.0, 1.0)
        track_crop.paste_frames(out, crop[None], alpha[index:index + 1] * share, track, [index], device)
    if laid < count:
        logger.warning(
            "%s: %d crop(s) for a clip of %d frame(s); frames %d to %d keep their own subject",
            NODE_NAME, laid, count, laid, count - 1,
        )
    return laid, kept


def _face_fit(crop, original, detector):
    """``(log scale, turn, dx, dy)`` laying the crop's face landmarks on the original's, or None."""
    import numpy as np
    import torch

    from ...modules.model import yunet

    marks = []
    for picture in (crop, original):
        pixels = (picture[..., :3] * 255.0).round().to(torch.uint8).cpu().numpy()
        rows = yunet.detect(detector, pixels, score_threshold=FACE_SCORE, landmarks=True)
        if not len(rows):
            return None
        height, width = pixels.shape[:2]
        centres = rows[:, 5:15].reshape(-1, 5, 2).mean(axis=1)
        nearest = int(np.argmin(np.hypot(centres[:, 0] - width / 2.0, centres[:, 1] - height / 2.0)))
        marks.append(rows[nearest, 5:15].reshape(5, 2).astype(np.float64))
    source, target = marks
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    a, b = source - source_mean, target - target_mean
    spread = float((a ** 2).sum())
    if spread < 1e-6:
        return None
    dot = float((a * b).sum())
    cross = float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum())
    turn = math.atan2(cross, dot)
    scale = math.hypot(dot, cross) / spread
    if not FACE_SCALE_RANGE[0] <= scale <= FACE_SCALE_RANGE[1]:
        return None
    height, width = int(crop.shape[0]), int(crop.shape[1])
    # Shift of the crop's centre once it is scaled and turned about that centre.
    cos, sin = math.cos(turn) * scale, math.sin(turn) * scale
    cx, cy = width / 2.0, height / 2.0
    moved_x = cos * (source_mean[0] - cx) - sin * (source_mean[1] - cy) + cx
    moved_y = sin * (source_mean[0] - cx) + cos * (source_mean[1] - cy) + cy
    return math.log(scale), turn, float(target_mean[0] - moved_x), float(target_mean[1] - moved_y)


def _moved(crop, log_scale, turn, dx, dy):
    """A ``(height, width, 3)`` crop scaled and turned about its centre, then shifted, edges repeated."""
    import torch
    import torch.nn.functional as F

    height, width = int(crop.shape[0]), int(crop.shape[1])
    if abs(log_scale) < 1e-6 and abs(turn) < 1e-6:
        from ...modules.media import track_crop

        return track_crop.shifted(crop, dy, dx)
    scale = math.exp(log_scale)
    cos, sin = math.cos(turn), math.sin(turn)
    ys = torch.arange(height, device=crop.device, dtype=torch.float32) + 0.5 - height / 2.0 - dy
    xs = torch.arange(width, device=crop.device, dtype=torch.float32) + 0.5 - width / 2.0 - dx
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    source_x = (cos * xx + sin * yy) / scale + width / 2.0
    source_y = (-sin * xx + cos * yy) / scale + height / 2.0
    grid = torch.stack([2.0 * source_x / width - 1.0, 2.0 * source_y / height - 1.0], -1).unsqueeze(0)
    moved = F.grid_sample(crop.float().permute(2, 0, 1).unsqueeze(0), grid, mode="bicubic", padding_mode="border",
                          align_corners=False)
    return moved[0].permute(1, 2, 0).clamp(0.0, 1.0)


def _bends(frames, crops, track, moves, shares, network, device) -> list:
    """Per crop, the smoothed flow from the original crop onto the moved restored one, or None."""
    import torch
    import torch.nn.functional as F

    from ...modules.image import optical_flow
    from ...modules.image.develop import soft_blur
    from ...modules.media import track_crop
    from ...modules.model import flow_networks

    crop_h, crop_w = track.size
    factor = min(1.0, BEND_SIDE / max(crop_h, crop_w))
    small = (max(16, round(crop_h * factor)), max(16, round(crop_w * factor)))
    reach = BEND_REACH * min(small)
    soften = max(1.0, BEND_SOFTEN * min(small))
    fields = []
    for index in range(int(crops.shape[0])):
        if shares[index] <= 0.0:
            fields.append(None)
            continue
        made = _moved(_fitted(crops[index, ..., :3], track.size, device), *moves[index])
        original, _inside = track_crop.crop_one(frames[index, ..., :3], track, index, device)
        pair = torch.stack([original, made]).permute(0, 3, 1, 2)
        pair = F.interpolate(pair, size=small, mode="area") * 255.0
        ahead, behind = flow_networks.flows(network, pair)
        ahead, behind = ahead.float(), behind.float()
        trust = optical_flow.consistent(ahead, behind).float()
        field = soft_blur(ahead * trust, soften) / soft_blur(trust, soften).clamp(min=1e-3)
        length = field.pow(2).sum(1, keepdim=True).sqrt()
        fields.append((field * (reach / length.clamp(min=reach)).clamp(max=1.0)).cpu())
    kernel = [math.exp(-0.5 * (k / BEND_SMOOTHING) ** 2) for k in range(-BEND_RADIUS, BEND_RADIUS + 1)]
    steady = []
    for index, field in enumerate(fields):
        if field is None:
            steady.append(None)
            continue
        total, mass = torch.zeros_like(field), 0.0
        for offset, weight in zip(range(-BEND_RADIUS, BEND_RADIUS + 1), kernel):
            other = index + offset
            if 0 <= other < len(fields) and fields[other] is not None:
                total += fields[other] * weight
                mass += weight
        steady.append(total / max(mass, 1e-6))
    return steady


def _bent(crop, field):
    """A ``(height, width, 3)`` crop resampled along a flow measured at a smaller size."""
    from ...modules.image import optical_flow

    height, width = int(crop.shape[0]), int(crop.shape[1])
    flow = optical_flow.resize_flow(field.to(crop.device), height, width)
    planes = crop.float().permute(2, 0, 1).unsqueeze(0)
    return optical_flow.warp(planes, flow)[0].permute(1, 2, 0).clamp(0.0, 1.0)


def _fitted(crop, size, device):
    """A ``(height, width, 3)`` crop on ``device`` at ``size``, resampled when it differs."""
    import torch
    import torch.nn.functional as F

    picture = crop.to(device=device, dtype=torch.float32)
    if tuple(picture.shape[:2]) == tuple(size):
        return picture
    planes = F.interpolate(picture.permute(2, 0, 1)[None], size=tuple(size), mode="bicubic", align_corners=False)
    return planes[0].permute(1, 2, 0).clamp(0.0, 1.0)
