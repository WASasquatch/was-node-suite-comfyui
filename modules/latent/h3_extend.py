"""Extending a MiniMax H3 video by sampling a window that carries the finished tail.

Frames run on the model's 17k+5 grid and latent tokens on its 5k+2 grid. A window holds
the clip's last rows at sigma 0.
"""

from __future__ import annotations

__all__ = [
    "AUDIO_LATENT_FPS",
    "AUDIO_RELEASE",
    "CLIP_FRAMES",
    "CLIP_LEAD",
    "CLIP_TOKENS",
    "REFERENCE_FRAMES",
    "TOKEN_LEAD",
    "FPS",
    "append",
    "AUDIO_REFERENCE",
    "BRIDGING",
    "CARRIED_PICTURES",
    "CARRY_REFERENCE",
    "CONTINUITY",
    "REFERENCING_PICTURES",
    "audio_carry",
    "audio_lands_whole",
    "audio_lead",
    "bands",
    "audio_span",
    "bridge",
    "bridge_frames",
    "cut_point",
    "empty_like",
    "extension_tokens",
    "floor_overlap",
    "frames_for",
    "is_video_only",
    "nearest_clips",
    "join",
    "samples_sound",
    "video_half",
    "with_held_audio",
    "masked_window",
    "reference_canvas",
    "SEGMENT_GAIN",
    "video_reference",
    "WINDOW_KEY",
    "window_place",
    "SOUNDS",
    "segment_rows",
    "CUT_PICTURES",
    "resolved",
    "geometry_of",
    "snap_clip",
    "snap_extension",
    "snap_overlap",
    "scene_starts",
    "settled",
    "split",
    "tail",
    "tokens_for",
    "window_frames",
    "with_scenes",
]

#: Frames one clip of latent tokens covers, and the lead frame every sequence opens with.
CLIP_FRAMES = 17
CLIP_LEAD = 5

#: Latent tokens per clip, and the tokens a sequence opens with.
CLIP_TOKENS = 5
TOKEN_LEAD = 2

#: Video frames a second, and audio latent frames a second.
FPS = 24
AUDIO_LATENT_FPS = 40

#: Passes one extend loop may run, its prompt rows or a shared prompt.
MAX_PASSES = 1000


def audio_lands_whole(frames: int) -> bool:
    """Whether an overlap covers a whole number of audio latent steps.

    Args:
        frames: A snapped overlap in frames.

    Returns:
        True where ``frames`` maps onto the audio grid exactly.
    """
    return (int(frames) * AUDIO_LATENT_FPS) % FPS == 0


#: Audio latent steps a carried soundtrack is released over at the seam.
AUDIO_RELEASE = 8


def audio_carry(frames: int) -> int:
    """Whole audio latent steps that fit inside an overlap.

    Args:
        frames: A snapped overlap in frames.

    Returns:
        The step count, rounded down so the carry ends at or before the seam.
    """
    return max(0, int(frames)) * AUDIO_LATENT_FPS // FPS


def audio_lead(frames: int) -> float:
    """Seconds between the end of a carried soundtrack and the seam it meets.

    Args:
        frames: A snapped overlap in frames.

    Returns:
        The gap in seconds, 0.0 where the overlap lands on a whole step.
    """
    whole = audio_carry(frames)
    return (max(0, int(frames)) * AUDIO_LATENT_FPS / FPS - whole) / AUDIO_LATENT_FPS


#: A cut referencing the clip's last frames as a video.
REFERENCE_VIDEO = "reference (video)"

#: A cut referencing stills sampled across the whole clip as pictures.
REFERENCE_SAMPLE = "reference (sample)"

#: A cut to new picture with the soundtrack carried across it.
AUDIO_CARRY = "carry (audio only)"

#: A cut to new picture referencing the clip's last frames, with the soundtrack carried across.
AUDIO_REFERENCE = "carry (audio) + reference (video)"

#: A carried shot that also references stills sampled across the scene it continues.
CARRY_REFERENCE = "carry + reference (sample)"

#: How a segment continues from the one before it.
CONTINUITY = ("carry", "refresh", "handoff", REFERENCE_VIDEO, REFERENCE_SAMPLE, "cut", AUDIO_CARRY,
              AUDIO_REFERENCE, CARRY_REFERENCE)

#: Picture transitions that hold the last frames of the shot they continue.
CARRIED_PICTURES = ("carry", "refresh", CARRY_REFERENCE)

#: Picture transitions whose window adds references to the segment's prompt.
REFERENCING_PICTURES = (REFERENCE_VIDEO, REFERENCE_SAMPLE, CARRY_REFERENCE)

#: Continuities that carry the soundtrack across a cut to new picture.
BRIDGING = (AUDIO_CARRY, AUDIO_REFERENCE)

#: Continuity names a saved workflow may still hold, and what each is now.
CONTINUITY_RENAMED = {"reference": REFERENCE_VIDEO}

#: Latent key holding the clip's frame count at the end of each segment.
SEGMENT_ENDS_KEY = "h3_segment_frames"

#: Latent key holding the clip's audio length in steps at the end of each segment.
SEGMENT_AUDIO_KEY = "h3_segment_audio"

#: Window key marking a pass carried from an earlier segment than the last, holding the
#: window rows to skip at the join.
REJOIN_KEY = "h3_rejoin"

#: Latent key holding the rows and audio a cut trimmed off each segment's end, by segment.
TAILS_KEY = "h3_segment_tails"

#: Latent key holding the token each fresh scene of a joined clip opens on, the first at 0.
SCENES_KEY = "h3_scene_starts"

#: Window key marking a pass that carries sound but no picture, holding the bridge in frames.
BRIDGE_KEY = "h3_sound_bridge"

#: How a row's sound follows the scene before: as its transition does, carried, or fresh.
SOUNDS: tuple[str, ...] = ("auto", "carry", "fresh")

#: Picture transitions that cut to a new scene, which a carried sound bridges.
CUT_PICTURES: tuple[str, ...] = ("cut", "handoff", REFERENCE_VIDEO, REFERENCE_SAMPLE)

#: Window key placing a pass on the finished clip, as ``{"start": frame, "head": frames,
#: "audio": step}``, ``audio`` the clip's audio step the window's first audio step sits on.
WINDOW_KEY = "h3_window_place"

#: Stills `reference (sample)` takes from the clip by default.
REFERENCE_SAMPLES = 4

#: Latent rows decoded ahead of a sampled row, for the video decoder's context.
SAMPLE_CONTEXT_ROWS = 2

#: Fine detail a segment is expected to add, which a handoff frame is softened below.
SEGMENT_GAIN = 1.15

#: Mask value `refresh` gives the carried video rows.
RENEWAL = 0.35

#: Fewest frames a continuation reference holds, 2.33 seconds on the grid.
REFERENCE_FRAMES = 56

#: Short edge a re-encoded reference is sized to, the largest area it is given, and the
#: multiple both sides take.
REFERENCE_EDGE = 768
REFERENCE_AREA = 768 * 1344
CANVAS_MULTIPLE = 32


def reference_canvas(width: int, height: int, edge: int = REFERENCE_EDGE):
    """A canvas for a re-encoded reference video, never larger than the source.

    Args:
        width: The clip's width in pixels.
        height: The clip's height in pixels.
        edge: Short edge to aim for.

    Returns:
        ``(width, height)``, each a multiple of :data:`CANVAS_MULTIPLE`, covering at most
        :data:`REFERENCE_AREA`.
    """
    width, height = max(1, int(width)), max(1, int(height))
    scale = min(1.0, edge / min(width, height))
    area = width * height * scale * scale
    if area > REFERENCE_AREA:
        scale *= (REFERENCE_AREA / area) ** 0.5
    sides = [max(CANVAS_MULTIPLE, round(side * scale / CANVAS_MULTIPLE) * CANVAS_MULTIPLE)
             for side in (width, height)]
    return sides[0], sides[1]


def sampled_rows(rows: int, count: int) -> list[int]:
    """Latent rows spread evenly across a clip, first and last included.

    Args:
        rows: Latent rows the clip holds.
        count: Rows wanted.

    Returns:
        Distinct row indices in order, at most ``rows`` of them.
    """
    rows, count = max(1, int(rows)), max(1, int(count))
    if count == 1:
        return [rows - 1]
    picked = [round(index * (rows - 1) / (count - 1)) for index in range(count)]
    return sorted(set(picked))


def last_frame_of(row: int) -> int:
    """The index of the last video frame a latent row decodes to.

    Args:
        row: A latent row, from 0.

    Returns:
        A frame index, from 0.
    """
    return frames_for(int(row) + 1) - 1


def picture_reference(latent) -> dict:
    """One ``minimax_refs`` block carrying a still the new segment references.

    Args:
        latent: A ``[B, 24, 1, H, W]`` picture latent.

    Returns:
        The reference block.
    """
    return {"kind": "image", "latent_h": latent.shape[-2], "latent_w": latent.shape[-1],
            "latent": latent}


def video_reference(latent, audio_latent=None) -> dict:
    """One ``minimax_refs`` block carrying a clip the new segment continues.

    Args:
        latent: A ``[B, 24, T, H, W]`` reference latent.
        audio_latent: Its soundtrack, or ``None``.

    Returns:
        The reference block.
    """
    audio_rows = 0 if audio_latent is None else audio_latent.shape[-1]
    return {
        "kind": "video_audio" if audio_rows else "video",
        "latent_t": latent.shape[2],
        "latent_h": latent.shape[3],
        "latent_w": latent.shape[4],
        "ref_audio_t": audio_rows,
        "latent": latent,
        "audio_latent": audio_latent,
    }


def empty_like(video, audio, frames: int) -> dict:
    """A silent, empty latent shaped like an existing clip but a given length.

    Args:
        video: A clip's video half, for its channels and canvas.
        audio: A clip's audio half, for its channels.
        frames: Frames the new latent covers.

    Returns:
        The empty joint latent.
    """
    import torch

    return join(
        torch.zeros(
            [video.shape[0], video.shape[1], tokens_for(frames),
             video.shape[3], video.shape[4]],
            device=video.device, dtype=video.dtype,
        ),
        torch.zeros(
            [audio.shape[0], audio.shape[1], audio.shape[2], audio_span(frames)],
            device=audio.device, dtype=audio.dtype,
        ),
    )


def bands(rows):
    """The low and high spatial bands of a stretch of latent rows.

    Args:
        rows: Rows shaped ``[B, 24, t, H, W]``.

    Returns:
        ``(low, high)``, summing back to ``rows``.
    """
    import torch.nn.functional as functional

    low = functional.avg_pool3d(rows, (1, 3, 3), stride=1, padding=(0, 1, 1),
                                count_include_pad=False)
    return low, rows - low


def settled(video, rows: int, strength: float):
    """Carried rows brought back to the scale and fine detail of the clip's opening.

    Args:
        video: The clip's video half, whose first ``rows`` rows are the reference.
        rows: How many rows the carry takes from the end.
        strength: How much of the correction to apply, from 0.0 to 1.0.

    Returns:
        ``(carried, scale, gain)``, the corrected rows and the two factors applied.
    """
    taken = min(int(rows), video.shape[2])
    carried = video[:, :, -taken:].float()
    anchor = video[:, :, :taken].float()
    amount = max(0.0, min(1.0, float(strength)))
    scale, gain = 1.0, 1.0
    if amount <= 0.0 or taken <= 0:
        return video[:, :, -taken:].clone(), scale, gain

    target, current = float(anchor.std()), float(carried.std())
    if target > 0.0 and current > 0.0:
        scale = 1.0 + (target / current - 1.0) * amount
        carried = carried * scale

    low, high = bands(carried)
    _, anchor_high = bands(anchor)
    energy, wanted = float(high.pow(2).mean()), float(anchor_high.pow(2).mean())
    if energy > 0.0 and wanted > 0.0:
        # Clamped at 1.0, which softens and never sharpens.
        gain = max(0.5, min(1.0, (wanted / energy) ** 0.5))
        gain = 1.0 + (gain - 1.0) * amount
        carried = low + high * gain
    return carried.to(video.dtype), scale, gain


def masked_window(video_tail, audio_tail, video_tokens: int, audio_length: int,
                  audio_steps: int, release: int = AUDIO_RELEASE, renewal: float = 0.0):
    """A window holding the finished tail, masked so the sampler leaves it alone.

    Args:
        video_tail: The carried video rows, shaped ``[B, 24, t, H, W]``.
        audio_tail: The carried audio, shaped ``[B, 32, 2, l]``.
        video_tokens: Rows the whole window holds.
        audio_length: Audio latent frames the whole window holds.
        audio_steps: Audio latent steps of the tail to hold, 0 to hold none.
        release: Steps at the end of the carry the mask opens over.
        renewal: Mask value over the carried video rows, ``0.0`` to hold them exactly and
            ``1.0`` to sample them freely. A row at ``m`` runs at ``m`` times each step's noise.

    Returns:
        ``(latent, mask, held)``, a joint latent, a joint mask and the audio steps held.
        The mask is 1 where the pass generates and ``renewal`` over the carried rows.
    """
    import math

    import torch

    video = torch.zeros(
        [video_tail.shape[0], video_tail.shape[1], video_tokens,
         video_tail.shape[3], video_tail.shape[4]],
        device=video_tail.device, dtype=video_tail.dtype,
    )
    audio = torch.zeros(
        [audio_tail.shape[0], audio_tail.shape[1], audio_tail.shape[2], audio_length],
        device=audio_tail.device, dtype=audio_tail.dtype,
    )
    video_mask = torch.ones(
        [video.shape[0], 1, video_tokens, video.shape[3], video.shape[4]],
        device=video.device, dtype=torch.float32,
    )
    audio_mask = torch.ones(
        [audio.shape[0], 1, audio.shape[2], audio_length],
        device=audio.device, dtype=torch.float32,
    )

    rows = min(video_tail.shape[2], video_tokens)
    video[:, :, :rows] = video_tail[:, :, -rows:]
    video_mask[:, :, :rows] = max(0.0, min(1.0, float(renewal)))

    held = max(0, min(int(audio_steps), audio_tail.shape[-1], audio_length))
    audio[..., :held] = audio_tail[..., -held:] if held else audio_tail[..., :0]
    # The mask opens over a half cosine.
    opened = max(0, min(int(release), held))
    audio_mask[..., :held - opened] = 0.0
    for step in range(opened):
        audio_mask[..., held - opened + step] = 0.5 - 0.5 * math.cos(
            math.pi * (step + 1) / (opened + 1)
        )
    return join(video, audio), join(video_mask, audio_mask), held


def tokens_for(frames: int) -> int:
    """Latent tokens a frame count occupies.

    Args:
        frames: A frame count on the ``17k + 5`` grid.

    Returns:
        The token count, ``5k + 2``.
    """
    if frames <= CLIP_LEAD:
        return TOKEN_LEAD
    return ((frames - CLIP_LEAD) // CLIP_FRAMES) * CLIP_TOKENS + TOKEN_LEAD


def frames_for(tokens: int) -> int:
    """Frames a token count covers, the inverse of :func:`tokens_for`.

    Args:
        tokens: A token count on the ``5k + 2`` grid.

    Returns:
        The frame count.
    """
    if tokens <= TOKEN_LEAD:
        return CLIP_LEAD
    return ((tokens - TOKEN_LEAD) // CLIP_TOKENS) * CLIP_FRAMES + CLIP_LEAD


def cut_point(tokens: int) -> tuple:
    """Where a clip ends ahead of a cut, on the last whole clip it holds.

    Args:
        tokens: Rows the clip holds.

    Returns:
        ``(rows, frames)`` kept. A clip shorter than one whole clip is kept entire.
    """
    whole = int(tokens) - int(tokens) % CLIP_TOKENS
    if whole <= 0:
        return int(tokens), frames_for(tokens)
    return whole, whole // CLIP_TOKENS * CLIP_FRAMES


def nearest_clips(frames: int, least: int = 0) -> int:
    """The whole number of clips closest to a frame count, halves rounding up.

    Args:
        frames: Frames asked for.
        least: Fewest clips answered.

    Returns:
        A clip count.
    """
    return max(int(least), (2 * int(frames) + CLIP_FRAMES) // (2 * CLIP_FRAMES))


def floor_overlap(frames: int) -> int:
    """The longest guide length at or below a frame count, never under the lead.

    Args:
        frames: Frames available.

    Returns:
        A count on the ``17k + 5`` grid, at least :data:`CLIP_LEAD`.
    """
    return CLIP_LEAD + max(0, int(frames) - CLIP_LEAD) // CLIP_FRAMES * CLIP_FRAMES


def snap_overlap(frames: int) -> int:
    """The guide length closest to a frame count, never under the lead.

    Args:
        frames: Frames asked for.

    Returns:
        A count on the ``17k + 5`` grid, at least :data:`CLIP_LEAD`.
    """
    return CLIP_LEAD + nearest_clips(max(0, int(frames) - CLIP_LEAD)) * CLIP_FRAMES


def snap_clip(frames: int) -> int:
    """The clip length closest to a frame count.

    Args:
        frames: Frames asked for.

    Returns:
        A count on the ``17k + 5`` grid, at least :data:`CLIP_LEAD`.
    """
    return snap_overlap(frames)


def snap_extension(frames: int) -> int:
    """The extension closest to a frame count, never under one clip.

    Args:
        frames: Frames asked for.

    Returns:
        A positive multiple of :data:`CLIP_FRAMES`.
    """
    return nearest_clips(frames, 1) * CLIP_FRAMES


def window_frames(overlap: int, extension: int) -> int:
    """Frames one continuation pass samples, the overlap plus the extension.

    Args:
        overlap: A snapped overlap.
        extension: A snapped extension.

    Returns:
        The window's frame count, which lands back on the ``17k + 5`` grid.
    """
    return snap_overlap(overlap) + snap_extension(extension)


def extension_tokens(extension: int) -> int:
    """Tokens a snapped extension adds.

    Args:
        extension: A snapped extension.

    Returns:
        The token count, five per clip.
    """
    return (snap_extension(extension) // CLIP_FRAMES) * CLIP_TOKENS


def audio_span(frames: int) -> int:
    """Audio latent frames a video frame count covers.

    Args:
        frames: A video frame count.

    Returns:
        The audio latent length, rounded as the empty latent rounds it.
    """
    return round(int(frames) / FPS * AUDIO_LATENT_FPS)


def segment_ends(latent: dict) -> list[int] | None:
    """Where each segment of a joined clip ends, as H3 Extend Append recorded it.

    Args:
        latent: A joined clip.

    Returns:
        The clip's frame count at the end of each segment in order, or ``None`` where
        nothing was recorded.
    """
    ends = latent.get(SEGMENT_ENDS_KEY) if isinstance(latent, dict) else None
    return [int(end) for end in ends] if ends else None


def with_ends(latent: dict, ends: list[int]) -> dict:
    """A joined clip carrying where each of its segments ends.

    Args:
        latent: A joined clip.
        ends: Frame counts at the end of each segment.

    Returns:
        A shallow copy of the latent holding the record.
    """
    out = dict(latent)
    out[SEGMENT_ENDS_KEY] = [int(end) for end in ends]
    return out


def scene_starts(latent: dict) -> list[int] | None:
    """The token each fresh scene of a joined clip opens on, as H3 Extend Append recorded it.

    Args:
        latent: A joined clip.

    Returns:
        Token numbers in order, the first ``0``, or ``None`` where nothing was recorded.
    """
    starts = latent.get(SCENES_KEY) if isinstance(latent, dict) else None
    return [int(start) for start in starts] if starts else None


def with_scenes(latent: dict, starts: list[int]) -> dict:
    """A joined clip carrying the token each of its fresh scenes opens on.

    Args:
        latent: A joined clip.
        starts: Token numbers in order, the first ``0``.

    Returns:
        A shallow copy of the latent holding the record.
    """
    out = dict(latent)
    out[SCENES_KEY] = [int(start) for start in starts]
    return out


def until_segment(latent: dict, index: int) -> dict:
    """A joined clip cut back to the end of one of its segments.

    Args:
        latent: A joined clip that carries its segment ends.
        index: Segment number, from 0.

    Returns:
        The clip as it stood when that segment ended, or the whole clip where that segment
        is its last.

    Raises:
        ValueError: The clip carries no segment ends, or fewer segments than ``index``.
    """
    ends = segment_ends(latent)
    if not ends:
        raise ValueError(
            "this clip carries no record of where its segments end, so it cannot continue "
            "from an earlier one. Build it with H3 Extend Append, or set the source to -1"
        )
    if int(index) >= len(ends):
        raise ValueError(
            f"segment {int(index) + 1} was asked for and the clip holds {len(ends)}. Set "
            f"the source to a finished segment"
        )
    if int(index) == len(ends) - 1:
        return latent
    import torch

    video, audio = split(latent)
    end = ends[int(index)]
    tail = (latent.get(TAILS_KEY) or {}).get(int(index))
    if tail is not None and end % CLIP_FRAMES == 0:
        # The rows a cut trimmed go back on, so the segment ends where it was sampled.
        rows = end // CLIP_FRAMES * CLIP_TOKENS
        restored = join(
            torch.cat([video[:, :, :rows], tail[0].to(video)], dim=2),
            torch.cat([audio[..., :audio_span(end)], tail[1].to(audio)], dim=-1),
        )
        return with_ends(restored, ends[:int(index)] + [frames_for(rows + tail[0].shape[2])])
    tokens = clip_end(tokens_for(end))
    frames = frames_for(tokens)
    heard = [int(step) for step in (latent.get(SEGMENT_AUDIO_KEY) or [])]
    steps = heard[int(index)] if int(index) < len(heard) else audio_span(frames)
    cut = join(video[:, :, :tokens], audio[..., :steps])
    out = with_ends(cut, ends[:int(index)] + [frames])
    if heard:
        out[SEGMENT_AUDIO_KEY] = heard[:int(index)] + [int(steps)]
    return out


def seen_rows(frames: int) -> int:
    """Latent rows a segment end covers, on either the clip or the cut grid.

    Args:
        frames: A frame count from :func:`segment_ends`.

    Returns:
        The rows those frames decode from.
    """
    frames = int(frames)
    if frames % CLIP_FRAMES == 0:
        return frames // CLIP_FRAMES * CLIP_TOKENS
    return tokens_for(frames)


def rejoin_skip(seen: int, rows: int, head: int) -> int:
    """Window rows a return drops so it opens on the first frame not yet shown.

    Args:
        seen: Rows of the earlier segment shown before the cut away.
        rows: Rows of the clip the window carries from.
        head: Rows the window carries.

    Returns:
        A multiple of :data:`CLIP_TOKENS`, so the join lands on a decoder clip.
    """
    ahead = max(0, int(seen) - (int(rows) - int(head)))
    return (2 * ahead + CLIP_TOKENS) // (2 * CLIP_TOKENS) * CLIP_TOKENS


def with_tail(latent: dict, index: int, video, audio) -> dict:
    """A joined clip recording the rows and audio a cut trimmed off one segment.

    Args:
        latent: A joined clip.
        index: The trimmed segment, from 0.
        video: The trimmed video rows.
        audio: The trimmed audio.

    Returns:
        A shallow copy of the latent holding the record.
    """
    out = dict(latent)
    tails = dict(latent.get(TAILS_KEY) or {})
    if video.shape[2]:
        tails[int(index)] = (video.clone(), audio.clone())
    out[TAILS_KEY] = tails
    return out


def clip_end(tokens: int) -> int:
    """The last point at or before a token count where a sampled clip can end.

    Args:
        tokens: Latent rows.

    Returns:
        The largest count of the form ``5k + 2`` not above ``tokens``, or ``tokens`` where
        it is shorter than one lead.
    """
    tokens = int(tokens)
    if tokens < TOKEN_LEAD:
        return tokens
    return tokens - (tokens - TOKEN_LEAD) % CLIP_TOKENS


def rejoin(done: dict, sampled: dict, overlap: int) -> tuple[dict, int, int]:
    """Join a window carried from an earlier segment, as a cut back to that scene.

    Args:
        done: The clip so far.
        sampled: The window, whose opening rows are the earlier segment's tail.
        overlap: The overlap in frames.

    Returns:
        ``(joined, kept, dropped)``: the joined clip, the frames of the clip kept ahead of
        the cut, and the window frames left out ahead of the join. The clip ends at
        :func:`cut_point` and the window follows from the rows its ``REJOIN_KEY`` names.
    """
    import torch

    done_video, done_audio = split(done)
    new_video, new_audio = split(sampled)
    rows, kept = cut_point(done_video.shape[2])
    start = rejoin_start(sampled, overlap, new_video.shape[2])
    dropped = start // CLIP_TOKENS * CLIP_FRAMES
    joined = join(
        torch.cat([done_video[:, :, :rows], new_video[:, :, start:]], dim=2),
        torch.cat([done_audio[..., :min(done_audio.shape[-1], audio_span(kept))],
                   new_audio[..., min(new_audio.shape[-1], audio_span(dropped)):]], dim=-1),
    )
    return joined, kept, dropped


def resolved(continuity: str, sound: str = "auto") -> tuple[str, bool, bool]:
    """What a transition draws once its sound choice is applied.

    Args:
        continuity: The row's continuity.
        sound: An entry of :data:`SOUNDS`.

    Returns:
        ``(picture, bridged, fresh)``: the picture transition, whether the scene before's sound
        carries across a cut, and whether a carried shot's sound starts fresh.
    """
    named = CONTINUITY_RENAMED.get(continuity, continuity)
    picture = {AUDIO_CARRY: "cut", AUDIO_REFERENCE: REFERENCE_VIDEO}.get(named, named)
    bridged = named in BRIDGING
    if sound == "fresh":
        return picture, False, picture in CARRIED_PICTURES
    if sound == "carry" and picture in CUT_PICTURES:
        bridged = True
    return picture, bridged, False


def geometry_of(continuity: str, sound: str = "auto") -> str:
    """The continuity a row's window is sized as once its sound choice is applied.

    Args:
        continuity: The row's continuity.
        sound: An entry of :data:`SOUNDS`.

    Returns:
        :data:`AUDIO_CARRY` for a bridged cut, else the picture transition.
    """
    picture, bridged, _ = resolved(continuity, sound)
    return AUDIO_CARRY if bridged else picture


def segment_rows(latent: dict, index: int) -> tuple[int, int | None]:
    """The latent rows one segment of a joined clip covers.

    Args:
        latent: A joined clip carrying :data:`SEGMENT_ENDS_KEY`.
        index: The segment, from 0.

    Returns:
        ``(first, end)``, or ``(0, None)`` for the whole clip where the segment is not recorded.
    """
    ends = segment_ends(latent) or []
    if not 0 <= int(index) < len(ends):
        return 0, None
    start = ends[int(index) - 1] if int(index) > 0 else 0
    return (tokens_for(start) if start > 0 else 0), tokens_for(ends[int(index)])


def window_place(clip_rows: int, window: dict, overlap: int, opening: bool,
                 clip_audio: int | None = None) -> dict:
    """Where a pass's window lands on the finished clip.

    Args:
        clip_rows: Rows of the whole clip the pass continues.
        window: The window the pass samples.
        overlap: Frames the pass carries, 0 for a cut.
        opening: True for the pass that opens the clip.
        clip_audio: Audio steps the whole clip holds, or ``None``.

    Returns:
        ``{"start": frame, "head": frames, "audio": step}``: the finished clip's frame the
        window's first kept frame lands on, the window frames ahead of that one, and the clip's
        audio step the window's first audio step sits on.
    """
    if opening:
        return {"start": 0, "head": 0, "audio": 0}
    _, kept = cut_point(clip_rows)
    held = clip_audio if clip_audio is not None else audio_span(frames_for(clip_rows))
    if BRIDGE_KEY in window:
        start, head, base = kept, int(window[BRIDGE_KEY]), min(held, audio_span(kept))
    elif REJOIN_KEY in window:
        rows = split(window)[0].shape[2]
        start = kept
        head = rejoin_start(window, overlap, rows) // CLIP_TOKENS * CLIP_FRAMES
        base = min(held, audio_span(kept))
    elif int(overlap) > 0:
        start, head, base = frames_for(clip_rows), snap_overlap(overlap), held
    else:
        start, head, base = kept, 0, min(held, audio_span(kept))
    window_audio = split(window)[1].shape[-1]
    return {"start": start, "head": head, "audio": max(0, base - min(audio_span(head), window_audio))}


def rejoin_start(window: dict, overlap: int, rows: int) -> int:
    """The window row a return's join opens on.

    Args:
        window: A window marked with ``REJOIN_KEY``.
        overlap: The overlap in frames.
        rows: Rows the window holds.

    Returns:
        A multiple of :data:`CLIP_TOKENS` below ``rows``.
    """
    marked = window.get(REJOIN_KEY) if isinstance(window, dict) else None
    if isinstance(marked, bool) or marked is None:
        head = min(tokens_for(snap_overlap(overlap)), rows)
        start = max(0, head - TOKEN_LEAD)
    else:
        start = int(marked)
    return max(0, min(start, (int(rows) - 1) // CLIP_TOKENS * CLIP_TOKENS))


def split(latent: dict):
    """The video and audio halves of an H3 joint latent.

    Args:
        latent: A latent whose ``samples`` is a nested pair.

    Returns:
        ``(video, audio)``, video shaped ``[B, 24, T, H, W]`` and audio ``[B, 32, 2, L]``.

    Raises:
        ValueError: The latent is not a MiniMax H3 joint latent.
    """
    samples = latent.get("samples") if isinstance(latent, dict) else None
    tensors = getattr(samples, "tensors", None)
    if tensors is None or len(tensors) != 2:
        raise ValueError(
            "this is not a MiniMax H3 video and audio latent. Build one with Empty MiniMax "
            "H3 AV Latent, or take the output of an H3 sampler"
        )
    video, audio = tensors[0], tensors[1]
    if video.ndim != 5 or video.shape[1] != 24:
        raise ValueError(
            f"the video half is shaped {tuple(video.shape)}, and a MiniMax H3 latent is "
            f"[batch, 24, tokens, height, width]"
        )
    return video, audio


def join(video, audio) -> dict:
    """One H3 joint latent from a video and an audio half.

    Args:
        video: A ``[B, 24, T, H, W]`` tensor.
        audio: A ``[B, 32, 2, L]`` tensor.

    Returns:
        A latent carrying both under ``samples``.
    """
    import comfy.nested_tensor

    return {"samples": comfy.nested_tensor.NestedTensor((video, audio))}


def samples_sound(model) -> bool:
    """Whether a model is MiniMax H3, which samples an audio half beside every video.

    Args:
        model: A model patcher.

    Returns:
        ``True`` for an H3 model.
    """
    try:
        latent_format = model.get_model_object("latent_format")
    except (AttributeError, KeyError):
        return False
    return type(latent_format).__name__ == "MiniMaxH3AV"


def is_video_only(latent: dict) -> bool:
    """Whether a latent holds an H3 video ``[B, 24, T, H, W]`` and no audio half.

    Args:
        latent: A latent dictionary.

    Returns:
        ``True`` for a bare H3 video tensor.
    """
    samples = latent.get("samples") if isinstance(latent, dict) else None
    return (getattr(samples, "tensors", None) is None and getattr(samples, "ndim", 0) == 5
            and int(samples.shape[1]) == 24)


def with_held_audio(latent: dict, audio=None) -> dict:
    """A video-only H3 latent joined with an audio half that sampling holds as it is.

    Args:
        latent: A latent whose ``samples`` is an H3 video ``[B, 24, T, H, W]``.
        audio: An H3 audio latent, or ``None`` for silence.

    Returns:
        A shallow copy holding the joint pair, its noise mask freeing the video (or keeping
        the video mask the latent carried) and holding every audio row.
    """
    import torch

    video = latent["samples"]
    span = audio_span(frames_for(int(video.shape[2])))
    sound = audio.get("samples") if isinstance(audio, dict) else None
    if getattr(sound, "tensors", None) is not None:
        sound = sound.tensors[-1]
    if not isinstance(sound, torch.Tensor) or sound.ndim != 4:
        sound = torch.zeros([video.shape[0], 32, 2, span], dtype=video.dtype, device=video.device)
    sound = sound[..., :span].to(video)
    if sound.shape[-1] < span:
        sound = torch.nn.functional.pad(sound, (0, span - sound.shape[-1]))
    shape = [video.shape[0], 1, *video.shape[2:]]
    carried = latent.get("noise_mask")
    if (isinstance(carried, torch.Tensor) and carried.ndim == 5
            and tuple(carried.shape[2:]) == tuple(video.shape[2:])):
        video_mask = carried[:, :1].to(device=video.device, dtype=torch.float32).expand(shape)
    else:
        video_mask = torch.ones(shape, dtype=torch.float32, device=video.device)
    audio_mask = torch.zeros([sound.shape[0], 1, *sound.shape[2:]], dtype=torch.float32,
                             device=sound.device)
    joined = dict(latent)
    joined.update(join(video, sound))
    joined["noise_mask"] = join(video_mask, audio_mask)["samples"]
    return joined


def video_half(latent: dict, source: dict) -> dict:
    """The video half of a latent :func:`with_held_audio` joined, as ``source`` came in.

    Args:
        latent: The sampled joint latent.
        source: The video-only latent before joining.

    Returns:
        A shallow copy holding the video tensor and the noise mask ``source`` carried, if any.
    """
    out = dict(latent)
    out["samples"] = split(latent)[0]
    out.pop("noise_mask", None)
    if isinstance(source, dict) and "noise_mask" in source:
        out["noise_mask"] = source["noise_mask"]
    return out


def tail(latent: dict, overlap: int):
    """The last stretch of a finished latent, for the next pass to be guided by.

    Args:
        latent: The finished joint latent.
        overlap: A snapped overlap in frames.

    Returns:
        ``(video_tail, audio_tail)``, each a contiguous copy.

    Raises:
        ValueError: The latent is shorter than the overlap.
    """
    video, audio = split(latent)
    tokens = tokens_for(snap_overlap(overlap))
    if video.shape[2] < tokens:
        raise ValueError(
            f"a {snap_overlap(overlap)} frame guide needs {tokens} of the clip's "
            f"{video.shape[2]} tokens. Ask for a shorter overlap, or extend a longer clip"
        )
    span = min(audio.shape[-1], audio_span(snap_overlap(overlap)))
    return video[:, :, -tokens:].clone(), audio[..., -span:].clone()


def bridge_frames(frames: int) -> int:
    """The sound bridge closest to a frame count, in whole clips and never under one.

    Args:
        frames: Frames asked for.

    Returns:
        A positive multiple of :data:`CLIP_FRAMES`.
    """
    return nearest_clips(max(1, int(frames)), 1) * CLIP_FRAMES


def bridge(done: dict, sampled: dict) -> tuple[dict, int, int]:
    """Join a window that carried sound but no picture: a cut for the picture, a carry for the sound.

    Args:
        done: The clip so far.
        sampled: The window, marked with :data:`BRIDGE_KEY`.

    Returns:
        ``(joined, rows, kept)``: the joined clip, the token its new scene opens on, and the
        frames of the clip so far kept ahead of it.
    """
    import torch

    frames = int(sampled[BRIDGE_KEY])
    done_video, done_audio = split(done)
    new_video, new_audio = split(sampled)
    rows, kept = cut_point(done_video.shape[2])
    span = min(audio_span(frames), new_audio.shape[-1])
    joined = join(
        torch.cat([done_video[:, :, :rows], new_video[:, :, frames // CLIP_FRAMES * CLIP_TOKENS:]], dim=2),
        torch.cat([done_audio[..., :min(done_audio.shape[-1], audio_span(kept))], new_audio[..., span:]],
                  dim=-1),
    )
    return joined, rows, kept


def append(done: dict, sampled: dict, overlap: int) -> dict:
    """Join a sampled window onto the clip it continues, dropping the carried head.

    Args:
        done: The clip so far.
        sampled: The window, whose opening rows are the carried tail, or a fresh scene
            where ``overlap`` is ``0``.
        overlap: The overlap in frames, ``0`` for a cut.

    Returns:
        The joined clip. A cut ends the clip at :func:`cut_point` before the new scene.
    """
    import torch

    done_video, done_audio = split(done)
    new_video, new_audio = split(sampled)
    if int(overlap) <= 0:
        rows, span = 0, 0
        # The new scene opens on a clip boundary, where the decoder starts a clip.
        kept, frames = cut_point(done_video.shape[2])
        done_video = done_video[:, :, :kept]
        done_audio = done_audio[..., :min(done_audio.shape[-1], audio_span(frames))]
    else:
        rows = min(tokens_for(snap_overlap(overlap)), done_video.shape[2], new_video.shape[2])
        span = min(audio_span(snap_overlap(overlap)), done_audio.shape[-1], new_audio.shape[-1])
    return join(
        torch.cat([done_video, new_video[:, :, rows:]], dim=2),
        torch.cat([done_audio, new_audio[..., span:]], dim=-1),
    )
