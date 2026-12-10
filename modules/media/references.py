"""Reference pictures, clips and sounds read from a list of cards under one size rule.

A card is ``{"file": label, "start": seconds, "end": seconds}``, its kind taken from the
extension. Sizes are ``(width, height)`` in pixels, times in seconds.
"""

from __future__ import annotations

import json
import math
import os
from typing import NamedTuple

from .. import deps, log
from ..constants import ALLOWED_EXT
from ..image import resolution, sizing
from ..util import file_listing, sandbox
from . import demux, reader

__all__ = [
    "ASPECTS",
    "AUDIO_EXTENSIONS",
    "Card",
    "EXTENSIONS",
    "IMAGE_EXTENSIONS",
    "KINDS",
    "MAX_SPEC_BYTES",
    "SLOTS",
    "Settings",
    "VIDEO_EXTENSIONS",
    "kind_of",
    "parse",
    "read_audio",
    "read_image",
    "read_video",
    "resolve",
    "target_size",
]

logger = log.get_logger("media.references")

#: The three kinds of card, in the order their outputs are declared.
KINDS: tuple[str, ...] = ("image", "video", "audio")

#: Suffixes read as each kind. A GIF is a picture, read at its first frame.
IMAGE_EXTENSIONS: tuple[str, ...] = tuple(ALLOWED_EXT)
VIDEO_EXTENSIONS: tuple[str, ...] = tuple(
    suffix for suffix in reader.VIDEO_EXTENSIONS if suffix not in ALLOWED_EXT
)
AUDIO_EXTENSIONS: tuple[str, ...] = (
    ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".aiff", ".wma",
)
EXTENSIONS: tuple[str, ...] = (*IMAGE_EXTENSIONS, *VIDEO_EXTENSIONS, *AUDIO_EXTENSIONS)

#: Output sockets declared per kind, which is the most cards of that kind one node reads.
SLOTS: dict[str, int] = {"image": 16, "video": 8, "audio": 8}

#: Largest card list read, in bytes of JSON.
MAX_SPEC_BYTES = 256 * 1024

#: ``source`` keeps each file's own shape; the rest are width:height, sorted numerically.
ASPECTS: tuple[str, ...] = ("source", *resolution.RATIOS)

#: Seconds a clip or sound may be cut to at the finest.
MIN_SPAN = 0.01

#: Most seconds one sound card keeps: an hour of 48 kHz stereo is 1.4 GB as float32.
MAX_AUDIO_SECONDS = 3600


class Card(NamedTuple):
    """One reference as the panel wrote it.

    Attributes:
        kind: ``image``, ``video`` or ``audio``.
        label: The file's menu label, as ``cast/alice.png [input]``.
        start: Seconds into the file the kept span starts, 0 for a picture.
        end: Seconds into the file it ends, None for the end of the file.
        slot: 1-based position among the cards of its kind, which is its output socket.
    """

    kind: str
    label: str
    start: float
    end: float | None
    slot: int


class Settings(NamedTuple):
    """The size rule every picture and clip frame is brought to.

    Attributes:
        megapixels: Largest area in megapixels of 1024 by 1024, 0 for no limit.
        aspect: An entry of :data:`ASPECTS`.
        resize_mode: One of :data:`modules.image.sizing.MODES`.
        scale_up: Enlarge a smaller file to ``megapixels`` as well.
        multiple_of: Step both sides land on.
        interpolation: A name from :data:`modules.image.sizing.FILTER_NAMES`.
        align: A name from :data:`modules.image.sizing.ALIGNMENT_NAMES`.
        pad: ``(red, green, blue, alpha)`` filling what a picture does not cover.
        frame_rate: Rate clips are read at, 0 for each file's own.
    """

    megapixels: float
    aspect: str
    resize_mode: str
    scale_up: bool
    multiple_of: int
    interpolation: str
    align: str
    pad: tuple[int, int, int, int]
    frame_rate: float


def kind_of(label: str) -> str | None:
    """The kind a label's file is read as, from its extension.

    Args:
        label: A menu label or a file name.

    Returns:
        ``image``, ``video`` or ``audio``, or None for any other suffix.
    """
    name = str(label or "").strip()
    if name.endswith("]") and " [" in name:
        name = name[: name.rindex(" [")]
    suffix = os.path.splitext(name)[1].lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    return None


def _seconds(value, card: int, name: str) -> float | None:
    """A time from a card, or None where it is absent."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"card {card} holds `{name}` = {value!r}; it must be a number of seconds")
    if value < 0:
        raise ValueError(f"card {card} starts or ends at {value} s; times count from 0")
    return float(value)


def parse(text: str) -> list[Card]:
    """The cards a ``references`` value holds, in panel order.

    Args:
        text: JSON, a list of ``{"file", "start", "end"}`` objects. Empty for no cards.

    Returns:
        One :class:`Card` per entry, numbered within its kind.

    Raises:
        ValueError: The text is not such a list, a card names no file or one of no kind read
            here, a time is not a number, or a kind holds more cards than it has sockets.
    """
    raw = str(text or "").strip()
    if not raw:
        return []
    if len(raw.encode("utf-8")) > MAX_SPEC_BYTES:
        raise ValueError(
            f"the reference list is over {MAX_SPEC_BYTES // 1024} KB, more than any set of cards "
            "the panel writes. Clear it on the node and add the files again"
        )
    try:
        entries = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(
            f"the reference list is not readable JSON ({error.msg} at character {error.pos}). "
            "Clear it on the node and add the files again"
        ) from None
    if not isinstance(entries, list):
        raise ValueError("the reference list must be a JSON list of cards, as `[{\"file\": ...}]`")
    counts = dict.fromkeys(KINDS, 0)
    cards = []
    for number, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict) or not isinstance(entry.get("file"), str) or not entry["file"].strip():
            raise ValueError(f"card {number} names no file. Remove it on the node or pick a file for it")
        label = entry["file"].strip()
        kind = kind_of(label)
        if kind is None:
            raise ValueError(
                f"card {number} names `{label}`, which is not a picture, clip or sound. Pick a file "
                f"ending in one of: {', '.join(EXTENSIONS)}"
            )
        counts[kind] += 1
        if counts[kind] > SLOTS[kind]:
            raise ValueError(
                f"card {number} is {kind} {counts[kind]}, past the {SLOTS[kind]} {kind} outputs the "
                "node has. Remove a card of that kind"
            )
        start = _seconds(entry.get("start"), number, "start") or 0.0
        end = _seconds(entry.get("end"), number, "end")
        if kind == "image":
            start, end = 0.0, None
        elif end is not None and end - start < MIN_SPAN:
            raise ValueError(
                f"card {number} ({label}) keeps {max(0.0, end - start):.3f} s; drag its handles "
                "apart so it keeps some of the file"
            )
        cards.append(Card(kind, label, start, end, counts[kind]))
    return cards


def resolve(label: str) -> str:
    """The file a card names, resolved inside a permitted read root.

    Args:
        label: The card's label, as ``cast/alice.png [input]``.

    Returns:
        The absolute path.

    Raises:
        PathNotAllowed: The file resolved outside every permitted read root.
        ValueError: No listed file carries that label any more.
    """
    chosen = str(label or "").strip()
    if sandbox.names_another_host(chosen):
        raise sandbox.PathNotAllowed(f"`{chosen}` names another machine. Pick a file on the node")
    found = file_listing.resolve(chosen, EXTENSIONS, file_listing.ROOTS)
    if found is None:
        raise ValueError(
            f"`{chosen}` is not in ComfyUI's input, output or temp folder any more. Pick it again "
            "on the node, or upload it again"
        )
    path = str(sandbox.resolve_read(found))
    if not os.path.isfile(path):
        raise ValueError(f"`{chosen}` is not a file. Pick another on the node")
    return path


def _natural_area(width: int, height: int, shape: float, mode: str) -> float:
    """The area a file covers at the target shape before any limit, by how it meets that shape."""
    if mode == sizing.FILL_AND_CROP:
        return min(width, height * shape) * min(height, width / shape)
    if mode == sizing.FIT_AND_PAD:
        return max(width, height * shape) * max(height, width / shape)
    return float(width * height)


def _snap(value: float, step: int) -> int:
    """The nearest whole step, at least one step and at most the canvas side."""
    snapped = int(round(value / step)) * step
    return max(step, min(snapped, (sizing.MAX_CANVAS_SIDE // step) * step))


def target_size(width: int, height: int, settings: Settings) -> tuple[int, int]:
    """The size one picture or clip is brought to.

    Args:
        width: The file's width in pixels.
        height: The file's height in pixels.
        settings: The size rule.

    Returns:
        ``(width, height)``, both whole steps of ``multiple_of``. With ``source``, no limit and a
        step of 1, the file's own size.
    """
    width, height = max(1, int(width)), max(1, int(height))
    if settings.aspect == "source" or settings.aspect not in ASPECTS:
        shape = width / height
    else:
        wide, high = resolution.parse_ratio(settings.aspect)
        shape = wide / high
    area = _natural_area(width, height, shape, settings.resize_mode)
    if settings.megapixels > 0:
        limit = float(settings.megapixels) * resolution.MEGAPIXEL
        area = limit if settings.scale_up else min(area, limit)
    step = max(1, int(settings.multiple_of))
    across = math.sqrt(area * shape)
    return _snap(across, step), _snap(across / shape, step)


def read_image(path: str, label: str, settings: Settings):
    """One picture at the size rule.

    Args:
        path: The file, already contained.
        label: Its label, named in a refusal.
        settings: The size rule.

    Returns:
        ``(IMAGE (1, H, W, 3), (source width, source height))``.

    Raises:
        ValueError: The file is not a picture, is damaged, or is larger than one picture may be.
    """
    import node_helpers
    from PIL import Image, ImageOps, UnidentifiedImageError

    from ..convert.tensors import pil2tensor

    try:
        with node_helpers.pillow(Image.open, path) as opened:
            width, height = opened.size
            if width * height > sizing.MAX_SOURCE_PIXELS:
                raise ValueError(
                    f"`{label}` is {width}x{height}, more than the "
                    f"{sizing.MAX_SOURCE_PIXELS // (1024 * 1024)} megapixels one picture may hold"
                )
            picture = node_helpers.pillow(ImageOps.exif_transpose, opened).convert("RGBA")
    except sizing.BOMB:
        raise ValueError(f"`{label}` declares more pixels than a picture may hold") from None
    except (UnidentifiedImageError, OSError, EOFError) as error:
        raise ValueError(f"`{label}` could not be read as a picture ({type(error).__name__})") from None
    source = picture.size
    target = target_size(*source, settings)
    fitted = sizing.fit(
        picture, target[0], target[1], settings.resize_mode, settings.interpolation, settings.align,
        settings.pad,
    )
    return pil2tensor(sizing.as_channels(fitted, "RGB")), source


def _span(start: float, end: float | None, length: float) -> tuple[float, float]:
    """``(start, end)`` held inside a file of ``length`` seconds."""
    if length <= 0:
        return start, end if end is not None else start
    first = min(max(0.0, start), max(0.0, length - MIN_SPAN))
    last = length if end is None else min(max(first + MIN_SPAN, end), length)
    return first, last


def read_video(path: str, card: Card, settings: Settings):
    """The kept span of one clip, every frame at the size rule, with its sound.

    Args:
        path: The file, already contained.
        card: The card, for its span and its label.
        settings: The size rule and the rate.

    Returns:
        ``(VIDEO, facts)``; facts holds the source size and rate, the size and rate read, the
        frame count and the span.

    Raises:
        DependencyError: PyAV is not installed.
        ValueError: The file holds no video stream, nothing in the span decodes, the span holds
            more frames than one read answers, or neither memory nor a scratch drive has room.
    """
    av = deps.require("av")
    import torch

    from ..convert.tensors import pil2tensor
    from ..image import scratch

    label = card.label
    try:
        source = reader.probe(path)
    except ValueError:
        raise ValueError(f"`{label}` holds no video stream, so there are no frames to read") from None
    if source.width <= 0 or source.height <= 0:
        raise ValueError(f"`{label}` reports no frame size; re-encode it and pick it again")
    start, end = _span(card.start, card.end, source.duration)
    rate = float(settings.frame_rate) if settings.frame_rate > 0 else float(source.fps)
    count = max(1, int(round((end - start) * rate)))
    if count > reader.MAX_FRAMES:
        longest = reader.MAX_FRAMES / rate
        raise ValueError(
            f"video {card.slot} ({label}) keeps {end - start:.2f} s, {count} frames at {rate:g} fps, "
            f"past the {reader.MAX_FRAMES} one clip may hold. Drag its handles to {longest:.1f} s or "
            "less, or lower frame_rate"
        )
    target = target_size(source.width, source.height, settings)
    sizing.check_canvas(target[0], target[1], "A reference frame", "Lower max_megapixels.")
    try:
        batch = scratch.allocate(
            (count, target[1], target[0], 3), node="Load References",
            advice="Trim the clip shorter, lower max_megapixels or lower frame_rate.",
        )
    except MemoryError as short:
        raise ValueError(str(short)) from short

    # The last frame brought to size, so a frame filling several slots is resampled once.
    held: list = [None, None]

    def plane(frame) -> torch.Tensor:
        if held[0] is not frame:
            fitted = sizing.fit(
                frame.to_image().convert("RGBA"), target[0], target[1], settings.resize_mode,
                settings.interpolation, settings.align, settings.pad,
            )
            held[0], held[1] = frame, pil2tensor(sizing.as_channels(fitted, "RGB"))[0]
        return held[1]

    filled = 0
    with av.open(path, mode="r", container_options=demux.OPTIONS) as container:
        stream = next((entry for entry in container.streams if entry.type == "video"), None)
        if stream is None:
            raise ValueError(f"`{label}` holds no video stream, so there are no frames to read")
        stream.thread_type = "AUTO"
        if start > 0 and stream.time_base:
            container.seek(int(start / stream.time_base), stream=stream, backward=True)
        step = 1.0 / source.fps
        previous = None
        previous_time = -math.inf
        try:
            for frame in container.decode(stream):
                when = float(frame.time) if frame.time is not None else previous_time + step
                while filled < count and start + filled / rate <= when:
                    slot_time = start + filled / rate
                    nearer = previous is not None and slot_time - previous_time < when - slot_time
                    batch[filled].copy_(plane(previous if nearer else frame))
                    scratch.trim(batch[filled])
                    filled += 1
                previous, previous_time = frame, when
                if filled >= count:
                    break
        except av.error.FFmpegError as error:
            logger.warning("video %d stopped decoding after %d frame(s): %s", card.slot, filled,
                           type(error).__name__)
        # Slots in the final frame's own interval are held from it; past that the file has ended.
        while (previous is not None and filled < count
               and start + filled / rate < min(end, previous_time + step)):
            batch[filled].copy_(plane(previous))
            filled += 1
    if filled == 0:
        raise ValueError(
            f"no frame between {start:.2f} s and {end:.2f} s of `{label}` could be decoded. The file "
            "may be truncated, or the span past its last frame"
        )
    images = batch[:filled]
    seconds = filled / rate
    audio = reader.audio_span(path, start, seconds) if source.has_audio else None
    facts = {
        "source": (source.width, source.height),
        "size": target,
        "source_fps": float(source.fps),
        "fps": rate,
        "frames": filled,
        "start": start,
        "end": start + seconds,
        "sound": audio is not None,
    }
    return reader.to_video(images, rate, audio, source.bit_depth), facts


def read_audio(path: str, card: Card):
    """The kept span of one sound.

    Args:
        path: The file, already contained.
        card: The card, for its span and its label.

    Returns:
        ``(AUDIO, facts)``; facts holds the span, the rate and the channel count.

    Raises:
        DependencyError: PyAV is not installed.
        ValueError: The file holds no sound in the span.
    """
    length = reader.audio_length(path)
    start, end = _span(card.start, card.end, length)
    if length <= 0 and card.end is None:
        end = start + MAX_AUDIO_SECONDS
    if end - start > MAX_AUDIO_SECONDS:
        raise ValueError(
            f"audio {card.slot} ({card.label}) keeps {(end - start) / 60:.1f} minutes, past the "
            f"{MAX_AUDIO_SECONDS // 60} one sound may hold. Drag its handles closer together"
        )
    audio = reader.audio_span(path, start, end - start)
    if audio is None:
        raise ValueError(
            f"audio {card.slot} ({card.label}) holds no sound that could be decoded"
            + (f" from {start:.2f} s" if start > 0 else "")
        )
    samples = int(audio["waveform"].shape[-1])
    rate = int(audio["sample_rate"])
    facts = {
        "start": start,
        "end": start + samples / max(1, rate),
        "sample_rate": rate,
        "channels": int(audio["waveform"].shape[1]),
    }
    return audio, facts
