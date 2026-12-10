"""What a reference card draws for one listed file: its size, length, a filmstrip and a waveform.

Route:
    ``GET /was/interface/api/media_card?label=<label>&tiles=<count>&height=<pixels>``

Returns:
    JSON with ``kind``, ``width``, ``height``, ``duration``, ``fps``, ``frames``, ``has_audio``,
    ``sample_rate``, ``peaks`` (0 to 1, one per bin) and ``strip`` (a JPEG data URL of ``tiles``
    frames side by side). Fields a kind lacks are absent. 204 for a label naming no listed file.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import threading
from collections import OrderedDict

from .. import log
from ..image.sizing import MAX_SOURCE_PIXELS
from ..media import demux, references
from ..util import file_listing, sandbox
from .channel import NO_STORE

__all__ = ["ROUTE", "card", "register_routes"]

logger = log.get_logger("interface.media_card")

ROUTE = "/was/interface/api/media_card"

#: Frames a filmstrip holds: the default and the bounds a request is held to.
DEFAULT_TILES = 10
MAX_TILES = 24

#: Pixels tall a filmstrip frame is drawn: the default and the bounds.
DEFAULT_HEIGHT = 72
MIN_HEIGHT = 32
MAX_HEIGHT = 160

#: Bins a waveform is summed into, and the rate it is decoded at.
PEAK_BINS = 480
PEAK_RATE = 4000

#: Most seconds of sound a waveform is drawn from; a longer file draws its first hour.
PEAK_SECONDS = 3600

#: Answers held, and bytes of them.
MAX_ENTRIES = 128
MAX_BYTES = 24 * 1024 * 1024

#: Files read at once, each on a worker thread.
READERS = 2

CACHED = {"Cache-Control": "private, max-age=86400"}

_lock = threading.Lock()
_cache: OrderedDict[tuple, bytes] = OrderedDict()
_held = 0
_registered = False


def _peaks(av, path: str, duration: float) -> list[float]:
    """The loudest sample of each bin across a file's first audio stream, scaled to its loudest."""
    import numpy as np

    with av.open(path, mode="r", container_options=demux.OPTIONS) as container:
        stream = next((entry for entry in container.streams.audio if entry.codec_context is not None), None)
        if stream is None:
            return []
        span = min(duration if duration > 0 else PEAK_SECONDS, PEAK_SECONDS)
        total = max(1, int(span * PEAK_RATE))
        bins = np.zeros(PEAK_BINS, dtype=np.float32)
        resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=PEAK_RATE)
        read = 0
        try:
            for frame in container.decode(stream):
                for block in resampler.resample(frame):
                    samples = np.abs(block.to_ndarray().reshape(-1))
                    if not samples.size:
                        continue
                    keep = samples[: max(0, total - read)]
                    if keep.size:
                        where = ((read + np.arange(keep.size)) * PEAK_BINS // total).clip(0, PEAK_BINS - 1)
                        starts = np.flatnonzero(np.diff(where, prepend=-1))
                        loudest = np.maximum.reduceat(keep, starts)
                        np.maximum(bins[where[starts]], loudest, out=loudest)
                        bins[where[starts]] = loudest
                    read += samples.size
                if read >= total:
                    break
        except av.error.FFmpegError as error:
            logger.debug("%s stopped reading sound early (%s)", ROUTE, type(error).__name__)
    loudest = float(bins.max()) if bins.size else 0.0
    if loudest <= 0:
        return [0.0] * PEAK_BINS
    return [round(float(value) / loudest, 3) for value in bins]


def _strip(av, path: str, source, tiles: int, height: int) -> str:
    """``tiles`` frames spread across a clip, side by side, as a JPEG data URL."""
    from PIL import Image

    width = max(8, int(round(height * source.width / max(1, source.height))))
    sheet = Image.new("RGB", (width * tiles, height))
    with av.open(path, mode="r", container_options=demux.OPTIONS) as container:
        stream = next((entry for entry in container.streams if entry.type == "video"), None)
        if stream is None:
            return ""
        stream.thread_type = "AUTO"
        duration = max(source.duration, 1e-3)
        for index in range(tiles):
            wanted = (index + 0.5) * duration / tiles
            try:
                if stream.time_base:
                    container.seek(int(wanted / stream.time_base), stream=stream, backward=True)
                chosen = None
                for frame in container.decode(stream):
                    chosen = frame
                    if frame.time is None or float(frame.time) >= wanted - 0.5 / max(1.0, source.fps):
                        break
            except av.error.FFmpegError:
                chosen = None
            if chosen is None:
                continue
            picture = chosen.to_image()
            picture.thumbnail((width * 4, height * 4))
            sheet.paste(picture.resize((width, height), Image.Resampling.BILINEAR), (index * width, 0))
    buffer = io.BytesIO()
    sheet.save(buffer, format="JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _describe(path: str, kind: str, tiles: int, height: int) -> dict:
    """The facts and pictures one file's card draws."""
    answer: dict = {"kind": kind}
    if kind == "image":
        from PIL import Image

        with Image.open(path) as opened:
            width, high = opened.size
            orientation = opened.getexif().get(0x0112, 1)
        if orientation in (5, 6, 7, 8):
            width, high = high, width
        answer.update(width=int(width), height=int(high))
        return answer

    from .. import deps
    from ..media import reader

    av = deps.require("av")
    if kind == "video":
        source = reader.probe(path)
        if source.width * source.height > MAX_SOURCE_PIXELS:
            raise ValueError("the frames are larger than a picture may be drawn from")
        answer.update(
            width=source.width, height=source.height, duration=round(source.duration, 4),
            fps=round(source.fps, 4), frames=source.frame_count, has_audio=source.has_audio,
            strip=_strip(av, path, source, tiles, height), tiles=tiles,
        )
        if source.has_audio:
            answer["peaks"] = _peaks(av, path, source.duration)
        return answer

    length = reader.audio_length(path)
    with av.open(path, mode="r", container_options=demux.OPTIONS) as container:
        stream = next((entry for entry in container.streams.audio if entry.codec_context is not None), None)
        if stream is None:
            raise ValueError("there is no sound stream")
        answer.update(sample_rate=int(stream.sample_rate or 0), channels=int(stream.channels or 0))
    answer.update(duration=round(length, 4), peaks=_peaks(av, path, length))
    return answer


def card(label: str, tiles: int = DEFAULT_TILES, height: int = DEFAULT_HEIGHT) -> tuple[bytes, str] | None:
    """The JSON one label's card draws, and its etag.

    Never raises.

    Args:
        label: A label the file listing offers, as ``takes/shot_03.mp4 [input]``.
        tiles: Frames in a clip's filmstrip, held to the bounds.
        height: Pixels tall each filmstrip frame is, held to the bounds.

    Returns:
        ``(JSON bytes, etag)``, or None where the label names no listed picture, clip or sound,
        or the file cannot be read.
    """
    global _held
    tiles = max(1, min(MAX_TILES, int(tiles or DEFAULT_TILES)))
    height = max(MIN_HEIGHT, min(MAX_HEIGHT, int(height or DEFAULT_HEIGHT)))
    try:
        entry = file_listing.find(label, references.EXTENSIONS, file_listing.ROOTS)
        if entry is None:
            return None
        kind = references.kind_of(entry.label)
        path = str(sandbox.resolve_read(entry.path))
        if kind is None or not os.path.isfile(path):
            return None
        stat = os.stat(path)
        key = (entry.label, tiles, height, int(stat.st_mtime_ns), int(stat.st_size))
        etag = '"' + hashlib.sha1(repr(key).encode("utf-8")).hexdigest()[:20] + '"'
        with _lock:
            held = _cache.get(key)
            if held is not None:
                _cache.move_to_end(key)
                return held, etag
        facts = _describe(path, kind, tiles, height)
        facts = {name: value for name, value in facts.items()
                 if not (isinstance(value, float) and not math.isfinite(value))}
        body = json.dumps(facts, separators=(",", ":")).encode("utf-8")
        with _lock:
            _cache[key] = body
            _held += len(body)
            while _cache and (len(_cache) > MAX_ENTRIES or _held > MAX_BYTES):
                _, dropped = _cache.popitem(last=False)
                _held -= len(dropped)
        return body, etag
    except Exception as error:
        logger.debug("%s could not read %r (%s)", ROUTE, label, type(error).__name__)
        return None


def register_routes() -> bool:
    """Register the route serving reference cards.

    Returns:
        True when the route was registered. False when it was registered already, or when the
        server could not be reached, in which case a card draws its file's name alone.
    """
    global _registered
    if _registered:
        return False
    try:
        import asyncio

        from aiohttp import web
        from server import PromptServer

        gate = asyncio.Semaphore(READERS)

        @PromptServer.instance.routes.get(ROUTE)
        async def get_media_card(request):
            try:
                tiles = int(request.query.get("tiles", DEFAULT_TILES))
                height = int(request.query.get("height", DEFAULT_HEIGHT))
            except (TypeError, ValueError):
                tiles, height = DEFAULT_TILES, DEFAULT_HEIGHT
            async with gate:
                answer = await asyncio.to_thread(card, request.query.get("label", ""), tiles, height)
            if answer is None:
                return web.Response(status=204, headers={**NO_STORE, "X-WAS-Refusal": "nothing to draw"})
            body, etag = answer
            headers = {**CACHED, "ETag": etag}
            if request.headers.get("If-None-Match") == etag:
                return web.Response(status=304, headers=headers)
            return web.Response(body=body, content_type="application/json", headers=headers)

    except Exception as error:
        logger.warning(
            "%s was not registered (%s), so reference cards draw file names without pictures",
            ROUTE, type(error).__name__,
        )
        return False
    _registered = True
    return True
