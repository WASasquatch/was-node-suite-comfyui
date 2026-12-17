"""A video file's frames decoded one window at a time, indexed like a ``(frames, height, width, 3)`` uint8 batch.

Windows are sized from free memory; a clip that fits is decoded whole, once.
"""

from __future__ import annotations

import bisect
from fractions import Fraction

import torch

from .. import log
from ..image import scratch
from . import demux

__all__ = ["MINIMUM_BLOCK", "Sections", "open_sections"]

logger = log.get_logger("media.sections")

#: Fewest frames one steadying block of a sectioned clip holds.
MINIMUM_BLOCK = 16

#: Share of a frame interval a timestamp may sit off the frame grid and still count as on it.
GRID_TOLERANCE = 0.5


class Sections:
    """The frames of one video file, decoded a window at a time; indexed by an int or a step-1 slice.

    Attributes:
        shape: ``(frames, height, width, 3)``.
        block: Frames each steadying block holds, or ``None`` where the whole clip is one window.
        window: Frames one window holds.
    """

    ndim = 4
    dtype = torch.uint8
    device = torch.device("cpu")

    def __init__(self, path: str, times: list, keys: list, time_base, size, block, window: int):
        self.path = path
        self.times = times
        self.keys = keys
        self.time_base = time_base
        self.shape = torch.Size((len(times), int(size[1]), int(size[0]), 3))
        self.block = block
        self.window = int(window)
        self.first = 0
        self.held = None
        self.position = {stamp: index for index, stamp in enumerate(times)}

    def __len__(self) -> int:
        return int(self.shape[0])

    def __getitem__(self, key):
        rest = ()
        if isinstance(key, tuple):
            key, rest = key[0], key[1:]
        count = len(self)
        if isinstance(key, int):
            index = key + count if key < 0 else key
            if not 0 <= index < count:
                raise IndexError(f"frame {key} is outside a clip of {count}")
            start, stop, single = index, index + 1, True
        elif isinstance(key, slice):
            start, stop, step = key.indices(count)
            if step != 1:
                raise IndexError("a sectioned clip is read in runs of neighbouring frames")
            single = False
        else:
            raise TypeError(f"a sectioned clip is indexed by an int or a slice, not {type(key).__name__}")
        if stop <= start:
            picked = torch.empty((0,) + tuple(self.shape[1:]), dtype=self.dtype)
        else:
            self._cover(start, stop)
            picked = self.held[start - self.first:stop - self.first]
            if single:
                picked = picked[0]
        if rest:
            picked = picked[(slice(None),) + rest] if not single else picked[rest]
        return picked

    def _cover(self, start: int, stop: int) -> None:
        """Decode a window holding frames ``start`` to ``stop`` where the one held does not."""
        if self.held is not None and self.first <= start and stop <= self.first + int(self.held.shape[0]):
            return
        count = len(self)
        # A window opens one steadying block before the block holding the first frame asked for.
        if self.block:
            first = max(0, (start // self.block - 1) * self.block)
        else:
            first = 0
        last = min(count, max(first + self.window, stop))
        first = min(first, start)
        self.held = None
        self.held = self._decode(first, last)
        self.first = first

    def _decode(self, first: int, last: int) -> torch.Tensor:
        """Frames ``first`` to ``last`` of the clip, seeking to the keyframe before ``first``."""
        import av

        wanted = last - first
        out = scratch.allocate(
            (wanted,) + tuple(self.shape[1:]), torch.uint8,
            advice="A shorter clip, or the clip at a smaller size, also fits it.",
        )
        filled = [False] * wanted
        opening = self.times[first]
        closing = self.times[last - 1]
        seek_at = bisect.bisect_right(self.keys, opening) - 1
        while True:
            key = self.keys[max(seek_at, 0)]
            with av.open(self.path, mode="r", container_options=demux.OPTIONS) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                container.seek(int(key), stream=stream, backward=True, any_frame=False)
                for frame in container.decode(stream):
                    if frame.pts is None or frame.pts < opening:
                        continue
                    if frame.pts > closing:
                        break
                    index = self.position.get(frame.pts)
                    if index is None:
                        continue
                    slot = index - first
                    out[slot] = torch.from_numpy(frame.to_ndarray(format="rgb24"))
                    filled[slot] = True
            missing = wanted - sum(filled)
            if not missing:
                return out
            if seek_at <= 0:
                break
            # Frames that depend on an earlier keyframe decode only from that one.
            seek_at -= 1
        for slot, done in enumerate(filled):
            if not done:
                out[slot] = out[slot - 1] if slot > 0 else 0
        logger.warning("%d frame(s) of %s did not decode and repeat the frame before", missing, self.path)
        return out


def open_sections(video, block_ahead: int):
    """A VIDEO's frames as :class:`Sections`, with its rate, or ``None`` for a video it cannot read.

    Args:
        video: A ``VIDEO``; only an 8-bit, unrotated, uncropped file on disk is read.
        block_ahead: Frames a steadying block's backward pass reads past its end.

    Returns:
        ``(sections, rate, (start_seconds, seconds))`` or ``None``.
    """
    from comfy_api.latest import InputImpl

    if not isinstance(video, InputImpl.VideoFromFile):
        return None
    path = video.get_stream_source()
    if not isinstance(path, str) or getattr(video, "_VideoFromFile__crop", None) is not None:
        return None
    if int(getattr(video, "get_bit_depth", lambda: 8)()) > 8:
        return None
    start_time, duration = video.get_active_trim_window()
    import av

    with av.open(path, mode="r", container_options=demux.OPTIONS) as container:
        stream = container.streams.video[0]
        time_base = stream.time_base
        rate = Fraction(stream.average_rate or 24)
        width, height = int(stream.codec_context.width), int(stream.codec_context.height)
        stamps, keys = [], []
        for packet in container.demux(stream):
            if packet.pts is None:
                if packet.size:
                    return None
                continue
            stamps.append(int(packet.pts))
            if packet.is_keyframe:
                keys.append(int(packet.pts))
        if not stamps or not keys or time_base is None:
            return None
        container.seek(min(keys), stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            if getattr(frame, "rotation", 0):
                return None
            break
    stamps.sort()
    keys.sort()
    interval = 1.0 / float(rate) if rate else 0.0
    slack = GRID_TOLERANCE * interval
    seconds = [float(stamp * time_base) for stamp in stamps]
    origin = seconds[0]
    first = bisect.bisect_left(seconds, origin + float(start_time) - slack)
    stop = len(seconds)
    if duration and duration > 0:
        stop = bisect.bisect_left(seconds, origin + float(start_time) + float(duration) - slack)
    times = stamps[first:stop]
    if not times:
        return None
    frame_bytes = width * height * 3
    room = int(scratch.available_memory() * scratch.MEMORY_SHARE)
    if len(times) * frame_bytes <= room:
        block, window = None, len(times)
    else:
        block = max(MINIMUM_BLOCK, (room // frame_bytes - block_ahead) // 2)
        window = min(len(times), 2 * block + block_ahead)
        logger.info(
            "%s is read in windows of %d frame(s) of %d, as %s of memory holds fewer than all of them",
            path, window, len(times), scratch.spelled(room),
        )
    return Sections(path, times, keys, time_base, (width, height), block, window), rate, (
        seconds[first] - origin, len(times) / float(rate),
    )
