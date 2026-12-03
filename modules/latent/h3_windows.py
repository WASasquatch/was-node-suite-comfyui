"""Context windows over one long MiniMax H3 clip, and the prompt each window takes.

Lengths are frames at 24 fps unless named latents. Windows follow ComfyUI's static schedule.
"""

from __future__ import annotations

from typing import NamedTuple

from . import h3_extend

__all__ = [
    "HANDOVER", "Plan", "Window", "frames_in", "handover_weights", "join_shift", "moved_starts",
    "moving_joins", "own_slots", "plan", "region", "spans_of", "windowed",
]

#: The fuse that gives every shared frame to the earlier window alone.
HANDOVER = "handover"

#: Latents in one block of the video latent. A window starts on a block.
BLOCK = 5

#: Frames each latent of a block covers after its first, which covers one.
LATENT_FRAMES = 4

#: The weight a window's output takes on frames an earlier window owns.
YIELDED = 1e-6

#: How far past one prompt a window the search for an ordering goes.
SLOT_SEARCH = 4

#: The least share of a window a second prompt covers before the two are blended.
BLEND_FLOOR = 0.1

#: The step a blend's lean is rounded to, so like windows share one conditioning.
BLEND_STEP = 0.05


class Window(NamedTuple):
    """One context window.

    Attributes:
        number: Its place, from 1.
        first: Its first latent.
        last: Its last latent.
        start: Its first frame.
        end: One past its last frame.
        row: The prompt it takes, from 0.
        second: A prompt blended into it, from 0, or -1.
        mix: How far it leans toward ``second``, 0 to 1.
        cut: Frames into the window its prompt cuts to its own scene at, or 0.
    """

    number: int
    first: int
    last: int
    start: int
    end: int
    row: int
    second: int = -1
    mix: float = 0.0
    cut: int = 0

    @property
    def key(self) -> tuple:
        """What its conditioning is made from: ``(row, second, mix, cut)``."""
        return (self.row, self.second, self.mix, self.cut)


class Plan(NamedTuple):
    """Where every window sits and what it is prompted with.

    Attributes:
        frames: Frames in the whole clip.
        latents: Video latents in the whole clip.
        length: Latents in a window.
        overlap: Latents two neighbouring windows share.
        windows: The windows, in order.
        spans: ``(start, end)`` frames of each prompt, in order.
        slots: The :attr:`Window.key` at each place of the conditioning list.
    """

    frames: int
    latents: int
    length: int
    overlap: int
    windows: list
    spans: list
    slots: list


def frames_in(latents: int) -> int:
    """Frames a count of video latents covers, counted from the start of a block."""
    whole, rest = divmod(max(0, int(latents)), BLOCK)
    return whole * h3_extend.CLIP_FRAMES + (1 + (rest - 1) * LATENT_FRAMES if rest else 0)


def region(first: int, last: int, total: int, count: int) -> int:
    """The place in a list of ``count`` prompts a window takes, by where its centre sits."""
    return min(max(int((first + last) / (2 * total) * count), 0), count - 1)


def handover_weights(length: int, idxs=(), handler=None, context_overlap: int = 0, **_) -> list[float]:
    """Fuse weights for one window: nothing on the frames it shares with the window before.

    Args:
        length: Latents in the window.
        idxs: The latents it covers, in order.
        handler: The context handler, for the window length and overlap of the video.
        context_overlap: Latents this window shares with a neighbour.

    Returns:
        One weight a latent: :data:`YIELDED` over the shared opening, 1 elsewhere.
    """
    weights = [1.0] * int(length)
    first = min(idxs) if len(idxs) else 0
    if first <= 0:
        return weights
    shared = int(context_overlap)
    if handler is not None and int(length) == int(getattr(handler, "context_length", 0)):
        # The last window is moved back to fit, and shares more than the overlap.
        step = max(1, int(length) - int(handler.context_overlap))
        shared = ((first - 1) // step) * step + int(length) - first
    for index in range(max(0, min(int(length) - 1, shared))):
        weights[index] = YIELDED
    return weights


def spans_of(durations: list[int], frames: int) -> list[tuple[int, int]]:
    """Each prompt's frames, the durations scaled to fill the clip.

    Args:
        durations: Frames each prompt asks for, in order.
        frames: Frames in the whole clip.

    Returns:
        One ``(start, end)`` pair a prompt, end exclusive, the last ending on ``frames``.
    """
    asked = sum(max(1, int(each)) for each in durations)
    spans, passed = [], 0
    for index, each in enumerate(durations):
        start = round(passed / asked * frames)
        passed += max(1, int(each))
        end = frames if index == len(durations) - 1 else round(passed / asked * frames)
        spans.append((start, end))
    return spans


def _starts(latents: int, length: int, overlap: int) -> list[int]:
    if latents <= length:
        return [0]
    starts = []
    for start in range(0, latents, length - overlap):
        if start + length >= latents:
            starts.append(latents - length)
            break
        starts.append(start)
    return starts


def join_shift(step: int, stride: int) -> int:
    """How many latents the joins move at ``step``: whole blocks below ``stride``, 0 at step 0."""
    # Each step halves the gaps the steps before it left, so a few steps spread the joins evenly.
    fraction, half, index = 0.0, 0.5, max(0, int(step))
    while index:
        if index & 1:
            fraction += half
        index >>= 1
        half /= 2
    return BLOCK * int(fraction * max(0, int(stride)) / BLOCK)


def moved_starts(latents: int, length: int, overlap: int, shift: int) -> list[int]:
    """Window starts with every join after the first window moved ``shift`` latents later.

    Args:
        latents: Video latents in the clip.
        length: Latents in one window.
        overlap: Latents neighbouring windows share.
        shift: Latents the joins move, a whole number of blocks; 0 gives the static layout.

    Returns:
        Starts in order. Every window is ``length`` long, the first at 0, the last ending the clip.
    """
    if latents <= length or shift <= 0:
        return _starts(latents, length, overlap)
    starts = [0] + list(range(int(shift), latents - length, length - overlap)) + [latents - length]
    return sorted(set(starts))


def moving_joins(num_frames: int, handler, model_options=None) -> list[list[int]]:
    """A context schedule whose joins fall on different latents each step.

    Args:
        num_frames: Video latents in the clip.
        handler: The context handler: its window length, overlap and current step.
        model_options: Unused.

    Returns:
        One list of latents a window.
    """
    length, overlap = int(handler.context_length), int(handler.context_overlap)
    shift = join_shift(getattr(handler, "_step", 0), length - overlap)
    return [list(range(start, start + min(length, num_frames)))
            for start in moved_starts(int(num_frames), length, overlap, shift)]


def _slots(windows: list[Window], latents: int) -> list[tuple]:
    """The shortest prompt order whose region split gives every window its own conditioning.

    Raises:
        ValueError: No order within the search does.
    """
    if len({window.key for window in windows}) == 1:
        return [windows[0].key]
    for count in range(2, len(windows) * SLOT_SEARCH + 2):
        held: dict[int, tuple] = {}
        for window in windows:
            place = region(window.first, window.last, latents, count)
            if held.setdefault(place, window.key) != window.key:
                break
        else:
            filled = sorted(held)
            return [held[min(filled, key=lambda place: abs(place - each))] for each in range(count)]
    raise ValueError(
        "these windows overlap too closely for each to take its own prompt. Lower "
        "context_overlap, or raise context_length.")


def own_slots(windows: list[Window], latents: int) -> list[int]:
    """A conditioning order that gives every window a conditioning of its own.

    Args:
        windows: The windows, in order.
        latents: Video latents in the whole clip.

    Returns:
        The window, from 0, whose conditioning sits at each place of the list.

    Raises:
        ValueError: No order gives each window its own place.
    """
    numbered = [window._replace(row=index, second=-1, mix=0.0, cut=0) for index, window in enumerate(windows)]
    return [key[0] for key in _slots(numbered, latents)]


def windowed(model, context_length: int, context_overlap: int, fuse_method: str, freenoise: bool,
             moving: bool = False, node: str = ""):
    """A model with ComfyUI's MiniMax H3 context windows set, its conditioning split across them.

    Args:
        model: The ``ModelPatcher``.
        context_length: Frames in a window.
        context_overlap: Frames neighbouring windows share.
        fuse_method: :data:`HANDOVER` or one of ComfyUI's fuse methods.
        freenoise: Repeat the starting noise across windows.
        moving: The joins fall on different latents each step sampled together.
        node: The display name of the node asking, for the message.

    Returns:
        The patched clone.

    Raises:
        ValueError: This ComfyUI has no MiniMax H3 context windows.
    """
    try:
        from comfy_extras import nodes_context_windows as core
    except Exception:
        core = None
    maker = getattr(core, "MiniMaxH3ContextWindowsNode", None)
    if maker is None:
        raise ValueError(
            f"{node} needs ComfyUI's MiniMax H3 Context Windows node, which this ComfyUI "
            "does not have. Update ComfyUI.")
    own = fuse_method == HANDOVER
    patched = maker.execute(model, int(context_length), int(context_overlap), "flat" if own else fuse_method,
                            bool(freenoise), split_conds_to_windows=True).args[0]
    if own or moving:
        import comfy.context_windows

        handler = patched.model_options["context_handler"]
        if own:
            handler.fuse_method = comfy.context_windows.ContextFuseMethod(HANDOVER, handover_weights)
        if moving:
            handler.context_schedule = comfy.context_windows.ContextSchedule("was_h3_moving_joins", moving_joins)
    return patched


def plan(durations: list[int], context_length: int, context_overlap: int, blend: bool = False,
         cut_rows=(), held: int = 0) -> Plan:
    """Lay windows over a clip and give each the prompt playing at its centre.

    Args:
        durations: Frames each prompt runs for, in order.
        context_length: Frames in a window, snapped down onto ``17n + 5``.
        context_overlap: Frames neighbouring windows share, snapped down onto ``17n + 5``.
        blend: Lean a window that spans two prompts toward the second by the share of its
            frames that prompt covers.
        cut_rows: Prompts, from 0, that open on a cut. The first window taking one cuts to it
            where the prompt starts, and never before the frames it shares with the window
            before.
        held: Frames of the window before that a window keeps, at least the overlap.

    Returns:
        The layout.

    Raises:
        ValueError: There is no prompt, or no prompt order suits the windows.
    """
    if not durations:
        raise ValueError("there is no prompt to lay over the windows. Write at least one.")
    frames = h3_extend.snap_clip(sum(max(1, int(each)) for each in durations))
    latents = h3_extend.tokens_for(frames)
    length = h3_extend.tokens_for(int(context_length))
    overlap = min(h3_extend.tokens_for(int(context_overlap)), length - h3_extend.CLIP_TOKENS)
    spans = spans_of(durations, frames)
    windows = []
    for number, first in enumerate(_starts(latents, length, overlap), start=1):
        last = min(latents, first + length) - 1
        start, end = frames_in(first), frames_in(last + 1)
        centre = (start + end) / 2
        row = next((index for index, (begin, finish) in enumerate(spans) if begin <= centre < finish),
                   len(spans) - 1)
        second, mix, cut = -1, 0.0, 0
        if windows and row != windows[-1].row and row in cut_rows:
            cut = max(int(held), frames_in(overlap), spans[row][0] - start)
        if blend and not cut:
            shares = [max(0, min(end, finish) - max(start, begin)) for begin, finish in spans]
            other = max((index for index in range(len(spans)) if index != row),
                        key=lambda index: shares[index], default=-1)
            if other >= 0 and shares[other] >= BLEND_FLOOR * (end - start):
                lean = shares[other] / (shares[other] + shares[row])
                second, mix = other, round(round(lean / BLEND_STEP) * BLEND_STEP, 2)
        windows.append(Window(number, first, last, start, end, row, second if mix > 0 else -1, mix, cut))
    return Plan(frames, latents, length, overlap, windows, spans, _slots(windows, latents))
