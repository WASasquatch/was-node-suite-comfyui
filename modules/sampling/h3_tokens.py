"""Count the packed sequence a MiniMax H3 run attends over, before sampling and while it samples.

Counts are rows of core's ``PackedLayout``, one per token. Memory figures are bytes.
"""

from __future__ import annotations

import inspect
import threading
from dataclasses import dataclass

from .. import log

__all__ = [
    "KEY",
    "LIVE_EVENT",
    "NAMES",
    "Count",
    "Meter",
    "Width",
    "apply",
    "count",
    "largest",
    "readable",
    "report",
    "width_of",
]

logger = log.get_logger("modules.sampling.h3_tokens")

#: What the key a meter's wrappers are filed under on a model opens with, the node id after it.
KEY = "was_h3_tokens"

#: The socket event sent each time a node's report moves on.
LIVE_EVENT = "was.h3_tokens.live"

#: Core's segment kinds in the order the panel draws them, each with the name it is drawn under.
NAMES = {
    "text": "text",
    "cond": "keyframes",
    "cond_audio": "keyframe sound",
    "ref_img": "references",
    "ref_audio": "reference sound",
    "audio": "sound",
    "video": "video",
}

#: What the target segment is called for a latent with no sound stream.
PICTURE = "image"

#: The prefix core files each optional layout argument under in a conditioning entry.
CONDITIONING_PREFIX = "minimax_"

#: Conditioning entries that add rows to the sequence, by the layout argument each one feeds.
LAYOUT_ENTRIES = ("keyframes", "refs", "frame_count")

#: Layout arguments read from the latent rather than from the conditioning.
SHAPE_ARGUMENTS = ("self", "text_len", "latent_t", "latent_h", "latent_w", "audio_t")

#: Where a report stands: counted before sampling, sampling now, or sampled.
COUNTED, SAMPLING, SAMPLED = 0, 1, 2


@dataclass(frozen=True)
class Count:
    """One packed sequence, counted.

    Attributes:
        total: Tokens in the sequence.
        rows: ``(kind, tokens, blocks)`` per segment kind present, in :data:`NAMES` order.
        frames: Latent frames of the target.
        grid: ``(rows, columns)`` of patches in one target frame.
        sound: True when the target carries a sound stream.
    """

    total: int
    rows: tuple
    frames: int
    grid: tuple
    sound: bool


@dataclass(frozen=True)
class Width:
    """How wide one token of the sequence is.

    Attributes:
        values: Values one token holds.
        bytes: Bytes one value takes.
    """

    values: int
    bytes: int

    def of(self, tokens: int) -> int:
        """Bytes one copy of a sequence takes.

        Args:
            tokens: Tokens in the sequence.

        Returns:
            The byte count.
        """
        return int(tokens) * self.values * self.bytes


@dataclass
class Meter:
    """One node's record of the sequences a model was sampled with.

    Attributes:
        node_id: The node the record is filed under.
        planned: The largest sequence counted before sampling.
        width: The width of one token.
        positive: Tokens in the positive prompt's longest sequence.
        negative: Tokens in the negative prompt's longest sequence, or None with none wired.
        entries: How many conditioning entries the positive prompt holds.
        prompt: The prompt the record belongs to.
        state: :data:`COUNTED`, :data:`SAMPLING` or :data:`SAMPLED`.
        passes: Model calls counted in this prompt.
        last: The sequence of the latest model call, or None.
        peak: The largest sequence a model call ran, or None.
        peak_bytes: The most working memory one model call took, or 0 when none was measured.
        where: Words placing the latest call in its run.
    """

    node_id: str | None
    planned: Count
    width: Width
    positive: int = 0
    negative: int | None = None
    entries: int = 1
    prompt: str | None = None
    state: int = COUNTED
    passes: int = 0
    last: Count | None = None
    peak: Count | None = None
    peak_bytes: int = 0
    where: str = ""


def split(samples) -> tuple:
    """A latent as its video and the length of its sound.

    Args:
        samples: A ``LATENT`` dict.

    Returns:
        ``(video, audio_t)``, ``audio_t`` 0 for a latent with no sound stream.

    Raises:
        ValueError: The video is not shaped ``[batch, channels, frames, height, width]``.
    """
    latent = samples["samples"]
    video, audio_t = latent, 0
    if getattr(latent, "is_nested", False):
        video, audio = latent.unbind()[:2]
        audio_t = int(audio.shape[-1])
    if video.ndim != 5:
        raise ValueError(
            "H3 Token Counter reads a MiniMax H3 latent shaped [batch, channels, frames, height, "
            f"width]. This one is {tuple(video.shape)}. Wire the latent the sampler takes."
        )
    return video, audio_t


def _layout(text_len: int, video, audio_t: int, entry: dict):
    """Core's layout for one conditioning entry over one latent."""
    from comfy.ldm.minimax.model import PackedLayout

    accepted = inspect.signature(PackedLayout.__init__).parameters
    unread = [name for name in LAYOUT_ENTRIES
              if name not in accepted and entry.get(CONDITIONING_PREFIX + name) is not None]
    if unread:
        raise ValueError(
            f"H3 Token Counter cannot count this prompt: it carries {', '.join(unread)}, which this "
            "ComfyUI's MiniMax H3 layout does not take. Update ComfyUI."
        )
    extra = {}
    for name in accepted:
        if name in SHAPE_ARGUMENTS:
            continue
        value = entry.get(CONDITIONING_PREFIX + name)
        if value is not None:
            extra[name] = value
    # Both sides are rounded up to whole 2x2 patches.
    height = (int(video.shape[3]) + 1) // 2 * 2
    width = (int(video.shape[4]) + 1) // 2 * 2
    return PackedLayout(int(text_len), int(video.shape[2]), height, width, int(audio_t), **extra)


def tally(layout, frames: int, grid: tuple, sound: bool) -> Count:
    """A layout's segments added up by kind.

    Args:
        layout: A core ``PackedLayout``.
        frames: Latent frames of the target.
        grid: ``(rows, columns)`` of patches in one target frame.
        sound: True when the target carries a sound stream.

    Returns:
        The count.
    """
    tokens: dict = {}
    blocks: dict = {}
    for start, stop, kind in layout.segments:
        tokens[kind] = tokens.get(kind, 0) + int(stop - start)
        blocks[kind] = blocks.get(kind, 0) + 1
    known = [kind for kind in NAMES if kind in tokens]
    other = [kind for kind in tokens if kind not in NAMES]
    rows = tuple((kind, tokens[kind], blocks[kind]) for kind in known + other)
    return Count(int(layout.seq_len), rows, int(frames), tuple(grid), bool(sound))


def count(samples, conditioning) -> list:
    """Every sequence a conditioning runs over a latent, one per entry.

    Args:
        samples: The ``LATENT`` that will be sampled.
        conditioning: A ``CONDITIONING`` list.

    Returns:
        One :class:`Count` per conditioning entry, in order.

    Raises:
        ValueError: The latent is not an H3 latent, the conditioning is empty, or it carries rows
            this ComfyUI's layout does not take.
    """
    video, audio_t = split(samples)
    if not conditioning:
        raise ValueError("H3 Token Counter was handed an empty conditioning. Wire the prompt the sampler takes.")
    grid = ((int(video.shape[3]) + 1) // 2, (int(video.shape[4]) + 1) // 2)
    counted = []
    for states, entry in conditioning:
        layout = _layout(states.shape[1], video, audio_t, entry or {})
        counted.append(tally(layout, video.shape[2], grid, audio_t > 0))
    return counted


def largest(counts) -> Count:
    """The longest of several sequences.

    Args:
        counts: One or more :class:`Count`.

    Returns:
        The one holding the most tokens, the first of them on a tie.
    """
    return max(counts, key=lambda counted: counted.total)


def width_of(model) -> Width:
    """The width of one token for a model.

    Args:
        model: A ``ModelPatcher`` holding a MiniMax H3 model.

    Returns:
        The width.

    Raises:
        ValueError: The model is not a MiniMax H3 model.
    """
    import torch
    from comfy.ldm.minimax.model import MiniMaxH3Model

    diffusion = model.get_model_object("diffusion_model")
    if not isinstance(diffusion, MiniMaxH3Model):
        raise ValueError(
            "H3 Token Counter counts MiniMax H3 sequences. The model wired into it is a "
            f"{type(diffusion).__name__}. Wire a MiniMax H3 or H3 Image model."
        )
    dtype = model.model.get_dtype_inference()
    return Width(int(diffusion.hidden_size), int(torch.empty((), dtype=dtype).element_size()))


def readable(size: int) -> str:
    """A byte count in the largest unit that keeps it readable.

    Args:
        size: Bytes.

    Returns:
        The count with its unit, such as ``639.2 MB`` or ``4.2 GB``.
    """
    from ..interface.batch_report import readable_bytes

    return readable_bytes(max(0, int(size)))


def _names(counted: Count) -> list:
    """A count's rows as ``(name, tokens, blocks)`` under the names they are drawn with."""
    named = []
    for kind, tokens, blocks in counted.rows:
        name = NAMES.get(kind, kind)
        if kind == "video" and not counted.sound:
            name = PICTURE
        named.append((name, tokens, blocks))
    return named


def _holds(counted: Count) -> str:
    """The blocks a sequence carries beside its prompt and its target, in words."""
    parts = []
    for kind, single, several in (
        ("cond", "keyframe", "keyframes"),
        ("cond_audio", "keyframe sound", "keyframe sounds"),
        ("ref_img", "reference", "references"),
        ("ref_audio", "reference sound", "reference sounds"),
    ):
        blocks = next((row[2] for row in counted.rows if row[0] == kind), 0)
        if blocks:
            parts.append(f"{blocks} {single if blocks == 1 else several}")
    return ", ".join(parts)


def breakdown(meter: Meter) -> str:
    """A meter's counted sequence as lines of text.

    Args:
        meter: The record to write out.

    Returns:
        One ``name: value`` line for the total, each segment and one copy's size.
    """
    counted = meter.planned
    lines = [f"total: {counted.total}"]
    lines += [f"{name}: {tokens}" for name, tokens, _ in _names(counted)]
    if meter.negative is not None:
        lines.append(f"positive total: {meter.positive}")
        lines.append(f"negative total: {meter.negative}")
    lines.append(f"one copy: {readable(meter.width.of(counted.total))}")
    return "\n".join(lines)


def report(meter: Meter) -> dict:
    """A meter as the fields of a run report.

    Args:
        meter: The record to report.

    Returns:
        ``summary``, ``counts``, ``tallies`` and ``facts`` for ``run_result.publish``.
    """
    shown = meter.planned
    if meter.state == SAMPLING and meter.last is not None:
        shown = meter.last
    elif meter.state == SAMPLED and meter.peak is not None:
        shown = meter.peak

    if meter.state == SAMPLING:
        summary = f"In use now, {meter.where}" if meter.where else "Sampling, waiting for the first pass"
    elif meter.state == SAMPLED:
        summary = f"Largest sequence sampled, over {meter.passes} model {'pass' if meter.passes == 1 else 'passes'}"
    else:
        summary = "Counted before sampling"

    facts = {}
    unit = "frame" if shown.frames == 1 else "frames"
    facts["grid"] = f"{shown.frames} {unit} of {shown.grid[0]} x {shown.grid[1]} patches"
    held = _holds(shown)
    if held:
        facts["holds"] = held
    if meter.negative is not None:
        facts["positive"] = f"{meter.positive:,} tokens"
        facts["negative"] = f"{meter.negative:,} tokens"
    if meter.entries > 1:
        facts["ranges"] = f"{meter.entries}, the longest counted"
    if meter.state != COUNTED and shown.total != meter.planned.total:
        facts["counted"] = f"{meter.planned.total:,} tokens before sampling"
    width = meter.width
    if meter.peak_bytes and meter.peak is not None:
        each = meter.peak_bytes / max(1, meter.peak.total)
        facts["peak"] = f"{readable(each)} a token, measured"

    counts = {
        "tokens": shown.total,
        "state": meter.state,
        "copy bytes": width.of(shown.total),
        "peak bytes": meter.peak_bytes,
        "values": width.values,
        "bits": width.bytes * 8,
    }
    tallies = [{"name": name, "value": tokens} for name, tokens, _ in _names(shown)]
    return {"summary": summary, "counts": counts, "tallies": tallies, "facts": facts}


def publish(meter: Meter) -> None:
    """File a meter as its node's report and tell the panel to read it.

    Args:
        meter: The record to publish. One with no node id publishes nothing.
    """
    if meter.node_id is None:
        return
    try:
        from server import PromptServer

        from ..interface import run_result
        from ..interface.channel import executing_client_id, node_key

        run_result.publish(node_id=meter.node_id, **report(meter))
        PromptServer.instance.send_sync(
            LIVE_EVENT, {"node_id": node_key(meter.node_id)}, executing_client_id() or None)
    except Exception as error:
        logger.debug("the token count was not published (%s)", error)


def _graph():
    """Core's allocation record for the calling thread while it is recording, or None."""
    try:
        import comfy.model_prefetch as prefetch
    except Exception:
        return None
    graph = getattr(prefetch, "MALLOC_GRAPHS", {}).get(threading.get_ident())
    return graph if graph is not None and getattr(graph, "_comfy_active", False) else None


def _device(arguments) -> object:
    """The device a model call's latent sits on, or None."""
    latent = arguments[0] if arguments else None
    if isinstance(latent, (list, tuple)):
        latent = latent[0] if latent else None
    return getattr(latent, "device", None)


def _mark(device):
    """Open a measurement of one model call's working memory.

    Returns:
        What :func:`_peak` reads the measurement back with, or None where nothing measures it.
    """
    if _graph() is not None:
        return ("graph", None)
    try:
        import torch

        if device is None or device.type != "cuda":
            return None
        torch.cuda.reset_peak_memory_stats(device)
        return ("torch", int(torch.cuda.memory_allocated(device)))
    except Exception as error:
        logger.debug("working memory is not measured here (%s)", error)
        return None


def _peak(mark, device) -> int:
    """The most working memory used since a mark, in bytes, or 0 where it was not measured."""
    if mark is None:
        return 0
    try:
        if mark[0] == "graph":
            graph = _graph()
            return int(graph.peak_used) if graph is not None else 0
        import torch

        return max(0, int(torch.cuda.max_memory_allocated(device)) - mark[1])
    except Exception as error:
        logger.debug("working memory could not be read (%s)", error)
        return 0


def _where(options: dict) -> str:
    """Words placing a model call in its run: the step, the prompt and the window."""
    parts = []
    try:
        schedule, sigma = options.get("sample_sigmas"), options.get("sigmas")
        if schedule is not None and sigma is not None and schedule.numel() > 1:
            at = float(sigma.flatten()[0])
            steps = int(schedule.numel()) - 1
            step = int((schedule.detach().float().cpu() - at).abs().argmin())
            parts.append(f"step {min(step + 1, steps)} of {steps}")
    except Exception as error:
        logger.debug("the step could not be read (%s)", error)
    side = options.get("cond_or_uncond")
    if side == [0]:
        parts.append("positive prompt")
    elif side == [1]:
        parts.append("negative prompt")
    frames = getattr(options.get("context_window"), "index_list", None)
    if frames:
        parts.append(f"latent frames {int(frames[0]) + 1} to {int(frames[-1]) + 1}")
    return ", ".join(parts)


def _passed(meter: Meter, options: dict, used: int) -> None:
    """Record one finished model call and publish the record."""
    layout = options.get("minimax_h3_layout") if isinstance(options, dict) else None
    if layout is None:
        return
    planned = meter.planned
    signature = getattr(layout, "signature", None) or (
        0, planned.frames, planned.grid[0] * 2, planned.grid[1] * 2, int(planned.sound))
    ran = tally(layout, signature[1], (signature[2] // 2, signature[3] // 2), signature[4] > 0)
    meter.passes += 1
    meter.last = ran
    if meter.peak is None or ran.total > meter.peak.total:
        meter.peak = ran
    meter.peak_bytes = max(meter.peak_bytes, int(used))
    meter.where = _where(options)
    meter.state = SAMPLING
    publish(meter)


def _begin(meter: Meter) -> None:
    """Open a sampling run on a meter, clearing what an earlier prompt left on it."""
    from ..interface.channel import executing_prompt_id

    prompt = executing_prompt_id()
    if prompt != meter.prompt:
        meter.prompt, meter.passes, meter.last, meter.peak, meter.peak_bytes = prompt, 0, None, None, 0
    meter.state, meter.where = SAMPLING, ""
    publish(meter)


def _model_wrapper(meter: Meter):
    """A diffusion model wrapper counting the sequence each call ran."""

    def wrapper(executor, *arguments, **named):
        options = named.get("transformer_options")
        if options is None and len(arguments) > 3:
            options = arguments[3]
        device = _device(arguments)
        mark = _mark(device)
        answer = executor(*arguments, **named)
        try:
            _passed(meter, options, _peak(mark, device))
        except Exception as error:
            logger.debug("a model pass was not counted (%s)", error)
        return answer

    return wrapper


def _sample_wrapper(meter: Meter):
    """An outer sampling wrapper marking where a meter's run starts and ends."""

    def wrapper(executor, *arguments, **named):
        try:
            _begin(meter)
        except Exception as error:
            logger.debug("the sampling run was not opened on the meter (%s)", error)
        try:
            return executor(*arguments, **named)
        finally:
            meter.state = SAMPLED if meter.passes else COUNTED
            publish(meter)

    return wrapper


def apply(model, meter: Meter):
    """A copy of a MiniMax H3 model that reports the sequence of every call to a meter.

    Args:
        model: The ``ModelPatcher`` to copy.
        meter: The record the copy reports to.

    Returns:
        The copy. It samples exactly as the model does.
    """
    import comfy.patcher_extension as extension

    patched = model.clone()
    key = f"{KEY}.{meter.node_id}"
    patched.remove_wrappers_with_key(extension.WrappersMP.DIFFUSION_MODEL, key)
    patched.remove_wrappers_with_key(extension.WrappersMP.OUTER_SAMPLE, key)
    patched.add_wrapper_with_key(extension.WrappersMP.DIFFUSION_MODEL, key, _model_wrapper(meter))
    patched.add_wrapper_with_key(extension.WrappersMP.OUTER_SAMPLE, key, _sample_wrapper(meter))
    return patched
