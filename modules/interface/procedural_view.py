"""Procedural blocks drawn as they stand on the canvas, without a run.

A page sends its wiring and one block of it is drawn. Pictures, sounds and other outside wires
come from the last run of that tab and workflow.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import io as bytes_io
import math
import secrets
import threading
import time
from collections import OrderedDict

from .. import log
from .channel import NO_STORE, REFUSAL_HEADER, executing_client_id, executing_workflow_id

__all__ = ["MARKS_ROUTE", "ROUTE", "SCRIPT_ROUTE", "keep", "register_routes", "stamp"]

logger = log.get_logger("interface.procedural_view")

ROUTE = "/was/interface/api/procedural_view"
MARKS_ROUTE = "/was/interface/api/procedural_marks"
SCRIPT_ROUTE = "/was/interface/api/procedural_script"

#: Where procedural node classes are defined, and how their ids begin.
PREFIX, HOME = "WASProcedural", ".nodes.procedural."

#: The node that sets the canvas.
RENDER = "WASProceduralRender"

#: The block that holds a graph as text.
SCRIPT = "WASProceduralScript"

#: The block that saves a file, which no view may run.
EXPORT = "WASProceduralExport"

#: Tabs and workflows whose outside wires are held, the most wires of each, and their bytes in all.
MAX_SESSIONS, MAX_WIRES, MAX_HELD = 24, 64, 2 * 1024 ** 3

#: The longest request read, the most blocks in it and the deepest chain followed.
MAX_BODY, MAX_BLOCKS, MAX_DEPTH = 4 * 1024 * 1024, 2000, 400

#: Rows a held picture is kept at, and the most frames of a held clip.
HELD_ROWS, HELD_FRAMES = 540, 960

#: Rows a view is drawn at, at most.
MAX_ROWS = 720

#: Seconds one view may take.
MAX_SECONDS = 20

#: The longest text taken for one widget.
MAX_TEXT = 60_000

KIND_HEADER = "X-WAS-Kind"
RANGE_HEADER = "X-WAS-Range"
FRAMES_HEADER = "X-WAS-Frames"
KEY_HEADER = "X-WAS-Key"

#: What a view asked for while ComfyUI is running a prompt is answered with.
BUSY = "Paused while ComfyUI is working"

_squares = None
_registered = False
_lock = threading.Lock()
_sessions: OrderedDict[tuple, "_Session"] = OrderedDict()


class Refused(ValueError):
    """A view that cannot be drawn, with words for the panel."""


class Superseded(Exception):
    """A newer request for the same view has arrived."""


class _Session:
    """What one workflow in one tab has brought in, and what has been built from it."""

    def __init__(self):
        self.wires: OrderedDict[tuple, object] = OrderedDict()
        self.built: OrderedDict[str, tuple] = OrderedDict()
        self.runs: OrderedDict[tuple, object] = OrderedDict()
        self.asked: dict[tuple, int] = {}
        self.plan: tuple = (None, {}, {})
        self.whole: dict = {}
        self.stamp = secrets.token_hex(6)
        self.lock = threading.Lock()

    def held(self) -> int:
        """Bytes of the pictures, masks and sounds held."""
        return sum(_bytes(value) for value in list(self.wires.values()))


def _bytes(value) -> int:
    """What a value takes in memory, counting the tensors in a dictionary such as a sound."""
    if isinstance(value, dict):
        return sum(_bytes(each) for each in value.values())
    return int(getattr(value, "nbytes", 0) or 0)


def _session(client, workflow) -> _Session:
    key = (str(client or ""), str(workflow or ""))
    with _lock:
        held = _sessions.pop(key, None) or _Session()
        _sessions[key] = held
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
    return held


def _hold(session, wire, value) -> None:
    """Hold one outside wire, letting the oldest workflows and then this one's oldest wires go to stay within bounds."""
    with _lock:
        with session.lock:
            session.wires.pop(wire, None)
            if _bytes(value) <= MAX_HELD:
                session.wires[wire] = value
            while len(session.wires) > MAX_WIRES or session.held() > MAX_HELD:
                session.wires.popitem(last=False)
        while len(_sessions) > 1 and sum(each.held() for each in _sessions.values()) > MAX_HELD:
            oldest = next(key for key, each in _sessions.items() if each is not session)
            _sessions.pop(oldest)


def stamp() -> str:
    """What the running tab and workflow's outside wires are held under.

    It changes once they have been dropped.
    """
    return _session(executing_client_id(), executing_workflow_id()).stamp


def _small(value):
    """A picture, clip or mask kept small, as 8-bit codes; anything else as it is."""
    import torch
    import torch.nn.functional as F

    if not torch.is_tensor(value) or value.ndim not in (3, 4) or not value.is_floating_point():
        return value
    from ..procedural.core import mask_frames

    whole = value.ndim == 4 and value.shape[-1] in (3, 4)
    planes = value if whole else mask_frames(value)[..., None]
    height, width = int(planes.shape[1]), int(planes.shape[2])
    rows = min(height, HELD_ROWS)
    columns = max(1, round(width * rows / height))
    planes = planes[:max(1, min(HELD_FRAMES, MAX_HELD // (rows * columns * planes.shape[-1])))]
    made = torch.empty((len(planes), rows, columns, planes.shape[-1]), dtype=torch.uint8)
    for start in range(0, len(planes), 16):
        part = planes[start:start + 16].float()
        if rows != height:
            part = F.interpolate(part.permute(0, 3, 1, 2), size=(rows, columns), mode="area").permute(0, 2, 3, 1)
        made[start:start + 16] = (part.clamp(0, 1) * 255).round().to(torch.uint8).cpu()
    return made if whole else made[..., 0]


def keep(cls, **given) -> None:
    """Hold what a running procedural node was handed by nodes outside the procedural graph.

    Never raises.

    Args:
        cls: The node class ComfyUI is running.
        given: Its inputs, by name.
    """
    hidden = getattr(cls, "hidden", None)
    try:
        prompt, own = getattr(hidden, "prompt", None), str(getattr(hidden, "unique_id", None))
        entry = prompt.get(own) if isinstance(prompt, dict) else None
        if not entry:
            return
        for name, value in given.items():
            link = entry.get("inputs", {}).get(name)
            if not isinstance(link, (list, tuple)) or len(link) != 2:
                continue
            source = prompt.get(str(link[0])) or {}
            if str(source.get("class_type", "")).startswith(PREFIX):
                continue
            session = _session(executing_client_id(), executing_workflow_id())
            key = (str(link[0]), int(link[1]))
            _hold(session, key, _small(value))
    except Exception as error:
        logger.debug("a wire into a procedural node was not kept for its view (%s)", type(error).__name__)


def _node_class(name):
    import nodes

    found = nodes.NODE_CLASS_MAPPINGS.get(name) if isinstance(name, str) and name.startswith(PREFIX) else None
    if found is None or HOME not in f".{found.__module__}.":
        raise Refused("A block here is not part of this WAS Node Suite")
    if name == EXPORT:
        raise Refused("Queue to save this")
    return found


def _literal(socket, value):
    """A widget's value held to what its input declares."""
    own = getattr(socket, "input_override", None) or socket
    kind = own.get_io_type()
    if "FLOAT" in kind.split(",")[1:] and isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if math.isfinite(value) else 0.0
    label = str(socket.id)
    if kind in ("FLOAT", "INT"):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise Refused(f"`{label}` needs a number")
        low, high = own.min, own.max
        value = value if low is None else max(low, value)
        value = value if high is None else min(high, value)
        return int(value) if kind == "INT" else float(value)
    if kind == "BOOLEAN":
        return bool(value)
    if kind == "COMBO":
        if value not in list(own.options or []):
            raise Refused(f"`{label}` holds a choice this block does not offer")
        return value
    if kind == "STRING":
        if len(str(value)) > MAX_TEXT:
            raise Refused(f"`{label}` runs to {len(str(value)):,} letters, and {MAX_TEXT:,} is the most drawn here")
        return str(value)
    raise Refused(f"Wire something into `{label}`")


def _build(session, graph, node_id, walking, answers):
    """``(digest, outputs)`` of one block, built again only where something before it changed."""
    if node_id in answers:
        return answers[node_id]
    if node_id in walking or len(walking) > MAX_DEPTH:
        raise Refused("The wiring here runs in a circle. Use Procedural Loop Start and Loop End")
    entry = graph.get(node_id)
    if not isinstance(entry, dict) or not isinstance(entry.get("inputs"), dict):
        raise Refused("A block before this one is missing or switched off")
    found = _node_class(entry.get("class_type"))
    given, signs = {}, [found.__name__]
    for socket in found.GET_SCHEMA().inputs:
        name = socket.id
        value = entry["inputs"].get(name)
        if isinstance(value, dict) and value.get("from") == "block":
            slot = int(value.get("slot") or 0)
            digest, outputs = _build(session, graph, str(value.get("node")), walking | {node_id}, answers)
            if not 0 <= slot < len(outputs):
                raise Refused(f"Nothing arrives at `{name}`")
            given[name] = outputs[slot]
            signs.append(f"{name}<{digest}.{slot}")
        elif isinstance(value, dict) and value.get("from") == "outside":
            key = (str(value.get("node")), int(value.get("slot") or 0))
            with session.lock:
                held = session.wires.get(key)
            if held is None:
                raise Refused(f"Queue once to bring in `{name}`")
            given[name] = held
            signs.append(f"{name}<{id(held)}")
        elif value is None:
            if socket.optional:
                continue
            raise Refused(f"Wire something into `{name}`")
        else:
            given[name] = _literal(socket, value)
            signs.append(f"{name}={given[name]!r}")
    digest = hashlib.blake2b("|".join(signs).encode("utf-8", "replace"), digest_size=12).hexdigest()
    if digest in session.built:
        session.built.move_to_end(digest)
    elif found.__name__ == "ProceduralRender":
        session.built[digest] = (given,)
    else:
        session.built[digest] = tuple(found.execute(**given).result)
    answers[node_id] = digest, session.built[digest]
    return answers[node_id]


def _number(session, graph, value, fallback, low, high):
    """A canvas setting, typed or wired in, held to its range."""
    if isinstance(value, dict):
        try:
            if value.get("from") == "block":
                value = _build(session, graph, str(value.get("node")), frozenset(), {})[1][int(value.get("slot") or 0)]
            else:
                value = session.wires.get((str(value.get("node")), int(value.get("slot") or 0)))
        except (Refused, IndexError, TypeError, ValueError):
            return fallback
    good = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    return min(high, max(low, value)) if good else fallback


def _canvas(session, graph, node_id):
    """``(width, height, frames, fps)`` of the render this block leads to, or a wide default."""
    def leads(name, seen):
        if name == node_id:
            return True
        if name in seen or len(seen) > MAX_BLOCKS:
            return False
        seen.add(name)
        links = (graph.get(name) or {}).get("inputs") or {}
        return any(isinstance(value, dict) and value.get("from") == "block" and leads(str(value.get("node")), seen)
                   for value in links.values())

    renders = [name for name, entry in graph.items() if entry.get("class_type") == RENDER]
    chosen = next((name for name in renders if leads(name, set())), renders[0] if renders else None)
    if chosen is None:
        return 1024, 576, 48, 24.0
    inputs = graph[chosen]["inputs"]

    def number(name, fallback, low, high):
        return _number(session, graph, inputs.get(name), fallback, low, high)

    width, height = number("width", 1024, 16, 32768), number("height", 576, 16, 32768)
    frames, fps = number("frames", 1, 1, 100000), number("fps", 24.0, 1.0, 240.0)
    match = inputs.get("match")
    if isinstance(match, dict) and match.get("from") == "outside":
        held = session.wires.get((str(match.get("node")), int(match.get("slot") or 0)))
        if getattr(held, "ndim", 0) == 4:
            frames, height, width = (int(size) for size in held.shape[:3])
    sound = inputs.get("audio")
    if isinstance(sound, dict) and sound.get("from") == "outside":
        held = session.wires.get((str(sound.get("node")), int(sound.get("slot") or 0)))
        if isinstance(held, dict) and "waveform" in held:
            from ..procedural.draw import frames_of

            frames = min(100000, frames_of(held, fps))
    if match is not None and frames > 1:
        frames -= min(int(frames) // 2, round(number("loop", 0.0, 0.0, 600.0) * fps))
    return int(width), int(height), int(frames), float(fps)


def _plot(run, lines, head):
    """Lines across a small canvas, each filling it from its lowest to its highest point.

    Args:
        run: The run, for its size and device.
        lines: ``(values, linear colour)`` pairs, the values evenly spaced from left to right.
        head: Where the upright mark stands, 0 to 1, or ``None``.
    """
    import torch

    height, width = run.height, run.width
    everything = [float(value) for values, _ in lines for value in values]
    low, room = min(everything), max(everything) - min(everything)
    top, tall, thick = height * 0.12, height * 0.76, max(1.0, height / 130)
    rows = torch.arange(height, dtype=torch.float32)[:, None] + 0.5
    column = (torch.arange(width, dtype=torch.float32)[None] + 0.5) / width
    picture = torch.zeros(height, width, 3)
    for values, colour in lines:
        line, count = torch.tensor([float(value) for value in values]), len(values)
        level = (1 - (line - low) / room if room > 1e-9 else torch.full_like(line, 0.5)) * tall + top
        # The line at each column, and how steep it is there, for an even width.
        spots = torch.linspace(0, count - 1, width)
        first = spots.floor().long().clamp(max=max(0, count - 2))
        second = (first + 1).clamp(max=count - 1)
        at = level[first] + (level[second] - level[first]) * (spots - first)
        slope = (level[second] - level[first]).abs() * (count - 1) / max(1, width)
        ink = (thick + 0.5 - (rows - at[None]).abs() / (1 + slope[None] ** 2).sqrt()).clamp(0, 1)
        under = ((rows - at[None]) / tall).clamp(0, 1) * (rows > at[None])
        picture = picture + torch.tensor(colour) * (ink * 0.95 + under * 0.08)[..., None]
        if head is not None:
            here = at[min(width - 1, int(head * width))]
            picture = picture + (thick * 3.2 + 0.5 - (((column - head) * width) ** 2 + (rows - here) ** 2).sqrt()).clamp(0, 1)[..., None]
    if head is not None:
        picture = picture + (((column - head).abs() * width < max(1.0, thick * 0.6)).float() * 0.35)[..., None]
    return torch.cat((picture.clamp(0, 1), torch.ones(height, width, 1)), -1).to(run.device)


def _over_time(run, item):
    """A value that is the same everywhere, as a line over the clip, and its number now."""
    from ..procedural import core

    twin = core.Run(run.width, run.height, run.frames, run.fps, "cpu")
    count = min(run.frames, 160)
    values = []
    for index in range(count):
        twin.seek(round(index * (run.frames - 1) / max(1, count - 1)))
        values.append(twin.number(item))
    twin.seek(run.frame)
    now = twin.number(item)
    drawn = _plot(run, [(values, (0.06, 0.62, 0.9))], run.frame / max(1, run.frames - 1))
    return drawn, "over time", f"{now:.4g}, from {min(values):.3g} to {max(values):.3g}"


def _along_the_way(run, item):
    """A direction that is nothing on the canvas and something past it, as lines into the picture, or ``None``."""
    import torch

    from ..procedural import core

    twin = core.Run(run.width, run.height, run.frames, run.fps, "cpu")
    twin.seek(run.frame)
    ahead = torch.linspace(0, 16, 160)
    middle = torch.tensor([[twin.aspect / 2, 0.5]]).expand(160, 2)
    way = item.at(core.Place(twin, middle, 1 / twin.height, z=ahead), core.VECTOR).expand(160, 3)
    if float(way.abs().max()) < 1e-6:
        return None
    drawn = _plot(run, [(way[:, 0], (0.06, 0.62, 0.9)), (way[:, 1], (0.95, 0.22, 0.42))], None)
    return drawn, "along z", "x blue, y pink, 16 deep"


def _shown(run, item):
    """``(height, width, 4)`` linear colour standing for one procedural value, its kind and range."""
    import torch

    from ..procedural import core, draw, fields, flow

    for slot in sorted(getattr(item, "slots", ()), key=lambda each: each.order):
        reached = run.kept.get(slot)
        run.state[slot] = reached[1] if reached else flow.taken(run, slot, slot.initial)
        run.version[slot] = run.version.get(slot, 0) + 1
    white = core.constant((1.0, 1.0, 1.0, 1.0), core.COLOR)
    if isinstance(item, core.Points):
        held = item.now(run)
        tint = fields.attribute("color")[2] if "color" in held.attrs else white
        # A dot stays visible however close the points stand.
        floor = 1.6 / run.height
        size = core.Field(core.VALUE, lambda place: (0.55 * place.attrs["spacing"]).clamp_min(floor)
                          / place.attrs["spacing"].clamp_min(1e-6))
        marks = draw.marks(item, "circle", size, tint, core.constant(0.0), core.constant(0.2))
        return run.drawn(marks, kind=core.COLOR), f"{len(held):,} points", ""
    if isinstance(item, core.Shapes):
        faint = core.constant((0.16, 0.16, 0.16, 0.5), core.COLOR)
        lines = draw.strokes(item, core.constant(1.6 / run.height), white, faint)
        return run.drawn(lines, kind=core.COLOR), "shapes", ""
    if item.kind == core.VALUE and item.even and item.timed and run.frames > 1:
        return _over_time(run, item)
    drawn = run.drawn(item)
    if item.kind == core.COLOR:
        return drawn, "color", ""
    if item.kind == core.VECTOR:
        length = drawn.norm(dim=-1)
        most = float(length.max())
        if most < 1e-6:
            deep = _along_the_way(run, item)
            if deep is not None:
                return deep
        turn = torch.atan2(drawn[..., 1], drawn[..., 0])[..., None]
        hue = 0.5 + 0.5 * torch.cos(turn - turn.new_tensor((0.0, math.tau / 3, 2 * math.tau / 3)))
        light = hue * (length / max(most, 1e-6))[..., None]
        return torch.cat((light, torch.ones_like(turn)), -1), "direction", f"up to {most:.3g}"
    values = drawn[..., 0]
    low, high = float(values.min()), float(values.max())
    inside = low >= -0.01 and high <= 1.01
    level = values if inside else (values - low) / max(1e-6, high - low)
    grey = core.decode(level.clamp(0, 1))[..., None].expand(-1, -1, 3)
    return torch.cat((grey, torch.ones_like(grey[..., :1])), -1), "value", f"{low:.3g} to {high:.3g}"


def _checks():
    """The faint squares behind whatever is clear."""
    global _squares
    if _squares is None:
        from ..procedural import fields

        _squares = fields.ramp(fields.pattern("checker", 24.0)["value"], fields.parse_colors("#191919, #292929"))
    return _squares


def _draw(session, asked) -> dict:
    """One view, drawn on the calling thread."""
    import comfy.model_management as management
    import torch
    from PIL import Image

    from ..procedural import core, fields
    from ..procedural.draw import CLEAR, Seams, finished, seams_of

    graph, node_id, ticket = asked["graph"], asked["node"], asked["ticket"]
    # Frame after frame of one canvas finds its blocks as they were built.
    with session.lock:
        held = tuple((key, id(value)) for key, value in session.wires.items())
    sign = hashlib.blake2b(json.dumps(graph, sort_keys=True).encode("utf-8", "replace"), digest_size=16).digest(), held
    if session.plan[0] != sign:
        session.plan = (sign, {}, {})
    _, answers, canvases = session.plan
    if node_id not in canvases:
        canvases[node_id] = _canvas(session, graph, node_id)
    width, height, frames, fps = canvases[node_id]
    digest, outputs = _build(session, graph, node_id, frozenset(), answers)
    backing = None
    if graph[node_id]["class_type"] == RENDER:
        given = outputs[0]
        item = core.as_field(given["field"])
        clear = str(given["background"]).strip().lower() in CLEAR
        backing = _checks() if clear else fields.color_of(given["background"])
    else:
        slot = min(asked["slot"], len(outputs) - 1)
        item = outputs[slot]
        if isinstance(item, core.Slot):
            raise Refused("Close the loop with Procedural Loop End")
        digest = f"{digest}.{slot}"
    seams = Seams()
    if backing is not None:
        seams = seams_of(width, height, frames, fps, given.get("loop", 0.0), given.get("tile", "off"),
                         given.get("tile_blend", 0.12))
    rows = min(asked["rows"], height, MAX_ROWS)
    # A canvas far wider than tall is held to the pixels of a square one.
    rows = max(16, min(rows, int(rows * 2.4 * height / width) if width > height * 2.4 else rows))
    frame = min(asked["frame"], frames - 1) if item.timed or item.slots else 0
    key = f"{digest}:{width}x{height}:{rows}:{frames}:{fps:g}:{frame}:{asked['quick']}"
    if asked["known"] == key:
        return {"key": key}
    seams.across, seams.down = round(seams.across * rows / height), round(seams.down * rows / height)
    size = (max(1, round(rows * width / height)) + seams.across, rows + seams.down, frames, fps)
    kept = (*size, asked["quick"])
    device = management.get_torch_device()
    with _lock:
        others = [each for each in _sessions.values() if each is not session]
    for each in others:
        each.runs.clear()
    run = session.runs.get(kept)
    if run is None:
        run = session.runs[kept] = core.Run(*size, device)
        run.quick = asked["quick"]
        run.draft = run.shaders = True
        while len(session.runs) > 3:
            session.runs.popitem(last=False)
    session.runs.move_to_end(kept)
    began = time.monotonic()

    def halt():
        if session.asked.get(asked["view"]) != ticket or _working():
            raise Superseded
        if time.monotonic() - began > MAX_SECONDS:
            raise Refused("This moment takes too long to work out live. Move nearer the start, or queue it")

    run.halt = halt
    run.used = set()
    try:
        with torch.inference_mode():
            run.seek(frame)
            if isinstance(item, core.Field) and item.kind == core.COLOR and not item.slots:
                whole = session.whole.get(digest)
                if whole is None:
                    while len(session.whole) > 64:
                        session.whole.pop(next(iter(session.whole)))
                    whole = session.whole[digest] = finished(item, _checks() if backing is None else backing)
                run.used.add(whole)
                codes, kind, spread = seams.sides(run.shown(whole))[..., :3], "color", ""
                if frame < seams.time:
                    # The end shows through the beginning it is melted into.
                    share = float(seams.shares(seams.time)[frame])
                    run.seek(frames + frame)
                    past = seams.sides(run.shown(whole))[..., :3].to(codes.device)
                    codes = past + (codes - past) * share
            else:
                drawn, kind, spread = _shown(run, item)
                colour, cover = drawn[..., :3], drawn[..., 3:].clamp(0, 1)
                behind = run.drawn(_checks() if backing is None else backing, kind=core.COLOR)[..., :3]
                codes = core.encode(colour + behind * (1 - cover)).clamp(0, 1)
            codes = (codes * 255).round().to(torch.uint8).cpu().numpy()
    finally:
        run.halt = None
        run.state.clear()
        run.forget()
    page = bytes_io.BytesIO()
    Image.fromarray(codes).save(page, "JPEG", quality=88, subsampling=0)
    while len(session.built) > MAX_BLOCKS:
        session.built.popitem(last=False)
    return {"key": key, "body": page.getvalue(), "kind": kind, "range": spread, "frames": frames, "fps": fps}


def _marks(session, body) -> dict:
    """The beats of a held song and the cuts of a held clip, in seconds."""
    import torch

    from ..procedural.timeline import cuts

    def wire(name):
        link = body.get(name)
        if not isinstance(link, dict):
            return None
        slot = link.get("slot")
        with session.lock:
            return session.wires.get((str(link.get("node")), slot if isinstance(slot, int) else 0))

    song, clip = wire("beats"), wire("video")
    made = {"beats": [], "bars": [], "cuts": [], "energy": [], "seconds": 0.0}
    if hasattr(song, "downbeats"):
        level = list(song.energy)
        step = max(1, len(level) // 800)
        made.update(beats=[round(float(at), 3) for at in song.times[:4000]],
                    bars=[round(float(at), 3) for at in song.downbeats[:1000]],
                    energy=[round(float(value), 3) for value in level[::step]][:801], seconds=float(song.duration))
    if torch.is_tensor(clip) and clip.ndim == 4:
        fps = body.get("fps")
        fps = float(fps) if isinstance(fps, (int, float)) and 1 <= fps <= 240 else 24.0
        key = f"cuts:{id(clip)}:{fps:g}"
        if key not in session.built:
            session.built[key] = (cuts(clip, fps),)
        made["cuts"] = session.built[key][0]
        made["seconds"] = max(made["seconds"], len(clip) / fps)
    return made


def _laid_out(session, asked) -> dict:
    """The blocks a script stands for, to be set on the canvas."""
    from ..procedural.script import WIRES, blocks, laid_out, read

    entry = asked["graph"][asked["node"]]
    if entry.get("class_type") != SCRIPT:
        raise Refused("Only a Procedural Script can be laid out")
    text = entry["inputs"].get("script")
    if isinstance(text, dict):
        with session.lock:
            text = session.wires.get((str(text.get("node")), int(text.get("slot") or 0)))
        if text is None:
            raise Refused("Queue once to bring in the script")
    return laid_out(read(str(text or ""), blocks(), WIRES))


def _working() -> bool:
    """Whether ComfyUI is running a prompt."""
    try:
        from server import PromptServer

        return bool(PromptServer.instance.prompt_queue.currently_running)
    except Exception:
        return False


def _read(body) -> dict:
    """A request's body, checked."""
    if not isinstance(body, dict) or not isinstance(body.get("graph"), dict) or len(body["graph"]) > MAX_BLOCKS:
        raise Refused("The wiring could not be read")
    graph = {str(name): entry for name, entry in body["graph"].items()
             if isinstance(entry, dict) and isinstance(entry.get("inputs"), dict)}
    if str(body.get("node")) not in graph:
        raise Refused("This block could not be found in the wiring")

    def whole(name, fallback, high):
        value = body.get(name)
        return min(high, max(0, value)) if isinstance(value, int) and not isinstance(value, bool) else fallback

    return {"graph": graph, "node": str(body.get("node")), "slot": whole("slot", 0, 16), "quick": body.get("quick") is True,
            "frame": whole("frame", 0, 100000), "rows": whole("rows", 180, MAX_ROWS) or 180,
            "known": str(body.get("known") or "")[:200]}


def register_routes() -> bool:
    """Register the route that draws one procedural block.

    Returns:
        True when it was registered. False when it was already, or the server could not be reached.
    """
    global _registered
    if _registered:
        return False
    try:
        from aiohttp import web
        from server import PromptServer

        gate = asyncio.Semaphore(1)

        def refusal(words):
            said = str(words).encode("ascii", "replace").decode("ascii")[:300].replace("\n", " ").replace("\r", " ")
            return web.Response(status=204, headers={**NO_STORE, REFUSAL_HEADER: said})

        @PromptServer.instance.routes.post(ROUTE)
        async def post_procedural_view(request):
            if request.content_length is None or request.content_length > MAX_BODY:
                return refusal("The wiring is too large to draw live")
            try:
                body = await request.json()
                asked = _read(body)
            except Refused as error:
                return refusal(error)
            except Exception:
                return refusal("The wiring could not be read")
            session = _session(str(body.get("client_id") or "")[:200], str(body.get("workflow") or "")[:200])
            # Frames drawn ahead stand beside one another; any other request takes the place of the last.
            asked["view"] = (asked["node"], asked["frame"]) if body.get("ahead") is True else (asked["node"],)
            while len(session.asked) > 512:
                session.asked.pop(next(iter(session.asked)))
            asked["ticket"] = session.asked[asked["view"]] = session.asked.get(asked["view"], 0) + 1
            async with gate:
                if session.asked.get(asked["view"]) != asked["ticket"]:
                    return web.Response(status=409, headers=NO_STORE)
                if _working():
                    # What the view held on the graphics card is handed back to the run.
                    session.runs.clear()
                    return refusal(BUSY)
                try:
                    made = await asyncio.to_thread(_draw, session, asked)
                except Superseded:
                    return refusal(BUSY) if _working() else web.Response(status=409, headers=NO_STORE)
                except ValueError as error:
                    # Raised by the blocks themselves, about values this request carried.
                    return refusal(error)
                except Exception as error:
                    logger.warning("a procedural view could not be drawn (%s)", type(error).__name__)
                    logger.debug("a procedural view could not be drawn", exc_info=True)
                    return refusal("This block could not be drawn. ComfyUI's log names the reason")
            if "body" not in made:
                return web.Response(status=304, headers=NO_STORE)
            return web.Response(body=made["body"], content_type="image/jpeg", headers={
                **NO_STORE, KEY_HEADER: made["key"], KIND_HEADER: made["kind"], RANGE_HEADER: made["range"],
                FRAMES_HEADER: f"{made['frames']},{made['fps']:g}",
            })

        @PromptServer.instance.routes.post(SCRIPT_ROUTE)
        async def post_procedural_script(request):
            if request.content_length is None or request.content_length > MAX_BODY:
                return refusal("The wiring is too large to read")
            try:
                body = await request.json()
                asked = _read(body)
                session = _session(str(body.get("client_id") or "")[:200], str(body.get("workflow") or "")[:200])
                made = await asyncio.to_thread(_laid_out, session, asked)
            except ValueError as error:
                return refusal(error)
            except Exception as error:
                logger.debug("a script could not be laid out (%s)", type(error).__name__)
                return refusal("The script could not be read")
            return web.json_response(made, headers=NO_STORE)

        @PromptServer.instance.routes.post(MARKS_ROUTE)
        async def post_procedural_marks(request):
            if request.content_length is None or request.content_length > 65536:
                return refusal("The request is too large")
            try:
                body = await request.json()
                session = _session(str(body.get("client_id") or "")[:200], str(body.get("workflow") or "")[:200])
                async with gate:
                    made = await asyncio.to_thread(_marks, session, body)
            except Exception as error:
                logger.debug("a timeline's marks could not be read (%s)", type(error).__name__)
                return refusal("The marks could not be read")
            return web.json_response(made, headers=NO_STORE)

    except Exception as error:
        logger.warning("%s was not registered (%s), so procedural blocks show no live view", ROUTE,
                       type(error).__name__)
        logger.debug("%s could not be registered", ROUTE, exc_info=True)
        return False
    _registered = True
    return True
