"""Evening out a clip's motion: bad frames redrawn, or every frame re-spaced, its length kept.

Frames are ``(frames, height, width, channels)`` in ``[0, 1]``. Pair ``i`` is frames ``i`` and
``i + 1``. Times are in source frame intervals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from ..image import motion as motion_field
from ..image import optical_flow, scratch

__all__ = [
    "DRAW",
    "MODES",
    "Plan",
    "draw",
    "plan",
    "steady",
]

#: What the node evens out: bad frames only, the spacing of every frame, or each pixel's path.
MODES = ("repair", "even pace", "steady")

#: How a frame between two source frames is drawn.
DRAW = ("interpolate", "motion", "blend")

#: Flow length, in pixels of the measured size, below which a pixel counts as still.
NOISE_PX = 0.25

#: Mean motion per frame, in pixels of the measured size, below which a stretch counts as still.
MOVING_PX = 0.05

#: Pairs either side the local pace is averaged over, as a Gaussian sigma.
PACE_SIGMA = 2.0

#: Share of the local pace and change below which a frame repeats the one before it.
DUPLICATE_SHARE = 0.25

#: Share of the local pace above which frames are missing from a pair, in repair.
DROP_SHARE = 1.6

#: Most frame intervals one source pair is given.
MAX_GAP = 4.0

#: Share of the local pace a pair may differ by and keep its spacing, in even pace.
TOLERANCE = 0.25

#: How much worse than its neighbours, as a share plus a floor in levels of 255, a pair's match
#: has to be for a frame between two such pairs to count as a glitch.
GLITCH_MATCH = (3.0, 2.0)

#: Pairs either side a pair's match is compared with.
GLITCH_REACH = 4

#: Seconds apart a repaired duplicate and skip may be and still cancel each other's timing.
DRIFT_SECONDS = 0.5

#: Pairs apart two re-spaced pairs may be and still cancel each other's timing, in even pace.
EVEN_WAIT = 3

#: Untouched pairs that give or take one frame of timing left over by a repair.
PAYBACK = 6

#: Distance from a source frame, in frame intervals, within which that frame is used as it is.
SNAP = 0.08

#: Path correction, in pixels of the measured size, below which a pixel is left where it is and
#: above which it is capped, in steady.
STEADY_RANGE = (0.35, 6.0)

#: Gaussian sigma, in pixels of the measured size, the path correction is smoothed with.
STEADY_SIGMA = 2.0


@dataclass
class Pair:
    """Two kept source frames that follow each other once glitches are left out.

    Attributes:
        first: Source index of the earlier frame.
        second: Source index of the later frame.
        pace: Mean motion between them, in pixels of the measured size.
        change: Mean luminance difference between them, in levels of 255.
        cut: Whether the clip cuts between them.
        explained: Whether their motion accounts for what changes between them.
    """

    first: int
    second: int
    pace: float
    change: float
    cut: bool
    explained: bool

    @property
    def span(self) -> int:
        """Source frame intervals the pair covers."""
        return self.second - self.first


@dataclass
class Plan:
    """What each output frame is made from, and what was found.

    Attributes:
        sources: One ``(first, second, share)`` per output frame: drawn ``share`` of the way
            from source ``first`` to ``second``, or source ``first`` as it is where both match.
        found: Source frame index to what was found there: ``"duplicate"``, ``"dropped"``
            (frames missing before it) or ``"glitch"``.
        bridges: Flows measured between kept frames that are not neighbours,
            ``(first, second)`` to ``(forward, backward)`` at the measured size.
        held: Pairs, as ``(first, second)``, whose change the motion does not account for;
            a frame between them is the nearer one held rather than drawn.
    """

    sources: list
    found: dict = field(default_factory=dict)
    bridges: dict = field(default_factory=dict)
    held: set = field(default_factory=set)

    def redrawn(self) -> int:
        """How many output frames are not a source frame as it is."""
        return sum(1 for first, second, _ in self.sources if first != second)

    def describe(self) -> str:
        """Lines naming what was found and what was done about it."""
        lines = []
        for kind, label in (
            ("duplicate", "duplicated frame(s)"),
            ("dropped", "frame(s) following a skip"),
            ("glitch", "glitch frame(s)"),
        ):
            where = sorted(index for index, found in self.found.items() if found == kind)
            if where:
                shown = ", ".join(str(index) for index in where[:24])
                more = f" and {len(where) - 24} more" if len(where) > 24 else ""
                lines.append(f"{len(where)} {label}: {shown}{more}")
        if not lines:
            lines.append("no duplicated, skipped or glitch frames found")
        lines.append(f"{self.redrawn()} of {len(self.sources)} frame(s) redrawn")
        return "\n".join(lines)


def _pace(flow) -> torch.Tensor:
    """Mean flow length per pair, lengths under :data:`NOISE_PX` counted as none."""
    length = flow.float().norm(dim=1)
    return torch.where(length > NOISE_PX, length, torch.zeros_like(length)).mean((1, 2))


def _luma(motion, index: int, device):
    """Luminance of frame ``index`` at the measured size, float in ``[0, 255]``."""
    return motion.luma[index:index + 1].to(device=device, dtype=torch.float32)


def _explained(here, there, flow) -> bool:
    """Whether following ``flow`` accounts for the change from ``here`` to ``there``."""
    from .retime import AUTO_UNEXPLAINED

    levels = motion_field.CHANGED_LEVELS
    changed = float(((there - here).abs() > levels).sum())
    if changed <= 0:
        return True
    left = float(((optical_flow.warp(there, flow) - here).abs() > levels).sum())
    return left / changed <= AUTO_UNEXPLAINED


def _bridge(motion, first: int, second: int, device):
    """Flows between two frames that are not neighbours, measured from the stored luminance.

    Returns:
        ``(forward, backward, agreement, mismatch)``.
    """
    here = _luma(motion, first, device)
    there = _luma(motion, second, device)
    forward = optical_flow.estimate(here, there)
    backward = optical_flow.estimate(there, here)
    agreement = float(optical_flow.consistent(forward, backward).float().mean())
    mismatch = float((here - optical_flow.warp(there, forward)).abs().mean())
    return forward, backward, agreement, mismatch


def _typical(values: list[float], index: int, skip: set[int]) -> float:
    """Median of ``values`` within :data:`GLITCH_REACH` of ``index``, leaving out ``skip``."""
    near = [
        values[other]
        for other in range(max(0, index - GLITCH_REACH), min(len(values), index + GLITCH_REACH + 2))
        if other not in skip
    ]
    if not near:
        return 0.0
    near.sort()
    return near[len(near) // 2]


def _smooth(values: list[float], weights: list[float], sigma: float) -> list[float]:
    """Gaussian-weighted ratio ``sum(w g v) / sum(w g)`` at each position."""
    count = len(values)
    reach = max(1, int(math.ceil(3.0 * sigma)))
    out = []
    for index in range(count):
        top = bottom = 0.0
        for other in range(max(0, index - reach), min(count, index + reach + 1)):
            g = math.exp(-0.5 * ((other - index) / sigma) ** 2)
            top += g * values[other]
            bottom += g * weights[other]
        out.append(top / bottom if bottom > 0 else 0.0)
    return out


def _glitches(motion, cuts: list[bool], device) -> tuple[set, dict]:
    """Single frames that break from both neighbours while the neighbours agree with each other.

    Returns:
        ``(frames, bridges)``: glitch frame indices, and the flows measured across each.
    """
    count = motion.count
    agreement = [float(v) for v in motion.agreement.tolist()]
    mismatch = [float(v) for v in motion.mismatch.tolist()]
    share, floor = GLITCH_MATCH
    found: set = set()
    bridges: dict = {}
    for index in range(1, count - 1):
        if index - 1 in found:
            continue
        before, after = index - 1, index
        typical = _typical(mismatch, index, {before, after})
        limit = share * typical + floor

        def broken(pair):
            return agreement[pair] < motion_field.CUT_SHARE or mismatch[pair] > limit

        if not (broken(before) and broken(after)):
            continue
        forward, backward, agree, left = _bridge(motion, index - 1, index + 1, device)
        if agree >= motion_field.CUT_SHARE and left <= limit:
            found.add(index)
            bridges[(index - 1, index + 1)] = (forward, backward)
            cuts[before] = cuts[after] = False
    return found, bridges


def _pairs(motion, kept: list[int], cuts: list[bool], bridges: dict, device) -> list[Pair]:
    """The pairs between kept frames, measured from the stored motion or across a glitch."""
    paces = []
    for start in range(0, motion.count - 1, motion_field.PAIR_BATCH):
        chunk = motion.forward[start:start + motion_field.PAIR_BATCH].to(device)
        paces.extend(_pace(chunk).tolist())
    pairs = []
    for first, second in zip(kept[:-1], kept[1:]):
        here = _luma(motion, first, device)
        there = _luma(motion, second, device)
        if second == first + 1:
            flow = motion.forward[first:first + 1].to(device=device, dtype=torch.float32)
            pace = float(paces[first])
            change = float(motion.change[first])
            cut = bool(cuts[first])
        else:
            flow = bridges[(first, second)][0]
            pace = float(_pace(flow)[0])
            change = float((here - there).abs().mean())
            cut = False
        pairs.append(Pair(first, second, pace, change, cut, cut or _explained(here, there, flow)))
    return pairs


def _intervals(pairs: list[Pair], mode: str, found: dict) -> list[float]:
    """Frame intervals each pair is given, marking duplicates and skips in ``found``."""
    paces = _smooth([p.pace for p in pairs], [float(p.span) for p in pairs], PACE_SIGMA)
    changes = _smooth([p.change for p in pairs], [float(p.span) for p in pairs], PACE_SIGMA)
    spans = []
    for pair, pace, change in zip(pairs, paces, changes):
        span = float(pair.span)
        if pace < MOVING_PX:
            spans.append(span)
            continue
        measured = pair.pace / pace
        if measured < DUPLICATE_SHARE * span and pair.change < DUPLICATE_SHARE * change * span:
            found[pair.second] = "duplicate"
            spans.append(0.0)
        elif not pair.explained:
            spans.append(span)
        elif mode == "repair":
            if measured > span + (DROP_SHARE - 1.0):
                found.setdefault(pair.second, "dropped")
                spans.append(min(float(round(measured)), span + MAX_GAP - 1.0))
            else:
                spans.append(span)
        elif abs(measured - span) > TOLERANCE * span:
            if measured > span + (DROP_SHARE - 1.0):
                found.setdefault(pair.second, "dropped")
            spans.append(min(measured, span * MAX_GAP))
        else:
            spans.append(span)
    return spans


def _balanced(spans: list[float], nominal: list[float], wait: float) -> list[float]:
    """Spans whose changes cancel in nearby pairs, the rest spread over the nearest untouched pairs.

    Args:
        spans: Frame intervals given to each pair.
        nominal: Frame intervals each pair covers in the source.
        wait: Pairs apart two changes may be and still cancel each other.

    Returns:
        The spans, summing to ``sum(nominal)`` wherever untouched pairs allow it.
    """
    left = [span - covered for span, covered in zip(spans, nominal)]
    changed = [index for index, value in enumerate(left) if abs(value) > 1e-6]
    for position, index in enumerate(changed):
        for other in changed[position + 1:]:
            if abs(left[index]) <= 1e-6 or other - index > wait:
                break
            if left[other] * left[index] < 0:
                take = min(abs(left[index]), abs(left[other]))
                left[index] -= math.copysign(take, left[index])
                left[other] -= math.copysign(take, left[other])
    out = list(spans)
    touched = set(changed)
    free = [index for index in range(len(spans)) if index not in touched]
    for index in changed:
        owed = left[index]
        if abs(owed) <= 1e-6 or not free:
            continue
        reach = max(2, int(math.ceil(abs(owed) * PAYBACK)))
        nearest = sorted(free, key=lambda other: (abs(other - index), other < index))[:reach]
        for other in nearest:
            out[other] = max(0.0, out[other] - owed / len(nearest))
    return out


def _segment_sources(frames: list[int], spans: list[float], wait: float) -> list[tuple]:
    """Output frames for one stretch between cuts, each drawn from where it falls on the new timeline.

    Args:
        frames: Kept source frames of the stretch, in order.
        spans: Frame intervals given to each pair between them.
        wait: Pairs apart two timing changes may be and still cancel each other.

    Returns:
        One ``(first, second, share)`` per source frame index the stretch covers.
    """
    start, stop = frames[0], frames[-1]
    if stop == start:
        return [(start, start, 0.0)]
    nominal = [float(second - first) for first, second in zip(frames[:-1], frames[1:])]
    spans = _balanced(spans, nominal, wait)
    times = [float(start)]
    for span in spans:
        times.append(times[-1] + span)
    total = times[-1] - start
    if total > 1e-9 and abs(total - (stop - start)) > 1e-6:
        times = [start + (time - start) * (stop - start) / total for time in times]
    for index in range(1, len(times)):
        times[index] = max(times[index], times[index - 1])
    times[0], times[-1] = float(start), float(stop)

    out = []
    at = 0
    for output in range(start, stop + 1):
        while at < len(times) - 2 and times[at + 1] <= output + 1e-9:
            at += 1
        low, high = times[at], times[at + 1]
        if high - low <= 1e-9 or output <= low:
            share = 0.0 if output <= low else 1.0
        else:
            share = min(1.0, (output - low) / (high - low))
        if share < SNAP:
            out.append((frames[at], frames[at], 0.0))
        elif share > 1.0 - SNAP:
            out.append((frames[at + 1], frames[at + 1], 0.0))
        else:
            out.append((frames[at], frames[at + 1], share))
    return out


def plan(motion, mode: str, rate: float, device=None, progress=None) -> Plan:
    """Where each output frame comes from, for ``repair`` or ``even pace``.

    Args:
        motion: A :class:`~modules.image.motion.Motion` of the clip.
        mode: ``"repair"`` or ``"even pace"``.
        rate: Frames per second, for how far a timing change spreads.
        device: Where the measuring runs.
        progress: Optional callable taking a step count.

    Returns:
        The :class:`Plan`, one source per frame of the clip.
    """
    count = motion.count
    if count < 3:
        return Plan(sources=[(index, index, 0.0) for index in range(count)])
    cuts = motion.cuts()
    glitches, bridges = _glitches(motion, cuts, device)
    found = {index: "glitch" for index in glitches}
    kept = [index for index in range(count) if index not in glitches]
    pairs = _pairs(motion, kept, cuts, bridges, device)

    sources: list = []
    held = {(p.first, p.second) for p in pairs if not p.explained}
    wait = max(1.0, DRIFT_SECONDS * float(rate)) if mode == "repair" else EVEN_WAIT
    stretch_frames = [kept[0]]
    stretch_pairs: list[Pair] = []
    for pair in pairs + [None]:
        if pair is None or pair.cut:
            spans = _intervals(stretch_pairs, mode, found) if stretch_pairs else []
            sources.extend(_segment_sources(stretch_frames, spans, wait))
            if pair is not None:
                stretch_frames, stretch_pairs = [pair.second], []
            continue
        stretch_pairs.append(pair)
        stretch_frames.append(pair.second)
    if progress is not None:
        progress(1)
    return Plan(sources=sources, found=found, bridges=bridges, held=held)


def _flows(motion, plan_: Plan, first: int, second: int, height: int, width: int, device):
    """Forward and backward flow between two kept frames, at the frame size."""
    if second == first + 1:
        forward = motion.forward[first:first + 1].to(device=device, dtype=torch.float32)
        backward = motion.backward[first:first + 1].to(device=device, dtype=torch.float32)
    else:
        forward, backward = (flow.to(device) for flow in plan_.bridges[(first, second)])
    return (
        optical_flow.resize_flow(forward, height, width),
        optical_flow.resize_flow(backward, height, width),
    )


def _along_motion(first, second, forward, backward, share: float):
    """A frame ``share`` of the way between two, each pulled along its flow, hidden pixels left out.

    Args:
        first: ``(1, channels, height, width)``.
        second: Shaped like ``first``.
        forward: Flow from ``first`` onto ``second`` at the frame size.
        backward: Flow from ``second`` onto ``first``.
        share: 0 is ``first``, 1 is ``second``.

    Returns:
        Shaped like ``first``.
    """
    t = float(share)
    to_first = -(1.0 - t) * t * forward + t * t * backward
    to_second = (1.0 - t) * (1.0 - t) * forward - t * (1.0 - t) * backward
    seen_first = optical_flow.consistent(forward, backward).float()
    seen_second = optical_flow.consistent(backward, forward).float()
    weight_first = (1.0 - t) * optical_flow.warp(seen_first, to_first)
    weight_second = t * optical_flow.warp(seen_second, to_second)
    pulled_first = optical_flow.warp(first, to_first)
    pulled_second = optical_flow.warp(second, to_second)
    total = weight_first + weight_second
    mixed = (weight_first * pulled_first + weight_second * pulled_second) / total.clamp_min(1e-4)
    plain = (1.0 - t) * pulled_first + t * pulled_second
    return torch.where(total > 1e-3, mixed, plain)


def draw(frames, alpha, plan_: Plan, motion, how: str, net=None, device=None, progress=None, name: str = ""):
    """The output frames of a plan.

    Args:
        frames: ``(frames, height, width, 3)`` on the CPU.
        alpha: ``(frames, height, width)`` or ``None``.
        plan_: From :func:`plan`.
        motion: The :class:`~modules.image.motion.Motion` it was made from.
        how: One of :data:`DRAW`.
        net: The EMA-VFI network, for ``interpolate``.
        device: Where the drawing runs.
        progress: Optional callable taking a step count, called once per output frame.
        name: Display name of the calling node, for the refusal.

    Returns:
        ``(frames, alpha)`` shaped like the inputs.

    Raises:
        MemoryError: Neither free memory nor a scratch drive can hold the frames.
    """
    from ..model import frame_interpolation

    height, width = (int(v) for v in frames.shape[1:3])
    out = scratch.allocate(tuple(frames.shape), frames.dtype, node=name, advice="A shorter clip also fits it.")
    mask = None if alpha is None else alpha.clone()
    for index, (first, second, share) in enumerate(plan_.sources):
        if first == second:
            out[index] = frames[first]
        elif (first, second) in plan_.held:
            out[index] = frames[first if share < 0.5 else second]
        else:
            a = optical_flow.unit(frames[first:first + 1], device).permute(0, 3, 1, 2)
            b = optical_flow.unit(frames[second:second + 1], device).permute(0, 3, 1, 2)
            if how == "blend":
                made = a * (1.0 - share) + b * share
            elif how == "interpolate":
                made = frame_interpolation.interpolate(net, a, b, float(share))
            else:
                forward, backward = _flows(motion, plan_, first, second, height, width, device)
                made = _along_motion(a, b, forward, backward, share)
            out[index] = made[0].permute(1, 2, 0).clamp(0.0, 1.0).to(out.dtype).cpu()
        if mask is not None:
            if first == second:
                mask[index] = alpha[first]
            else:
                mask[index] = alpha[first] * (1.0 - share) + alpha[second] * share
        if progress is not None:
            progress(1)
    return out, mask


def steady(frames, motion, device=None, progress=None, name: str = ""):
    """Each pixel moved onto the straight path through where it sits in the frames either side.

    Args:
        frames: ``(frames, height, width, 3)`` on the CPU.
        motion: A :class:`~modules.image.motion.Motion` of the clip.
        device: Where the work runs.
        progress: Optional callable taking a step count, called once per frame.
        name: Display name of the calling node, for the refusal.

    Returns:
        ``(frames, moved)``: the frames, and how many of them had pixels moved.

    Raises:
        MemoryError: Neither free memory nor a scratch drive can hold the frames.
    """
    count, height, width = (int(v) for v in frames.shape[:3])
    out = scratch.allocate(tuple(frames.shape), frames.dtype, node=name, advice="A shorter clip also fits it.")
    low, high = STEADY_RANGE
    moved = 0
    for index in range(count):
        _, curve, hidden = motion.paths(index, device)
        length = curve.norm(dim=1, keepdim=True)
        weight = ((length - low) / low).clamp(0.0, 1.0) * (1.0 - hidden)
        if index == 0 or index == count - 1 or float(weight.max()) <= 0:
            out[index] = frames[index]
        else:
            capped = curve * (high / length.clamp_min(high))
            shift = optical_flow.gaussian(capped * weight, STEADY_SIGMA)
            weight = optical_flow.gaussian(weight, STEADY_SIGMA)
            shift = optical_flow.resize_flow(shift, height, width)
            weight = F.interpolate(weight, size=(height, width), mode="bilinear", align_corners=False)
            picture = optical_flow.unit(frames[index:index + 1], device).permute(0, 3, 1, 2)
            pulled = optical_flow.warp(picture, -shift)
            made = picture + (pulled - picture) * weight.clamp(0.0, 1.0)
            out[index] = made[0].permute(1, 2, 0).clamp(0.0, 1.0).to(out.dtype).cpu()
            moved += 1
        if progress is not None:
            progress(1)
    return out, moved
