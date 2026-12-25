"""Blocks with memory: a loop over any blocks, and a flowing fluid."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .core import COLOR, VALUE, VECTOR, Field, Points, Slot, sample, way

__all__ = ["fluid", "loop_end", "loop_start", "taken"]

#: Rows and steps a fluid is held to in a draft.
DRAFT_ROWS, DRAFT_STEPS = 256, 2


def loop_start(initial, detail: int = 0):
    """The remembered value at the top of a loop.

    Args:
        initial: The field or points it starts from.
        detail: Rows a remembered field is held at, ``0`` for the canvas height.

    Returns:
        ``(state, slot)``: the value as it stands on each pass, and what the end of the loop takes.
    """
    slot = Slot(initial, detail)
    if isinstance(initial, Points):
        return Points(lambda run: _held(run, slot), (initial,), (slot,)), slot
    return Field(initial.kind, lambda place: sample(_held(place.run, slot), place.xy, place.run.aspect),
                 (initial,), (slot,)), slot


def _held(run, slot):
    if slot not in run.state:
        raise ValueError("a state from Procedural Loop Start is used outside its loop. Wire what is built from it "
                         "into the next input of Procedural Loop End")
    return run.state[slot]


def taken(run, slot, item):
    """A field or points as a loop remembers them at the current frame."""
    if isinstance(slot.initial, Points):
        return item.now(run)
    rows = slot.detail or run.height
    return run.drawn(item, rows, slot.initial.kind)


def loop_end(slot: Slot, following, passes: int = 1, over_time: bool = True):
    """What a loop has built.

    Args:
        slot: What :func:`loop_start` answered.
        following: The next value, built from the state.
        passes: Times the blocks run, for each frame or in all.
        over_time: Carry the value on from frame to frame, rather than start again on each.

    Returns:
        A field or points, like the value the loop started from.

    Raises:
        ValueError: ``following`` is points where the loop holds a field, or the reverse.
    """
    pointed = isinstance(slot.initial, Points)
    if pointed != isinstance(following, Points):
        raise ValueError(f"the loop started from {'points' if pointed else 'a field'} and its next input was given "
                         f"{'a field' if pointed else 'points'}. Wire back the same kind it started from")
    count = max(1, int(passes))

    def advance(run):
        for _ in range(count):
            made = taken(run, slot, following)
            run.state[slot] = made
            run.version[slot] = run.version.get(slot, 0) + 1

    def begin(run):
        run.state[slot] = taken(run, slot, slot.initial)
        run.version[slot] = run.version.get(slot, 0) + 1

    def value(run):
        run.used.add(slot)
        wanted, outer = run.frame, run.state.get(slot)
        if not over_time:
            begin(run)
            advance(run)
        else:
            reached, held = run.kept.get(slot, (None, None))
            if reached is None or reached > wanted:
                run.seek(0)
                begin(run)
                reached = 0
            else:
                run.state[slot] = held
            run.kept[slot] = (reached, run.state[slot])
            while reached < wanted:
                reached += 1
                run.seek(reached)
                advance(run)
                run.kept[slot] = (reached, run.state[slot])
            run.frame = wanted
        made = run.state[slot]
        if outer is None:
            del run.state[slot]
        else:
            run.state[slot] = outer
        return made

    outside = (slot.initial.slots | following.slots) - {slot}
    moving = over_time or slot.initial.timed or following.timed
    if pointed:
        return Points(value, (), outside, moving)

    def body(place):
        return sample(place.run.once(result, "state", lambda: value(place.run)), place.xy, place.run.aspect)

    result = Field(slot.initial.kind, body, (), outside, moving, op=("raster", {"draw": lambda run: run.once(result, "state", lambda: value(run)), "edge": "clamp"}))
    return result


def _mirrored(planes, odd_x: bool, odd_y: bool):
    wide = torch.cat((planes, planes.flip(-1) * (-1 if odd_x else 1)), -1)
    return torch.cat((wide, wide.flip(-2) * (-1 if odd_y else 1)), -2)


def _gathered(velocity):
    """A velocity with what gathers or spreads taken out, held inside the canvas edges."""
    height, width = velocity.shape[:2]
    u = torch.fft.rfft2(_mirrored(velocity[..., 0], True, False))
    v = torch.fft.rfft2(_mirrored(velocity[..., 1], False, True))
    ky = torch.fft.fftfreq(height * 2, device=velocity.device)[:, None]
    kx = torch.fft.rfftfreq(width * 2, device=velocity.device)[None]
    along = (u * kx + v * ky) / (kx * kx + ky * ky).clamp_min(1e-12)
    u, v = u - along * kx, v - along * ky
    size = (height * 2, width * 2)
    return torch.stack((torch.fft.irfft2(u, s=size)[:height, :width],
                        torch.fft.irfft2(v, s=size)[:height, :width]), -1)


def fluid(push: Field, ink: Field, block: Field | None = None, strength: float = 1.0, swirl: float = 0.3,
          calm: float = 0.2, fade: float = 0.2, detail: int = 512, substeps: int = 3) -> tuple[Field, Field]:
    """Ink carried by a fluid that cannot be squeezed.

    Args:
        push: Velocity the fluid is dragged at, in canvas heights a second; 0 leaves it be.
        ink: Colour poured in on every frame, where it is not clear.
        block: Where nothing flows, or ``None``.
        strength: Share of the push taken up.
        swirl: How strongly small eddies are kept turning.
        calm: Share of its speed the fluid loses each second.
        fade: Share of its ink the fluid loses each second.
        detail: Rows the fluid is worked out on.
        substeps: Steps taken for each frame.

    Returns:
        ``(ink, velocity)`` fields.
    """
    def carried(run, held, velocity, spots, step):
        middle = spots - velocity * step * 0.5
        back = spots - sample(velocity, middle, run.aspect) * step
        return sample(held, back, run.aspect)

    def crisp(run, held, velocity, spots, step):
        # Carried on and back again, the difference put back, held between its neighbours.
        ahead = carried(run, held, velocity, spots, step)
        behind = carried(run, ahead, velocity, spots, -step)
        fixed = ahead + (held - behind) * 0.5
        planes = held.permute(2, 0, 1)[None]
        high = F.max_pool2d(planes, 3, 1, 1)[0].permute(1, 2, 0)
        low = -F.max_pool2d(-planes, 3, 1, 1)[0].permute(1, 2, 0)
        return torch.minimum(torch.maximum(fixed, carried(run, low, velocity, spots, step)),
                             carried(run, high, velocity, spots, step))

    def curled(velocity, step, rows):
        u, v = velocity[..., 0], velocity[..., 1]
        turn = (torch.gradient(v, dim=1)[0] - torch.gradient(u, dim=0)[0]) * rows
        gy, gx = torch.gradient(turn.abs())
        length = (gx * gx + gy * gy).sqrt() + 1e-5
        return velocity + torch.stack((gy / length * turn, -gx / length * turn), -1) * swirl * step / rows * 8

    def stepped(run, velocity, dye, rows, count):
        spots = run.grid(rows)
        step = 1 / run.fps / count
        pushed = run.drawn(push, rows, VECTOR)[..., :2]
        # Slight movement in the measurement does not stir the fluid.
        share = ((pushed.norm(dim=-1, keepdim=True) - 0.02) / 0.08).clamp(0, 1) * strength
        poured = run.drawn(ink, rows, COLOR)
        open_ = None if block is None else 1 - run.drawn(block, rows, VALUE).clamp(0, 1)
        for _ in range(count):
            velocity = carried(run, velocity, velocity, spots, step) * math.exp(-calm * step)
            velocity = velocity + (pushed - velocity) * (share / count).clamp(0, 1)
            if swirl:
                velocity = curled(velocity, step, rows)
            for _ in range(1 if open_ is None else 3):
                velocity = _gathered(velocity if open_ is None else velocity * open_)
            velocity = velocity.clamp(-8, 8)
            dye = crisp(run, dye, velocity, spots, step).clamp_min(0) * math.exp(-fade * step)
        return velocity, poured + dye * (1 - poured[..., 3:])

    def value(run):
        run.used.add(dyed)
        rows, count = max(32, int(detail)), max(1, int(substeps))
        if run.draft:
            rows, count = min(rows, DRAFT_ROWS), min(count, DRAFT_STEPS)
        wanted = run.frame
        reached, velocity, dye = run.kept.get(dyed, (None, None, None))
        if reached is None or reached > wanted:
            height, width = run.size_at(rows)
            run.seek(0)
            velocity, dye = torch.zeros(height, width, 2, device=run.device), run.drawn(ink, rows, COLOR)
            reached = 0
        while reached < wanted:
            reached += 1
            run.seek(reached)
            velocity, dye = stepped(run, velocity, dye, rows, count)
            run.kept[dyed] = (reached, velocity, dye)
        run.frame = wanted
        run.kept[dyed] = (reached, velocity, dye)
        return velocity, dye

    def read(which):
        def body(place):
            held = place.run.once(dyed, "fluid", lambda: value(place.run))
            read = sample(held[which], place.xy, place.run.aspect)
            return read if which else way(*read.unbind(-1))
        return body

    parents = (push, ink, block)
    dyed = Field(COLOR, read(1), parents, timed=True, op=("raster", {"draw": lambda run: run.once(dyed, "fluid", lambda: value(run))[1], "edge": "clamp"}))
    return dyed, Field(VECTOR, read(0), parents, timed=True)
