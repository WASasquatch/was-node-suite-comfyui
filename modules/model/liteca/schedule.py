"""Which steps of a LiteCa run sample in full: a speed planned from the step count, a warm-up with a
fixed refresh interval, or a list."""

from __future__ import annotations

__all__ = ["SPEEDS", "cooldown", "fixed", "planned", "parse_steps"]

#: Speed -> (fewest cached steps in a row, run steps per further cached step in a row).
RUNS = {"quality": (1, 25), "balanced": (2, 16), "fast": (3, 10)}

#: Speed -> (run steps, most cached steps in a row) for runs shorter than that many steps.
SHORT_RUNS = {"quality": (), "balanced": ((20, 1),), "fast": ((20, 1),)}

#: The speeds that plan their own full steps.
SPEEDS = tuple(RUNS)

#: Share of a run's leading steps that sample in full under a speed.
WARMUP_SHARE = 0.15


def fixed(total: int, warmup_steps: int, refresh_interval: int) -> set[int]:
    """Full steps of a run with a warm-up, a fixed refresh interval and a full last step.

    Args:
        total: Steps in the run.
        warmup_steps: Leading steps that all sample in full.
        refresh_interval: Steps from one full step to the next after the warm-up.

    Returns:
        The full step indices, counting from 0.
    """
    warmup = max(1, int(warmup_steps))
    interval = max(1, int(refresh_interval))
    return {step for step in range(total) if step < warmup or step == total - 1 or (step - warmup + 1) % interval == 0}


def cooldown(total: int, end: float) -> set[int]:
    """The steps from ``end`` of the run onward, which all sample in full.

    Args:
        total: Steps in the run.
        end: Share of the run after which every step is full; 1.0 keeps only the last step.

    Returns:
        The step indices counting from 0.
    """
    first = min(int(total) - 1, round(int(total) * float(end)))
    return set(range(max(0, first), int(total)))


def planned(total: int, speed: str, max_order: int, start: float = WARMUP_SHARE,
            end: float = 1.0) -> tuple[set[int], int, int]:
    """Full steps a speed plans for a run of ``total`` steps.

    Args:
        total: Steps in the run.
        speed: One of :data:`SPEEDS`.
        max_order: Highest derivative the forecast uses; the warm-up holds one more full step.
        start: Share of the run that all samples in full first.
        end: Share of the run after which every step samples in full.

    Returns:
        ``(steps, warmup, interval)``: the full step indices counting from 0, the warm-up and the
        refresh interval they follow.
    """
    shortest, per = RUNS[speed]
    cached = max(shortest, int(total) // per)
    for below, most in SHORT_RUNS[speed]:
        if int(total) < below:
            cached = min(cached, most)
            break
    interval = cached + 1
    warmup = max(int(max_order) + 1, round(int(total) * float(start)))
    return fixed(total, warmup, interval) | cooldown(total, end), warmup, interval


def parse_steps(text: str, total: int) -> set[int]:
    """Full steps from a list such as ``0, 1, 4, 8``.

    Args:
        text: Step indices counting from 0, separated by commas or spaces.
        total: Steps in the run.

    Returns:
        The full step indices.

    Raises:
        ValueError: An entry is not a number, the list does not start at 0 or rise, or a step lies
            past the run.
    """
    parts = str(text or "").replace(",", " ").split()
    try:
        steps = [int(part) for part in parts]
    except ValueError:
        raise ValueError(
            f"anchor_steps `{text}` holds something that is not a step number. Write step indices "
            "such as 0, 1, 4, 8."
        ) from None
    if not steps or steps[0] != 0 or any(b <= a for a, b in zip(steps, steps[1:])):
        raise ValueError(
            f"anchor_steps `{text}` must start at 0 and rise, such as 0, 1, 4, 8: step 0 always "
            "samples in full."
        )
    if steps[-1] >= total:
        raise ValueError(
            f"anchor_steps names step {steps[-1]}, but this run has steps 0 to {total - 1}."
        )
    return set(steps)
