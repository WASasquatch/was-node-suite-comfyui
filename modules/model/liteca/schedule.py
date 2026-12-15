"""Which steps of a LiteCa run sample in full: a warm-up with a fixed refresh interval, or a list."""

from __future__ import annotations

__all__ = ["fixed", "parse_steps"]


def fixed(total: int, warmup_steps: int, refresh_interval: int) -> set[int]:
    """Full steps of a run with a warm-up and a fixed refresh interval.

    Args:
        total: Steps in the run.
        warmup_steps: Leading steps that all sample in full.
        refresh_interval: Steps from one full step to the next after the warm-up.

    Returns:
        The full step indices, counting from 0.
    """
    warmup = max(1, int(warmup_steps))
    interval = max(1, int(refresh_interval))
    return {step for step in range(total) if step < warmup or (step - warmup + 1) % interval == 0}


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
