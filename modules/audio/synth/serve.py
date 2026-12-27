"""What every synthesizer node does with the sound it has made."""

from __future__ import annotations

__all__ = ["finished", "sharing", "stepping"]

#: The highest level a synthesizer hands on.
CEILING = 0.97


def finished(sound, volume_db: float):
    """A sound at the level asked for, as a waveform ``(1, 2, samples)``, and what was done to it.

    Args:
        sound: ``(2, samples)``.
        volume_db: Decibels added.

    Returns:
        ``(waveform, facts)``. Where it would pass full level the whole is turned down, by ``lowered_db``.
    """
    sound = sound * 10 ** (float(volume_db) / 20)
    peak = float(sound.abs().amax()) if sound.numel() else 0.0
    lowered = 0.0
    if peak > CEILING:
        import math

        lowered = 20 * math.log10(CEILING / peak)
        sound = sound * (CEILING / peak)
    return sound[None].contiguous(), {"lowered_db": round(lowered, 2)}


def stepping(count: int):
    """Something to call after each of ``count`` notes, which moves the progress bar and heeds a stop."""
    from ...interface.progress import progress_bar

    try:
        from comfy.model_management import throw_exception_if_processing_interrupted as heed
    except ImportError:
        def heed():
            return None

    bar = progress_bar(max(1, count))

    def step():
        heed()
        bar.update(1)

    return step


def sharing():
    """Something to call with the share done, 0 to 1 or ``None``, which moves the progress bar and heeds a stop."""
    from ...interface.progress import progress_bar

    try:
        from comfy.model_management import throw_exception_if_processing_interrupted as heed
    except ImportError:
        def heed():
            return None

    bar, done = progress_bar(100), [0]

    def step(share):
        heed()
        whole = int(100 * (share or 0))
        if whole > done[0]:
            bar.update(whole - done[0])
            done[0] = whole

    return step
