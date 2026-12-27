"""Audio plug-ins held open for the nodes and their panels, wherever they run."""

from __future__ import annotations

import queue
import threading
import time

from ...config import load_config

__all__ = ["OPENING", "PLAYING", "Holder", "PluginError", "borrowed", "close_all"]

#: Seconds a plug-in may take to open, and to give a sign of life while it plays.
OPENING, PLAYING = 60.0, 60.0

#: Plug-ins kept open for their panels, and seconds one is kept unused.
MOST_KEPT, KEPT_FOR = 3, 90.0


class PluginError(ValueError):
    """A plug-in that could not be opened, or stopped while it was in use."""


class Holder:
    """One open plug-in and the way to speak to it.

    Attributes:
        entry: The plug-in's catalogue entry.
        info: What the plug-in said of itself when it was opened.
        answers: ``(answer, bytes)`` as they come, ``(None, b"")`` once there will be no more.
        lost: What is said of the rest of ComfyUI where it crashes.
        ended: What is said where it is given up on.
    """

    lost, ended = "", ""

    def __init__(self, entry):
        self.entry, self.info, self.used, self.lock = entry, None, time.monotonic(), threading.Lock()
        self.answers: queue.SimpleQueue = queue.SimpleQueue()

    def alive(self) -> bool:
        """Whether it can still be spoken to."""
        raise NotImplementedError

    def close(self) -> None:
        """Let go of the plug-in now."""
        raise NotImplementedError

    def send(self, asked: dict, data: bytes) -> None:
        """Hand over a request.

        Raises:
            OSError: Nothing is there to take it.
        """
        raise NotImplementedError

    def heard(self) -> float:
        """When it last gave a sign of life, on the monotonic clock."""
        return 0.0

    def ask(self, asked: dict, data: bytes = b"", patience: float = OPENING, step=None) -> tuple[dict, bytes]:
        """Send a request and wait for its answer.

        Args:
            asked: The request.
            data: Bytes that go with it.
            patience: Seconds without a sign of life after which the plug-in is given up on.
            step: Called with the share done, 0 to 1, as it plays; raises to stop it.

        Raises:
            PluginError: The plug-in refused, crashed or hung.
        """
        name = self.entry.name
        try:
            self.send(asked, data)
        except OSError:
            self.close()
            raise PluginError(f"{name} stopped working. {self.lost}") from None
        heard = time.monotonic()
        while True:
            try:
                answer, held = self.answers.get(timeout=0.25)
            except queue.Empty:
                if step is not None:
                    self._step(step, None)
                if time.monotonic() - max(heard, self.heard()) > patience:
                    self.close()
                    raise PluginError(f"{name} gave no answer for {patience:.0f} seconds and was {self.ended}. It may be waiting for its "
                                      "licence or a window: open it once in a music program first") from None
                continue
            heard = time.monotonic()
            if answer is None:
                self.close()
                raise PluginError(f"{name} crashed. {self.lost}. Another version of it, or its VST3 or CLAP twin, may work")
            if not answer.get("done"):
                if step is not None:
                    self._step(step, float(answer.get("share", 0.0)))
                continue
            self.used = time.monotonic()
            if answer.get("error"):
                raise PluginError(f"{name}: {answer['error']}")
            return answer, held

    def _step(self, step, share) -> None:
        try:
            step(share)
        except BaseException:
            self.close()
            raise


def _made(entry) -> Holder:
    """A holder of the kind config.yaml asks for."""
    if (load_config().get("plugins") or {}).get("separate_process") is True:
        from .helper import Helper

        return Helper(entry)
    from .inside import Inside

    return Inside(entry)


_kept: dict = {}
_guard = threading.Lock()


def _tidy() -> None:
    """Let go of plug-ins that died, that nobody has used for a while, or that are one too many."""
    now = time.monotonic()
    for key, holder in sorted(_kept.items(), key=lambda pair: pair[1].used):
        if holder.lock.locked():
            continue
        if not holder.alive() or now - holder.used > KEPT_FOR or len(_kept) > MOST_KEPT:
            _kept.pop(key).close()


def _sweep() -> None:
    while True:
        time.sleep(15)
        with _guard:
            _tidy()
            if not _kept:
                return


class borrowed:
    """An open plug-in, opened now or still open from before, for one caller at a time.

    Args:
        entry: The plug-in's catalogue entry.
        wait: Seconds to wait for whoever is using it, or ``-1`` for as long as it takes.
    """

    def __init__(self, entry, wait: float = -1):
        self.entry, self.wait = entry, wait

    def __enter__(self) -> Holder:
        with _guard:
            holder = _kept.get(self.entry.key)
            if holder is None or not holder.alive():
                alone = not _kept
                holder = _kept[self.entry.key] = _made(self.entry)
                _tidy()
                if alone:
                    threading.Thread(target=_sweep, name="was-plugin-sweep", daemon=True).start()
        if not holder.lock.acquire(timeout=self.wait):
            raise PluginError(f"{self.entry.name} is playing. Its knobs can be read once it has finished")
        self.holder = holder
        try:
            if holder.info is None:
                asked = {"op": "open", "sort": self.entry.sort, "path": str(self.entry.path), "id": self.entry.id,
                         "instrument": self.entry.instrument}
                holder.info = holder.ask(asked)[0]
        except BaseException:
            holder.close()
            holder.lock.release()
            raise
        return holder

    def __exit__(self, *failure) -> None:
        self.holder.used = time.monotonic()
        self.holder.lock.release()


def close_all() -> None:
    """Let go of every plug-in."""
    with _guard:
        while _kept:
            _kept.popitem()[1].close()
