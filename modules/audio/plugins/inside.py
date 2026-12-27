"""Audio plug-ins held in ComfyUI's own process, on one thread that all of them share."""

from __future__ import annotations

import queue
import threading
import time

from .holder import Holder
from .host import worker

__all__ = ["Inside"]


class _Desk:
    """The thread plug-ins are opened, asked and closed on, as a music program does on its own."""

    def __init__(self):
        self.work: queue.SimpleQueue = queue.SimpleQueue()
        self.heard = time.monotonic()
        self.given_up = False
        threading.Thread(target=self._run, name="was-audio-plugins", daemon=True).start()

    def _run(self) -> None:
        worker.settled()
        while not self.given_up:
            try:
                job = self.work.get(timeout=0.5)
            except queue.Empty:
                worker.pump()
                continue
            self.heard = time.monotonic()
            job()
            self.heard = time.monotonic()


class _Wire:
    """What the plug-in's answers are written to."""

    def __init__(self, holder: "Inside"):
        self.holder = holder

    def write(self, answer: dict, data: bytes = b"") -> None:
        if self.holder.closed:
            raise worker.Ended
        self.holder.desk.heard = time.monotonic()
        self.holder.answers.put((answer, data))


_desk: _Desk | None = None


def _shared() -> _Desk:
    global _desk
    if _desk is None or _desk.given_up:
        _desk = _Desk()
    return _desk


class Inside(Holder):
    """A plug-in in ComfyUI's own process."""

    lost, ended = "Restart ComfyUI before using it again", "given up on. Restart ComfyUI before using it again"

    def __init__(self, entry):
        super().__init__(entry)
        self.desk, self.closed, self.served, self.busy = _shared(), False, None, False

    def alive(self) -> bool:
        return not self.closed and not self.desk.given_up

    def heard(self) -> float:
        return self.desk.heard

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        # One that hangs keeps its thread, and the next plug-in gets another.
        if self.busy and time.monotonic() - self.desk.heard > 10:
            self.desk.given_up = True
            return
        self.desk.work.put(self._let_go)

    def _let_go(self) -> None:
        served, self.served = self.served, None
        if served is not None and served.plugin is not None:
            try:
                served.plugin.stop()
            except Exception:  # noqa: BLE001
                pass

    def send(self, asked: dict, data: bytes) -> None:
        if not self.alive():
            raise OSError("closed")
        self.busy = True

        def job() -> None:
            if self.closed:
                return
            if self.served is None:
                self.served = worker.Served(_Wire(self))
            try:
                self.answers.put(worker.answered(self.served, asked, data))
            except worker.Ended:
                pass
            finally:
                self.busy = False

        self.desk.work.put(job)
