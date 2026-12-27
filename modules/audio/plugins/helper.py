"""The process an audio plug-in runs in where config.yaml asks for one of its own."""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
import threading
from pathlib import Path

from .holder import Holder

__all__ = ["Helper"]

#: The one program this module ever starts, by this Python.
WORKER = Path(__file__).with_name("host") / "worker.py"

#: Variables that hold keys and passwords, which a plug-in is not handed.
SECRET = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|ACCESS_KEY|CREDENTIAL|PRIVATE_KEY", re.IGNORECASE)


class Helper(Holder):
    """A process holding one plug-in, so one that crashes or hangs ends alone."""

    lost, ended = "It ran apart from ComfyUI, so nothing else was lost", "ended"

    def __init__(self, entry):
        super().__init__(entry)
        surroundings = {name: value for name, value in os.environ.items() if not SECRET.search(name)}
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.process = subprocess.Popen(  # noqa: S603
            [sys.executable, "-u", str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=str(WORKER.parent), env=surroundings, creationflags=flags, shell=False)
        threading.Thread(target=self._listen, name="was-plugin-answers", daemon=True).start()

    def _exactly(self, count: int) -> bytes:
        parts, left = [], count
        while left:
            some = self.process.stdout.read(min(left, 1 << 20))
            if not some:
                raise EOFError
            parts.append(some)
            left -= len(some)
        return b"".join(parts)

    def _listen(self) -> None:
        try:
            while True:
                size = struct.unpack("<I", self._exactly(4))[0]
                answer = json.loads(self._exactly(size))
                self.answers.put((answer, self._exactly(int(answer.get("bytes", 0)))))
        except Exception:  # noqa: BLE001
            self.answers.put((None, b""))

    def alive(self) -> bool:
        return self.process.poll() is None

    def close(self) -> None:
        if self.alive():
            self.process.kill()
        try:
            self.process.wait(5)
        except subprocess.TimeoutExpired:
            pass

    def send(self, asked: dict, data: bytes) -> None:
        head = json.dumps({**asked, "bytes": len(data)}).encode()
        self.process.stdin.write(struct.pack("<I", len(head)) + head + data)
        self.process.stdin.flush()
