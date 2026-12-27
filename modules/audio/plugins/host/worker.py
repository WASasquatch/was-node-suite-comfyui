"""What an audio plug-in is asked, and the helper process it can run in, until its standard input closes.

Requests and answers there are each a length, a line of JSON and the bytes that go with it.
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.util
import json
import os
import struct
import sys
import time

#: Bytes of JSON one request may hold.
MOST_JSON = 32 * 1024 * 1024

#: Seconds of silence a plug-in is given to settle before it is heard, and between two pumps of its window messages.
SETTLE, PUMP = 0.25, 24

#: Seconds a plug-in is given to hand on the names its knobs have with a preset.
NAMING = 0.2

#: Samples handed over at once while a knob is moving, few enough that its steps are not heard.
FINE = 32


def beside(name: str):
    """A module that lies next to this file."""
    if __package__:
        return importlib.import_module(f".{name}", __package__)
    if name not in sys.modules:
        about = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}.py"))
        sys.modules[name] = importlib.util.module_from_spec(about)
        about.loader.exec_module(sys.modules[name])
    return sys.modules[name]


class Wire:
    """Requests read and answers written, apart from anything a plug-in prints."""

    def __init__(self):
        self.source = os.fdopen(os.dup(0), "rb", buffering=0)
        self.answers = os.fdopen(os.dup(1), "wb", buffering=0)
        # What the plug-in prints goes to the error output, and never into the answers.
        os.dup2(2, 1)

    def _exactly(self, count: int) -> bytes:
        parts, left = [], count
        while left:
            some = self.source.read(min(left, 1 << 20))
            if not some:
                raise EOFError
            parts.append(some)
            left -= len(some)
        return b"".join(parts)

    def read(self) -> tuple[dict, bytes]:
        """The next request, and the bytes that came with it."""
        size = struct.unpack("<I", self._exactly(4))[0]
        if size > MOST_JSON:
            raise EOFError
        asked = json.loads(self._exactly(size))
        return asked, self._exactly(int(asked.get("bytes", 0)))

    def write(self, answer: dict, data: bytes = b"") -> None:
        """Send an answer, and bytes with it."""
        head = json.dumps({**answer, "bytes": len(data)}).encode()
        view = memoryview(struct.pack("<I", len(head)) + head + data)
        while view:
            view = view[self.answers.write(view):]


def pump() -> None:
    """Hand on the window messages a plug-in has sent itself."""
    if sys.platform != "win32":
        return
    from ctypes import wintypes

    user, message = ctypes.windll.user32, wintypes.MSG()
    for _ in range(256):
        if not user.PeekMessageW(ctypes.byref(message), None, 0, 0, 1):
            break
        user.TranslateMessage(ctypes.byref(message))
        user.DispatchMessageW(ctypes.byref(message))


class Ended(Exception):
    """The plug-in was let go of while it was playing."""


#: Plug-in files opened so far.
_opened: dict = {}


class Served:
    """One plug-in and what is asked of it."""

    def __init__(self, wire: Wire):
        self.wire, self.module, self.plugin, self.sort, self.path = wire, None, None, None, None
        self.preset = (b"", b"")

    def open(self, asked: dict, data: bytes) -> dict:
        """Load a plug-in's file, and make the plug-in wanted or the first of its kind."""
        if self.module is None:
            self.sort = beside({"vst3": "vst3", "clap": "clap"}[asked["sort"]])
            # A file is opened once and stays open, however often its plug-in is.
            self.path = asked["path"]
            self.module = _opened[self.path] = _opened.get(self.path) or self.sort.Module(self.path)
        elif self.path != asked["path"]:
            raise RuntimeError("this helper already holds another plug-in")
        self.classes = self.module.classes()
        if not self.classes:
            raise RuntimeError("it holds nothing that makes or changes sound")
        wanted = asked.get("id")
        self.about = next((each for each in self.classes if each["id"] == wanted), None)
        if self.about is None:
            self.about = next((each for each in self.classes if each["instrument"] == bool(asked.get("instrument"))), self.classes[0])
        self._fresh()
        return {"classes": self.classes, "about": self.about, "knobs": self._knobs()}

    def _fresh(self) -> None:
        """A new copy of the plug-in, as it was made, with the preset in use."""
        if self.plugin is not None:
            self.plugin.stop()
        self.plugin = self.sort.Plugin(self.module, self.about)
        pump()
        if any(self.preset):
            self.plugin.restore(*self.preset)
            pump()

    def _knobs(self) -> list[dict]:
        # Hosts reach MIDI controllers through these; they are not knobs of the plug-in.
        return [knob for knob in self.plugin.knobs() if not (knob["name"].startswith("MIDI CC ") and not knob["group"])]

    def load(self, asked: dict, data: bytes) -> dict:
        """Take up a preset, or none."""
        self.preset = beside("vst3").preset(data) if data else (b"", b"")
        self._fresh()
        return {"knobs": self._knobs()}

    def survey(self, asked: dict, data: bytes) -> dict:
        """Every knob with what it is, once those a node has turned are where it has them."""
        import numpy as np

        self._fresh()
        turned = {int(knob): float(value) for knob, value in asked.get("knobs", {}).items()}
        before = {knob["id"]: knob for knob in self._knobs()} if turned else {}
        # A plug-in that is bypassed takes up no choices, so it is bypassed last.
        last = {knob for knob in turned if before.get(knob, {}).get("bypass")}
        for knob, value in turned.items():
            if knob not in last:
                self.plugin.turn(knob, value)
        # Names and texts are right only once the plug-in has played, with the choices made.
        self.plugin.start(48000)
        still = None if self.about["instrument"] else np.zeros((2, self.sort.BLOCK), np.float32)
        index, until = 0, time.monotonic() + NAMING
        while index < 4 or time.monotonic() < until:
            self.plugin.block(still, (), index * self.sort.BLOCK, 120.0, (), self.sort.BLOCK)
            index += 1
            pump()
            time.sleep(0.005)
        self.plugin.stop()
        pump()
        for knob in last:
            self.plugin.turn(knob, turned[knob])
        self.plugin.renew()
        knobs = beside("survey").surveyed(self.plugin, self._knobs())
        for knob in knobs:
            if knob["id"] in turned:
                value = turned[knob["id"]]
                knob.update(value=value, text=self.plugin.shown(knob["id"], value), home=before.get(knob["id"], {}).get("value", knob["default"]))
        return {"knobs": knobs}

    def text(self, asked: dict, data: bytes) -> dict:
        """What the plug-in writes for some values of a knob."""
        return {"text": [self.plugin.shown(int(asked["knob"]), float(value)) for value in asked["values"][:256]]}

    def place(self, asked: dict, data: bytes) -> dict:
        """Where the plug-in puts a value a person typed, and what it writes there."""
        knob = int(asked["knob"])
        at = self.plugin.placed(knob, str(asked["words"])[:120])
        return {"at": at, "text": "" if at is None else self.plugin.shown(knob, at)}

    def play(self, asked: dict, data: bytes) -> tuple[dict, bytes]:
        """Play notes or sound through the plug-in from the beginning."""
        import numpy as np

        rate, tempo, length = int(asked["rate"]), float(asked["tempo"]), int(asked["samples"])
        sound = np.frombuffer(data, np.float32).reshape(2, -1) if data else None
        self._fresh()
        plugin, block = self.plugin, FINE if any(asked.get("moves", {}).values()) else self.sort.BLOCK
        for knob, value in asked.get("knobs", {}).items():
            plugin.turn(int(knob), float(value))
        plugin.start(rate)
        moves = [(int(knob), np.asarray(points, np.float64)) for knob, points in asked.get("moves", {}).items() if points]
        still = np.zeros((2, block), np.float32)
        for index in range(max(1, int(SETTLE * rate / block))):
            now = [(knob, [(0, float(points[0, 1]))]) for knob, points in moves] if not index else ()
            plugin.block(None if sound is None else still, (), 0, tempo, now, block)
            if index % 8 == 0:
                pump()
        late = plugin.latency
        total = length + late
        events = []
        for number, (start, end, pitch, strength) in enumerate(asked.get("notes", ())):
            events += [(int(start), 1, number, int(pitch), float(strength)), (max(int(start) + 1, int(end)), 0, number, int(pitch), 0.0)]
        events.sort(key=lambda event: event[:2])
        out, place, last = np.zeros((2, total), np.float32), 0, {}
        for at in range(0, total, block):
            count = min(block, total - at)
            here = []
            while place < len(events) and events[place][0] < at + block:
                when, on, number, pitch, strength = events[place]
                here.append((max(0, when - at), bool(on), pitch, strength, number))
                place += 1
            now = []
            for knob, points in moves:
                value = float(np.interp(at / rate, points[:, 0], points[:, 1]))
                if abs(value - last.get(knob, -1.0)) > 1e-5:
                    now.append((knob, [(0, value)]))
                    last[knob] = value
            heard = None
            if sound is not None:
                heard = still.copy()
                some = sound[:, at:at + block]
                heard[:, :some.shape[1]] = some
            made = plugin.block(heard, here, at, tempo, now, block)
            out[:, at:at + count] = made[:2, :count] if len(made) > 1 else made[:1, :count]
            if at // block % (PUMP * self.sort.BLOCK // block) == 0:
                pump()
                self.wire.write({"share": at / total})
        plugin.stop()
        return {"latency": late}, out[:, late:].tobytes()


def settled() -> None:
    """Make this thread one that plug-ins can put their windows on."""
    if sys.platform == "win32":
        ctypes.windll.ole32.OleInitialize(None)


def answered(served: Served, asked: dict, data: bytes) -> tuple[dict, bytes]:
    """What a plug-in answers a request with, its failures put in words."""
    try:
        answer = getattr(served, {"open": "open", "load": "load", "survey": "survey", "text": "text", "place": "place", "play": "play"}[asked["op"]])(asked, data)
    except Ended:
        raise
    except Exception as error:  # noqa: BLE001
        return {"done": True, "error": str(error)[:500] or type(error).__name__}, b""
    answer, data = answer if isinstance(answer, tuple) else (answer, b"")
    return {"done": True, **answer}, data


def main() -> None:
    """Serve requests until there are no more."""
    if sys.platform == "win32":
        # No box on the screen when a plug-in crashes.
        ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    settled()
    wire = Wire()
    served = Served(wire)
    while True:
        try:
            asked, data = wire.read()
        except EOFError:
            break
        wire.write(*answered(served, asked, data))
    # A plug-in's own ending is not waited for.
    os._exit(0)


if __name__ == "__main__":
    main()
