"""CLAP plug-ins loaded and played through ctypes.

The structures follow the CLAP headers, copyright Alexandre Bique, under the MIT licence in ``LICENSE.clap``. This file is
run by the helper process alone.
"""

from __future__ import annotations

import ctypes as c
import math
import os
import sys

import numpy as np

WINDOWS, MAC = sys.platform == "win32", sys.platform == "darwin"

NOTE_ON, NOTE_OFF, KNOB, TRANSPORT = 0, 1, 5, 9
STEPPED, HIDDEN, READ_ONLY, BYPASS = 1, 4, 8, 16

#: Most parameters of one plug-in that are listed, and samples handed over at once.
MOST_PARAMETERS, BLOCK = 20_000, 512

P = c.c_void_p


class Version(c.Structure):
    _fields_ = [("major", c.c_uint32), ("minor", c.c_uint32), ("revision", c.c_uint32)]


class Entry(c.Structure):
    _fields_ = [("version", Version), ("init", c.CFUNCTYPE(c.c_bool, c.c_char_p)), ("deinit", c.CFUNCTYPE(None)),
                ("get_factory", c.CFUNCTYPE(P, c.c_char_p))]


class Descriptor(c.Structure):
    _fields_ = [("version_", Version), ("id", c.c_char_p), ("name", c.c_char_p), ("vendor", c.c_char_p), ("url", c.c_char_p),
                ("manual", c.c_char_p), ("support", c.c_char_p), ("version", c.c_char_p), ("description", c.c_char_p),
                ("features", c.POINTER(c.c_char_p))]


class Host(c.Structure):
    _fields_ = [("version_", Version), ("data", P), ("name", c.c_char_p), ("vendor", c.c_char_p), ("url", c.c_char_p),
                ("version", c.c_char_p), ("get_extension", P), ("request_restart", P), ("request_process", P),
                ("request_callback", P)]


class Header(c.Structure):
    _fields_ = [("size", c.c_uint32), ("time", c.c_uint32), ("space", c.c_uint16), ("kind", c.c_uint16), ("flags", c.c_uint32)]


class NoteEvent(c.Structure):
    _fields_ = [("header", Header), ("note", c.c_int32), ("port", c.c_int16), ("channel", c.c_int16), ("key", c.c_int16),
                ("velocity", c.c_double)]


class KnobEvent(c.Structure):
    _fields_ = [("header", Header), ("knob", c.c_uint32), ("cookie", P), ("note", c.c_int32), ("port", c.c_int16),
                ("channel", c.c_int16), ("key", c.c_int16), ("value", c.c_double)]


class Transport(c.Structure):
    _fields_ = [("header", Header), ("flags", c.c_uint32), ("beats", c.c_int64), ("seconds", c.c_int64), ("tempo", c.c_double),
                ("tempo_inc", c.c_double), ("loop_start_beats", c.c_int64), ("loop_end_beats", c.c_int64),
                ("loop_start_seconds", c.c_int64), ("loop_end_seconds", c.c_int64), ("bar_start", c.c_int64), ("bar", c.c_int32),
                ("over", c.c_uint16), ("under", c.c_uint16)]


class InEvents(c.Structure):
    _fields_ = [("ctx", P), ("size", P), ("get", P)]


class OutEvents(c.Structure):
    _fields_ = [("ctx", P), ("push", P)]


class Buffer(c.Structure):
    _fields_ = [("data32", c.POINTER(c.POINTER(c.c_float))), ("data64", P), ("channels", c.c_uint32), ("latency", c.c_uint32),
                ("constant", c.c_uint64)]


class Process(c.Structure):
    _fields_ = [("steady", c.c_int64), ("frames", c.c_uint32), ("transport", c.POINTER(Transport)), ("ins", c.POINTER(Buffer)),
                ("outs", c.POINTER(Buffer)), ("in_count", c.c_uint32), ("out_count", c.c_uint32), ("in_events", c.POINTER(InEvents)),
                ("out_events", c.POINTER(OutEvents))]


class KnobInfo(c.Structure):
    _fields_ = [("id", c.c_uint32), ("flags", c.c_uint32), ("cookie", P), ("name", c.c_char * 256), ("module", c.c_char * 1024),
                ("low", c.c_double), ("high", c.c_double), ("default", c.c_double)]


class PortInfo(c.Structure):
    _fields_ = [("id", c.c_uint32), ("name", c.c_char * 256), ("flags", c.c_uint32), ("channels", c.c_uint32),
                ("sort", c.c_char_p), ("pair", c.c_uint32)]


class StreamOf(c.Structure):
    _fields_ = [("ctx", P), ("call", P)]


_shapes: dict = {}


def ask(table: int, index: int, answers, takes: tuple, *given):
    """Call the function kept ``index`` places into a table of pointers."""
    shape = _shapes.get((answers, takes))
    if shape is None:
        shape = _shapes[(answers, takes)] = c.CFUNCTYPE(answers, *takes)
    place = c.cast(table, c.POINTER(P))[index]
    if not place:
        return None
    return shape(place)(*given)


def _words(text) -> str:
    return (text or b"").decode("utf-8", "replace")


class Module:
    """A ``.clap`` file, loaded once for the life of the process."""

    def __init__(self, path: str):
        binary = path
        if os.path.isdir(path):
            binary = os.path.join(path, "Contents", "MacOS", os.path.splitext(os.path.basename(path))[0])
        self.library = c.CDLL(binary, winmode=0x8) if WINDOWS else c.CDLL(binary)
        self.entry = Entry.in_dll(self.library, "clap_entry")
        if self.entry.version.major < 1:
            raise RuntimeError("it was made for an unfinished version of CLAP")
        if not self.entry.init(os.fsencode(path)):
            raise RuntimeError("it refused to start")
        self.factory = self.entry.get_factory(b"clap.plugin-factory")
        if not self.factory:
            raise RuntimeError("it holds no plug-ins")
        self._offer()

    def _offer(self) -> None:
        """The host as the plug-in sees it."""
        nothing, yes = c.CFUNCTYPE(None, P), c.CFUNCTYPE(c.c_bool, P)
        self.wanted = False

        def callback(host):
            self.wanted = True

        self.held = [nothing(lambda host: None), nothing(callback), yes(lambda host: True),
                     c.CFUNCTYPE(None, P, c.c_uint32)(lambda host, flags: None),
                     c.CFUNCTYPE(None, P, c.c_uint32, c.c_uint32)(lambda host, knob, flags: None),
                     c.CFUNCTYPE(None, P, c.c_int32, c.c_char_p)(lambda host, how, said: None)]
        quiet, call, true, rescan, clear, log = (c.cast(each, P).value for each in self.held)
        self.offered = {b"clap.params": (P * 3)(rescan, clear, quiet), b"clap.state": (P * 1)(quiet), b"clap.latency": (P * 1)(quiet),
                        b"clap.tail": (P * 1)(quiet), b"clap.thread-check": (P * 2)(true, true), b"clap.log": (P * 1)(log)}
        find = c.CFUNCTYPE(P, P, c.c_char_p)(lambda host, name: c.addressof(self.offered[name]) if name in self.offered else None)
        self.held.append(find)
        self.host = Host(Version(1, 2, 0), None, b"ComfyUI", b"ComfyUI", b"", b"1", c.cast(find, P).value, quiet, quiet, call)

    def classes(self) -> list[dict]:
        """The plug-ins it holds."""
        found = []
        for index in range(min(4096, ask(self.factory, 0, c.c_uint32, (P,), self.factory) or 0)):
            place = ask(self.factory, 1, P, (P, c.c_uint32), self.factory, index)
            if not place:
                continue
            about = c.cast(place, c.POINTER(Descriptor))[0]
            kinds, at = [], 0
            while about.features and about.features[at] and at < 64:
                kinds.append(_words(about.features[at]))
                at += 1
            found.append({"id": _words(about.id), "name": _words(about.name), "vendor": _words(about.vendor),
                          "version": _words(about.version), "kinds": kinds, "instrument": "instrument" in kinds})
        return found


class Plugin:
    """One plug-in, ready to be set and played.

    Attributes:
        about: What its module says of it.
        latency: Samples it answers late by, known once it has been started.
    """

    def __init__(self, module: Module, about: dict):
        self.module, self.about, self.latency, self.running = module, about, 0, False
        self.plugin = ask(module.factory, 2, P, (P, P, c.c_char_p), module.factory, c.addressof(module.host), about["id"].encode())
        if not self.plugin:
            raise RuntimeError("it could not be made")
        if not self._own(2, c.c_bool):
            raise RuntimeError("it refused to start")
        self.params, self.keeps = self._ability(b"clap.params"), self._ability(b"clap.state")
        self.info: dict[int, KnobInfo] = {}
        self.moved: dict[int, float] = {}
        self._list()

    def _own(self, index, answers, takes=(), *given):
        return ask(self.plugin, index, answers, (P, *takes), self.plugin, *given)

    def _ability(self, name: bytes):
        return self._own(10, P, (c.c_char_p,), name)

    def _list(self) -> None:
        if self.params:
            for index in range(min(MOST_PARAMETERS, ask(self.params, 0, c.c_uint32, (P,), self.plugin) or 0)):
                info = KnobInfo()
                if ask(self.params, 1, c.c_bool, (P, c.c_uint32, P), self.plugin, index, c.addressof(info)):
                    self.info[info.id] = info

    def settle(self) -> None:
        """Do what the plug-in asked to have done between blocks."""
        if self.module.wanted:
            self.module.wanted = False
            self._own(11, None)

    # What it is ------------------------------------------------------------------------------------------------------

    def state(self) -> tuple[bytes, bytes]:
        """Its state as the plug-in writes it, and nothing."""
        data = bytearray()

        def write(stream, source, size):
            data.extend(c.string_at(source, size))
            return size

        call = c.CFUNCTYPE(c.c_int64, P, P, c.c_uint64)(write)
        stream = StreamOf(None, c.cast(call, P).value)
        if self.keeps:
            ask(self.keeps, 0, c.c_bool, (P, P), self.plugin, c.addressof(stream))
        return bytes(data), b""

    def restore(self, component: bytes, controller: bytes = b"") -> None:
        """Put back a state."""
        if not component or not self.keeps:
            return
        at = [0]

        def read(stream, into, size):
            some = component[at[0]:at[0] + size]
            if some:
                c.memmove(into, some, len(some))
            at[0] += len(some)
            return len(some)

        call = c.CFUNCTYPE(c.c_int64, P, P, c.c_uint64)(read)
        stream = StreamOf(None, c.cast(call, P).value)
        if not ask(self.keeps, 1, c.c_bool, (P, P), self.plugin, c.addressof(stream)):
            raise RuntimeError("it refused the preset, which may belong to another plug-in")
        self.settle()

    def _plain(self, knob: int, value: float) -> float:
        info = self.info[knob]
        return info.low + (info.high - info.low) * min(1.0, max(0.0, value))

    def knobs(self) -> list[dict]:
        """Every knob a person may turn, with its value now, 0 to 1."""
        found = []
        for knob, info in self.info.items():
            if info.flags & (READ_ONLY | HIDDEN):
                continue
            now, span = c.c_double(info.default), (info.high - info.low) or 1.0
            ask(self.params, 2, c.c_bool, (P, c.c_uint32, P), self.plugin, knob, c.addressof(now))
            value = min(1.0, max(0.0, (now.value - info.low) / span))
            steps = min(100_000, max(1, round(info.high - info.low))) if info.flags & STEPPED else 0
            found.append({"id": knob, "name": _words(info.name) or str(knob), "units": "", "steps": steps,
                          "default": min(1.0, max(0.0, (info.default - info.low) / span)), "value": value, "text": self.shown(knob, value),
                          "group": _words(info.module).strip("/").replace("/", ", "), "bypass": bool(info.flags & BYPASS), "program": False})
        return found

    def renew(self) -> None:
        """Read the knobs again, their names and ranges as they are now."""
        self.info.clear()
        self._list()

    def shown(self, knob: int, value: float) -> str:
        """A knob's value as the plug-in writes it."""
        if knob not in self.info:
            return ""
        place = c.create_string_buffer(256)
        if not ask(self.params, 3, c.c_bool, (P, c.c_uint32, c.c_double, P, c.c_uint32), self.plugin, knob, self._plain(knob, value),
                   c.addressof(place), 256):
            return ""
        return _words(place.value)

    def placed(self, knob: int, words: str) -> float | None:
        """Where the plug-in puts a value that was typed, 0 to 1, ``None`` where it cannot read it."""
        info, plain = self.info.get(knob), c.c_double(math.nan)
        if info is None or not ask(self.params, 4, c.c_bool, (P, c.c_uint32, c.c_char_p, P), self.plugin, knob, words.encode()[:255],
                                   c.addressof(plain)):
            return None
        return min(1.0, max(0.0, (plain.value - info.low) / ((info.high - info.low) or 1.0))) if math.isfinite(plain.value) else None

    def turn(self, knob: int, value: float) -> None:
        """Set a knob, 0 to 1."""
        if int(knob) in self.info:
            self.moved[int(knob)] = float(value)

    # Playing ---------------------------------------------------------------------------------------------------------

    def _ports(self, inward: bool) -> list[int]:
        ports = self._ability(b"clap.audio-ports")
        found = []
        if ports:
            for index in range(min(64, ask(ports, 0, c.c_uint32, (P, c.c_bool), self.plugin, inward) or 0)):
                info = PortInfo()
                ask(ports, 1, c.c_bool, (P, c.c_uint32, c.c_bool, P), self.plugin, index, inward, c.addressof(info))
                found.append(max(0, min(64, info.channels)))
        return found

    def start(self, rate: float) -> None:
        """Make it ready to play at a sample rate."""
        render = self._ability(b"clap.render")
        if render:
            ask(render, 1, c.c_bool, (P, c.c_int32), self.plugin, 1)
        self.sides = {True: self._ports(True), False: self._ports(False)}
        if not self._own(4, c.c_bool, (c.c_double, c.c_uint32, c.c_uint32), float(rate), 1, BLOCK):
            raise RuntimeError(f"it does not play at {rate:g} samples a second")
        late = self._ability(b"clap.latency")
        self.latency = min(int(rate) * 10, ask(late, 0, c.c_uint32, (P,), self.plugin) or 0) if late else 0
        if not self._own(6, c.c_bool):
            raise RuntimeError("it refused to play")
        self.rate, self.running = float(rate), True
        self.sound, self.lists = {}, {}
        for side in (True, False):
            buses = []
            for count in self.sides[side]:
                held = np.zeros((max(1, count), BLOCK), np.float32)
                rows = (c.POINTER(c.c_float) * max(1, count))(*(row.ctypes.data_as(c.POINTER(c.c_float)) for row in held))
                buses.append((count, held, rows))
            self.sound[side] = buses
            self.lists[side] = (Buffer * max(1, len(buses)))(*(Buffer(rows, None, count, 0, 0) for count, _, rows in buses))
        self.queue: list = []
        size = c.CFUNCTYPE(c.c_uint32, P)(lambda events: len(self.queue))
        get = c.CFUNCTYPE(P, P, c.c_uint32)(lambda events, index: c.addressof(self.queue[index]) if index < len(self.queue) else None)
        push = c.CFUNCTYPE(c.c_bool, P, P)(lambda events, event: True)
        self.kept = (size, get, push)
        self.heard = InEvents(None, c.cast(size, P).value, c.cast(get, P).value)
        self.answers = OutEvents(None, c.cast(push, P).value)
        self.clock = Transport(Header(c.sizeof(Transport), 0, 0, TRANSPORT, 0), 1 | 2 | 4 | 8 | 16, over=4, under=4)
        self.data = Process(0, BLOCK, c.pointer(self.clock), self.lists[True], self.lists[False], len(self.sound[True]),
                            len(self.sound[False]), c.pointer(self.heard), c.pointer(self.answers))

    def _knob(self, knob: int, value: float, offset: int = 0) -> KnobEvent:
        return KnobEvent(Header(c.sizeof(KnobEvent), offset, 0, KNOB, 0), knob, self.info[knob].cookie, -1, -1, -1, -1,
                         self._plain(knob, value))

    def block(self, sound, events, at: int, tempo: float, moves=(), count: int = BLOCK):
        """Play one block.

        Args:
            sound: ``(2, samples)`` heard by its first input, or ``None``.
            events: ``(offset, on, pitch, strength, number)`` of each note begun or ended.
            at: Samples since the beginning.
            tempo: Beats a minute.
            moves: ``(knob, points)`` for knobs that move by themselves.
            count: Samples wanted where no sound is given.

        Returns:
            ``(channels, samples)`` of its first output.
        """
        count = count if sound is None else sound.shape[1]
        if self.sound[True]:
            wide, held, _ = self.sound[True][0]
            held[:] = 0
            if sound is not None and wide:
                held[:wide, :count] = sound[:wide] if wide <= len(sound) else np.resize(sound, (wide, count))
        queue = [self._knob(knob, value) for knob, value in self.moved.items()]
        self.moved = {}
        queue += [self._knob(knob, value, offset) for knob, points in moves if knob in self.info for offset, value in points]
        queue += [NoteEvent(Header(c.sizeof(NoteEvent), offset, 0, NOTE_ON if on else NOTE_OFF, 0), number, 0, 0, pitch, strength)
                  for offset, on, pitch, strength, number in events]
        self.queue = sorted(queue, key=lambda event: event.header.time)
        beat = at / self.rate * tempo / 60
        self.clock.beats, self.clock.seconds, self.clock.tempo = int(beat * 2 ** 31), int(at / self.rate * 2 ** 31), tempo
        self.clock.bar_start, self.clock.bar = int((beat - beat % 4) * 2 ** 31), int(beat // 4)
        self.data.steady, self.data.frames = at, count
        if self._own(9, c.c_int32, (P,), c.addressof(self.data)) == 0:
            raise RuntimeError("it stopped with an error while playing")
        self.settle()
        if not self.sound[False]:
            return np.zeros((2, count), np.float32)
        return self.sound[False][0][1][:, :count].copy()

    def stop(self) -> None:
        """End playing."""
        if self.running:
            self._own(7, None)
            self._own(5, None)
            self.running = False
