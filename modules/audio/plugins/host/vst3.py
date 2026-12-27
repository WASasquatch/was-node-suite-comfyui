"""VST 3 plug-ins loaded and played through ctypes.

The tables follow Steinberg's VST 3 plug-in interfaces, copyright Steinberg Media Technologies GmbH, under the MIT
licence in ``LICENSE.vst3``. Only the helper process runs this file.
"""

from __future__ import annotations

import ctypes as c
import math
import os
import struct
import sys

import numpy as np

WINDOWS, MAC = sys.platform == "win32", sys.platform == "darwin"

OK, FALSE = 0, 1
NO_INTERFACE = c.c_int32(0x80004002).value if WINDOWS else -1
NOT_IMPLEMENTED = c.c_int32(0x80004001).value if WINDOWS else 3

AUDIO, EVENT = 0, 1
INPUT, OUTPUT = 0, 1
STEREO, MONO = 0x3, 0x80000
OFFLINE = 2

CAN_AUTOMATE, READ_ONLY, LIST, HIDDEN, PROGRAM, BYPASS = 1, 2, 8, 16, 1 << 15, 1 << 16

#: Most parameters of one plug-in that are listed, and most samples handed over at once.
MOST_PARAMETERS, BLOCK = 20_000, 512


def uid(a: int, b: int, d: int, e: int) -> bytes:
    """An interface's id as the bytes it is compared by."""
    if WINDOWS:
        return struct.pack("<IHH", a, b >> 16, b & 0xFFFF) + struct.pack(">II", d, e)
    return struct.pack(">IIII", a, b, d, e)


FUNKNOWN = uid(0x00000000, 0x00000000, 0xC0000000, 0x00000046)
FACTORY2 = uid(0x0007B650, 0xF24B4C0B, 0xA464EDB9, 0xF00B2ABB)
FACTORY3 = uid(0x4555A2AB, 0xC1234E57, 0x9B122910, 0x36878931)
STREAM = uid(0xC3BF6EA2, 0x30994752, 0x9B6BF990, 0x1EE33E9B)
COMPONENT = uid(0xE831FF31, 0xF2D54301, 0x928EBBEE, 0x25697802)
PROCESSOR = uid(0x42043F99, 0xB7DA453C, 0xA569E79D, 0x9AAEC33D)
CONTROLLER = uid(0xDCD7BBE3, 0x7742448D, 0xA874AACC, 0x979C759E)
HANDLER = uid(0x93A0BEA3, 0x0BD045DB, 0x8E890B0C, 0xC1E46AC6)
HANDLER2 = uid(0xF040B4B3, 0xA36045EC, 0xABCDC045, 0xB4D5A2CC)
QUEUE = uid(0x01263A18, 0xED074F6F, 0x98C9D356, 0x4686F9BA)
CHANGES = uid(0xA4779663, 0x0BB64A56, 0xB44384A8, 0x466FEB9D)
EVENTS = uid(0x3A2C4214, 0x346349FE, 0xB2C4F397, 0xB9695A44)
MESSAGE = uid(0x936F033B, 0xC6C047DB, 0xBB0882F8, 0x13C1E613)
CONNECTION = uid(0x70A4156F, 0x6E6E4026, 0x989148BF, 0xAA60D8D1)
ATTRIBUTES = uid(0x1E5F0AEB, 0xCC7F4533, 0xA2544011, 0x38AD5EE4)
APPLICATION = uid(0x58E595CC, 0xDB2D4969, 0x8B6AAF8C, 0x36A664E5)
UNITS = uid(0x3D4BD6B5, 0x913A4FD2, 0xA886E768, 0xA5EB92C1)

String128 = c.c_uint16 * 128
P = c.c_void_p


class FactoryInfo(c.Structure):
    _fields_ = [("vendor", c.c_char * 64), ("url", c.c_char * 256), ("email", c.c_char * 128), ("flags", c.c_int32)]


class ClassInfo(c.Structure):
    _fields_ = [("cid", c.c_uint8 * 16), ("cardinality", c.c_int32), ("category", c.c_char * 32), ("name", c.c_char * 64)]


class ClassInfo2(c.Structure):
    _fields_ = [*ClassInfo._fields_, ("flags", c.c_uint32), ("sub", c.c_char * 128), ("vendor", c.c_char * 64),
                ("version", c.c_char * 64), ("sdk", c.c_char * 64)]


class BusInfo(c.Structure):
    _fields_ = [("media", c.c_int32), ("direction", c.c_int32), ("channels", c.c_int32), ("name", String128),
                ("kind", c.c_int32), ("flags", c.c_uint32)]


class ProcessSetup(c.Structure):
    _fields_ = [("mode", c.c_int32), ("size", c.c_int32), ("most", c.c_int32), ("rate", c.c_double)]


class BusBuffers(c.Structure):
    _fields_ = [("channels", c.c_int32), ("silence", c.c_uint64), ("buffers", c.POINTER(c.POINTER(c.c_float)))]


class Context(c.Structure):
    _fields_ = [("state", c.c_uint32), ("rate", c.c_double), ("project", c.c_int64), ("system", c.c_int64), ("continuous", c.c_int64),
                ("music", c.c_double), ("bar", c.c_double), ("cycle_start", c.c_double), ("cycle_end", c.c_double), ("tempo", c.c_double),
                ("over", c.c_int32), ("under", c.c_int32), ("key", c.c_uint8), ("root", c.c_uint8), ("mask", c.c_int16),
                ("subframes", c.c_int32), ("frames", c.c_uint32), ("frame_flags", c.c_uint32), ("clock", c.c_int32)]


class ProcessData(c.Structure):
    _fields_ = [("mode", c.c_int32), ("size", c.c_int32), ("samples", c.c_int32), ("ins", c.c_int32), ("outs", c.c_int32),
                ("inputs", c.POINTER(BusBuffers)), ("outputs", c.POINTER(BusBuffers)), ("changes", P), ("changed", P),
                ("events", P), ("answers", P), ("context", c.POINTER(Context))]


class ParameterInfo(c.Structure):
    _fields_ = [("id", c.c_uint32), ("title", String128), ("short", String128), ("units", String128), ("steps", c.c_int32),
                ("default", c.c_double), ("unit", c.c_int32), ("flags", c.c_int32)]


class UnitInfo(c.Structure):
    _fields_ = [("id", c.c_int32), ("parent", c.c_int32), ("name", String128), ("programs", c.c_int32)]


class ProgramList(c.Structure):
    _fields_ = [("id", c.c_int32), ("name", String128), ("count", c.c_int32)]


class NoteOn(c.Structure):
    _fields_ = [("channel", c.c_int16), ("pitch", c.c_int16), ("tuning", c.c_float), ("velocity", c.c_float), ("length", c.c_int32),
                ("note", c.c_int32)]


class NoteOff(c.Structure):
    _fields_ = [("channel", c.c_int16), ("pitch", c.c_int16), ("velocity", c.c_float), ("note", c.c_int32), ("tuning", c.c_float)]


class _Kinds(c.Union):
    _fields_ = [("on", NoteOn), ("off", NoteOff), ("room", c.c_uint64 * 3)]


class Event(c.Structure):
    _fields_ = [("bus", c.c_int32), ("offset", c.c_int32), ("beat", c.c_double), ("flags", c.c_uint16), ("kind", c.c_uint16),
                ("data", _Kinds)]


def text_of(letters) -> str:
    """UTF-16 letters up to the first empty one."""
    return bytes(letters).decode("utf-16-le", "replace").split("\0")[0]


def put_text(place: int, text: str, most: int = 128) -> None:
    """Text written as UTF-16 at an address holding ``most`` letters."""
    data = text.encode("utf-16-le")[:(most - 1) * 2] + b"\0\0"
    c.memmove(place, data, len(data))


# ---- objects the plug-in answers with -------------------------------------------------------------------------------

_shapes: dict = {}


def ask(thing: int, index: int, answers, takes: tuple, *given):
    """Call method ``index`` of an object by its address."""
    shape = _shapes.get((answers, takes))
    if shape is None:
        shape = _shapes[(answers, takes)] = c.CFUNCTYPE(answers, P, *takes)
    table = c.cast(thing, c.POINTER(P))[0]
    return shape(c.cast(table, c.POINTER(P))[index])(thing, *given)


def ability(thing: int, interface: bytes) -> int | None:
    """Another interface of an object, or ``None`` where it has none."""
    found = P()
    wanted = c.create_string_buffer(interface, 16)
    if ask(thing, 0, c.c_int32, (P, P), c.addressof(wanted), c.addressof(found)) != OK:
        return None
    return found.value


# ---- objects handed to the plug-in ----------------------------------------------------------------------------------


class Offered:
    """An object the plug-in calls back.

    Attributes:
        address: Where the plug-in finds it.
    """

    #: Ids it answers to, and ``(answers, takes, method)`` of each call after the first three.
    interfaces: tuple = ()
    calls: tuple = ()

    def __init__(self):
        shapes = [c.CFUNCTYPE(c.c_int32, P, P, P)(self._ability), c.CFUNCTYPE(c.c_uint32, P)(lambda this: 1000),
                  c.CFUNCTYPE(c.c_uint32, P)(lambda this: 1000)]
        shapes += [c.CFUNCTYPE(answers, P, *takes)(getattr(self, name)) for answers, takes, name in self.calls]
        self._held = shapes
        self._table = (P * len(shapes))(*(c.cast(each, P).value for each in shapes))
        self._place = (P * 1)(c.addressof(self._table))
        self.address = c.addressof(self._place)

    def _ability(self, this, wanted, found):
        if not wanted or not found:
            return NO_INTERFACE
        place = c.cast(found, c.POINTER(P))
        if c.string_at(wanted, 16) in (FUNKNOWN, *self.interfaces):
            place[0] = self.address
            return OK
        place[0] = None
        return NO_INTERFACE


class Stream(Offered):
    """Bytes a plug-in reads its state from, or writes it to."""

    interfaces = (STREAM,)
    calls = ((c.c_int32, (P, c.c_int32, P), "_read"), (c.c_int32, (P, c.c_int32, P), "_write"),
             (c.c_int32, (c.c_int64, c.c_int32, P), "_seek"), (c.c_int32, (P,), "_tell"))

    #: Bytes one state may run to.
    MOST = 256 * 1024 * 1024

    def __init__(self, data: bytes = b""):
        super().__init__()
        self.data, self.at = bytearray(data), 0

    def _read(self, this, into, count, done):
        some = bytes(self.data[self.at:self.at + max(0, count)])
        if some:
            c.memmove(into, some, len(some))
        self.at += len(some)
        if done:
            c.cast(done, c.POINTER(c.c_int32))[0] = len(some)
        return OK

    def _write(self, this, source, count, done):
        if count < 0 or self.at + count > self.MOST:
            return FALSE
        if count:
            self.data[self.at:self.at + count] = c.string_at(source, count)
        self.at += count
        if done:
            c.cast(done, c.POINTER(c.c_int32))[0] = count
        return OK

    def _seek(self, this, place, mode, done):
        self.at = max(0, min(len(self.data), place + (0 if mode == 0 else self.at if mode == 1 else len(self.data))))
        if done:
            c.cast(done, c.POINTER(c.c_int64))[0] = self.at
        return OK

    def _tell(self, this, place):
        c.cast(place, c.POINTER(c.c_int64))[0] = self.at
        return OK


class Attributes(Offered):
    """Named values inside a message between a plug-in's two halves."""

    interfaces = (ATTRIBUTES,)
    calls = ((c.c_int32, (c.c_char_p, c.c_int64), "_put_int"), (c.c_int32, (c.c_char_p, P), "_get_int"),
             (c.c_int32, (c.c_char_p, c.c_double), "_put_float"), (c.c_int32, (c.c_char_p, P), "_get_float"),
             (c.c_int32, (c.c_char_p, P), "_put_text"), (c.c_int32, (c.c_char_p, P, c.c_uint32), "_get_text"),
             (c.c_int32, (c.c_char_p, P, c.c_uint32), "_put_bytes"), (c.c_int32, (c.c_char_p, P, P), "_get_bytes"))

    def __init__(self):
        super().__init__()
        self.held: dict = {}

    def _put_int(self, this, name, value):
        self.held[name] = value
        return OK

    _put_float = _put_int

    def _get_int(self, this, name, place):
        if not isinstance(self.held.get(name), int):
            return FALSE
        c.cast(place, c.POINTER(c.c_int64))[0] = self.held[name]
        return OK

    def _get_float(self, this, name, place):
        if not isinstance(self.held.get(name), float):
            return FALSE
        c.cast(place, c.POINTER(c.c_double))[0] = self.held[name]
        return OK

    def _put_text(self, this, name, letters):
        read, at = c.cast(letters, c.POINTER(c.c_uint16)), 0
        while at < 65536 and read[at]:
            at += 1
        self.held[name] = c.create_string_buffer(c.string_at(letters, at * 2) + b"\0\0")
        return OK

    def _get_text(self, this, name, place, size):
        held = self.held.get(name)
        if held is None or isinstance(held, (int, float)) or size < 2:
            return FALSE
        data = held.raw[:max(0, size - 2)] + b"\0\0"
        c.memmove(place, data, len(data))
        return OK

    def _put_bytes(self, this, name, data, size):
        self.held[name] = c.create_string_buffer(c.string_at(data, size), max(1, size))
        return OK

    def _get_bytes(self, this, name, place, size):
        held = self.held.get(name)
        if held is None or isinstance(held, (int, float)):
            return FALSE
        c.cast(place, c.POINTER(P))[0] = c.addressof(held)
        c.cast(size, c.POINTER(c.c_uint32))[0] = len(held)
        return OK


class Message(Offered):
    """A message a plug-in's two halves send each other."""

    interfaces = (MESSAGE,)
    calls = ((P, (), "_name"), (None, (c.c_char_p,), "_call_it"), (P, (), "_values"))

    def __init__(self):
        super().__init__()
        self.name, self.values = c.create_string_buffer(b"", 1), Attributes()

    def _name(self, this):
        return c.addressof(self.name)

    def _call_it(self, this, name):
        self.name = c.create_string_buffer(name or b"")

    def _values(self, this):
        return self.values.address


class Application(Offered):
    """The host itself, as the plug-in sees it."""

    interfaces = (APPLICATION,)
    calls = ((c.c_int32, (P,), "_name"), (c.c_int32, (P, P, P), "_make"))

    def __init__(self):
        super().__init__()
        self.made: list = []

    def _name(self, this, place):
        put_text(place, "ComfyUI")
        return OK

    def _make(self, this, sort, wanted, place):
        made = {MESSAGE: Message, ATTRIBUTES: Attributes}.get(c.string_at(sort, 16))
        if made is None:
            c.cast(place, c.POINTER(P))[0] = None
            return NO_INTERFACE
        self.made.append(made())
        # Messages are spoken and done with; the last few are kept until the plug-in has read them.
        del self.made[:-512]
        c.cast(place, c.POINTER(P))[0] = self.made[-1].address
        return OK


class Handler(Offered):
    """What a plug-in's knobs report to when they are turned in its own window.

    Attributes:
        turned: Knob id to value, those turned so far.
        restarts: The flags of every restart the plug-in asked for, together.
    """

    interfaces = (HANDLER, HANDLER2)
    calls = ((c.c_int32, (c.c_uint32,), "_begin"), (c.c_int32, (c.c_uint32, c.c_double), "_turn"),
             (c.c_int32, (c.c_uint32,), "_begin"), (c.c_int32, (c.c_int32,), "_restart"))

    def __init__(self):
        super().__init__()
        self.turned: dict = {}
        self.restarts = 0

    def _ability(self, this, wanted, found):
        if found and wanted and c.string_at(wanted, 16) == HANDLER2:
            c.cast(found, c.POINTER(P))[0] = None
            return NO_INTERFACE
        return super()._ability(this, wanted, found)

    def _begin(self, this, knob):
        return OK

    def _turn(self, this, knob, value):
        self.turned[knob] = value
        return OK

    def _restart(self, this, flags):
        self.restarts |= flags
        return OK


class Queue(Offered):
    """The values one knob takes during a block."""

    interfaces = (QUEUE,)
    calls = ((c.c_uint32, (), "_id"), (c.c_int32, (), "_count"), (c.c_int32, (c.c_int32, P, P), "_point"),
             (c.c_int32, (c.c_int32, c.c_double, P), "_add"))

    def __init__(self):
        super().__init__()
        self.knob, self.points = 0, []

    def _id(self, this):
        return self.knob

    def _count(self, this):
        return len(self.points)

    def _point(self, this, index, offset, value):
        if not 0 <= index < len(self.points):
            return FALSE
        c.cast(offset, c.POINTER(c.c_int32))[0], c.cast(value, c.POINTER(c.c_double))[0] = self.points[index]
        return OK

    def _add(self, this, offset, value, index):
        self.points.append((offset, value))
        if index:
            c.cast(index, c.POINTER(c.c_int32))[0] = len(self.points) - 1
        return OK


class Changes(Offered):
    """Every knob that moves during a block."""

    interfaces = (CHANGES,)
    calls = ((c.c_int32, (), "_count"), (P, (c.c_int32,), "_one"), (P, (P, P), "_add"))

    def __init__(self):
        super().__init__()
        self.queues: list[Queue] = []
        self.used = 0

    def clear(self) -> None:
        """Forget the last block."""
        self.used = 0

    def add(self, knob: int, points) -> None:
        """Move a knob: ``(offset, value)`` pairs in time."""
        if self.used == len(self.queues):
            self.queues.append(Queue())
        queue = self.queues[self.used]
        queue.knob, queue.points = knob, list(points)
        self.used += 1

    def _count(self, this):
        return self.used

    def _one(self, this, index):
        return self.queues[index].address if 0 <= index < self.used else None

    def _add(self, this, knob, index):
        self.add(c.cast(knob, c.POINTER(c.c_uint32))[0], [])
        if index:
            c.cast(index, c.POINTER(c.c_int32))[0] = self.used - 1
        return self.queues[self.used - 1].address


class Events(Offered):
    """The notes of a block."""

    interfaces = (EVENTS,)
    calls = ((c.c_int32, (), "_count"), (c.c_int32, (c.c_int32, P), "_one"), (c.c_int32, (P,), "_add"))

    def __init__(self):
        super().__init__()
        self.held: list[Event] = []

    def _count(self, this):
        return len(self.held)

    def _one(self, this, index, place):
        if not 0 <= index < len(self.held):
            return FALSE
        c.memmove(place, c.addressof(self.held[index]), c.sizeof(Event))
        return OK

    def _add(self, this, event):
        return OK


# ---- a plug-in ------------------------------------------------------------------------------------------------------


def _binary(path: str) -> str:
    """The library inside a ``.vst3``, which may be a folder."""
    if not os.path.isdir(path):
        return path
    name = os.path.splitext(os.path.basename(path))[0]
    if WINDOWS:
        machine = "arm64-win" if os.environ.get("PROCESSOR_ARCHITECTURE", "").upper() == "ARM64" else "x86_64-win"
        tries = [(machine, name + ".vst3"), ("arm64ec-win", name + ".vst3"), ("arm64x-win", name + ".vst3")]
    elif MAC:
        tries = [("MacOS", name)]
    else:
        tries = [(f"{os.uname().machine}-linux", name + ".so")]
    for folder, file in tries:
        found = os.path.join(path, "Contents", folder, file)
        if os.path.isfile(found):
            return found
        inside = os.path.join(path, "Contents", folder)
        held = sorted(os.listdir(inside)) if os.path.isdir(inside) else []
        if len(held) == 1:
            return os.path.join(inside, held[0])
    raise RuntimeError("it holds no version for this machine")


class Module:
    """A ``.vst3`` file, loaded once for the life of the process."""

    def __init__(self, path: str):
        binary = _binary(path)
        # The library's own folder is searched for whatever it leans on.
        self.library = c.CDLL(binary, winmode=0x8) if WINDOWS else c.CDLL(binary)
        if WINDOWS:
            begin = getattr(self.library, "InitDll", None)
            begun = begin is None or (setattr(begin, "restype", c.c_bool) or begin())
        elif MAC:
            begun = self._bundle(path)
        else:
            begin = getattr(self.library, "ModuleEntry", None)
            begun = begin is None or (setattr(begin, "restype", c.c_bool) or begin(P(self.library._handle)))
        if not begun:
            raise RuntimeError("it refused to start")
        make = self.library.GetPluginFactory
        make.restype = P
        self.factory = make()
        if not self.factory:
            raise RuntimeError("it answers no factory")
        self.application = Application()
        third = ability(self.factory, FACTORY3)
        if third:
            ask(third, 9, c.c_int32, (P,), self.application.address)

    def _bundle(self, path: str) -> bool:
        core = c.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
        core.CFURLCreateFromFileSystemRepresentation.restype = core.CFBundleCreate.restype = P
        core.CFURLCreateFromFileSystemRepresentation.argtypes = [P, c.c_char_p, c.c_long, c.c_bool]
        core.CFBundleCreate.argtypes = [P, P]
        name = os.fsencode(path)
        self.bundle = core.CFBundleCreate(None, core.CFURLCreateFromFileSystemRepresentation(None, name, len(name), True))
        begin = self.library.bundleEntry
        begin.restype, begin.argtypes = c.c_bool, [P]
        return bool(begin(self.bundle))

    def classes(self) -> list[dict]:
        """The plug-ins it holds."""
        about = FactoryInfo()
        ask(self.factory, 3, c.c_int32, (P,), c.addressof(about))
        second = ability(self.factory, FACTORY2)
        found = []
        for index in range(max(0, min(4096, ask(self.factory, 4, c.c_int32, ())))):
            info = ClassInfo2()
            if second:
                ask(second, 7, c.c_int32, (c.c_int32, P), index, c.addressof(info))
            else:
                ask(self.factory, 5, c.c_int32, (c.c_int32, P), index, c.addressof(info))
            if info.category != b"Audio Module Class":
                continue
            kinds = [kind for kind in info.sub.decode("latin-1").split("|") if kind]
            found.append({"id": bytes(info.cid).hex(), "name": info.name.decode("utf-8", "replace"),
                          "vendor": (info.vendor or about.vendor).decode("utf-8", "replace"),
                          "version": info.version.decode("utf-8", "replace"), "kinds": kinds,
                          "instrument": "Instrument" in kinds})
        return found

    def make(self, cid: bytes, interface: bytes) -> int | None:
        """A new object of a class."""
        found = P()
        sort, wanted = c.create_string_buffer(cid, 16), c.create_string_buffer(interface, 16)
        made = ask(self.factory, 6, c.c_int32, (P, P, P), c.addressof(sort), c.addressof(wanted), c.addressof(found))
        return found.value if made == OK else None


class Plugin:
    """One plug-in, ready to be set and played.

    Attributes:
        about: What its module says of it.
        latency: Samples it answers late by, known once it has been started.
    """

    def __init__(self, module: Module, about: dict):
        self.module, self.about, self.latency, self.running = module, about, 0, False
        host = module.application.address
        self.component = module.make(bytes.fromhex(about["id"]), COMPONENT)
        if not self.component:
            raise RuntimeError("it could not be made")
        if ask(self.component, 3, c.c_int32, (P,), host) != OK:
            raise RuntimeError("it refused to start")
        ask(self.component, 6, c.c_int32, (c.c_int32,), 2)
        self.processor = ability(self.component, PROCESSOR)
        if not self.processor:
            raise RuntimeError("it handles no sound")
        self.controller, self.apart = ability(self.component, CONTROLLER), False
        if not self.controller:
            sort = c.create_string_buffer(16)
            if ask(self.component, 5, c.c_int32, (P,), c.addressof(sort)) == OK:
                self.controller = module.make(sort.raw, CONTROLLER)
                self.apart = bool(self.controller)
                if self.apart:
                    ask(self.controller, 3, c.c_int32, (P,), host)
        self.handler = Handler()
        if self.controller:
            ask(self.controller, 16, c.c_int32, (P,), self.handler.address)
            if self.apart:
                ends = [ability(each, CONNECTION) for each in (self.component, self.controller)]
                if all(ends):
                    ask(ends[0], 3, c.c_int32, (P,), ends[1])
                    ask(ends[1], 3, c.c_int32, (P,), ends[0])
            self._told(self.state()[0])
        self.moved: dict = {}
        self.sent: list = []

    # What it is ------------------------------------------------------------------------------------------------------

    def _told(self, data: bytes) -> None:
        """Show the controller the component's state."""
        if self.controller and data:
            ask(self.controller, 5, c.c_int32, (P,), Stream(data).address)

    def state(self) -> tuple[bytes, bytes]:
        """``(component, controller)`` states as the plug-in writes them."""
        out = []
        for thing, index in ((self.component, 13), (self.controller, 7)):
            stream = Stream()
            if thing:
                ask(thing, index, c.c_int32, (P,), stream.address)
            out.append(bytes(stream.data))
        return out[0], out[1]

    def restore(self, component: bytes, controller: bytes = b"") -> None:
        """Put back a state."""
        if component:
            stream = Stream(component)
            if ask(self.component, 12, c.c_int32, (P,), stream.address) not in (OK, NOT_IMPLEMENTED):
                raise RuntimeError("it refused the preset, which may belong to another plug-in")
            self._told(component)
        if controller and self.controller:
            ask(self.controller, 6, c.c_int32, (P,), Stream(controller).address)

    def groups(self) -> dict:
        """Names of the groups its knobs stand in, by number."""
        units = ability(self.controller, UNITS) if self.controller else None
        found = {}
        if units:
            for index in range(max(0, min(4096, ask(units, 3, c.c_int32, ())))):
                info = UnitInfo()
                if ask(units, 4, c.c_int32, (c.c_int32, P), index, c.addressof(info)) == OK:
                    found[info.id] = text_of(info.name)
        return found

    def knobs(self) -> list[dict]:
        """Every knob a person may turn, with its value now."""
        if not self.controller:
            return []
        groups, found = self.groups(), []
        for index in range(max(0, min(MOST_PARAMETERS, ask(self.controller, 8, c.c_int32, ())))):
            info = ParameterInfo()
            if ask(self.controller, 9, c.c_int32, (c.c_int32, P), index, c.addressof(info)) != OK:
                continue
            if info.flags & (READ_ONLY | HIDDEN):
                continue
            value = ask(self.controller, 14, c.c_double, (c.c_uint32,), info.id)
            found.append({"id": info.id, "name": text_of(info.title) or text_of(info.short) or str(info.id), "units": text_of(info.units),
                          "steps": max(0, info.steps), "default": info.default, "value": value, "text": self.shown(info.id, value),
                          "group": groups.get(info.unit, "") if info.unit else "", "bypass": bool(info.flags & BYPASS),
                          "program": bool(info.flags & PROGRAM)})
        return found

    def renew(self) -> None:
        """Read the knobs again. The plug-in is asked for them each time."""

    def shown(self, knob: int, value: float) -> str:
        """A knob's value as the plug-in writes it."""
        letters = String128()
        if ask(self.controller, 10, c.c_int32, (c.c_uint32, c.c_double, P), knob, value, c.addressof(letters)) != OK:
            return ""
        return text_of(letters)

    def placed(self, knob: int, words: str) -> float | None:
        """Where the plug-in puts a value that was typed, 0 to 1, ``None`` where it cannot read it."""
        letters, place = String128(), c.c_double(math.nan)
        units = words.encode("utf-16-le")[:254]
        c.memmove(c.addressof(letters), units, len(units))
        if ask(self.controller, 11, c.c_int32, (c.c_uint32, P, P), knob, c.addressof(letters), c.addressof(place)) != OK:
            return None
        return min(1.0, max(0.0, place.value)) if math.isfinite(place.value) else None

    def turn(self, knob: int, value: float) -> None:
        """Set a knob, 0 to 1."""
        value = min(1.0, max(0.0, float(value)))
        self.moved[int(knob)] = value
        if self.controller:
            ask(self.controller, 15, c.c_int32, (c.c_uint32, c.c_double), int(knob), value)

    # Playing ---------------------------------------------------------------------------------------------------------

    def _buses(self, media: int, direction: int) -> list[BusInfo]:
        found = []
        for index in range(max(0, min(64, ask(self.component, 7, c.c_int32, (c.c_int32, c.c_int32), media, direction)))):
            info = BusInfo()
            ask(self.component, 8, c.c_int32, (c.c_int32, c.c_int32, c.c_int32, P), media, direction, index, c.addressof(info))
            found.append(info)
        return found

    def start(self, rate: float) -> None:
        """Make it ready to play at a sample rate, in stereo wherever it can."""
        heard = {side: self._buses(AUDIO, side) for side in (INPUT, OUTPUT)}

        def kept(side, index, info):
            now = c.c_uint64()
            ask(self.processor, 4, c.c_int32, (c.c_int32, c.c_int32, P), side, index, c.addressof(now))
            return now.value

        plans = {side: [STEREO if index == 0 else kept(side, index, info) for index, info in enumerate(heard[side])]
                 for side in heard}
        ins, outs = ((c.c_uint64 * max(1, len(plans[side])))(*plans[side]) for side in (INPUT, OUTPUT))
        ask(self.processor, 3, c.c_int32, (P, c.c_int32, P, c.c_int32), c.addressof(ins), len(plans[INPUT]), c.addressof(outs),
            len(plans[OUTPUT]))
        self.sides = {}
        for side in (INPUT, OUTPUT):
            counts = []
            for index, info in enumerate(self._buses(AUDIO, side)):
                ask(self.component, 10, c.c_int32, (c.c_int32, c.c_int32, c.c_int32, c.c_uint8), AUDIO, side, index, int(index == 0))
                counts.append(max(0, min(64, info.channels)))
            self.sides[side] = counts
        for index, _ in enumerate(self._buses(EVENT, INPUT)):
            ask(self.component, 10, c.c_int32, (c.c_int32, c.c_int32, c.c_int32, c.c_uint8), EVENT, INPUT, index, 1)
        setup = ProcessSetup(OFFLINE, 0, BLOCK, float(rate))
        if ask(self.processor, 7, c.c_int32, (P,), c.addressof(setup)) not in (OK, NOT_IMPLEMENTED):
            raise RuntimeError(f"it does not play at {rate:g} samples a second")
        ask(self.component, 11, c.c_int32, (c.c_uint8,), 1)
        ask(self.processor, 8, c.c_int32, (c.c_uint8,), 1)
        self.latency = min(int(rate) * 10, ask(self.processor, 6, c.c_uint32, ()))
        self.rate, self.running = float(rate), True
        self._lay_out()

    def _lay_out(self) -> None:
        """The buffers and structures every block is handed over in."""
        self.sound = {}
        lists = {}
        for side in (INPUT, OUTPUT):
            buses = []
            for count in self.sides[side]:
                held = np.zeros((max(1, count), BLOCK), np.float32)
                rows = (c.POINTER(c.c_float) * max(1, count))(*(row.ctypes.data_as(c.POINTER(c.c_float)) for row in held))
                buses.append((count, held, rows))
            self.sound[side] = buses
            lists[side] = (BusBuffers * max(1, len(buses)))(*(BusBuffers(count, 0, rows) for count, _, rows in buses))
        self.lists = lists
        self.changes, self.changed, self.events, self.answers = Changes(), Changes(), Events(), Events()
        self.context = Context(state=1 << 1 | 1 << 9 | 1 << 10 | 1 << 11 | 1 << 13 | 1 << 17, rate=self.rate, tempo=120.0, over=4, under=4)
        self.data = ProcessData(OFFLINE, 0, BLOCK, len(self.sound[INPUT]), len(self.sound[OUTPUT]), lists[INPUT], lists[OUTPUT],
                                self.changes.address, self.changed.address, self.events.address, self.answers.address,
                                c.pointer(self.context))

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
        if self.sound[INPUT]:
            wide, held, _ = self.sound[INPUT][0]
            held[:] = 0
            if sound is not None and wide:
                held[:wide, :count] = sound[:wide] if wide <= len(sound) else np.resize(sound, (wide, count))
        self.changes.clear()
        self.changed.clear()
        for knob, value in self.moved.items():
            self.changes.add(knob, [(0, value)])
        self.moved = {}
        for knob, points in moves:
            self.changes.add(knob, points)
        beat = at / self.rate * tempo / 60
        self.events.held = []
        for offset, on, pitch, strength, number in events:
            event = Event(bus=0, offset=offset, beat=beat + offset / self.rate * tempo / 60, flags=0, kind=0 if on else 1)
            if on:
                event.data.on = NoteOn(0, pitch, 0.0, strength, 0, number)
            else:
                event.data.off = NoteOff(0, pitch, 0.0, number, 0.0)
            self.events.held.append(event)
        self.context.project = self.context.continuous = at
        self.context.music, self.context.tempo = beat, tempo
        self.context.bar = beat - beat % 4
        self.data.samples = count
        if ask(self.processor, 9, c.c_int32, (P,), c.addressof(self.data)) not in (OK, FALSE):
            raise RuntimeError("it stopped with an error while playing")
        # Knobs the plug-in moved by itself are shown to its controller, except those being moved from here.
        given = {queue.knob for queue in self.changes.queues[:self.changes.used]}
        for queue in self.changed.queues[:self.changed.used] if self.controller else ():
            if queue.points and queue.knob not in given and 0.0 <= queue.points[-1][1] <= 1.0:
                ask(self.controller, 15, c.c_int32, (c.c_uint32, c.c_double), queue.knob, queue.points[-1][1])
        if not self.sound[OUTPUT]:
            return np.zeros((2, count), np.float32)
        return self.sound[OUTPUT][0][1][:, :count].copy()

    def stop(self) -> None:
        """End playing."""
        if self.running:
            ask(self.processor, 8, c.c_int32, (c.c_uint8,), 0)
            ask(self.component, 11, c.c_int32, (c.c_uint8,), 0)
            self.running = False


def preset(data: bytes) -> tuple[bytes, bytes]:
    """``(component, controller)`` states inside a preset file.

    Args:
        data: A ``.vstpreset``, or an ``.fxp`` that holds the plug-in's own bytes.

    Raises:
        ValueError: It is neither, or is damaged.
    """
    if data[:4] == b"VST3" and len(data) >= 48:
        start = struct.unpack_from("<q", data, 40)[0]
        if not 0 <= start <= len(data) - 8 or data[start:start + 4] != b"List":
            raise ValueError("the preset file is damaged")
        parts = {}
        for index in range(min(64, max(0, struct.unpack_from("<i", data, start + 4)[0]))):
            place = start + 8 + index * 20
            if place + 20 > len(data):
                raise ValueError("the preset file is damaged")
            name, offset, size = struct.unpack_from("<4sqq", data, place)
            if offset < 0 or size < 0 or offset + size > len(data):
                raise ValueError("the preset file is damaged")
            parts[name] = data[offset:offset + size]
        return parts.get(b"Comp", b""), parts.get(b"Cont", b"")
    if data[:4] == b"CcnK" and len(data) > 60 and data[8:12] == b"FPCh":
        size = struct.unpack_from(">i", data, 56)[0]
        if not 0 < size <= len(data) - 60:
            raise ValueError("the preset file is damaged")
        return data[60:60 + size], b""
    raise ValueError("this is not a preset that can be read. A .vstpreset file or an .fxp with the plug-in's own data is needed")
