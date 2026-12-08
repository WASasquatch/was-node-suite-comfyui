"""NVIDIA's management library read through ctypes.

Indices are the driver's, as ``nvidia-smi`` numbers them. An unavailable reading is ``None``.
Degrees Celsius, bytes, watts and megahertz.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading

from .. import log

__all__ = [
    "available",
    "clock",
    "count",
    "driver_version",
    "fan",
    "memory",
    "name",
    "performance_state",
    "power",
    "power_limit",
    "temperature",
    "threshold",
    "throttle_reasons",
    "utilization",
    "uuid",
    "THRESHOLD_SHUTDOWN",
    "THRESHOLD_SLOWDOWN",
    "THRESHOLD_GPU_MAX",
    "THRESHOLD_TARGET",
    "CLOCK_GRAPHICS",
    "CLOCK_MEMORY",
]

logger = log.get_logger("gpu.nvml")

#: The status every library call answers on success.
SUCCESS = 0

#: The sensor on the graphics die.
SENSOR_GPU = 0

#: Temperature thresholds the driver acts at.
THRESHOLD_SHUTDOWN = 0
THRESHOLD_SLOWDOWN = 1
THRESHOLD_GPU_MAX = 3
THRESHOLD_TARGET = 5

#: Clock domains.
CLOCK_GRAPHICS = 0
CLOCK_MEMORY = 2

#: Clock event bits and the words a report uses for them.
REASONS = (
    (0x0000000000000004, "power cap"),
    (0x0000000000000008, "hardware slowdown"),
    (0x0000000000000020, "thermal (driver)"),
    (0x0000000000000040, "thermal (hardware)"),
    (0x0000000000000080, "power brake"),
)

#: Length of the buffers names and versions are read into.
TEXT_BUFFER = 96

_lock = threading.Lock()
_library = None
_tried = False
_handles: dict[int, ctypes.c_void_p] = {}


class _Memory(ctypes.Structure):
    """Card memory in bytes, as the library fills it."""

    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _Utilization(ctypes.Structure):
    """Busy percentages over the last sample period, as the library fills them."""

    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


def _candidates() -> list[str]:
    """Absolute or loader-resolved names the library may be found under on this system."""
    if sys.platform == "win32":
        root = os.environ.get("SystemRoot") or r"C:\Windows"
        programs = os.environ.get("ProgramFiles") or r"C:\Program Files"
        return [
            os.path.join(root, "System32", "nvml.dll"),
            os.path.join(programs, "NVIDIA Corporation", "NVSMI", "nvml.dll"),
        ]
    if sys.platform == "darwin":
        return []
    return ["libnvidia-ml.so.1", "libnvidia-ml.so", "/usr/lib/wsl/lib/libnvidia-ml.so.1"]


def _load():
    """The initialised library, loaded on first use, or None where it cannot be."""
    global _library, _tried
    if _tried:
        return _library
    with _lock:
        if _tried:
            return _library
        for candidate in _candidates():
            if os.path.isabs(candidate) and not os.path.isfile(candidate):
                continue
            try:
                library = ctypes.CDLL(candidate)
            except OSError:
                continue
            initialise = getattr(library, "nvmlInit_v2", None) or getattr(library, "nvmlInit", None)
            try:
                status = initialise() if initialise is not None else -1
            except Exception as error:
                logger.debug("the NVIDIA management library failed to start: %s", error)
                continue
            if status == SUCCESS:
                _library = library
                break
            logger.debug("the NVIDIA management library answered %s on start", status)
        _tried = True
    return _library


def _call(function: str, *args) -> bool:
    """Call one library function, answering whether it succeeded."""
    library = _load()
    target = getattr(library, function, None) if library is not None else None
    if target is None:
        return False
    try:
        return target(*args) == SUCCESS
    except Exception as error:
        logger.debug("%s failed: %s", function, error)
        return False


def _handle(index: int):
    """The library's handle for a card, or None."""
    if index in _handles:
        return _handles[index]
    handle = ctypes.c_void_p()
    if not _call("nvmlDeviceGetHandleByIndex_v2", ctypes.c_uint(int(index)), ctypes.byref(handle)):
        return None
    _handles[index] = handle
    return handle


def _uint(function: str, index: int, *leading) -> int | None:
    """An unsigned reading of one card, or None."""
    handle = _handle(index)
    if handle is None:
        return None
    value = ctypes.c_uint()
    if not _call(function, handle, *leading, ctypes.byref(value)):
        return None
    return int(value.value)


def _text(function: str, index: int | None = None) -> str | None:
    """A text reading of one card, or of the driver when ``index`` is None."""
    buffer = ctypes.create_string_buffer(TEXT_BUFFER)
    if index is None:
        done = _call(function, buffer, ctypes.c_uint(TEXT_BUFFER))
    else:
        handle = _handle(index)
        done = handle is not None and _call(function, handle, buffer, ctypes.c_uint(TEXT_BUFFER))
    if not done:
        return None
    return buffer.value.decode("utf-8", "replace").strip() or None


def available() -> bool:
    """Whether the library loaded and answers.

    Returns:
        True when at least one card can be read.
    """
    return (count() or 0) > 0


def count() -> int | None:
    """How many cards the driver sees.

    Returns:
        The count, or None without the library.
    """
    if _load() is None:
        return None
    value = ctypes.c_uint()
    if not _call("nvmlDeviceGetCount_v2", ctypes.byref(value)):
        return None
    return int(value.value)


def name(index: int) -> str | None:
    """The card's product name, as ``NVIDIA GeForce RTX 4090``."""
    return _text("nvmlDeviceGetName", index)


def uuid(index: int) -> str | None:
    """The card's identifier, as ``GPU-`` followed by hex groups."""
    return _text("nvmlDeviceGetUUID", index)


def driver_version() -> str | None:
    """The installed driver's version, as ``591.44``."""
    return _text("nvmlSystemGetDriverVersion")


def temperature(index: int) -> int | None:
    """The graphics die temperature in degrees Celsius."""
    return _uint("nvmlDeviceGetTemperature", index, ctypes.c_int(SENSOR_GPU))


def threshold(index: int, kind: int) -> int | None:
    """A temperature the driver acts at.

    Args:
        index: The card.
        kind: :data:`THRESHOLD_SHUTDOWN`, :data:`THRESHOLD_SLOWDOWN`, :data:`THRESHOLD_GPU_MAX` or
            :data:`THRESHOLD_TARGET`, the temperature the card holds itself to.

    Returns:
        Degrees Celsius, or None where the card reports none.
    """
    return _uint("nvmlDeviceGetTemperatureThreshold", index, ctypes.c_int(int(kind)))


def memory(index: int) -> tuple[int, int, int] | None:
    """Card memory as ``(total, used, free)`` bytes, every process counted."""
    handle = _handle(index)
    if handle is None:
        return None
    value = _Memory()
    if not _call("nvmlDeviceGetMemoryInfo", handle, ctypes.byref(value)):
        return None
    return int(value.total), int(value.used), int(value.free)


def utilization(index: int) -> tuple[int, int] | None:
    """How busy the card was over the last sample period, as ``(compute, memory)`` percent."""
    handle = _handle(index)
    if handle is None:
        return None
    value = _Utilization()
    if not _call("nvmlDeviceGetUtilizationRates", handle, ctypes.byref(value)):
        return None
    return int(value.gpu), int(value.memory)


def power(index: int) -> float | None:
    """The card's draw in watts."""
    milliwatts = _uint("nvmlDeviceGetPowerUsage", index)
    return None if milliwatts is None else round(milliwatts / 1000.0, 1)


def power_limit(index: int) -> float | None:
    """The draw the driver holds the card to, in watts."""
    milliwatts = _uint("nvmlDeviceGetEnforcedPowerLimit", index)
    return None if milliwatts is None else round(milliwatts / 1000.0, 1)


def fan(index: int) -> int | None:
    """The first fan's speed in percent of its maximum."""
    return _uint("nvmlDeviceGetFanSpeed", index)


def clock(index: int, domain: int) -> int | None:
    """A clock in megahertz.

    Args:
        index: The card.
        domain: :data:`CLOCK_GRAPHICS` or :data:`CLOCK_MEMORY`.
    """
    return _uint("nvmlDeviceGetClockInfo", index, ctypes.c_int(int(domain)))


def performance_state(index: int) -> int | None:
    """The performance state, 0 for full speed to 12 for the lowest."""
    handle = _handle(index)
    if handle is None:
        return None
    value = ctypes.c_int()
    if not _call("nvmlDeviceGetPerformanceState", handle, ctypes.byref(value)):
        return None
    return int(value.value)


def throttle_reasons(index: int) -> list[str] | None:
    """What is holding the clocks down right now, in words.

    Returns:
        The reasons, empty when nothing is, or None where the card reports none.
    """
    handle = _handle(index)
    if handle is None:
        return None
    value = ctypes.c_ulonglong()
    for function in ("nvmlDeviceGetCurrentClocksEventReasons", "nvmlDeviceGetCurrentClocksThrottleReasons"):
        if _call(function, handle, ctypes.byref(value)):
            return [words for bit, words in REASONS if value.value & bit]
    return None
