"""Waiting for a graphics card to cool, and pausing sampling while it is too hot.

Degrees Celsius and seconds. :data:`EVENT` carries ``node_id``, ``kind``, ``phase``,
``temperature``, ``target``, ``elapsed`` and ``samples``, plus the guard's counts.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field

from .. import log
from . import Card, nvml, temperature

__all__ = [
    "DEFAULT_CEILING",
    "EVENT",
    "Cooling",
    "Guard",
    "Announcer",
    "ceiling_for",
    "cool_down",
    "note",
    "coolest",
]

logger = log.get_logger("gpu.thermal")

#: The message live readings are sent under.
EVENT = "was-wait"

#: Seconds between readings while waiting.
POLL = 1.0

#: Longest single sleep between checks for a cancelled run.
TICK = 0.05

#: Seconds of readings the cooling rate is measured over.
RATE_WINDOW = 30.0

#: Least seconds watched before a card is judged settled on its own.
MIN_WATCH = 15.0

#: Seconds a reading has to stay at or below the idle temperature to count as cooled.
HOLD = 5.0

#: Time constant assumed for a card's cooling when the readings cannot fit one.
DEFAULT_TAU = 90.0

#: Range a fitted time constant is held to.
TAU_RANGE = (30.0, 300.0)

#: Least spread of readings, in degrees, and least seconds of them, a time constant is fitted from.
FIT_SPAN = 4.0
FIT_SECONDS = 60.0

#: Lowest temperature an estimate of idle may answer.
LOWEST_IDLE = 20.0

#: Pause ceiling below the card's target temperature, in degrees.
CEILING_MARGIN = 3

#: Pause ceiling where the card reports no target temperature.
DEFAULT_CEILING = 83

#: Readings kept for a panel's trace.
MAX_SAMPLES = 600

#: Seconds between guard readings during sampling.
GUARD_INTERVAL = 1.0

_coolest: dict[str, int] = {}
_coolest_lock = threading.Lock()


def _key(card: Card) -> str:
    """The key a card's coolest reading is filed under."""
    return card.label


def note(card: Card, reading: int | None) -> None:
    """Remember a reading if it is the coolest this card has shown since ComfyUI started.

    Args:
        card: The card read.
        reading: Degrees, or None.
    """
    if reading is None:
        return
    with _coolest_lock:
        known = _coolest.get(_key(card))
        if known is None or reading < known:
            _coolest[_key(card)] = int(reading)


def coolest(card: Card) -> int | None:
    """The coolest reading of a card since ComfyUI started, or None."""
    with _coolest_lock:
        return _coolest.get(_key(card))


def ceiling_for(card: Card, ceiling: int = 0) -> int:
    """The temperature sampling pauses at.

    Args:
        card: The card watched.
        ceiling: Degrees, or ``0`` for the card's target temperature less
            :data:`CEILING_MARGIN`, else :data:`DEFAULT_CEILING`.

    Returns:
        Degrees.
    """
    if int(ceiling) > 0:
        return int(ceiling)
    target = nvml.threshold(card.index, nvml.THRESHOLD_TARGET) if card.index is not None else None
    return int(target) - CEILING_MARGIN if target else DEFAULT_CEILING


def _slope(points: list[tuple[float, float]]) -> float | None:
    """Least squares slope of ``(x, y)`` points, or None for fewer than three or no spread."""
    if len(points) < 3:
        return None
    count = len(points)
    mean_x = sum(x for x, _ in points) / count
    mean_y = sum(y for _, y in points) / count
    spread = sum((x - mean_x) ** 2 for x, _ in points)
    if spread <= 0.0:
        return None
    return sum((x - mean_x) * (y - mean_y) for x, y in points) / spread


def settling_estimate(samples: list[tuple[float, int]]) -> tuple[float | None, float]:
    """Where a cooling card is heading, by Newton's law of cooling over the recent readings.

    Args:
        samples: ``(seconds, degrees)`` readings, oldest first.

    Returns:
        The temperature the card is settling towards, or None before :data:`RATE_WINDOW`
        worth of readings can say, and the time constant used.
    """
    if not samples:
        return None, DEFAULT_TAU
    now = samples[-1][0]
    recent = [(t, float(d)) for t, d in samples if now - t <= RATE_WINDOW]
    if len(recent) < 3 or recent[-1][0] - recent[0][0] < min(RATE_WINDOW, MIN_WATCH):
        return None, DEFAULT_TAU
    rate = _slope(recent)
    if rate is None:
        return None, DEFAULT_TAU
    tau = DEFAULT_TAU
    history = [(t, float(d)) for t, d in samples]
    spread = max(d for _, d in history) - min(d for _, d in history)
    if spread >= FIT_SPAN and now - history[0][0] >= FIT_SECONDS:
        # Rate against temperature over every reading: a straight line of slope -1/tau.
        stride = max(1, int(round(5.0 / POLL)))
        pairs = []
        for i in range(stride, len(history) - stride):
            (t0, d0), (t1, d1) = history[i - stride], history[i + stride]
            if t1 > t0:
                pairs.append((history[i][1], (d1 - d0) / (t1 - t0)))
        fitted = _slope(pairs)
        if fitted is not None and fitted < 0.0:
            tau = min(max(-1.0 / fitted, TAU_RANGE[0]), TAU_RANGE[1])
    current = sum(d for _, d in recent[-3:]) / min(3, len(recent))
    return max(current + min(rate, 0.0) * tau, LOWEST_IDLE), tau


@dataclass
class Cooling:
    """What one wait for a card to cool did.

    Attributes:
        card: The card watched.
        start: Degrees when the wait began, or None without a sensor.
        end: Degrees when it finished, or None without a sensor.
        target: The temperature waited for, as given or as worked out.
        threshold: Degrees above the target that count as cool.
        waited: Seconds spent.
        reason: ``cooled``, ``settled``, ``already cool``, ``timed out`` or ``no sensor``.
        auto: Whether the target was worked out rather than given.
        samples: ``(seconds, degrees)`` readings taken.
    """

    card: Card
    start: int | None = None
    end: int | None = None
    target: int | None = None
    threshold: float = 3.0
    waited: float = 0.0
    reason: str = "no sensor"
    auto: bool = True
    samples: list = field(default_factory=list)

    def report(self) -> str:
        """The wait written out on one line, for a log or a text socket."""
        if self.start is None:
            return f"{self.card.label}: no temperature could be read, so nothing was waited for"
        target = f"{self.target} C" if self.target is not None else "unknown"
        how = "worked out" if self.auto else "given"
        return (
            f"{self.card.label} {self.card.name}: {self.start} C to {self.end} C in "
            f"{self.waited:.1f} s, {self.reason}; idle target {target} ({how}), "
            f"threshold {self.threshold:g} C"
        )


class Announcer:
    """Sends live readings of one node's wait to the tab that queued the run."""

    def __init__(self, kind: str, card: Card | None, node_id=None, client=None):
        """Bind the announcer to the executing node.

        Args:
            kind: ``wait``, ``guard`` or ``sleep``, which panel draws it.
            card: The card watched, or None for a timed wait.
            node_id: The node's id, read from the execution context when left out.
            client: The tab's client id, read from the execution context when left out.
        """
        from ..interface.channel import executing_client_id, executing_node_id

        self.kind = kind
        self.card = card
        self.node_id = node_id if node_id is not None else executing_node_id()
        self.client = client if client is not None else executing_client_id()

    def __call__(self, phase: str, **fields) -> None:
        """Send one reading.

        Args:
            phase: ``cooling``, ``done``, ``watching``, ``paused`` or ``resumed``.
            **fields: The readings, as :data:`EVENT` lists them.
        """
        if self.node_id is None:
            return
        message = {"node_id": str(self.node_id), "kind": self.kind, "phase": phase, **fields}
        if self.card is not None:
            message.update(label=self.card.label, name=self.card.name)
        try:
            from server import PromptServer

            PromptServer.instance.send_sync(EVENT, message, self.client or None)
        except Exception as error:
            logger.debug("a thermal reading could not be announced (%s)", error)


def _sleep(seconds: float) -> None:
    """Sleep in short ticks, raising the moment the run is cancelled."""
    import comfy.model_management

    ends = time.monotonic() + max(0.0, seconds)
    while True:
        comfy.model_management.throw_exception_if_processing_interrupted()
        left = ends - time.monotonic()
        if left <= 0.0:
            return
        time.sleep(min(TICK, left))


def _held(samples: list[tuple[float, int]], limit: float) -> bool:
    """Whether every reading of the last :data:`HOLD` seconds is at or below a limit."""
    if not samples or samples[-1][1] > limit:
        return False
    now = samples[-1][0]
    for seconds, degrees in reversed(samples):
        if degrees > limit:
            return False
        if now - seconds >= HOLD:
            return True
    return False


def _trace(samples: list[tuple[float, int]]) -> list[int]:
    """The readings a panel draws, newest last."""
    return [int(d) for _, d in samples[-MAX_SAMPLES:]]


def cool_down(
    card: Card,
    idle: int = 0,
    threshold: float = 3.0,
    max_wait: float = 600.0,
    announce=None,
    phase: str = "cooling",
    extra=None,
    history=None,
) -> Cooling:
    """Wait until a card has cooled to around its idle temperature.

    Args:
        card: The card to watch.
        idle: Degrees to cool to, or ``0`` to work it out: the coolest reading since ComfyUI
            started when the card is already near it, else the temperature the cooling curve
            is settling towards.
        threshold: Degrees above the idle temperature that count as cool.
        max_wait: Seconds to give up after; ``0`` waits without a limit.
        announce: An :class:`Announcer`, or None.
        phase: The phase readings are announced under.
        extra: A callable answering further fields for each announcement, or None.
        history: Earlier ``(seconds, degrees)`` readings an announced trace starts with.

    Returns:
        What the wait did.

    Raises:
        InterruptProcessingException: The run was cancelled during the wait.
    """
    threshold = max(0.0, float(threshold))
    given = int(idle) if idle and int(idle) > 0 else 0
    outcome = Cooling(card=card, threshold=threshold, auto=not given)
    started = time.monotonic()
    reading = temperature(card)
    if reading is None:
        return outcome
    baseline = coolest(card)
    note(card, reading)
    outcome.start = outcome.end = reading
    samples = [(0.0, reading)]
    target = given or (baseline if baseline is not None else None)
    prior = list(history or [])
    offset = prior[-1][0] if prior else 0.0

    def drawn():
        return _trace(prior + [(offset + seconds, degrees) for seconds, degrees in samples])

    def send(current_target):
        if announce is not None:
            more = extra() if extra is not None else {}
            announce(
                phase, temperature=samples[-1][1], target=current_target,
                threshold=threshold, elapsed=round(samples[-1][0], 2), samples=drawn(),
                start=outcome.start, **more,
            )

    if given and reading <= given + threshold:
        outcome.reason, outcome.target = "already cool", given
    elif not given and baseline is not None and reading <= baseline + threshold:
        outcome.reason, outcome.target = "already cool", baseline
    else:
        outcome.reason = ""
    while not outcome.reason:
        send(target)
        _sleep(POLL)
        elapsed = time.monotonic() - started
        current = temperature(card)
        if current is None:
            outcome.reason = "no sensor"
            break
        note(card, current)
        samples.append((elapsed, current))
        if given:
            target = given
            if _held(samples, given + threshold):
                outcome.reason = "cooled"
        else:
            heading, _ = settling_estimate(samples)
            if heading is not None:
                floor = baseline if baseline is not None else -math.inf
                target = int(round(max(heading, floor)))
            if baseline is not None and _held(samples, baseline + threshold):
                outcome.reason, target = "cooled", baseline
            elif heading is not None and elapsed >= MIN_WATCH and current - heading <= threshold:
                outcome.reason = "settled"
        if not outcome.reason and max_wait and elapsed >= max_wait:
            outcome.reason = "timed out"
    outcome.end = samples[-1][1]
    outcome.target = target if target is not None else outcome.end
    outcome.waited = round(time.monotonic() - started, 3)
    outcome.samples = samples
    if announce is not None:
        more = extra() if extra is not None else {}
        announce(
            "done" if phase == "cooling" else "resumed", temperature=outcome.end,
            target=outcome.target, threshold=threshold, elapsed=round(outcome.waited, 2),
            samples=drawn(), start=outcome.start, reason=outcome.reason, **more,
        )
    return outcome


class Guard:
    """A sampling wrapper that pauses while the card is at or above a ceiling.

    Attributes:
        card: The card watched.
        ceiling: Degrees sampling pauses at.
        idle: Degrees sampling resumes at, or ``0`` to work it out.
        threshold: Degrees above ``idle`` that count as cool.
        max_pause: Seconds one pause lasts at most; ``0`` is no limit.
        pauses: Pauses taken.
        paused: Seconds spent paused.
        hottest: The highest reading seen, or None.
    """

    def __init__(self, card: Card, ceiling: int, idle: int, threshold: float, max_pause: float, announce):
        """Set up the guard.

        Args:
            card: The card watched.
            ceiling: Degrees sampling pauses at.
            idle: Degrees sampling resumes at, or ``0`` to work it out.
            threshold: Degrees above ``idle`` that count as cool.
            max_pause: Seconds one pause lasts at most; ``0`` is no limit.
            announce: An :class:`Announcer`, or None.
        """
        self.card = card
        self.ceiling = int(ceiling)
        self.idle = int(idle)
        self.threshold = float(threshold)
        self.max_pause = float(max_pause)
        self.announce = announce
        self.pauses = 0
        self.paused = 0.0
        self.hottest = None
        self.trace: list[tuple[float, int]] = []
        self.began = None
        self.last = 0.0
        self.lock = threading.Lock()

    def _fields(self) -> dict:
        """What every announcement from the guard carries besides the reading."""
        return {"ceiling": self.ceiling, "pauses": self.pauses, "paused": round(self.paused, 2),
                "hottest": self.hottest}

    def check(self) -> None:
        """Read the card at most once a :data:`GUARD_INTERVAL`, and pause if it is too hot.

        Raises:
            InterruptProcessingException: The run was cancelled during a pause.
        """
        now = time.monotonic()
        if now - self.last < GUARD_INTERVAL:
            return
        with self.lock:
            if now - self.last < GUARD_INTERVAL:
                return
            self.last = now
            if self.began is None:
                self.began = now
            reading = temperature(self.card)
            if reading is None:
                return
            note(self.card, reading)
            self.hottest = reading if self.hottest is None else max(self.hottest, reading)
            self.trace.append((now - self.began, reading))
            del self.trace[:-MAX_SAMPLES]
            if reading < self.ceiling:
                if self.announce is not None:
                    self.announce(
                        "watching", temperature=reading, target=self.idle or None,
                        threshold=self.threshold, elapsed=round(now - self.began, 2),
                        samples=_trace(self.trace), **self._fields(),
                    )
                return
            self.pauses += 1
            logger.info(
                "%s is at %s C, at or above %s C: sampling paused until it cools",
                self.card.label, reading, self.ceiling,
            )
            outcome = cool_down(
                self.card, idle=self.idle, threshold=self.threshold, max_wait=self.max_pause,
                announce=self.announce, phase="paused", extra=self._fields, history=self.trace,
            )
            self.paused += outcome.waited
            self.last = time.monotonic()
            offset = now - self.began
            for seconds, degrees in outcome.samples[1:]:
                self.trace.append((offset + seconds, degrees))
            del self.trace[:-MAX_SAMPLES]
            logger.info("sampling resumed: %s", outcome.report())

    def __call__(self, executor, *args, **kwargs):
        """The model wrapper: check, then run the model."""
        self.check()
        return executor(*args, **kwargs)
