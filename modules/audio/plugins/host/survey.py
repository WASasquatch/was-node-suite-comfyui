"""What each knob of a plug-in is, told by what the plug-in writes for places along it."""

from __future__ import annotations

import re
import time

__all__ = ["LOOKS", "surveyed"]

#: What a knob can be drawn as. An idle one writes the same words wherever it stands.
LOOKS = ("dial", "steps", "choice", "switch", "idle")

#: Places looked at along a knob, and along one with more names than those tell apart.
PLACES, FINER = 33, 257

#: Most choices one knob may offer, letters kept of each, and seconds a whole plug-in may take.
MOST, LETTERS, SECONDS = 128, 60, 8.0

#: A number, and the unit that may follow it.
NUMBER = re.compile(r"""\s*([+-]?(?:\d+(?:[.,]\d+)?|[.,]\d+))(?:[^\W\d]|[\s%°/.()"'^-])*""")


def _number(text: str) -> float | None:
    """The number a text is, whatever its unit."""
    found = NUMBER.fullmatch(text.replace("\u2212", "-"))
    return float(found.group(1).replace(",", ".")) if found else None


def _runs(shown, places: int) -> list[tuple[str, float]]:
    """The texts along a knob, each once with the middle of where it is written."""
    texts = [shown(index / (places - 1)) for index in range(places)]
    runs, start = [], 0
    for index in range(1, places + 1):
        if index == places or texts[index] != texts[start]:
            runs.append((texts[start], (start + index - 1) / 2 / (places - 1)))
            start = index
    return runs


def _placed(shown, runs: list) -> list[dict]:
    """Choices at even places where the plug-in agrees they stand there, else where they were found."""
    out, last = [], len(runs) - 1
    for index, (text, at) in enumerate(runs):
        even = index / last
        out.append({"text": text[:LETTERS], "at": round(even if shown(even) == text else at, 6)})
    return out


def _one(shown, steps: int) -> dict:
    """What one knob is.

    Args:
        shown: What the plug-in writes for a value from 0 to 1.
        steps: How many steps the plug-in says it has, 0 for none.
    """
    runs = _runs(shown, steps + 1 if 1 <= steps < MOST else PLACES)
    if len(runs) == 1:
        # A number or nothing at all is a plug-in that does not write for the place it is asked about.
        text = runs[0][0]
        return {"look": "dial", "mute": True} if not text or _number(text) is not None else {"look": "idle"}
    numbers = [_number(text) for text, _ in runs]
    named = sum(number is None for number in numbers) > len(runs) / 2
    if named and len(runs) > PLACES // 2 and not 1 <= steps < MOST:
        runs = _runs(shown, FINER)
        numbers = [_number(text) for text, _ in runs]
    whole = all(number is not None and number == int(number) for number in numbers)
    if len(runs) == 2:
        return {"look": "switch", "choices": _placed(shown, runs)}
    if named and len(runs) <= MOST:
        return {"look": "choice", "choices": _placed(shown, runs)}
    first, final = numbers[0], numbers[-1]
    even = first is not None and final is not None and first < 0 < final and abs(first + final) <= 0.02 * (final - first)
    middle = {"middle": 0.5} if even else {}
    if (whole and len(runs) < PLACES * 0.8) or 1 <= steps < MOST:
        return {"look": "steps", "choices": _placed(shown, runs), **middle}
    return {"look": "dial", **middle}


def surveyed(plugin, knobs: list[dict]) -> list[dict]:
    """The knobs with what each is, the rest left as dials once the time is up."""
    until = time.monotonic() + SECONDS
    for knob in knobs:
        if time.monotonic() > until:
            knob["look"] = "dial"
            continue
        knob.update(_one(lambda value, number=knob["id"]: str(plugin.shown(number, value)).strip(), int(knob["steps"])))
    return knobs
