"""MAGI-2 structured caption prompts: tidy one into the trained shape and check it.

A prompt is ``#`` and ``##`` headings over ``key:value`` lines. Times are seconds.
"""

from __future__ import annotations

import re
from typing import NamedTuple

__all__ = ["CEILING", "ERROR", "LANGUAGES", "Problem", "Result", "WARNING", "check", "tidy"]

#: Problem levels.
ERROR, WARNING = "error", "warning"

#: Most characters a prompt may hold.
CEILING = 13500

#: Languages a prompt can be held to, in the order the widget offers them.
LANGUAGES = ["any", "Chinese", "English"]

#: Top-level sections, in order.
SECTIONS = ("global_caption", "reference_bank", "shot_timeline", "audio_event_timeline", "visible_text")

#: Every key a prompt may carry.
KEYS = (
    "core_caption", "format_and_structure", "narrative_and_emotional_design", "visual_design",
    "audio_design", "continuity_requirements", "reference_identifier", "reference_type", "label",
    "role", "description", "appearance_or_design", "shot_identifier", "time_range_seconds",
    "scene_reference_identifier", "shot_caption", "camera_lighting_and_composition",
    "motion_and_physical_logic", "reference_identifiers", "audio_event_identifiers",
    "audio_event_identifier", "event_type", "source_reference_identifier", "audio_caption",
    "spoken_text", "synchronization_note", "visible_text_identifier", "text", "position_and_role",
    "generation_requirements",
)

#: Keys whose value is a list.
LISTS = ("continuity_requirements", "reference_identifiers", "audio_event_identifiers",
         "generation_requirements")

#: Keys a blank line comes before.
SPACED = ("continuity_requirements", "time_range_seconds", "reference_identifiers",
          "audio_event_identifiers", "generation_requirements")

#: Keys whose value is copied, never translated.
FIXED = ("reference_identifier", "reference_type", "shot_identifier", "time_range_seconds",
         "scene_reference_identifier", "reference_identifiers", "audio_event_identifiers",
         "audio_event_identifier", "event_type", "source_reference_identifier", "spoken_text",
         "visible_text_identifier", "text")

#: Fastest speech that reads, in words and in CJK characters a second.
WORDS_A_SECOND, CHARACTERS_A_SECOND = 4.5, 8.0

#: Shortest time on-screen text stays up.
TEXT_SECONDS = 1.0

_KEY = re.compile(r"^\s*(?:[-*#]+\s*)?`?(" + "|".join(KEYS) + r")`?\s*[:：]\s?(.*)$")
_HEADING = re.compile(r"^\s*(#{1,2})\s*`?([a-z_]+?)(\d*)`?\s*:?\s*$")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_CJK = re.compile(r"[㐀-鿿]")
_BAR = re.compile(r"\s*[|｜]\s*")


class Problem(NamedTuple):
    """One fault found in a prompt.

    Attributes:
        level: :data:`ERROR` or :data:`WARNING`.
        where: The block or key it concerns.
        text: What is wrong and what to change.
    """

    level: str
    where: str
    text: str


class Result(NamedTuple):
    """A checked prompt.

    Attributes:
        prompt: The tidied prompt.
        problems: Faults, errors first.
        changes: What tidying changed, as short phrases.
        duration: Seconds the shot timeline ends at, or 0 without one.
        shots: Shots in the timeline.
    """

    prompt: str
    problems: list
    changes: list
    duration: float
    shots: int

    @property
    def valid(self) -> bool:
        return not any(problem.level == ERROR for problem in self.problems)


def _entries(text: str, changes: list) -> list[tuple[str, str, str]]:
    """A prompt's lines as ``(kind, name, value)``, kind ``#``, ``##`` or ``key``."""
    entries: list[tuple[str, str, str]] = []
    lines = [line.rstrip() for line in str(text).replace("\r\n", "\n").split("\n")]
    start = next((i for i, line in enumerate(lines) if _HEADING.match(line) and "global_caption" in line), 0)
    if start:
        changes.append("text before the prompt removed")
    for line in lines[start:]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("```"):
            changes.append("code fence removed")
            continue
        heading = _HEADING.match(line)
        if heading and (heading.group(2) in SECTIONS or heading.group(2) == "generation_requirements"):
            if heading.group(2) == "generation_requirements":
                entries.append(("key", "generation_requirements", ""))
                changes.append("generation_requirements heading made a key")
            else:
                entries.append((heading.group(1), heading.group(2), heading.group(3)))
            continue
        key = _KEY.match(line)
        if key:
            if line != f"{key.group(1)}:{key.group(2)}":
                changes.append("key lines respaced")
            entries.append(("key", key.group(1), key.group(2).strip()))
            continue
        if entries and entries[-1][0] == "key":
            kind, name, value = entries[-1]
            entries[-1] = (kind, name, f"{value} {stripped}".strip())
            changes.append("wrapped values joined")
    return entries


def _range(value: str):
    numbers = _NUMBER.findall(value)
    return (float(numbers[0]), float(numbers[1])) if len(numbers) >= 2 else None


def tidy(text: str) -> tuple[str, list[tuple[str, str, str]], list[str]]:
    """A prompt rewritten in the trained shape, with nothing added to its content.

    Returns:
        ``(prompt, entries, changes)``: the text, its lines as ``(kind, name, value)``, and what
        was changed.
    """
    changes: list[str] = []
    entries = []
    for kind, name, value in _entries(text, changes):
        if kind == "key":
            if not value:
                changes.append("empty keys removed")
                continue
            if name in LISTS:
                value = " | ".join(part for part in _BAR.split(value) if part)
            elif name == "time_range_seconds":
                span = _range(value)
                if span:
                    value = f"{span[0]:.1f} | {span[1]:.1f}"
        entries.append((kind, name, value))
    last = [entry for entry in entries if entry[1] == "generation_requirements"]
    if last and entries[-1] != last[-1]:
        entries = [entry for entry in entries if entry[1] != "generation_requirements"] + last[-1:]
        changes.append("generation_requirements moved to the end")
    lines: list[str] = []
    for kind, name, value in entries:
        if kind != "key":
            if lines and lines[-1] != "":
                lines.append("")
            lines.extend([f"{kind} {name}{value}", ""])
            continue
        if name in SPACED and lines and lines[-1] != "":
            lines.append("")
        lines.append(f"{name}:{value}")
    seen = []
    for change in changes:
        if change not in seen:
            seen.append(change)
    return "\n".join(lines).strip("\n"), entries, seen


def _blocks(entries) -> dict[str, list[dict[str, str]]]:
    """Each section's blocks as key to value, the unnumbered section first."""
    found: dict[str, list[dict[str, str]]] = {name: [] for name in SECTIONS}
    found["tail"] = [{}]
    section, block = None, None
    for kind, name, value in entries:
        if kind != "key":
            section = name
            block = {}
            found[section].append(block)
        elif name == "generation_requirements":
            found["tail"][0][name] = value
        elif block is not None:
            block[name] = value
    return found


def _too_fast(words: str, seconds: float) -> bool:
    if seconds <= 0:
        return True
    characters = len(_CJK.findall(words))
    if characters:
        return characters / seconds > CHARACTERS_A_SECOND
    return len(words.split()) / seconds > WORDS_A_SECOND


def check(text: str, duration: float = 0.0, master: str = "", language: str = LANGUAGES[0]) -> Result:
    """Tidy a prompt and list what is wrong with it.

    Args:
        text: The prompt, as a language model wrote it.
        duration: Seconds the clip runs, or 0 to take the timeline's own end.
        master: The English prompt a translation came from, or empty.
        language: One of :data:`LANGUAGES`, the language descriptive fields must be in.

    Returns:
        The tidied prompt and its faults.
    """
    prompt, entries, changes = tidy(text)
    problems: list[Problem] = []

    def fault(level, where, message):
        problems.append(Problem(level, where, message))

    blocks = _blocks(entries)
    for name in SECTIONS[:3]:
        if not blocks[name]:
            fault(ERROR, name, f"The `# {name}` section is missing. Add it with its keys.")
    if "generation_requirements" not in blocks["tail"][0]:
        fault(ERROR, "generation_requirements", "The closing generation_requirements line is missing.")
    if "{" in prompt or "}" in prompt:
        fault(ERROR, "prompt", "A curly brace is left in the prompt. Replace every slot with its content.")
    if len(prompt) > CEILING:
        fault(ERROR, "prompt", f"The prompt is {len(prompt)} characters, past the {CEILING} MAGI-2 takes. Shorten it.")

    references = {b["reference_identifier"] for b in blocks["reference_bank"] if b.get("reference_identifier")}
    sounds = {b["audio_event_identifier"]: b for b in blocks["audio_event_timeline"] if b.get("audio_event_identifier")}
    shots = [b for b in blocks["shot_timeline"] if b.get("shot_identifier") or b.get("time_range_seconds")]

    at, end = 0.0, 0.0
    spans = []
    for index, shot in enumerate(shots, start=1):
        named = shot.get("shot_identifier", f"shot {index}")
        span = _range(shot.get("time_range_seconds", ""))
        spans.append(span)
        if span is None:
            fault(ERROR, named, "time_range_seconds is missing or unreadable. Write it as `0.0 | 4.0`.")
            continue
        if abs(span[0] - at) > 0.05:
            what = "overlaps the shot before" if span[0] < at else "leaves a gap after the shot before"
            fault(ERROR, named, f"It starts at {span[0]:g}s and {what}, which ends at {at:g}s.")
        if span[1] <= span[0]:
            fault(ERROR, named, f"It ends at {span[1]:g}s, not after its start at {span[0]:g}s.")
        at = end = span[1]
        for key in ("shot_caption", "camera_lighting_and_composition", "motion_and_physical_logic"):
            if not shot.get(key):
                fault(ERROR, named, f"{key} is missing.")
        used = set(_BAR.split(shot.get("reference_identifiers", "")))
        used.add(shot.get("scene_reference_identifier", ""))
        for name in sorted(used - {""} - references):
            fault(ERROR, named, f"`{name}` is not defined in reference_bank. Define it or use a defined identifier.")
        listed = set(_BAR.split(shot.get("audio_event_identifiers", ""))) - {""}
        for name in sorted(listed - set(sounds)):
            fault(ERROR, named, f"`{name}` is not defined in audio_event_timeline.")
        for name, sound in sounds.items():
            heard = _range(sound.get("time_range_seconds", ""))
            if heard and heard[0] < span[1] - 0.05 and heard[1] > span[0] + 0.05 and name not in listed:
                fault(WARNING, named, f"`{name}` sounds during this shot and is not in its audio_event_identifiers.")
    if shots and duration > 0 and abs(end - duration) > 0.05:
        fault(ERROR, "shot_timeline", f"The shots end at {end:g}s and the clip runs {duration:g}s. Retime them to the clip.")

    for name, sound in sounds.items():
        heard = _range(sound.get("time_range_seconds", ""))
        if heard is None:
            fault(ERROR, name, "time_range_seconds is missing or unreadable.")
            continue
        if end and heard[1] > end + 0.05:
            fault(ERROR, name, f"It ends at {heard[1]:g}s, after the clip's {end:g}s.")
        source = sound.get("source_reference_identifier", "")
        if source and source not in references:
            fault(ERROR, name, f"Its source `{source}` is not defined in reference_bank.")
        if sound.get("event_type") != "dialogue":
            continue
        words = sound.get("spoken_text", "")
        if not words:
            fault(ERROR, name, "A dialogue event needs spoken_text with the exact words.")
            continue
        inside = [shot for shot, span in zip(shots, spans)
                  if span and heard[0] >= span[0] - 0.05 and heard[1] <= span[1] + 0.05]
        if not inside:
            fault(ERROR, name, "The line crosses a cut. Keep it inside one shot.")
        elif source and source not in _BAR.split(inside[0].get("reference_identifiers", "")):
            fault(WARNING, name, f"Its speaker `{source}` is not in the reference_identifiers of the shot it is spoken in.")
        if _too_fast(words, heard[1] - heard[0]):
            fault(WARNING, name, f"The line is too long for {heard[1] - heard[0]:.1f}s. Give it a longer range.")

    for index, item in enumerate(b for b in blocks["visible_text"] if b.get("text") or b.get("visible_text_identifier")):
        named = item.get("visible_text_identifier", f"text {index + 1}")
        span = _range(item.get("time_range_seconds", ""))
        if span is None or span[1] - span[0] < TEXT_SECONDS - 0.05:
            fault(WARNING, named, f"On-screen text stays up at least {TEXT_SECONDS:g}s. Lengthen its range.")

    if language != LANGUAGES[0]:
        for kind, name, value in entries:
            if kind == "key" and name not in FIXED and len(value) > 12:
                chinese = bool(_CJK.search(value))
                if chinese != (language == "Chinese"):
                    fault(WARNING, name, f"This field is not in {language}.")
                    break

    if master.strip():
        _, origin, _ = tidy(master)
        if [(k, n) for k, n, _ in origin] != [(k, n) for k, n, _ in entries]:
            fault(ERROR, "translation", "Its headings and keys differ from the English prompt's. Keep the same lines in the same order.")
        else:
            for (kind, name, was), (_, _, now) in zip(origin, entries):
                if kind != "key":
                    continue
                if name in FIXED and was != now:
                    fault(ERROR, name, f"`{now[:40]}` was `{was[:40]}` in the English prompt. Copy it unchanged.")
                elif name not in FIXED and sorted(_NUMBER.findall(was)) != sorted(_NUMBER.findall(now)):
                    fault(WARNING, name, "Its numbers differ from the English prompt's.")

    problems.sort(key=lambda problem: problem.level != ERROR)
    return Result(prompt, problems, changes, end, len(shots))
