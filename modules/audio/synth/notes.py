"""Notes: when each starts, how long it lasts, its pitch and how hard it is struck.

Times are in beats. Pitches are MIDI numbers, 60 being middle C, and may lie between two keys. Drums use General MIDI's numbers.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field, replace

__all__ = [
    "DRUMS", "MAX_NOTES", "MAX_SECONDS", "Note", "Score", "STEPS", "STYLES", "chords", "drum_name", "drum_pattern", "drum_pitch",
    "described", "melody", "named", "picture", "placed", "repeated", "touched", "typed_pitch",
]

#: Letters of text, notes in one score, and seconds one score may last.
MAX_CHARS, MAX_NOTES, MAX_SECONDS = 40_000, 20_000, 1800.0

#: Beats each step of a pattern lasts.
STEPS = {"1/1": 4.0, "1/2": 2.0, "1/4": 1.0, "1/8": 0.5, "1/16": 0.25, "1/32": 0.125, "1/4 triplet": 2 / 3,
         "1/8 triplet": 1 / 3, "1/16 triplet": 1 / 6}

#: How a chord is played.
STYLES = ("together", "strum", "pulse", "up", "down", "up and down", "bass then chord")

#: Drums by name, and their General MIDI numbers.
DRUMS = {"kick": 36, "rim": 37, "snare": 38, "clap": 39, "low tom": 41, "hat": 42, "mid tom": 45, "open hat": 46,
         "high tom": 50, "crash": 49, "ride": 51, "cowbell": 56, "shaker": 70}

#: Other words for the same drums.
ALIKE = {"bd": "kick", "bass drum": "kick", "sd": "snare", "sn": "snare", "ch": "hat", "hh": "hat", "hi-hat": "hat", "hihat": "hat",
         "hi hat": "hat", "closed hat": "hat", "oh": "open hat", "cp": "clap", "cy": "crash", "cymbal": "crash", "rd": "ride",
         "rs": "rim", "rimshot": "rim", "lt": "low tom", "tom": "mid tom", "mt": "mid tom", "ht": "high tom", "cb": "cowbell",
         "sh": "shaker", "maracas": "shaker"}

#: General MIDI numbers near enough to one of the drums to be played by it.
NEAR = {35: 36, 40: 38, 43: 41, 44: 42, 47: 45, 48: 50, 52: 49, 53: 51, 54: 70, 55: 49, 57: 49, 59: 51, 69: 70, 75: 37, 76: 37,
        77: 37, 82: 70}

_LETTERS = {"c": 0, "d": 2, "e": 4, "f": 5, "g": 7, "a": 9, "b": 11}
_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

#: Semitones above the root of each kind of chord.
CHORDS = {
    "": (0, 4, 7), "maj": (0, 4, 7), "M": (0, 4, 7), "m": (0, 3, 7), "min": (0, 3, 7), "5": (0, 7), "6": (0, 4, 7, 9), "m6": (0, 3, 7, 9),
    "69": (0, 4, 7, 9, 14), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "M7": (0, 4, 7, 11), "m7": (0, 3, 7, 10), "min7": (0, 3, 7, 10),
    "mmaj7": (0, 3, 7, 11), "dim": (0, 3, 6), "dim7": (0, 3, 6, 9), "m7b5": (0, 3, 6, 10), "aug": (0, 4, 8), "+": (0, 4, 8),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "7sus4": (0, 5, 7, 10), "9": (0, 4, 7, 10, 14), "maj9": (0, 4, 7, 11, 14),
    "m9": (0, 3, 7, 10, 14), "add9": (0, 4, 7, 14), "madd9": (0, 3, 7, 14), "11": (0, 7, 10, 14, 17), "m11": (0, 3, 7, 10, 14, 17),
    "13": (0, 4, 10, 14, 21), "maj13": (0, 4, 11, 14, 21), "m13": (0, 3, 10, 14, 21), "7b9": (0, 4, 7, 10, 13), "7#9": (0, 4, 7, 10, 15),
    "maj7#11": (0, 4, 7, 11, 18),
}


@dataclass(frozen=True)
class Note:
    """One note.

    Attributes:
        start: Beats from the beginning.
        length: Beats it is held.
        pitch: MIDI number.
        strength: How hard it is struck, 0 to 1.
        part: Which line of the music it belongs to, from 0.
    """

    start: float
    length: float
    pitch: float
    strength: float = 0.8
    part: int = 0


@dataclass(frozen=True)
class Score:
    """Notes to be played.

    Attributes:
        notes: The notes, by when they start.
        bpm: Beats a minute.
        beats: Beats the whole lasts, rests at the end included.
        drums: Whether the pitches are drums.
        names: What each part is called.
    """

    notes: tuple[Note, ...]
    bpm: float
    beats: float
    drums: bool = False
    names: tuple[str, ...] = field(default=())

    @property
    def beat(self) -> float:
        """Seconds one beat lasts."""
        return 60.0 / self.bpm

    @property
    def seconds(self) -> float:
        """Seconds the whole lasts."""
        return self.beats * self.beat


def made(notes, bpm: float, beats: float, drums: bool = False, names=()) -> Score:
    """A score, checked.

    Raises:
        ValueError: It holds too many notes or lasts too long.
    """
    notes = tuple(sorted(notes, key=lambda note: (note.start, note.part, note.pitch)))
    if len(notes) > MAX_NOTES:
        raise ValueError(f"this comes to {len(notes):,} notes, and {MAX_NOTES:,} is the most. Repeat it fewer times")
    score = Score(notes, float(bpm), float(beats), drums, tuple(names))
    if score.seconds > MAX_SECONDS:
        raise ValueError(f"this lasts {score.seconds / 60:.0f} minutes, and {MAX_SECONDS / 60:.0f} is the most. Repeat it fewer "
                         "times, or raise the tempo")
    return score


def typed_pitch(word: str, octave: int = 4) -> float | None:
    """The MIDI number a note's name such as ``F#3`` stands for, or ``None``."""
    found = re.fullmatch(r"([A-Ga-g])(#{1,2}|b{1,2})?(-?\d)?", word)
    if not found:
        return None
    bend = found[2] or ""
    tall = octave if found[3] is None else int(found[3])
    return float((tall + 1) * 12 + _LETTERS[found[1].lower()] + (len(bend) if "#" in bend else -len(bend)))


def named(pitch: float) -> str:
    """A MIDI number as a note's name."""
    whole = round(pitch)
    return f"{_NAMES[whole % 12]}{whole // 12 - 1}"


def drum_pitch(word: str) -> int | None:
    """The General MIDI number of a drum by name, or ``None``."""
    word = " ".join(word.lower().replace("_", " ").split())
    return DRUMS.get(ALIKE.get(word, word))


def drum_name(pitch: float) -> str:
    """The drum that plays a General MIDI number."""
    whole = round(pitch)
    whole = NEAR.get(whole, whole)
    return next((name for name, number in DRUMS.items() if number == whole), "low tom" if whole < 60 else "shaker")


def _lines(text: str) -> list[str]:
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > MAX_CHARS:
        raise ValueError(f"the text runs to {len(text):,} letters, and {MAX_CHARS:,} is the most")
    lines = [line.split("//")[0].replace("|", " ").strip() for line in text.split("\n")]
    return [line for line in lines if line]


def _words(line: str, number: int):
    """``(word, steps, strength)`` of each word of a line; ``-`` answers as a hold and ``.`` as a rest."""
    for word in line.split():
        found = re.fullmatch(r"([^:!?]+)([!?]?)(?::(\d+(?:\.\d+)?|\.\d+))?([!?]?)", word)
        body, mark, steps = (found[1], found[2] or found[4], float(found[3] or 1)) if found else ("", "", 0.0)
        if not body or steps <= 0 or steps > 1024:
            raise ValueError(f"line {number}: `{word[:30]}` could not be read. A length follows a colon, as `C4:2`")
        yield body, steps, {"!": 1.0, "?": 0.45}.get(mark, 0.75)


def melody(text: str, bpm: float, step: float, octave: int = 4) -> Score:
    """Notes written by name.

    Args:
        text: One word a step: ``C4`` a note, ``C4+E4`` two at once, ``.`` a rest, ``-`` a hold. Lines play at once.
        bpm: Beats a minute.
        step: Beats one word lasts.
        octave: The octave of names without one.

    Raises:
        ValueError: A word is not a note, or nothing is written.
    """
    notes, longest, lines = [], 0.0, _lines(text)
    if not lines:
        raise ValueError("no notes are written. Try `C4 E4 G4 C5`")
    for part, line in enumerate(lines):
        at, held = 0.0, []
        for body, steps, strength in _words(line, part + 1):
            long = steps * step
            if body in ("-", "_"):
                for index in held:
                    notes[index] = replace(notes[index], length=notes[index].length + long)
            elif body == ".":
                held = []
            else:
                held = []
                for each in body.split("+"):
                    pitch = typed_pitch(each, octave)
                    if pitch is None or not 0 <= pitch <= 127:
                        raise ValueError(f"line {part + 1}: `{each[:30]}` is not a note. Write names such as `C4`, `F#3` or `Bb2`, "
                                         "`.` for a rest and `-` to hold, or set `read_as` to `chords`")
                    held.append(len(notes))
                    notes.append(Note(at, long, pitch, strength, part))
            at += long
        longest = max(longest, at)
    return made(notes, bpm, longest, names=[f"line {index + 1}" for index in range(len(lines))])


def _chord(word: str, octave: int) -> tuple[list[float], float | None] | None:
    """``(pitches from the root up, bass)`` of a chord's name, or ``None``."""
    body, _, below = word.partition("/")
    found = re.fullmatch(r"([A-Ga-g])([#b]?)(.*)", body)
    if not found or found[3] not in CHORDS:
        return None
    root = typed_pitch(found[1] + found[2], octave)
    bass = typed_pitch(below, octave - 1) if below else None
    if below and bass is None:
        return None
    return [root + each for each in CHORDS[found[3]]], bass


def _nearest(pitches: list[float], before: list[float]) -> list[float]:
    """A chord turned over so its notes move least from the last one."""
    turned, tries = sorted(pitches), []
    for _ in range(len(pitches)):
        turned = sorted([turned[0] + 12, *turned[1:]])
        for shift in (-24, -12, 0):
            tries.append([each + shift for each in turned])
    tries.append(sorted(pitches))
    middle = sum(before) / len(before)

    def moved(chord):
        return (sum(min(abs(each - other) for other in before) for each in chord) + sum(min(abs(each - other) for each in chord)
                for other in before) + 0.5 * abs(sum(chord) / len(chord) - middle))

    return min(tries, key=moved)


def chords(text: str, bpm: float, step: float, octave: int = 4, style: str = "together", speed: float = 0.5,
           smooth: bool = True) -> Score:
    """Chords written by name, and how they are played.

    Args:
        text: One word a step: ``Am7``, ``F``, ``Cmaj9/E``, ``.`` a rest, ``-`` a hold. Lines follow each other.
        bpm: Beats a minute.
        step: Beats one word lasts.
        octave: The octave the roots stand in.
        style: One of :data:`STYLES`.
        speed: Beats between the notes of a broken chord, or between pulses.
        smooth: Turn each chord over so it lies near the last.

    Raises:
        ValueError: A word is not a chord, or nothing is written.
    """
    spans, at, lines = [], 0.0, _lines(text)
    if not lines:
        raise ValueError("no chords are written. Try `Am F C G`")
    for number, line in enumerate(lines):
        for body, steps, strength in _words(line, number + 1):
            long = steps * step
            if body in ("-", "_"):
                if spans and spans[-1][0] + spans[-1][1] >= at - 1e-6:
                    spans[-1][1] += long
            elif body != ".":
                found = _chord(body, octave)
                if found is None:
                    raise ValueError(f"line {number + 1}: `{body[:30]}` is not a chord. Write names such as `Am`, `Fmaj7`, `Csus4` or "
                                     "`G/B`, `.` for a rest and `-` to hold, or set `read_as` to `notes`")
                spans.append([at, long, *found, strength])
            at += long
    notes, before = [], None
    for start, long, pitches, bass, strength in spans:
        root = pitches[0]
        if smooth and before:
            pitches = _nearest(pitches, before)
        before = pitches
        pitches = [each for each in ([bass, *pitches] if bass is not None else pitches) if 0 <= each <= 127]
        if style in ("together", "strum"):
            gap = 0.0 if style == "together" else min(0.06 * bpm / 120, long / (2 * len(pitches)))
            notes += [Note(start + index * gap, long - index * gap, pitch, strength) for index, pitch in enumerate(pitches)]
            continue
        count = max(1, round(long / speed)) if long >= speed else 1
        order = {"up": pitches, "down": pitches[::-1], "up and down": pitches + pitches[-2:0:-1]}.get(style)
        for index in range(count):
            when = start + index * speed
            held = min(speed, start + long - when)
            if held <= 1e-6:
                break
            softer = strength if index % 2 == 0 else strength * 0.82
            if order:
                notes.append(Note(when, held, order[index % len(order)], softer))
            elif style == "bass then chord" and index % 2 == 0:
                low = (bass if bass is not None else root - 12) - (5 if index % 4 == 2 and bass is None else 0)
                notes.append(Note(when, held, low, strength))
            else:
                notes += [Note(when, held, pitch, softer) for pitch in pitches]
    return made(notes, bpm, at, names=["chords"])


def drum_pattern(text: str, bpm: float, step: float) -> Score:
    """Drums written as a line of steps each.

    Args:
        text: ``kick: X--- x---`` and so on. ``X`` is loud, ``x`` plain, ``o`` soft, and ``-`` or ``.`` a rest.
        bpm: Beats a minute.
        step: Beats one step lasts.

    Raises:
        ValueError: A line names no drum or holds a letter it should not, or nothing is written.
    """
    rows, names = [], []
    for number, line in enumerate(_lines(text)):
        name, colon, steps = line.partition(":")
        pitch = drum_pitch(name)
        if not colon or pitch is None:
            raise ValueError(f"line {number + 1}: `{name.strip()[:30]}` is not a drum. Begin each line with one of {', '.join(DRUMS)}, "
                             "and a colon")
        steps = "".join(steps.split())
        wrong = set(steps) - set("Xxo-._")
        if wrong:
            raise ValueError(f"line {number + 1}: `{sorted(wrong)[0]}` is not a step. `X` is loud, `x` plain, `o` soft and `-` a rest")
        if steps:
            rows.append((pitch, steps))
            names.append(name.strip().lower())
    if not rows:
        raise ValueError("no drums are written. Try `kick: X---X---X---X---`")
    longest = max(len(steps) for _, steps in rows)
    # A shorter line starts again until the longest is done.
    notes = [Note(index * step, step, pitch, {"X": 1.0, "x": 0.72, "o": 0.38}[steps[index % len(steps)]], part)
             for part, (pitch, steps) in enumerate(rows) for index in range(longest) if steps[index % len(steps)] in "Xxo"]
    return made(notes, bpm, longest * step, True, names)


def repeated(score: Score, times: int) -> Score:
    """A score played a number of times, one after another."""
    times = max(1, int(times))
    if len(score.notes) * times > MAX_NOTES:
        raise ValueError(f"{times} times over comes to {len(score.notes) * times:,} notes, and {MAX_NOTES:,} is the most")
    return made([replace(note, start=note.start + turn * score.beats) for turn in range(times) for note in score.notes],
                score.bpm, score.beats * times, score.drums, score.names)


def touched(score: Score, step: float, swing: float = 0.0, gate: float = 1.0, loose: float = 0.0, move: float = 0.0,
            seed: int = 0) -> Score:
    """A score as a player would play it.

    Args:
        score: The score.
        step: Beats of one step, every second of which swing holds back.
        swing: How far, 0 to 1. ``0.66`` lands on the last third of the pair.
        gate: Share of its length each note is held.
        loose: How far notes stray in time and strength, 0 to 1.
        move: Semitones every note is moved by.
        seed: Where the straying starts from.
    """
    drawn, notes = random.Random(int(seed)), []
    for note in score.notes:
        place = note.start / step
        late = swing * step / 2 if abs(place - round(place)) < 1e-3 and round(place) % 2 else 0.0
        stray, hard = drawn.gauss(0, 1), drawn.gauss(0, 1)
        start = max(0.0, note.start + late + max(-2.5, min(2.5, stray)) * loose * 0.018 * score.bpm / 60)
        pitch = note.pitch + move
        if 0 <= pitch <= 127:
            notes.append(replace(note, start=start, length=max(0.01, note.length * gate), pitch=pitch,
                                 strength=max(0.05, min(1.0, note.strength * (1 + max(-2.5, min(2.5, hard)) * loose * 0.16)))))
    return made(notes, score.bpm, score.beats, score.drums, score.names)


def placed(words: str, moments, bpm: float, seconds: float, length: float) -> Score:
    """A note on each of a list of moments.

    Args:
        words: What is played, one after another: drums parted by commas, or notes by spaces, ``C4+E4`` being two at once.
        moments: ``(seconds, strength)`` of each.
        bpm: Beats a minute.
        seconds: How long the whole lasts.
        length: Beats each note is held.

    Raises:
        ValueError: Nothing that can be played is named.
    """
    drums = [drum_pitch(word) for word in str(words).split(",") if word.strip()]
    beaten = bool(drums) and None not in drums
    played = [[float(pitch)] for pitch in drums] if beaten else [
        [typed_pitch(each) for each in word.split("+")] for word in str(words).replace(",", " ").split()[:4096]]
    if not played or any(pitch is None or not 0 <= pitch <= 127 for group in played for pitch in group):
        raise ValueError(f"`{str(words)[:60]}` could not be read. Write drums as `kick, snare`, or notes as `C2 G2`. The drums are "
                         + ", ".join(DRUMS))
    notes, count = [], 0
    for when, strength in moments:
        if 0 <= when <= seconds:
            notes += [Note(when * bpm / 60, length, pitch, max(0.05, min(1.0, strength))) for pitch in played[count % len(played)]]
            count += 1
    return made(notes, bpm, max(0.01, seconds * bpm / 60), beaten, ["song"])


def described(score: Score) -> str:
    """One line on what a score holds."""
    if not score.notes:
        return f"no notes, {score.seconds:.2f} s at {score.bpm:g} bpm"
    low, high = min(note.pitch for note in score.notes), max(note.pitch for note in score.notes)
    span = ", ".join(dict.fromkeys(drum_name(note.pitch) for note in score.notes)) if score.drums else f"{named(low)} to {named(high)}"
    return f"{len(score.notes):,} notes, {span}, {score.beats:g} beats, {score.seconds:.2f} s at {score.bpm:g} bpm"


#: Colours the parts of a score are drawn in.
INKS = ((94, 176, 255), (255, 150, 90), (120, 220, 150), (230, 130, 220), (250, 210, 90), (120, 225, 225), (255, 120, 130), (180, 160, 255))


def picture(score: Score, width: int = 960, height: int = 300):
    """A score drawn as a piano roll, as ``(1, height, width, 3)``."""
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont

    page = Image.new("RGB", (width, height), (24, 26, 31))
    draw, small = ImageDraw.Draw(page), ImageFont.load_default(13)
    left, foot, beats = 74, height - 20, max(score.beats, 1e-6)
    if score.drums:
        rows = [number for number in DRUMS.values() if any(DRUMS[drum_name(note.pitch)] == number for note in score.notes)] or [36]
        rows.sort()
    else:
        pitches = [round(note.pitch) for note in score.notes] or [60]
        low, high = min(pitches) - 2, max(pitches) + 2
        while high - low < 14:
            low, high = low - 1, high + 1
        rows = list(range(low, high + 1))
    tall = (foot - 8) / len(rows)

    def across(beat):
        return left + (width - left - 8) * min(1.0, beat / beats)

    def down(pitch):
        row = rows.index(DRUMS[drum_name(pitch)]) if score.drums else round(pitch) - rows[0]
        return foot - (row + 1) * tall

    for index, row in enumerate(rows):
        top = foot - (index + 1) * tall
        if score.drums:
            draw.line((left, top + tall / 2, width - 8, top + tall / 2), fill=(44, 47, 56))
            draw.text((left - 8, top + tall / 2), drum_name(row), fill=(170, 175, 188), font=small, anchor="rm")
        else:
            if row % 12 in (1, 3, 6, 8, 10):
                draw.rectangle((left, top, width - 8, top + tall), fill=(30, 32, 39))
            if row % 12 == 0:
                draw.text((left - 8, top + tall / 2), named(row), fill=(170, 175, 188), font=small, anchor="rm")
    every = 1 if beats <= 64 else 4 if beats <= 256 else 16 if beats <= 1024 else 64
    for beat in range(0, int(beats) + 1, every):
        bar = beat % 4 == 0
        draw.line((across(beat), 8, across(beat), foot), fill=(74, 79, 93) if bar else (42, 45, 54))
        if bar and (beats <= 64 or beat % (4 * every) == 0):
            draw.text((across(beat) + 3, foot + 3), str(beat // 4 + 1), fill=(130, 135, 150), font=small)
    for note in score.notes:
        ink = INKS[note.part % len(INKS)]
        ink = tuple(round(24 + (each - 24) * (0.35 + 0.65 * note.strength)) for each in ink)
        x, y = across(note.start), down(note.pitch)
        wide = 5 if score.drums else max(3.0, across(note.start + note.length) - x - 1)
        draw.rounded_rectangle((x, y + 1, x + wide, y + max(3.0, tall - 1)), 2, fill=ink)
    return torch.from_numpy(np.asarray(page, np.float32) / 255)[None]
