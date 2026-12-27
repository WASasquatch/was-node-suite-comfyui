"""Standard MIDI files read into scores, and written from them."""

from __future__ import annotations

from bisect import bisect_right

from .notes import MAX_NOTES, Note, Score, made

__all__ = ["DRUM_CHANNEL", "MAX_BYTES", "read", "written"]

#: Bytes one file may run to.
MAX_BYTES = 8 * 1024 * 1024

#: The channel drums are played on, counted from 0.
DRUM_CHANNEL = 9

#: Ticks a beat is written in.
TICKS = 480


class _Bytes:
    """Bytes read from the front.

    Attributes:
        data: The bytes.
        at: How many have been read.
    """

    def __init__(self, data: bytes):
        self.data, self.at = data, 0

    def take(self, count: int) -> bytes:
        """The next ``count`` bytes."""
        if count < 0 or self.at + count > len(self.data):
            raise ValueError("the MIDI file ends in the middle of a track")
        self.at += count
        return self.data[self.at - count:self.at]

    def one(self) -> int:
        """The next byte."""
        return self.take(1)[0]

    def long(self) -> int:
        """A number kept seven bits to a byte."""
        value = 0
        for _ in range(4):
            byte = self.one()
            value = value << 7 | byte & 127
            if byte < 128:
                return value
        raise ValueError("the MIDI file holds a number longer than MIDI allows")


class _Track:
    """One track as it is played through.

    Attributes:
        name: What the file calls it.
        notes: ``[start, end, pitch, strength, channel]`` of each note, in ticks.
        tempos: ``(tick, microseconds a beat)`` it sets.
    """

    def __init__(self):
        self.name, self.notes, self.tempos = "", [], []
        self.open: dict = {}
        self.pedal: dict = {}
        self.waiting: dict = {}

    def press(self, tick: int, channel: int, pitch: int, hard: int) -> None:
        self.open.setdefault((channel, pitch), []).append((tick, hard))

    def let_go(self, tick: int, channel: int, pitch: int) -> None:
        begun = self.open.get((channel, pitch))
        if begun:
            start, hard = begun.pop(0)
            entry = [start, tick, pitch, hard, channel]
            self.notes.append(entry)
            if self.pedal.get(channel):
                self.waiting.setdefault(channel, []).append(entry)

    def step_on(self, tick: int, channel: int, down: bool) -> None:
        """The sustain pedal pressed or let up, which holds every note let go under it."""
        if self.pedal.get(channel) and not down:
            for entry in self.waiting.pop(channel, []):
                entry[1] = tick
        self.pedal[channel] = down

    def finish(self, tick: int) -> None:
        """End every note still sounding."""
        for channel in list(self.waiting):
            self.step_on(tick, channel, False)
        for (channel, pitch), begun in self.open.items():
            self.notes += [[start, tick, pitch, hard, channel] for start, hard in begun]


def _followed(body: _Bytes, room: int) -> _Track:
    """A track's events played through, holding no more than ``room`` notes."""
    track, tick, last = _Track(), 0, 0
    while body.at < len(body.data):
        tick += body.long()
        status = body.one()
        if status < 128:
            if not last:
                raise ValueError("the MIDI file begins a track without saying what it plays")
            status, body.at = last, body.at - 1
        if status == 255:
            sort = body.one()
            held = body.take(body.long())
            if sort == 0x51 and len(held) == 3:
                track.tempos.append((tick, max(1, int.from_bytes(held, "big"))))
            elif sort == 0x03 and not track.name:
                track.name = "".join(letter for letter in held[:60].decode("utf-8", "replace") if letter.isprintable())
            elif sort == 0x2F:
                break
            continue
        if status in (240, 247):
            body.take(body.long())
            continue
        if status > 240:
            raise ValueError("the MIDI file holds a message that does not belong in a file")
        last, channel, sort = status, status & 15, status >> 4
        first = body.one() & 127
        second = 0 if sort in (12, 13) else body.one() & 127
        if sort == 9 and second:
            room -= 1
            if room < 0:
                raise ValueError(f"the MIDI file holds more than {MAX_NOTES:,} notes")
            track.press(tick, channel, first, second)
        elif sort in (8, 9):
            track.let_go(tick, channel, first)
        elif sort == 11 and first == 64:
            track.step_on(tick, channel, second >= 64)
    track.finish(tick)
    return track


def read(data: bytes, track: int = 0) -> tuple[Score, Score]:
    """The notes of a MIDI file.

    Args:
        data: The whole file.
        track: The track wanted, counted from 1 among those that hold notes, ``0`` for all.

    Returns:
        ``(melody, drums)`` at the file's first tempo. Later changes of tempo are kept in when each note falls.

    Raises:
        ValueError: It is not a MIDI file, is damaged or too large, or holds no such track.
    """
    if len(data) > MAX_BYTES:
        raise ValueError(f"the MIDI file is larger than {MAX_BYTES // 1048576} MB")
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError("this is not a MIDI file")
    whole = _Bytes(data[4:])
    head = _Bytes(whole.take(int.from_bytes(whole.take(4), "big")))
    kind, _, unit = (int.from_bytes(head.take(2), "big") for _ in range(3))
    if kind == 2:
        raise ValueError("this MIDI file holds several separate songs, which cannot be read as one")
    if unit & 0x8000 or not unit:
        raise ValueError("this MIDI file counts in film frames, and only beats can be read")
    tracks, tempos = [], {0: 500_000}
    while whole.at + 8 <= len(whole.data):
        name, size = whole.take(4), int.from_bytes(whole.take(4), "big")
        body = whole.take(min(size, len(whole.data) - whole.at))
        if name != b"MTrk":
            continue
        found = _followed(_Bytes(body), MAX_NOTES - sum(len(each.notes) for each in tracks))
        tempos.update(found.tempos)
        if found.notes:
            tracks.append(found)
    if not tracks:
        raise ValueError("the MIDI file holds no notes")
    names = tuple(each.name or f"track {index + 1}" for index, each in enumerate(tracks))
    if track > len(tracks):
        raise ValueError(f"track {track} was asked for, and the file holds {len(tracks)} with notes: "
                         + ", ".join(f"{index + 1} {name}" for index, name in enumerate(names))[:300])
    # Seconds at each change of tempo, so every tick is told in seconds and then in beats of the first tempo.
    ticks = sorted(tempos)
    clock = [0.0]
    for before, after in zip(ticks, ticks[1:]):
        clock.append(clock[-1] + (after - before) / unit * tempos[before] / 1e6)
    bpm = max(1.0, min(1000.0, 60e6 / tempos[0]))

    def beat(tick):
        index = bisect_right(ticks, tick) - 1
        return (clock[index] + (tick - ticks[index]) / unit * tempos[ticks[index]] / 1e6) * bpm / 60

    sides: tuple[list, list] = ([], [])
    for part, held in enumerate(tracks if track <= 0 else [tracks[track - 1]]):
        for begun, ended, pitch, hard, channel in held.notes:
            start = beat(begun)
            sides[channel == DRUM_CHANNEL].append(Note(start, max(0.01, beat(ended) - start), float(pitch), hard / 127, part))
    beats = max(1.0, float(-(-round(max(note.start + note.length for side in sides for note in side), 3) // 1)))
    names = names if track <= 0 else names[track - 1:track]
    return made(sides[0], bpm, beats, False, names), made(sides[1], bpm, beats, True, names)


def _long(value: int) -> bytes:
    """A number kept seven bits to a byte."""
    out = [value & 127]
    while value := value >> 7:
        out.append(value & 127 | 128)
    return bytes(reversed(out))


def written(scores) -> bytes:
    """Scores as one MIDI file, each part a track of its own.

    Args:
        scores: The scores, the first of which sets the tempo.

    Raises:
        ValueError: None holds a note.
    """
    scores = [score for score in scores if score is not None and score.notes]
    if not scores:
        raise ValueError("there are no notes to write")
    bpm = scores[0].bpm
    tracks = [[(0, b"\xff\x51\x03" + min(0xFFFFFF, round(60e6 / bpm)).to_bytes(3, "big")), (0, b"\xff\x58\x04\x04\x02\x18\x08")]]
    channel = 0
    for score in scores:
        for part in sorted({note.part for note in score.notes}):
            name = (score.names[part] if part < len(score.names) else f"part {part + 1}").encode("utf-8")[:120]
            on = DRUM_CHANNEL if score.drums else channel
            events = [(0, b"\xff\x03" + _long(len(name)) + name)]
            for note in score.notes:
                if note.part != part:
                    continue
                pitch, hard = max(0, min(127, round(note.pitch))), max(1, min(127, round(note.strength * 127)))
                start = round(note.start * bpm / score.bpm * TICKS)
                end = max(start + 1, round((note.start + note.length) * bpm / score.bpm * TICKS))
                events += [(start, bytes((144 | on, pitch, hard))), (end, bytes((128 | on, pitch, 0)))]
            tracks.append(events)
            if not score.drums:
                channel = (channel + 1) % 16
                channel += channel == DRUM_CHANNEL
    out = [b"MThd", (6).to_bytes(4, "big"), (1).to_bytes(2, "big"), len(tracks).to_bytes(2, "big"), TICKS.to_bytes(2, "big")]
    for events in tracks:
        # At one moment, notes end before others begin.
        events.sort(key=lambda event: (event[0], event[1][0] >> 4 == 9))
        body, before = [], 0
        for tick, message in events:
            body += [_long(tick - before), message]
            before = tick
        track = b"".join(body) + b"\x00\xff\x2f\x00"
        out += [b"MTrk", len(track).to_bytes(4, "big"), track]
    return b"".join(out)
