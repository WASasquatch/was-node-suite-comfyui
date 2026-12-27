"""Read a MIDI file."""

from __future__ import annotations

import os

from comfy_api.latest import io

from ...modules.audio.synth import midi
from ...modules.audio.synth import notes as score_of
from ...modules.compat.types import NOTES
from ...modules.io import picker

REQUIRES = "audio"

#: Endings of a MIDI file, and what the menu says when it found none.
SUFFIXES = (".mid", ".midi")
NO_FILES = "no MIDI files found"


def options() -> list[str]:
    """The menu's entries, or ``[NO_FILES]`` when there are none."""
    return picker.labels(SUFFIXES) or [NO_FILES]


def chosen_path(file: str) -> str | None:
    """The file a menu label or a wired path names, contained, or None when nothing is there."""
    if not file or file == NO_FILES:
        return None
    return picker.resolve(file, SUFFIXES)


class MIDILoad(io.ComfyNode):
    """Read the notes of a MIDI file."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMIDILoad",
            display_name="MIDI Load",
            search_aliases=["WASMIDILoad", "MIDI Load", "load midi", "import midi", "mid file", "sheet music"],
            category="WAS Suite/Audio/Synth",
            description=(
                "Read a MIDI file made in any music program as notes, with its drums apart from its melody. Changes of tempo and "
                "the sustain pedal are kept. Play the notes with Synth Instrument and the drums with Synth Drums."
            ),
            inputs=[
                picker.path_input(io.Combo.Input(
                    "file", options=options(),
                    tooltip="Which file to read. The menu lists the newest .mid and .midi files in ComfyUI's input, output and temp folders and in any folder under paths.allow_read.")),
                io.Int.Input("track", default=0, min=0, max=1000,
                             tooltip="Which of its tracks: `0` = all of them together; `1` = the first that holds notes. The report lists them."),
                io.Int.Input("transpose", default=0, min=-48, max=48, tooltip="Semitones the melody is moved by: `12` = an octave up; `0` = as written."),
            ],
            outputs=[
                NOTES.Output(display_name="notes", tooltip="Everything but the drums, for Synth Instrument and Synth Voice."),
                NOTES.Output(display_name="drums", tooltip="The drums alone, from channel 10, for Synth Drums."),
                io.Float.Output(display_name="bpm", tooltip="The tempo it begins at, in beats a minute."),
                io.Float.Output(display_name="duration", tooltip="Seconds the music lasts."),
                io.String.Output(display_name="report", tooltip="Its tracks by number, and what the notes and drums hold."),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, file, track=0, transpose=0):
        """The picked file's size and change time, so an edited file is read again."""
        try:
            status = os.stat(chosen_path(file))
            return (file, status.st_size, status.st_mtime_ns, track, transpose)
        except Exception:
            return float("NaN")

    @classmethod
    def execute(cls, file, track=0, transpose=0) -> io.NodeOutput:
        """Read the file.

        Raises:
            ValueError: Nothing names a file, or it cannot be read as MIDI.
            PathNotAllowed: The picked or wired path lies outside every permitted read root.
        """
        from comfy_api.latest import ui

        found = chosen_path(file)
        if found is None:
            raise ValueError("MIDI Load has no file to read. Put a .mid file in ComfyUI's input folder and pick it" if file in ("", NO_FILES)
                             else f"MIDI Load cannot find '{str(file)[:120]}'. Refresh the node definitions and pick a file the menu lists")
        with open(found, "rb") as handle:
            data = handle.read(midi.MAX_BYTES + 1)
        melody, drums = midi.read(data, track)
        melody = score_of.touched(melody, 1.0, move=transpose)
        names = melody.names if track else tuple(f"{index + 1} {name}" for index, name in enumerate(melody.names))
        text = "\n".join([f"tracks: {', '.join(names)}", f"notes: {score_of.described(melody)}", f"drums: {score_of.described(drums)}"])
        shown = melody if melody.notes else drums
        return io.NodeOutput(melody, drums, melody.bpm, melody.seconds, text, ui=ui.PreviewImage(score_of.picture(shown), cls=cls))
