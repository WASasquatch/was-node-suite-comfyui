"""Write notes to a MIDI file."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log
from ...modules.audio.synth import midi
from ...modules.audio.synth import notes as score_of
from ...modules.compat.types import NOTES
from ...modules.io import rooted
from ...modules.util import sandbox

REQUIRES = "audio"

logger = log.get_logger("nodes.audio")

#: The file name used where filename_prefix names only folders.
DEFAULT_NAME = "ComfyUI"


class MIDISave(io.ComfyNode):
    """Write notes and drums to a numbered MIDI file."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMIDISave",
            display_name="MIDI Save",
            search_aliases=["WASMIDISave", "MIDI Save", "save midi", "export midi", "write mid"],
            category="WAS Suite/Audio/Synth",
            description=(
                "Write notes and drums to a numbered MIDI file, each part on a track of its own, to carry on with in any music "
                "program. The first notes wired set the tempo."
            ),
            is_output_node=True,
            inputs=[
                NOTES.Input("notes", tooltip="The notes to write, from Synth Notes, Synth Drum Pattern or Synth Notes from Beats."),
                NOTES.Input("drums", optional=True, tooltip="A second set for the same file, such as a drum pattern beside a melody."),
                io.Combo.Input(
                    "root",
                    options=rooted.options(),
                    tooltip=(
                        "Which folder the files land in: ComfyUI's own 'output' or 'temp', or any folder added "
                        "under paths.allow_write in config.yaml."
                    ),
                ),
                io.String.Input("filename_prefix", default="midi/ComfyUI",
                                tooltip="Folders and name below root: `midi/song` writes midi/song_00001_.mid. Tokens are expanded, as `[time(%Y-%m-%d)]/song`."),
            ],
            outputs=[],
        )

    @classmethod
    def execute(cls, notes, drums=None, root=rooted.DEFAULT, filename_prefix="midi/ComfyUI") -> io.NodeOutput:
        """Write the file at the next free numbered name.

        Raises:
            PathNotAllowed: The root or the prefix leaves every folder this pack may write to.
            ValueError: There are no notes to write.
        """
        from comfy_api.latest import ui

        data = midi.written([notes, drums])
        below, _, leaf = str(filename_prefix or "").replace("\\", "/").rpartition("/")
        folder, name, counter, _, _ = sandbox.save_image_path(leaf or DEFAULT_NAME, str(rooted.destination(root, below)))
        target = sandbox.resolve_write_file(sandbox.resolve_write(folder), f"{name}_{counter:05}_.mid")
        with open(target, "xb") as handle:
            handle.write(data)
        logger.info("MIDI Save wrote %s_%05d_.mid (%s)", name, counter, score_of.described(notes))
        return io.NodeOutput(ui=ui.PreviewImage(score_of.picture(notes), cls=cls))
