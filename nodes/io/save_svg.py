"""Write SVG markup to numbered .svg files in a folder the pack may write to."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log
from ...modules.interface import file_report
from ...modules.io import rooted
from ...modules.util import sandbox

logger = log.get_logger("nodes.io")

#: The file name used where filename_prefix names only folders.
DEFAULT_NAME = "ComfyUI"


def _first(value, default):
    """The first of a list input, or the value itself."""
    if isinstance(value, list):
        return value[0] if value else default
    return value


class SaveSVG(io.ComfyNode):
    """Save each SVG to its own numbered file."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSaveSVG",
            display_name="Save SVG",
            search_aliases=["WASSaveSVG", "Save SVG", "svg file", "write svg", "vector"],
            category="WAS Suite/IO",
            description=(
                "Writes SVG markup to numbered .svg files, named from filename_prefix, in the output folder or "
                "another folder the pack may write to. A list of SVGs, such as Image to SVG's answer for a "
                "batch, writes one file each."
            ),
            is_input_list=True,
            inputs=[
                io.String.Input(
                    "svg", force_input=True,
                    tooltip="The markup to save, as `<svg viewBox=\"0 0 64 64\">...</svg>` from Image to SVG's svg. "
                            "A list writes one file per SVG.",
                ),
                io.Combo.Input(
                    "root",
                    options=rooted.options(),
                    tooltip=(
                        "Which folder the files land in: ComfyUI's own 'output' or 'temp', or any folder added "
                        "under paths.allow_write in config.yaml."
                    ),
                ),
                io.String.Input(
                    "filename_prefix", default="svg/ComfyUI",
                    tooltip="Folders and name below root: `svg/logo` writes svg/logo_00001_.svg, then _00002_.",
                ),
            ],
            outputs=[],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, svg, root=rooted.DEFAULT, filename_prefix="svg/ComfyUI") -> io.NodeOutput:
        """Write every SVG to the next free numbered name.

        Raises:
            PathNotAllowed: The root or the prefix leaves every folder this pack may write to.
            ValueError: A text holds no ``<svg`` element.
        """
        texts = [str(item or "") for item in (svg if isinstance(svg, list) else [svg])]
        root = _first(root, rooted.DEFAULT)
        wanted = str(_first(filename_prefix, "svg/ComfyUI") or "").replace("\\", "/")
        below, _, leaf = wanted.rpartition("/")
        for position, text in enumerate(texts):
            if "<svg" not in text:
                raise ValueError(
                    f"Save SVG was handed text with no <svg> element (item {position + 1} of {len(texts)}), so "
                    f"nothing was written. Wire SVG markup into svg, such as Image to SVG's svg output."
                )
        base = str(rooted.destination(root, below))
        written = []
        for text in texts:
            folder, name, counter, _, _ = sandbox.save_image_path(leaf or DEFAULT_NAME, base)
            destination = sandbox.resolve_write(folder)
            target = sandbox.resolve_write_file(destination, f"{name}_{counter:05}_.svg")
            with open(target, "x", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
            written.append(target)
        place = f"{root or rooted.DEFAULT}/{below}".rstrip("/")
        logger.info("Save SVG wrote %d file(s) to %s", len(written), place)
        file_report.publish([str(path) for path in written], kind="svg", folder=place,
                            facts={"characters": sum(len(text) for text in texts)})
        return io.NodeOutput()
