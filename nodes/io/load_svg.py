"""Read an .svg file as markup and as a picture drawn at a chosen size."""

from __future__ import annotations

import os

from comfy_api.latest import io, ui

from ...modules import log
from ...modules.image.svg_raster import MAX_SIDE
from ...modules.io import picker
from ...modules.util import sandbox

logger = log.get_logger("nodes.io")

#: What the menu lists, and what it says when there is nothing to list.
EXTENSIONS = (".svg",)
NO_FILES = "no svg files found"

#: Largest file read, in bytes.
MAX_BYTES = 8_000_000


def _options() -> list[str]:
    """The menu's entries, or a line saying there are none."""
    return picker.labels(EXTENSIONS) or [NO_FILES]


def _path(svg_file) -> str | None:
    """The file one menu entry or wired path names, or ``None``."""
    entry = str(svg_file or "").strip()
    if not entry or entry == NO_FILES:
        return None
    return picker.resolve(entry, EXTENSIONS)


class LoadSVG(io.ComfyNode):
    """Read an SVG file and draw it."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASLoadSVG",
            display_name="Load SVG",
            search_aliases=["WASLoadSVG", "Load SVG", "svg file", "read svg", "rasterize svg", "vector"],
            category="WAS Suite/IO",
            description=(
                "Reads an .svg file as its markup and as a picture drawn at the size asked for, for editing "
                "the markup as text or for using a vector drawing as an image. The menu covers input, output, "
                "temp and the folders under paths.allow_read."
            ),
            inputs=[
                picker.path_input(io.Combo.Input(
                    "svg_file",
                    options=_options(),
                    tooltip="The .svg to read: `logo.svg` in input, `logo_00001_.svg [output]` from Save SVG.",
                )),
                io.Int.Input(
                    "width", default=1024, min=1, max=MAX_SIDE,
                    tooltip="Width of the drawn picture in pixels: `1024` draws it 1024 wide.",
                ),
                io.Int.Input(
                    "height", default=0, min=0, max=MAX_SIDE,
                    tooltip="Height in pixels: `0` = from the drawing's own proportions; any other value draws "
                            "it fitted and centred inside that box.",
                ),
            ],
            outputs=[
                io.Image.Output(display_name="image", tooltip="The drawing as a picture, transparent parts on white."),
                io.String.Output(display_name="svg", tooltip="The file's markup, unchanged."),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, svg_file, width, height):
        """The file's size and time, so an edited file is read again."""
        try:
            path = _path(svg_file)
            info = os.stat(path) if path else None
        except (OSError, sandbox.PathNotAllowed):
            return str(svg_file)
        return (path, info.st_size, info.st_mtime_ns, width, height) if info else str(svg_file)

    @classmethod
    def execute(cls, svg_file, width=1024, height=0) -> io.NodeOutput:
        """Read the markup and draw it.

        Raises:
            FileNotFoundError: The menu entry names no file that is there.
            PathNotAllowed: The file lies outside every folder the pack may read.
            ValueError: The file is too large, or holds no ``<svg>`` element.
        """
        import numpy as np
        import torch

        from ...modules.image import svg_raster

        path = _path(svg_file)
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(
                f"Load SVG found no .svg named `{sandbox._shown(str(svg_file or ''))}`. Pick one from the menu, "
                f"which lists input, output, temp and the folders under paths.allow_read, and press R after "
                f"adding a file."
            )
        size = os.path.getsize(path)
        if size > MAX_BYTES:
            raise ValueError(f"Load SVG reads files up to {MAX_BYTES // 1_000_000} MB, and this one is "
                             f"{size / 1_000_000:.1f} MB.")
        with open(path, encoding="utf-8", errors="replace") as handle:
            markup = handle.read()
        if "<svg" not in markup:
            raise ValueError("Load SVG read a file with no <svg> element. Pick an .svg drawing.")
        width = int(width)
        if int(height) > 0:
            height = int(height)
        else:
            stated = svg_raster.natural_size(markup)
            ratio = stated[1] / stated[0] if stated else 1.0
            height = max(1, min(MAX_SIDE, round(width * ratio)))
        picture, renderer = svg_raster.render(markup, width, height)
        logger.debug("Load SVG drew %dx%d with %s", width, height, renderer)
        frame = torch.from_numpy(np.asarray(picture, dtype=np.float32) / 255.0)[None]
        return io.NodeOutput(frame, markup, ui=ui.PreviewImage(frame, cls=cls))
