"""Load one image picked from ComfyUI's folders or a ``paths.allow_read`` folder."""

from __future__ import annotations

import os

from comfy_api.latest import io

from ...modules import log
from ...modules.compat.types import WAS_COLOUR_PROFILE
from ...modules.constants import ALLOWED_EXT
from ...modules.image import colour_profile, deep_png
from ...modules.interface import image_report, run_result
from ...modules.state import history
from ...modules.util import file_listing, sandbox
from ...modules.util.hashing import get_sha256

logger = log.get_logger("nodes.io")

#: Widget value that leaves a tagged file in its own colour space.
KEEP_PROFILE = colour_profile.KEEP

#: What the file listing puts after a name in ComfyUI's input folder, taken off again so the
#: menu holds what the upload button answers with.
INPUT_TAG = f" [{file_listing.INPUT}]"


def _publish_report(
    answered, decoded, kind, tagged, colour_space, icc_mode, recorded, depth=8
) -> None:
    """Report what came off disk and what changed on the way to the tensor.

    Never raises, and never changes what the node returns.

    Args:
        answered: The ``(1, height, width, channels)`` tensor the node answers with.
        decoded: The file as it decoded, before any colour conversion, or None.
        kind: The format the file was stored in, as PIL named it.
        tagged: The profile the file carried, or None.
        colour_space: The space widget's value.
        icc_mode: The mode widget's value.
        recorded: The path the picture came from.
        depth: Bits a sample the file stored.
    """
    try:
        moved = image_report.drift(decoded, answered[0]) if decoded is not None else {}
        if moved:
            # A picture that moved with no conversion behind it is worth the warning colour.
            moved["unexplained"] = moved["moved"] and tagged is None
        kept = colour_space == KEEP_PROFILE
        facts = {
            "file": f"{os.path.basename(recorded) or 'none'}, {kind or 'no format'}",
            "profile": tagged.name if tagged is not None else "none",
            "read as": "unchanged" if kept else f"{colour_space}, {icc_mode}",
        }
        summary = (
            f"{tagged.name}, kept as it is" if tagged is not None and kept
            else f"{tagged.name}, {icc_mode}ed to {colour_space}" if tagged is not None
            else ""
        )
        image_report.publish(
            answered, facts=facts, moved=moved or None, summary=summary, depth=depth
        )
    except Exception as error:
        logger.debug("no load report was published (%s)", error)


def decode(opened, kind, recorded, RGBA, filename_text_extension, colour_space, name=None,
           icc_mode=colour_profile.CONVERT):
    """Turn one decoded picture into the four outputs the node answers with.

    Args:
        opened: The PIL image, or None to substitute a black 512x512 one.
        kind: The format it was stored in, as PIL named it.
        recorded: The path it came from, for the history and the report.
        name: What to call it, or None to take the last part of ``recorded``.
        RGBA: Keep transparency in the image itself.
        filename_text_extension: Keep the extension on the name.
        colour_space: A value of :func:`modules.image.colour_profile.spaces`.
        icc_mode: :data:`~modules.image.colour_profile.CONVERT` or ``ASSIGN``.

    Returns:
        The image, the mask, the name and the profile, as a node output.
    """
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    import node_helpers

    tagged = None
    # Kept only while a browser is watching, since it is a second copy of the picture and
    # nothing but the readout reads it.
    decoded = None
    if opened is None:
        opened = Image.new(mode="RGB", size=(512, 512), color=(0, 0, 0))
    else:
        opened = node_helpers.pillow(ImageOps.exif_transpose, opened)
        # Transparency held in a palette entry or a grey or premultiplied band becomes RGBA.
        bands = {band.upper() for band in opened.getbands()}
        if opened.mode != "RGBA" and ("A" in bands or "transparency" in opened.info):
            opened = opened.convert("RGBA")
        if run_result.watching():
            decoded = torch.from_numpy(
                np.array(opened.convert("RGB")).astype(np.float32) / 255.0
            )
        opened, tagged = colour_profile.interpret(
            opened, colour_space, icc_mode, os.path.basename(str(recorded))
        )
        history.update_history_images(recorded)

    picture = opened if RGBA and opened.mode == "RGBA" else opened.convert("RGB")
    picture = np.array(picture).astype(np.float32) / 255.0
    picture = torch.from_numpy(picture)[None,]

    if "A" in opened.getbands():
        mask = np.array(opened.getchannel("A")).astype(np.float32) / 255.0
        mask = 1.0 - torch.from_numpy(mask)
    else:
        mask = torch.zeros((64, 64), dtype=torch.float32, device="cpu")

    called = name or os.path.basename(str(recorded).split(" [")[0])
    filename = called if filename_text_extension else os.path.splitext(called)[0]

    _publish_report(
        picture, decoded, kind, tagged, colour_space, icc_mode, str(recorded)
    )
    return io.NodeOutput(picture, mask, filename, tagged)


def decode_deep(path, RGBA, filename_text_extension, colour_space, icc_mode, name=None):
    """Read a 16-bit PNG at full precision into the four outputs the loaders answer with.

    Args:
        path: The file, already contained.
        RGBA: Keep transparency in the image itself.
        filename_text_extension: Keep the extension on the name.
        colour_space: A value of :func:`modules.image.colour_profile.spaces`.
        icc_mode: :data:`~modules.image.colour_profile.CONVERT` or ``ASSIGN``.
        name: What to call it, or None to take the file's own name.

    Returns:
        The image, the mask, the name and the profile, as a node output.

    Raises:
        ValueError: The file could not be decoded.
    """
    from PIL import Image

    picture = deep_png.read(path)
    tagged = None
    if picture.header.profile:
        with Image.open(path) as opened:
            tagged = colour_profile.carried(opened, converted=False)
    called = name or os.path.basename(str(path))
    tagged = colour_profile.interpret_deep(tagged, colour_space, icc_mode, called)
    image, mask = deep_png.tensors(picture, RGBA)
    history.update_history_images(str(path))
    if picture.header.linear:
        logger.info("%s is marked as linear light, and is loaded with no curve applied.", called)
    _publish_report(
        image, None, f"png, 16-bit{', linear' if picture.header.linear else ''}", tagged,
        colour_space, icc_mode, str(path), depth=16,
    )
    filename = called if filename_text_extension else os.path.splitext(called)[0]
    return io.NodeOutput(image, mask, filename, tagged)


def chosen_path(label: str):
    """The file one menu entry names, resolved inside a permitted read root.

    Args:
        label: The widget's value, such as ``cat.png [input]``.

    Returns:
        The absolute path as a string, or None when the entry names nothing that is there.

    Raises:
        PathNotAllowed: The file resolved outside every permitted read root.
    """
    chosen = (label or "").strip()
    if not chosen:
        return None
    if sandbox.names_another_host(chosen):
        raise sandbox.PathNotAllowed(
            f"`{chosen}` names another machine. Pick an image from the file list"
        )
    found = None
    # A bare name is an input file, which is what the upload button leaves behind.
    try:
        found = sandbox.annotated_path(chosen)
    except Exception as error:
        logger.debug("`%s` could not be resolved through folder_paths: %s", chosen, error)
    if found is None:
        found = file_listing.resolve(
            chosen, ALLOWED_EXT, tags=file_listing.ROOTS, paths=True
        )
    if found is None:
        return None
    return str(sandbox.resolve_read(found))


def image_labels() -> list[str]:
    """Every picture under the folders a menu offers, as the labels a widget stores.

    Returns:
        A bare ``<relative path>`` for a file in the input folder, and
        ``<relative path> [output]``, ``[temp]`` or a configured folder's own name for the
        rest. Empty outside ComfyUI and where no root can be read.
    """
    try:
        found = file_listing.labels(
            ALLOWED_EXT, tags=file_listing.ROOTS
        )
    except Exception as error:
        logger.debug("the file listing could not be read: %s", error)
        return []
    # The upload button answers a bare name, the way ComfyUI's own loader stores an input
    # file, so an input entry carries no tag and an uploaded picture is a value in this list.
    return [
        label[: -len(INPUT_TAG)] if label.endswith(INPUT_TAG) else label for label in found
    ]


class ImageLoad(io.ComfyNode):
    """Load one image picked from a menu of the folders this pack may read."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="Image Load",
            display_name="Image Load",
            search_aliases=["Image Load", "load image from path", "open image"],
            category="WAS Suite/IO",
            description=(
                "Load an image picked from ComfyUI's input, output and temp folders, or a "
                "folder under paths.allow_read in config.yaml, with its mask, filename and "
                "colour profile. Tagged files can be converted to sRGB or kept in their own "
                "space, and 16-bit PNGs load at full precision. An unreadable file gives a "
                "black 512x512 image."
            ),
            inputs=[
                io.Combo.Input(
                    "image",
                    options=image_labels(),
                    upload=io.UploadType.image,
                    tooltip=(
                        "Which picture to read. Input files are listed by name, others with "
                        "their folder, as `render.png [output]` or `scratch.png [temp]`; "
                        "paths.allow_read folders appear under their own names. The button "
                        "uploads into input and selects it."
                    ),
                ),
                io.Boolean.Input(
                    "RGBA",
                    default=False,
                    tooltip=(
                        "`off` discards any transparency and hands on a plain colour image, "
                        "which is what samplers and most nodes expect; `on` keeps "
                        "the transparency channel in the image itself. The mask output is "
                        "produced either way."
                    ),
                ),
                io.Boolean.Input(
                    "filename_text_extension",
                    default=True,
                    optional=True,
                    tooltip=(
                        "Whether the filename_text output keeps the extension. On = 'cat.png', "
                        "off = 'cat'. Handy when the name is being reused "
                        "as a caption or as a save prefix."
                    ),
                ),
                io.Combo.Input(
                    "colour_space",
                    options=colour_profile.spaces(),
                    default="sRGB",
                    optional=True,
                    tooltip=(
                        "The colour space the picture comes out in. \"the file's own\" = a "
                        "tagged file left as written; 'sRGB' = what samplers, filters "
                        "and LUTs expect; 'Adobe RGB (1998)', 'Display P3' and the rest = for "
                        "a photograph going back out in its own space."
                    ),
                ),
                io.Combo.Input(
                    "icc_mode",
                    options=list(colour_profile.MODES),
                    optional=True,
                    tooltip=(
                        "'convert' = the numbers change so the colour stays put, for a "
                        "photograph; 'assign' = the numbers are kept and declared to be in "
                        "that space, to fix an untagged file that is really Display P3. "
                        "Ignored for \"the file's own\"."
                    ),
                ),
                io.String.Input(
                    "path",
                    optional=True,
                    force_input=True,
                    tooltip=(
                        "A path wired in as text, such as `E:\\images\\cat.png`, read in place of the "
                        "image menu. Only a file in a folder that menu reads is opened."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(
                    display_name="image",
                    tooltip="The loaded image, as a batch of one.",
                ),
                io.Mask.Output(
                    display_name="mask",
                    tooltip=(
                        "The image's transparency as a mask, with the transparent parts "
                        "white and the opaque parts black. An image with no transparency "
                        "gives an empty 64x64 mask."
                    ),
                ),
                io.String.Output(
                    display_name="filename_text",
                    tooltip=(
                        "The file's own name, without the folders leading to it, for reuse "
                        "as a caption or a save prefix."
                    ),
                ),
                WAS_COLOUR_PROFILE.Output(
                    display_name="profile",
                    tooltip=(
                        "The colour profile the file was tagged with, such as Adobe RGB "
                        "(1998). Wire it into Image Save to write the result back in that "
                        "space rather than in sRGB. Empty for a file carrying no profile, "
                        "which is most of them."
                    ),
                ),
            ],
        )

    @classmethod
    def validate_inputs(cls, image=None):
        """Accept any ``image``; ``execute`` reports one that names nothing there.

        Args:
            image: The stored menu value, which a wired ``path`` replaces.

        Returns:
            True, always.
        """
        return True

    @classmethod
    def fingerprint_inputs(
        cls, image="", RGBA=False, filename_text_extension=True, colour_space="sRGB",
        icc_mode=colour_profile.CONVERT, path=None,
    ):
        """The file's digest, so a re-run reads it again once it has changed on disk."""
        found = chosen_path(path if str(path or "").strip() else image)
        if found is None:
            return float("NaN")
        return get_sha256(found)

    @classmethod
    def execute(
        cls, image="", RGBA=False, filename_text_extension=True, colour_space="sRGB",
        icc_mode=colour_profile.CONVERT, path=None,
    ) -> io.NodeOutput:
        """Load the chosen picture, or substitute a black one for anything unreadable.

        Raises:
            PathNotAllowed: The chosen file resolved outside every permitted read root.
        """
        from PIL import Image

        import node_helpers

        opened, kind = None, ""
        if str(path or "").strip():
            image = path
        found = chosen_path(image)
        if found is None:
            logger.error(
                "`%s` names no picture under ComfyUI's input, output or temp folders, or "
                "under a folder listed in paths.allow_read. Pick another from the menu, or "
                "upload one with the button.", image,
            )
        elif deep_png.is_deep(found):
            try:
                return decode_deep(found, RGBA, filename_text_extension, colour_space, icc_mode)
            except ValueError as error:
                logger.error("%s, so it is read at 8 bits instead", error)
        if found is not None:
            try:
                opened = node_helpers.pillow(Image.open, found)
                kind = (opened.format or "").lower()
            except OSError:
                logger.error("the image `%s` could not be opened", found)
        return decode(
            opened, kind, str(found or image), RGBA, filename_text_extension, colour_space,
            icc_mode=icc_mode,
        )
