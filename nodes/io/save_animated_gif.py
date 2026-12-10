"""Write a batch of images as one animated GIF, RGBA frames with their transparency."""

from __future__ import annotations

from comfy_api.latest import io, ui

from ...modules import log
from ...modules.interface import file_report
from ...modules.io import rooted
from ...modules.media import gif
from ...modules.util import sandbox
from .image_save import PLACEHOLDER_PREFIX, preview_place

logger = log.get_logger("nodes.io")


class SaveAnimatedGIF(io.ComfyNode):
    """Save a batch of frames as a looping animated GIF."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASSaveAnimatedGIF",
            display_name="Save Animated GIF",
            search_aliases=[
                "WASSaveAnimatedGIF",
                "Save Animated GIF",
                "animated gif",
                "transparent gif",
                "gif animation",
            ],
            category="WAS Suite/IO",
            description=(
                "Write a batch of images as one looping animated GIF, with the frames reduced "
                "to 256 colours side by side on every core. RGBA frames keep their "
                "transparency, so a clip cut out by Video Color Key plays over any page."
            ),
            inputs=[
                io.Image.Input("images", tooltip="The frames of the animation, in order, RGB or RGBA."),
                io.Combo.Input(
                    "root",
                    options=rooted.options(),
                    tooltip=(
                        "Which folder the file lands in: ComfyUI's own 'output' or 'temp', "
                        "or any folder added under paths.allow_write in config.yaml."
                    ),
                ),
                io.String.Input(
                    "filename_prefix",
                    default="ComfyUI",
                    tooltip="The file's name before its number, such as `renders/walk` for a subfolder.",
                ),
                io.Float.Input(
                    "fps", default=12.0, min=0.1, max=100.0, step=0.1,
                    tooltip="Frames per second, held to whole hundredths of a second per frame: `12` = smooth loop; `24` = film; `50` = the fastest GIF plays.",
                ),
                io.Int.Input(
                    "loop", default=0, min=0, max=65535,
                    tooltip="Plays before it stops: `0` = forever; `1` = once.",
                ),
                io.Combo.Input(
                    "palette_mode",
                    options=list(gif.PALETTE_MODES),
                    default="global",
                    tooltip=(
                        "`global` = one palette for the whole clip, so still areas hold steady; "
                        "`per_frame` = a palette fitted to each frame, truer colour that can "
                        "shimmer."
                    ),
                ),
                io.Boolean.Input(
                    "dither", default=True,
                    tooltip="`true` = fine speckle instead of bands in gradients; `false` = flat colour areas and a smaller file.",
                ),
                io.Int.Input(
                    "alpha_threshold", default=128, min=1, max=255,
                    tooltip=(
                        "Opacity at or above which an RGBA pixel is drawn, the rest transparent: "
                        "`128` = half; `32` = keeps soft edges; `250` = only solid pixels. "
                        "Unused on RGB frames."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(display_name="images", tooltip="The frames, passed through unchanged."),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, images, root=rooted.DEFAULT, filename_prefix="ComfyUI", fps=12.0, loop=0,
                palette_mode="global", dither=True, alpha_threshold=128) -> io.NodeOutput:
        """Quantise the frames and write the file.

        Args:
            images: ``(frames, height, width, channels)`` images, 3 or 4 channels.
            root: Which permitted folder the file lands in.
            filename_prefix: Name part before the counter, a subfolder allowed.
            fps: Frames per second.
            loop: Plays before stopping, 0 for forever.
            palette_mode: A value from :data:`modules.media.gif.PALETTE_MODES`.
            dither: Whether quantisation error is spread between neighbours.
            alpha_threshold: Opacity at or above which an RGBA pixel is drawn.

        Returns:
            The frames, with the written file as the node's preview.

        Raises:
            PathNotAllowed: The chosen root is not a folder this pack may write to.
            ValueError: The batch is empty.
        """
        if images is None or int(images.shape[0]) == 0:
            raise ValueError("Save Animated GIF was given no frames. Connect a batch of one image or more.")
        wanted = (filename_prefix or "").replace("\\", "/")
        below, _, leaf = wanted.rpartition("/")
        base = str(rooted.destination(root, below))
        folder, name, counter, _, _ = sandbox.save_image_path(
            leaf or PLACEHOLDER_PREFIX, base, images[0].shape[1], images[0].shape[0]
        )
        destination = sandbox.resolve_write(folder)
        file = f"{name}_{counter:05}_.gif"
        target = sandbox.resolve_write_file(destination, file)

        frames = [ui.ImageSaveHelper._convert_tensor_to_pil(image) for image in images]
        transparent = any(frame.mode == "RGBA" for frame in frames)
        data = gif.encode_animation(
            frames, max(10, round(1000.0 / float(fps))), loop=int(loop),
            palette_mode=palette_mode, dither=bool(dither), alpha_threshold=int(alpha_threshold),
        )
        target.write_bytes(data)
        logger.info("animated GIF saved to: %s", target)

        file_report.publish(
            [str(target)],
            kind="gif",
            folder=str(destination),
            facts={
                "frames": len(frames), "fps": fps, "palette": palette_mode,
                "transparency": "yes" if transparent else "no",
            },
        )
        place = preview_place(str(destination))
        if place is None:
            return io.NodeOutput(images)
        saved = ui.SavedResult(file, *place)
        return io.NodeOutput(images, ui=ui.SavedImages([saved], is_animated=len(frames) > 1))
