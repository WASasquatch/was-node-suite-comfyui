"""Where two images, masks, videos or sounds differ, drawn as a picture."""

from __future__ import annotations

from comfy_api.latest import io

from ....modules import log
from ....modules.image import difference

logger = log.get_logger("nodes.difference")

NODE_NAME = "Difference"

#: What each side of the comparison on the node is written under in the temp folder.
PREFIX = "was.difference"
PREFIX_A = "was.difference.a"
PREFIX_B = "was.difference.b"

#: The kinds each input takes.
MEDIA = [io.Image, io.Mask, io.Video, io.Audio]


def _kind(value, side: str) -> str:
    """Which kind of media an input holds: ``image``, ``mask``, ``video`` or ``audio``.

    Raises:
        ValueError: The input holds nothing the node can compare.
    """
    if isinstance(value, dict) and value.get("waveform") is not None:
        return "audio"
    if hasattr(value, "get_components"):
        return "video"
    dims = getattr(value, "ndim", 0)
    if dims == 4 and int(value.shape[0]) > 0:
        return "image"
    if dims == 3 and int(value.shape[0]) > 0:
        return "mask"
    raise ValueError(
        f"{NODE_NAME} could not read {side}: it holds no image, mask, video or sound. Connect "
        "an IMAGE, MASK, VIDEO or AUDIO output to it."
    )


def _blocked(message: str):
    """An output that stops the nodes reading it with ``message``."""
    from comfy_execution.graph_utils import ExecutionBlocker

    return ExecutionBlocker(message)


class Difference(io.ComfyNode):
    """Draw where two inputs of the same family differ."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASDifference",
            display_name=NODE_NAME,
            search_aliases=[
                "WASDifference", NODE_NAME,
                "image difference",
                "video difference",
                "audio difference",
                "heatmap",
                "diff",
                "ssim map",
                "null test",
                "onion skin",
            ],
            category="WAS Suite/Image/Analyze",
            description=(
                "Show where two images, masks, videos or sounds differ: as a heatmap, a signed "
                "brightness map, a structure map, an onion skin and more, with sound drawn on "
                "its spectrogram. Answers the picture, a mask of the difference, a clip, the "
                "sound left after subtracting b from a, and two figures for how far apart they are."
            ),
            is_output_node=True,
            inputs=[
                io.MultiType.Input(
                    "a",
                    MEDIA,
                    tooltip=(
                        "The first side: IMAGE, MASK, VIDEO or AUDIO. The pictures are drawn at "
                        "its size, and a VIDEO gives the video output its frame rate and sound."
                    ),
                ),
                io.MultiType.Input(
                    "b",
                    MEDIA,
                    tooltip=(
                        "The second side: any picture kind against a picture, AUDIO against AUDIO. "
                        "A different size is resized to a's; a shorter batch holds its last frame."
                    ),
                ),
                io.Combo.Input(
                    "render",
                    options=list(difference.RENDERS),
                    default="heatmap",
                    tooltip=(
                        "'heatmap' = how much, in colours; 'signed' = blue darker, orange brighter "
                        "in b; 'absolute' = the per-channel difference; 'overlay' = heatmap over a; "
                        "'changed' = past threshold marked over a; 'structure' = 1 - SSIM, ignores "
                        "brightness shifts; 'ghost' = a red, b cyan."
                    ),
                ),
                io.Combo.Input(
                    "colours",
                    options=list(difference.COLOUR_MAPS),
                    default="inferno",
                    tooltip=(
                        "Colour map for heatmap, overlay and structure, black for no difference: "
                        "'inferno' and 'magma' to pale yellow, 'viridis' purple to yellow. "
                        "'changed' marks in its top colour."
                    ),
                ),
                io.Float.Input(
                    "gain",
                    default=0.0,
                    min=0.0,
                    max=1000.0,
                    step=0.1,
                    tooltip=(
                        "0 = automatic, the strongest differences reach the top colour; 1 = only "
                        "black against white does; 10 = a tenth of that does. Unused by 'changed' "
                        "and the 'ghost' picture."
                    ),
                ),
                io.Float.Input(
                    "threshold",
                    default=0.05,
                    min=0.0,
                    max=1.0,
                    step=0.005,
                    tooltip=(
                        "Smallest difference 'changed' marks, as a share of full range: 0.02 = "
                        "subtle edits too; 0.05 = default; 0.2 = only bold changes. For sound, "
                        "a share of the 90 dB drawn."
                    ),
                ),
                io.Int.Input(
                    "audio_width",
                    default=1024,
                    min=64,
                    max=8192,
                    step=8,
                    advanced=True,
                    tooltip="Width of a sound's picture in pixels, such as `1024`; time runs left to right.",
                ),
                io.Int.Input(
                    "audio_height",
                    default=512,
                    min=64,
                    max=4096,
                    step=8,
                    advanced=True,
                    tooltip="Height of a sound's picture in pixels, such as `512`; frequency runs bottom to top.",
                ),
            ],
            outputs=[
                io.Image.Output(
                    display_name="image",
                    tooltip=(
                        "The difference drawn, one picture per frame pair; for sound, one per "
                        "clip pair, on the spectrogram."
                    ),
                ),
                io.Mask.Output(
                    display_name="mask",
                    tooltip=(
                        "What the picture measures, 0 to 1 after the gain, brightest where they "
                        "differ most; on 'changed', the marked pixels. Feeds an inpaint or a "
                        "masked blend."
                    ),
                ),
                io.Video.Output(
                    display_name="video",
                    tooltip=(
                        "The pictures as a clip at the video input's frame rate and with its sound, "
                        "a's first, or 24 fps for images. Not made for sound inputs."
                    ),
                ),
                io.Audio.Output(
                    display_name="audio",
                    tooltip=(
                        "a minus b, silent where they match: a null test. From two videos, their "
                        "soundtracks; not made for pictures without sound."
                    ),
                ),
                io.Float.Output(
                    display_name="mean_difference",
                    tooltip=(
                        "Mean absolute difference: 0 = identical; for pictures, 1 = black against "
                        "white everywhere; for sound, per sample."
                    ),
                ),
                io.Float.Output(
                    display_name="psnr",
                    tooltip=(
                        "How close they are in dB, higher is closer: 100 = identical; 40 = hard "
                        "to see; 20 = plainly different. For sound, a's level over the residual's."
                    ),
                ),
            ],
        )

    @classmethod
    def execute(cls, a, b, render="heatmap", colours="inferno", gain=0.0, threshold=0.05,
                audio_width=1024, audio_height=512) -> io.NodeOutput:
        """Draw the difference and write both sides for the comparison on the node.

        Raises:
            ValueError: An input holds nothing, or sound is set against a picture.
        """
        kind_a, kind_b = _kind(a, "a"), _kind(b, "b")
        if (kind_a == "audio") != (kind_b == "audio"):
            raise ValueError(
                f"{NODE_NAME} compares sound with sound and pictures with pictures, and was given "
                f"{kind_a} on a and {kind_b} on b. Connect two AUDIO, or two of IMAGE, MASK and VIDEO."
            )
        if render not in difference.RENDERS:
            raise ValueError(f"{NODE_NAME} has no render {render!r}. Pick one of {', '.join(difference.RENDERS)}.")
        if colours not in difference.COLOUR_MAPS:
            raise ValueError(
                f"{NODE_NAME} has no colours {colours!r}. Pick one of {', '.join(difference.COLOUR_MAPS)}."
            )
        if kind_a == "audio":
            return _sound(a, b, render, colours, float(gain), float(threshold), int(audio_width), int(audio_height))
        return _pictures(a, b, kind_a, kind_b, render, colours, float(gain), float(threshold))


def _frames(value, kind: str):
    """The frames, rate and sound of a picture input: ``(frames, rate or None, audio or None)``."""
    if kind != "video":
        return value, None, None
    from ....modules.media import clip as clips

    source = clips.open_clip(value, NODE_NAME, compact=True)
    return source.frames, source.rate, source.audio


def _as_video(frames, rate, audio=None):
    """A ``VIDEO`` built from frames."""
    from comfy_api.latest import InputImpl, Types

    return InputImpl.VideoFromComponents(
        Types.VideoComponents(images=frames, frame_rate=rate, audio=audio, metadata=None),
    )


def _pictures(a, b, kind_a, kind_b, render, colours, gain, threshold) -> io.NodeOutput:
    """Compare two picture inputs."""
    import comfy.model_management

    from ....modules.audio import difference as sound_difference
    from ....modules.interface import preview
    from ....modules.interface.compare_files import keep_ui
    from ....modules.media import clip as clips

    frames_a, rate_a, sound_a = _frames(a, kind_a)
    frames_b, rate_b, sound_b = _frames(b, kind_b)
    count = max(int(frames_a.shape[0]), int(frames_b.shape[0]))
    per = max(1, difference.CHUNK_PIXELS // max(1, int(frames_a.shape[1]) * int(frames_a.shape[2])))
    step = clips.progress(2 * -(-count // per))
    device = comfy.model_management.get_torch_device()
    result = difference.compare(
        frames_a, frames_b, render, colours, gain, threshold, device, step, NODE_NAME,
    )
    rate = rate_a or rate_b or clips.DEFAULT_RATE
    video = _as_video(result.pictures, rate, sound_a if kind_a == "video" else sound_b)
    if sound_a is not None and sound_b is not None:
        heard = sound_difference.residual(sound_a, sound_b, NODE_NAME)
    else:
        heard = _blocked(
            f"{NODE_NAME} has no sound to compare: its audio output needs two videos that both "
            "carry sound, or two AUDIO inputs."
        )
    logger.info(
        "compared %d frame pairs at %dx%d, render %s, gain x%.3g%s",
        count, int(frames_a.shape[2]), int(frames_a.shape[1]), render, result.gain,
        ", b resized to a" if result.resized else "",
    )
    if "video" in (kind_a, kind_b):
        before = a if kind_a == "video" else _as_video(difference.rgb(frames_a), rate)
        shown = clips.compare(before, video, PREFIX)
    else:
        kind = preview.MASK_KIND if kind_a == "mask" else preview.IMAGE_KIND
        shown = keep_ui({
            "a_images": preview.write_frames(frames_a, PREFIX_A, kind),
            "b_images": preview.write_frames(result.pictures, PREFIX_B),
        })
    return io.NodeOutput(
        result.pictures, result.field, video, heard, float(result.mean), float(result.psnr), ui=shown,
    )


def _sound(a, b, render, colours, gain, threshold, width, height) -> io.NodeOutput:
    """Compare two ``AUDIO`` inputs."""
    from ....modules.audio import clip as audio_clip
    from ....modules.audio import difference as sound_difference
    from ....modules.image import sizing
    from ....modules.interface import preview
    from ....modules.interface.compare_files import keep_ui

    sizing.check_canvas(width, height, "The sound's picture", "Lower audio_width or audio_height.")
    count = max(int(audio_clip.waveform_of(a, "a").shape[0]), int(audio_clip.waveform_of(b, "b").shape[0]))
    if count > sizing.batch_limit(width, height):
        raise ValueError(
            f"{count} pictures of {width}x{height} are more than one batch holds. Lower "
            "audio_width or audio_height, or split the batch."
        )
    result = sound_difference.compare(a, b, render, colours, gain, threshold, width, height, NODE_NAME)
    logger.info("compared %d clip pairs at %d Hz, render %s, gain x%.3g", count, result.rate, render, result.gain)
    shown = keep_ui({
        "a_images": preview.write_frames(result.sources, PREFIX_A),
        "b_images": preview.write_frames(result.pictures, PREFIX_B),
    })
    video = _blocked(
        f"{NODE_NAME} draws no video for sound. Use its image output, which holds the difference "
        "drawn on the spectrogram."
    )
    return io.NodeOutput(
        result.pictures, result.field, video, audio_clip.make(result.residual, result.rate),
        float(result.mean), float(result.snr), ui=shown,
    )
