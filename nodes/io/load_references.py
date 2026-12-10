"""Load reference pictures, clips and sounds picked on cards, each on an output of its kind."""

from __future__ import annotations

import os

from comfy_api.latest import io

from ...modules import log
from ...modules.image import sizing
from ...modules.image.draw import parse_color
from ...modules.media import reader
from ...modules.media import references as cards

logger = log.get_logger("nodes.io")

NODE_NAME = "Load References"

#: The output sockets, in declared order: every picture, then every clip, then every sound.
OUTPUT_NAMES: tuple[str, ...] = tuple(
    f"{kind}_{index}" for kind in cards.KINDS for index in range(1, cards.SLOTS[kind] + 1)
)


class WASLoadReferences(io.ComfyNode):
    """Pictures, clips and sounds picked on cards, each brought to one size rule."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASLoadReferences",
            display_name="Load References",
            search_aliases=[
                "WASLoadReferences",
                "Load References",
                "reference images",
                "reference video",
                "reference audio",
                "multimodal references",
                "mood board",
            ],
            category="WAS Suite/IO",
            description=(
                "Pick reference pictures, clips and sounds on cards, trimming each clip or sound "
                "by dragging its edges. Every picture and clip frame is brought to one size rule, "
                "and each card fills an image, video or audio output of its own."
            ),
            inputs=[
                io.Float.Input(
                    "max_megapixels",
                    default=1.0, min=0.0, max=64.0, step=0.01,
                    tooltip=(
                        "Largest area of a picture or clip frame, in megapixels of 1024x1024. "
                        "0 = each file's own size; 1.0 = 1024x1024 or its equal at another shape. "
                        "A smaller file is kept at its size unless scale_up is on."
                    ),
                ),
                io.Combo.Input(
                    "aspect_ratio",
                    options=list(cards.ASPECTS),
                    default="source",
                    tooltip=(
                        "Shape every picture and clip is brought to. `source` = each file keeps "
                        "its own; `16:9`, `1:1` = one shape for all, reached by resize_mode."
                    ),
                ),
                io.Combo.Input(
                    "resize_mode",
                    options=list(sizing.MODES),
                    default=sizing.FIT_AND_PAD,
                    tooltip=(
                        "How a file meets a different shape. `fit and pad` keeps all of it inside "
                        "bars; `fill and crop` fills the shape and trims the overhang; `stretch` "
                        "distorts; `crop or pad` never resamples."
                    ),
                ),
                io.Boolean.Input(
                    "scale_up",
                    default=False,
                    tooltip=(
                        "On = a file smaller than max_megapixels is enlarged to it, so every "
                        "picture at one aspect_ratio comes out the same size. Off = small files "
                        "keep their size."
                    ),
                ),
                io.Int.Input(
                    "multiple_of",
                    default=16, min=1, max=256, advanced=True,
                    tooltip=(
                        "Step both sides land on. 16 suits most image and video models; 64 for "
                        "older ones; 1 = no rounding, which with `source` and 0 megapixels keeps "
                        "each file exactly as it is."
                    ),
                ),
                io.Float.Input(
                    "frame_rate",
                    default=0.0, min=0.0, max=reader.MAX_RATE, step=0.01, advanced=True,
                    tooltip=(
                        "Rate clips are read at. 0 = each clip's own; 24 = every clip at 24 fps, "
                        "dropping or repeating frames so it runs as long as its trim."
                    ),
                ),
                io.Combo.Input(
                    "interpolation",
                    options=list(sizing.FILTER_NAMES),
                    default=sizing.DEFAULT_FILTER,
                    advanced=True,
                    tooltip="Resampling filter. `lanczos` is the sharpest for a downscale.",
                ),
                io.Combo.Input(
                    "align",
                    options=list(sizing.ALIGNMENT_NAMES),
                    default=sizing.DEFAULT_ALIGNMENT,
                    advanced=True,
                    tooltip=(
                        "Which part of a file survives a crop, and which side carries the wider "
                        "bar of a pad. `middle center` keeps the centre; `top left` keeps the "
                        "top left corner and pads right and below."
                    ),
                ),
                io.String.Input(
                    "pad_color",
                    default="#000000",
                    advanced=True,
                    tooltip="Fill for the bars `fit and pad` and `crop or pad` add, as `#000000` or `white`.",
                ),
                io.String.Input(
                    "references",
                    default="",
                    tooltip=(
                        "The cards, written by the panel as JSON such as "
                        "`[{\"file\": \"clip.mp4 [input]\", \"start\": 1.5, \"end\": 4}]`. Times are "
                        "seconds; no `end` = the file's end. On a card: drag an edge to trim, "
                        "drag the middle to move, double-click to reset."
                    ),
                ),
            ],
            outputs=[
                io.Image.Output(
                    display_name="image_1",
                    tooltip="The first picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_2",
                    tooltip="The second picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_3",
                    tooltip="The third picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_4",
                    tooltip="The fourth picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_5",
                    tooltip="The fifth picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_6",
                    tooltip="The sixth picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_7",
                    tooltip="The seventh picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_8",
                    tooltip="The eighth picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_9",
                    tooltip="The ninth picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_10",
                    tooltip="The tenth picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_11",
                    tooltip="The eleventh picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_12",
                    tooltip="The twelfth picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_13",
                    tooltip="The thirteenth picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_14",
                    tooltip="The fourteenth picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_15",
                    tooltip="The fifteenth picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Image.Output(
                    display_name="image_16",
                    tooltip="The sixteenth picture card at the size rule. Blocked while no picture card fills it.",
                ),
                io.Video.Output(
                    display_name="video_1",
                    tooltip="The first clip card's kept span, every frame at the size rule, with its sound. Blocked while no clip card fills it.",
                ),
                io.Video.Output(
                    display_name="video_2",
                    tooltip="The second clip card's kept span, every frame at the size rule, with its sound. Blocked while no clip card fills it.",
                ),
                io.Video.Output(
                    display_name="video_3",
                    tooltip="The third clip card's kept span, every frame at the size rule, with its sound. Blocked while no clip card fills it.",
                ),
                io.Video.Output(
                    display_name="video_4",
                    tooltip="The fourth clip card's kept span, every frame at the size rule, with its sound. Blocked while no clip card fills it.",
                ),
                io.Video.Output(
                    display_name="video_5",
                    tooltip="The fifth clip card's kept span, every frame at the size rule, with its sound. Blocked while no clip card fills it.",
                ),
                io.Video.Output(
                    display_name="video_6",
                    tooltip="The sixth clip card's kept span, every frame at the size rule, with its sound. Blocked while no clip card fills it.",
                ),
                io.Video.Output(
                    display_name="video_7",
                    tooltip="The seventh clip card's kept span, every frame at the size rule, with its sound. Blocked while no clip card fills it.",
                ),
                io.Video.Output(
                    display_name="video_8",
                    tooltip="The eighth clip card's kept span, every frame at the size rule, with its sound. Blocked while no clip card fills it.",
                ),
                io.Audio.Output(
                    display_name="audio_1",
                    tooltip="The first sound card's kept span. Blocked while no sound card fills it.",
                ),
                io.Audio.Output(
                    display_name="audio_2",
                    tooltip="The second sound card's kept span. Blocked while no sound card fills it.",
                ),
                io.Audio.Output(
                    display_name="audio_3",
                    tooltip="The third sound card's kept span. Blocked while no sound card fills it.",
                ),
                io.Audio.Output(
                    display_name="audio_4",
                    tooltip="The fourth sound card's kept span. Blocked while no sound card fills it.",
                ),
                io.Audio.Output(
                    display_name="audio_5",
                    tooltip="The fifth sound card's kept span. Blocked while no sound card fills it.",
                ),
                io.Audio.Output(
                    display_name="audio_6",
                    tooltip="The sixth sound card's kept span. Blocked while no sound card fills it.",
                ),
                io.Audio.Output(
                    display_name="audio_7",
                    tooltip="The seventh sound card's kept span. Blocked while no sound card fills it.",
                ),
                io.Audio.Output(
                    display_name="audio_8",
                    tooltip="The eighth sound card's kept span. Blocked while no sound card fills it.",
                ),
            ],
        )

    @classmethod
    def validate_inputs(cls, references=None):
        """Refuse a card list that cannot be read, naming the card at fault.

        Args:
            references: The panel's JSON, absent when wired.

        Returns:
            True, or a message naming the card that cannot be read.
        """
        if references is None:
            return True
        try:

            cards.parse(references)
        except ValueError as error:
            return f"Load References: {error}"
        return True

    @classmethod
    def fingerprint_inputs(cls, references="", **unused):
        """When each card's file was last written, so an edited file is read again."""

        try:
            found = cards.parse(references)
        except ValueError:
            return float("NaN")
        stamps = []
        for card in found:
            try:
                path = cards.resolve(card.label)
                stat = os.stat(path)
                stamps.append((card.label, int(stat.st_mtime_ns), int(stat.st_size)))
            except Exception:
                return float("NaN")
        return tuple(stamps)

    @classmethod
    def execute(
        cls, max_megapixels=1.0, aspect_ratio="source", resize_mode=sizing.FIT_AND_PAD,
        scale_up=False, multiple_of=16, frame_rate=0.0, interpolation=sizing.DEFAULT_FILTER,
        align=sizing.DEFAULT_ALIGNMENT, pad_color="#000000", references="",
    ) -> io.NodeOutput:
        """Read every card and hand each on its own output.

        Raises:
            DependencyError: A clip or sound is picked and PyAV is not installed.
            PathNotAllowed: A card's file resolved outside every permitted read root.
            ValueError: The card list cannot be read, or a card's file cannot be.
        """
        from comfy_execution.graph_utils import ExecutionBlocker


        settings = cards.Settings(
            megapixels=float(max_megapixels),
            aspect=aspect_ratio if aspect_ratio in cards.ASPECTS else "source",
            resize_mode=resize_mode if resize_mode in sizing.MODES else sizing.FIT_AND_PAD,
            scale_up=bool(scale_up),
            multiple_of=int(multiple_of),
            interpolation=interpolation if interpolation in sizing.FILTER_NAMES else sizing.DEFAULT_FILTER,
            align=align if align in sizing.ALIGNMENT_NAMES else sizing.DEFAULT_ALIGNMENT,
            pad=parse_color(pad_color, (0, 0, 0, 255))[:3] + (255,),
            frame_rate=float(frame_rate),
        )
        found = cards.parse(references)
        results = {}
        for card in found:
            path = cards.resolve(card.label)
            name = f"{card.kind}_{card.slot}"
            if card.kind == "image":
                picture, source = cards.read_image(path, card.label, settings)
                results[name] = picture
                logger.info("%s: %dx%d to %dx%d", name, source[0], source[1],
                            int(picture.shape[2]), int(picture.shape[1]))
            elif card.kind == "video":
                video, facts = cards.read_video(path, card, settings)
                results[name] = video
                logger.info("%s: %d frame(s) at %dx%d, %.6g fps, %.2f to %.2f s%s", name,
                            facts["frames"], facts["size"][0], facts["size"][1], facts["fps"],
                            facts["start"], facts["end"], " with sound" if facts["sound"] else "")
            else:
                audio, facts = cards.read_audio(path, card)
                results[name] = audio
                logger.info("%s: %.2f to %.2f s at %d Hz", name, facts["start"], facts["end"],
                            facts["sample_rate"])
        kinds = {"image": "picture", "video": "clip", "audio": "sound"}
        values = []
        for name in OUTPUT_NAMES:
            if name in results:
                values.append(results[name])
                continue
            kind, slot = name.rsplit("_", 1)
            values.append(ExecutionBlocker(
                f"{NODE_NAME} has no {kinds[kind]} card {slot}, so {name} is empty. Add one on "
                "the node, or unwire this output"
            ))
        return io.NodeOutput(*values)
