"""Line a replacement take up under a video's picture and original sound, and swap it in."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.audio import clip
from ...modules.audio import overdub as placing

REQUIRES = "audio"

NODE_NAME = "Audio Overdub"

#: The ``ui`` key naming the picture the editor plays above the tracks.
PICTURE_KEY = "was_overdub_picture"


class AudioOverdub(io.ComfyNode):
    """Place one take on a soundtrack, set by dragging it under the original's waveform."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASAudioOverdub",
            display_name=NODE_NAME,
            search_aliases=[
                "WASAudioOverdub", NODE_NAME, "overdub", "dub", "ADR", "replace dialogue",
                "dialogue replacement", "lip sync audio", "align audio to video", "swap audio",
            ],
            category="WAS Suite/Audio",
            description=(
                "Swap a new take of a line into a video's soundtrack. Drag the take under the original "
                "sound's waveform, with the picture above, to match the mouth; trim and stretch it by its "
                "edges. Chain one node per line."
            ),
            is_output_node=True,
            inputs=[
                io.Audio.Input("overdub", tooltip="The new take to place under the picture."),
                io.MultiType.Input(
                    "video", [io.Video, io.Image], optional=True,
                    tooltip=(
                        "The picture, drawn above the tracks: a VIDEO, whose own sound is the original "
                        "when original is not wired, or IMAGE frames at fps."
                    ),
                ),
                io.Audio.Input(
                    "original", optional=True,
                    tooltip="The soundtrack the take goes into. Empty = the video's own sound.",
                ),
                io.Float.Input(
                    "offset", default=0.0, min=0.0, max=clip.MAX_SECONDS, step=0.001, round=0.0001,
                    tooltip="Seconds into the soundtrack the take starts: `0` = the start; `2.5` = two "
                    "and a half seconds in. Set by dragging the take; the arrow keys move it one frame.",
                ),
                io.Float.Input(
                    "trim_start", default=0.0, min=0.0, max=clip.MAX_SECONDS, step=0.001, round=0.0001,
                    tooltip="Seconds into the take its kept part starts. 0 = the beginning. Set by "
                    "dragging the take's left edge.",
                ),
                io.Float.Input(
                    "trim_end", default=0.0, min=0.0, max=clip.MAX_SECONDS, step=0.001, round=0.0001,
                    tooltip="Seconds into the take its kept part ends. 0 = the end. Set by dragging "
                    "the take's right edge.",
                ),
                io.Float.Input(
                    "speed", default=1.0, min=placing.MIN_SPEED, max=placing.MAX_SPEED, step=0.001,
                    round=0.0001,
                    tooltip="How fast the take plays, its pitch kept: `1` = as recorded; `1.1` = 10% "
                    "shorter. Set by dragging a top corner handle of the take.",
                ),
                io.Float.Input(
                    "original_level", default=0.0, min=0.0, max=1.0, step=0.01,
                    tooltip="Level of the original sound while the take plays: `0` = replaced; "
                    "`0.3` = kept low underneath; `1` = unchanged.",
                ),
                io.Float.Input(
                    "overdub_db", default=0.0, min=-24.0, max=24.0, step=0.1,
                    tooltip="Gain on the take in decibels: `0` = as recorded; `6` = about twice as loud.",
                ),
                io.Float.Input(
                    "fade", default=0.05, min=0.0, max=5.0, step=0.01, round=0.0001,
                    tooltip="Seconds the take fades in and out over, the original falling and rising "
                    "with it: `0.05` = a soft join; `0` = a hard cut.",
                ),
                io.Float.Input(
                    "fps", default=24.0, min=1.0, max=240.0, step=0.001, advanced=True,
                    tooltip="Frames per second given to IMAGE frames: `24` = film. A VIDEO keeps its own.",
                ),
            ],
            outputs=[
                io.Video.Output(
                    display_name="video",
                    tooltip="The video with the new soundtrack. Needs video wired.",
                ),
                io.Audio.Output(display_name="soundtrack", tooltip="The original sound with the take swapped in."),
                io.Audio.Output(
                    display_name="take",
                    tooltip="The placed take alone, silent elsewhere, as long as the soundtrack.",
                ),
                io.Float.Output(display_name="start", tooltip="Seconds into the soundtrack the take starts."),
                io.Float.Output(display_name="end", tooltip="Seconds into the soundtrack the take ends."),
            ],
            hidden=[io.Hidden.prompt, io.Hidden.unique_id],
        )

    @classmethod
    def execute(cls, overdub, video=None, original=None, offset=0.0, trim_start=0.0, trim_end=0.0,
                speed=1.0, original_level=0.0, overdub_db=0.0, fade=0.05, fps=24.0) -> io.NodeOutput:
        """Place the take, and hand the editor both tracks and the picture.

        Raises:
            ValueError: No soundtrack is wired or carried by the video, the video output is
                wired with no video, or the trim or offset leaves nothing to place.
        """
        from fractions import Fraction

        import torch

        from ...modules.interface import audio_sides, channel
        from ...modules.lora import stack
        from ...modules.media import clip as clips

        picture = None
        if video is not None:
            picture = clips.open_clip(video, NODE_NAME, compact=True)
            if not hasattr(video, "get_components"):
                picture.rate = Fraction(float(fps)).limit_denominator(1001)
        sound = original if original is not None else (picture.audio if picture is not None else None)
        if sound is None:
            raise ValueError(
                f"{NODE_NAME} has no soundtrack to place the take in. Wire original, or a VIDEO "
                f"that carries sound."
            )
        wants_video = stack.consumed(cls.hidden.prompt, cls.hidden.unique_id, 0)
        if wants_video and picture is None:
            raise ValueError(
                f"{NODE_NAME}'s video output is wired but nothing is wired to video. Wire the "
                f"video, or take the soundtrack output instead."
            )

        base = clip.waveform_of(sound, "original")
        rate = clip.rate_of(sound, "original")
        take = clip.conformed(clip.waveform_of(overdub, "overdub")[:1], clip.rate_of(overdub, "overdub"),
                              rate, int(base.shape[1]))
        result = placing.placed(base, take, rate, offset, trim_start, trim_end, speed,
                                original_level, overdub_db, fade)

        made = None
        if picture is not None and wants_video:
            frames = picture.frames
            if frames.dtype == torch.uint8:
                frames = frames.float() / 255.0
            made = clips.rebuild(picture, frames, audio=clip.make(result.soundtrack, rate))

        settings = {
            "offset": float(offset), "trim_start": float(trim_start), "trim_end": float(trim_end),
            "speed": float(speed), "original_level": float(original_level),
            "overdub_db": float(overdub_db), "fade": float(fade),
        }
        report = {
            "original": audio_sides.figures(base, rate),
            "overdub": audio_sides.figures(take, rate),
            "soundtrack": audio_sides.figures(result.soundtrack, rate),
            "placed": {"start": result.start, "end": result.end, "kept": result.kept},
            "settings": settings,
            "fps": float(picture.rate) if picture is not None else None,
            "frames": int(picture.frames.shape[0]) if picture is not None else 0,
        }
        ui = audio_sides.panel_ui(
            [("original", base, rate), ("overdub", take, rate), ("soundtrack", result.soundtrack, rate)],
            report,
        )
        ui[PICTURE_KEY] = []
        if picture is not None and channel.watching():
            from ...modules.media import temp_video

            shown = video if hasattr(video, "get_components") else clips.rebuild(
                picture, picture.frames, audio=None, rate=picture.rate)
            written = temp_video.to_temp(shown, "was.audio_overdub.picture")
            if written:
                ui[PICTURE_KEY] = [written]
        return io.NodeOutput(
            made, clip.make(result.soundtrack, rate), clip.make(result.take, rate),
            result.start, result.end, ui=ui,
        )
