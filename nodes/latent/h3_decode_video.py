"""Decoding a joined MiniMax H3 clip scene by scene into a frame cache on disk."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log
from ...modules.compat import limits
from ...modules.io import rooted

logger = log.get_logger("nodes.h3_decode_video")


class _LimitReached(Exception):
    """The cache holds frame_limit frames."""


def _area(shape, x: int, y: int, width: int, height: int) -> tuple[int, int, int, int]:
    """The area kept from frames of one size, 0 for a width or height reaching the edge.

    Args:
        shape: The decoded frames' shape, ``(N, H, W, 3)``.
        x: Left edge.
        y: Top edge.
        width: Width, 0 to the right edge.
        height: Height, 0 to the bottom edge.

    Returns:
        ``(x, y, width, height)``.

    Raises:
        ValueError: The area reaches past the frame or holds no pixels.
    """
    high, wide = int(shape[1]), int(shape[2])
    width = int(width) or wide - int(x)
    height = int(height) or high - int(y)
    if width <= 0 or height <= 0 or int(x) + width > wide or int(y) + height > high:
        raise ValueError(
            f"the crop, {width}x{height} at x {int(x)}, y {int(y)}, reaches past the {wide}x{high} "
            f"frames the clip decodes to. Lower crop_x, crop_y, crop_width or crop_height"
        )
    return int(x), int(y), width, height

NODE_NAME = "H3 Decode Video"


class H3DecodeVideo(io.ComfyNode):
    """Decode an H3 clip one scene at a time into a frame cache, and answer it as a clip."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3DecodeVideo",
            display_name=NODE_NAME,
            search_aliases=[
                "WASH3DecodeVideo", NODE_NAME,
                "h3 decode",
                "decode long video",
                "decode scenes",
                "minimax decode",
            ],
            category="WAS Suite/Latent/Video",
            description=(
                "Decode a MiniMax H3 clip from an extend loop one scene at a time into a frame "
                "cache on disk, so a long run never has to fit in memory. Scenes that open on a "
                "cut decode on their own, carrying nothing of the scene before. Save Video "
                "writes the clip straight from disk."
            ),
            inputs=[
                io.Latent.Input(
                    "latent",
                    tooltip=(
                        "The finished clip, from the loop H3 Extend Append builds or any H3 "
                        "sampler. A video-only latent decodes silent."
                    ),
                ),
                io.Vae.Input("vae", tooltip="The H3 video VAE."),
                io.Combo.Input(
                    "root",
                    options=rooted.options(),
                    default=rooted.TEMP,
                    tooltip=(
                        "Which folder the cache lands in: 'temp' = cleared when ComfyUI "
                        "restarts; 'output' = kept until deleted, for Load Video Cache."
                    ),
                ),
                io.String.Input(
                    "name",
                    default="frame_cache/h3",
                    tooltip=(
                        "The cache's name below root, numbered on each run, as "
                        "`frame_cache/episode` for `frame_cache/episode_00001`."
                    ),
                ),
                io.Boolean.Input(
                    "delete_after_save",
                    default=False,
                    tooltip=(
                        "`true` = the cached frames are deleted once a save has written all of "
                        "them, and the decode runs again on every queue; `false` = they are kept."
                    ),
                ),
                io.Vae.Input(
                    "audio_vae",
                    optional=True,
                    tooltip=(
                        "The H3 audio VAE, for decoding the latent's audio half. Left empty, "
                        "with no sound on audio, the clip is silent."
                    ),
                ),
                io.Float.Input(
                    "frame_rate",
                    default=24.0,
                    min=1.0,
                    max=240.0,
                    step=0.001,
                    round=0.001,
                    tooltip=(
                        "Frames per second the clip plays at, as `24`, the rate H3 renders at, "
                        "or `23.976` or `30`. The sound keeps its own length at any rate."
                    ),
                ),
                io.Audio.Input(
                    "audio",
                    optional=True,
                    tooltip=(
                        "The clip's own sound, such as Load Video's audio, laid under the "
                        "frames as it is in place of the latent's audio half. Empty because "
                        "the file is silent, the latent's audio half is used."
                    ),
                ),
                io.Int.Input(
                    "crop_x",
                    default=0,
                    min=0,
                    max=limits.max_resolution(),
                    optional=True,
                    advanced=True,
                    tooltip="Left edge of the area kept from each frame: `0` = the frame's left edge.",
                ),
                io.Int.Input(
                    "crop_y",
                    default=0,
                    min=0,
                    max=limits.max_resolution(),
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Top edge of the area kept from each frame: `0` = the top; `448` = "
                        "below a 448 pixel strip, such as a side-by-side canvas's source."
                    ),
                ),
                io.Int.Input(
                    "crop_width",
                    default=0,
                    min=0,
                    max=limits.max_resolution(),
                    optional=True,
                    advanced=True,
                    tooltip="Width of the area kept: `0` = out to the right edge.",
                ),
                io.Int.Input(
                    "crop_height",
                    default=0,
                    min=0,
                    max=limits.max_resolution(),
                    optional=True,
                    advanced=True,
                    tooltip="Height of the area kept: `0` = down to the bottom edge.",
                ),
                io.Int.Input(
                    "frame_limit",
                    default=0,
                    min=0,
                    max=1000000,
                    optional=True,
                    advanced=True,
                    tooltip=(
                        "Frames written at most: `0` = every frame; `1001` = the first 1001, "
                        "such as a source clip's length when the last pass ran past its end."
                    ),
                ),
            ],
            outputs=[
                io.Video.Output(
                    display_name="video",
                    tooltip=(
                        "The decoded clip at frame_rate, read from disk by Save Video a frame "
                        "at a time."
                    ),
                ),
                io.Int.Output(display_name="frames", tooltip="Frames decoded."),
                io.String.Output(
                    display_name="report",
                    tooltip="Each scene's frames and where it opens in the clip.",
                ),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, delete_after_save=False, **inputs):
        """Run on every queue while the frames are deleted after saving."""
        return float("NaN") if delete_after_save else ""

    @classmethod
    def execute(
        cls, latent, vae, root=rooted.TEMP, name="frame_cache/h3", delete_after_save=False,
        audio_vae=None, frame_rate=24.0, audio=None, crop_x=0, crop_y=0, crop_width=0,
        crop_height=0, frame_limit=0,
    ) -> io.NodeOutput:
        """Decode every scene into a new cache and lay the sound under it.

        Raises:
            ValueError: The latent is not an H3 latent, or the crop reaches past the frames.
            PathNotAllowed: root and name settle outside every permitted write folder.
        """
        import comfy.model_management

        from ...modules.latent import h3_decode, h3_extend
        from ...modules.media import clip as clips
        from ...modules.media import frame_cache

        if h3_extend.is_video_only(latent):
            video, half = latent["samples"], None
        else:
            video, half = h3_extend.split(latent)
        sound = audio if isinstance(audio, dict) and audio.get("waveform") is not None else None
        if sound is None and (audio_vae is None or half is None):
            audio_vae = None
        spans = h3_decode.scenes(latent)
        below, _, leaf = (name or "").replace("\\", "/").rpartition("/")
        parent = rooted.destination(root, below)
        rate = float(frame_rate) if frame_rate and float(frame_rate) > 0 else h3_extend.FPS
        cache = frame_cache.FrameCache.create(str(parent), leaf.strip() or "h3", rate)
        pieces = sum(
            -(-(stop - start) // (h3_decode.PIECE_CLIPS * h3_extend.CLIP_TOKENS)) for start, stop in spans
        )
        step = clips.progress(pieces + (1 if sound is not None or audio_vae is not None else 0))
        device = comfy.model_management.get_torch_device()
        lines = []
        cropping = any(int(value) for value in (crop_x, crop_y, crop_width, crop_height))
        limit = int(frame_limit or 0)
        kept = []
        try:
            try:
                for number, (start, stop) in enumerate(spans, 1):
                    opening = cache.frames
                    fresh = [True]

                    def emit(frames):
                        if cropping:
                            if not kept:
                                kept.append(_area(frames.shape, crop_x, crop_y, crop_width,
                                                  crop_height))
                            left, top, wide, high = kept[0]
                            frames = frames[:, top:top + high, left:left + wide]
                        if limit:
                            frames = frames[:max(0, limit - cache.frames)]
                        if frames.shape[0]:
                            cache.append(frames, scene=fresh[0], device=device)
                            fresh[0] = False
                        step(1)
                        if limit and cache.frames >= limit:
                            raise _LimitReached

                    try:
                        h3_decode.decode_scene(vae, video, start, stop, emit)
                    finally:
                        if cache.frames > opening:
                            lines.append(
                                f"scene {number}: frames {opening} to {cache.frames - 1} "
                                f"({cache.frames - opening} frames, tokens {start} to {stop - 1})"
                            )
            except _LimitReached:
                lines.append(f"stopped at the frame limit, {limit} frames")
            if kept:
                left, top, wide, high = kept[0]
                lines.append(f"each frame cropped to {wide}x{high} at x {left}, y {top}")
            if sound is not None:
                cache.add_audio(sound)
                step(1)
            elif audio_vae is not None:
                cache.add_audio(h3_decode.decode_audio(audio_vae, half))
                step(1)
        except BaseException:
            cache.delete()
            raise
        report = f"{cache.frames} frames in {len(spans)} scene(s)\n" + "\n".join(lines)
        logger.info("decoded %d frame(s) in %d scene(s) into %s", cache.frames, len(spans), cache.folder)
        clip = frame_cache.CachedVideo(cache.folder, 0, cache.frames, bool(delete_after_save))
        return io.NodeOutput(clip, cache.frames, report)
