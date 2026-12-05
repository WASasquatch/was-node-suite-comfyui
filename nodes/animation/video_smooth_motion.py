"""A clip's stutter evened out: duplicated, skipped and glitch frames redrawn, or every frame re-spaced."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log
from ...modules.compat.types import EMA_VFI_MODEL, MOTION
from ...modules.media import smooth_motion

logger = log.get_logger("nodes.video_smooth_motion")

NODE_NAME = "Video Smooth Motion"

#: What both sides of the comparison on the node are written under in the temp folder.
PREFIX = "was.smooth_motion"


class VideoSmoothMotion(io.ComfyNode):
    """Even out a clip's stutter along its own measured motion, keeping its length."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASVideoSmoothMotion",
            display_name=NODE_NAME,
            search_aliases=[
                "WASVideoSmoothMotion", NODE_NAME,
                "stutter",
                "judder",
                "dropped frames",
                "duplicate frames",
                "frame skip",
                "frame pacing",
                "dejitter",
                "smooth video",
            ],
            category="WAS Suite/Animation",
            is_output_node=True,
            description=(
                "Remove stutter from a clip: frames that repeat, skip ahead or flash out of "
                "place are found from the motion between frames and redrawn, or every frame is "
                "re-spaced to an even pace. Length, frame rate and audio are kept, and nothing "
                "is drawn across a cut."
            ),
            inputs=[
                io.Video.Input(
                    "video",
                    tooltip="The clip to smooth, at least three frames. Frame rate and audio pass through.",
                ),
                io.Combo.Input(
                    "mode",
                    options=list(smooth_motion.MODES),
                    default="repair",
                    tooltip=(
                        "'repair' = redraws only duplicated, skipped and glitch frames; "
                        "'even pace' = also re-spaces frames that move too far or too little, "
                        "such as uneven cadence or holds on twos; 'steady' = keeps the "
                        "timing and moves each pixel onto a straight path, for jitter."
                    ),
                ),
                io.Combo.Input(
                    "new_frames",
                    options=list(smooth_motion.DRAW),
                    default="interpolate",
                    tooltip=(
                        "How a redrawn frame is made from the two either side: 'interpolate' = "
                        "EMA-VFI, cleanest, needs ema_vfi_model; 'motion' = pulls both along the "
                        "measured motion, no model, can tear where a limb crosses something; "
                        "'blend' = mixes the two. Unused on 'steady'."
                    ),
                ),
                EMA_VFI_MODEL.Input(
                    "ema_vfi_model",
                    optional=True,
                    tooltip=(
                        "The interpolation network from EMA-VFI Video Model Loader, for "
                        "'interpolate'. An 'ours_t' checkpoint draws at any point between two frames."
                    ),
                ),
                MOTION.Input(
                    "motion",
                    optional=True,
                    tooltip=(
                        "Motion from Video Motion, measured from this same clip at any size. "
                        "Left empty, it is measured here at 768 px on the long side."
                    ),
                ),
            ],
            outputs=[
                io.Video.Output(
                    display_name="video",
                    tooltip="The smoothed clip: same size, frame count, frame rate and audio.",
                ),
                io.String.Output(
                    display_name="report",
                    tooltip="Which frames were found duplicated, after a skip or glitched, and how many were redrawn.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        video,
        mode="repair",
        new_frames="interpolate",
        ema_vfi_model=None,
        motion=None,
    ) -> io.NodeOutput:
        """Smooth the clip and write both sides for the comparison on the node.

        Raises:
            ValueError: The clip holds fewer than three frames, the motion was measured from
                another clip, or 'interpolate' has no network or one that only lands halfway.
            MemoryError: Neither free memory nor a scratch drive can hold the smoothed clip.
        """
        import comfy.model_management

        from ...modules.media import clip as clips
        from ...modules.media import retime

        source = clips.open_clip(video, NODE_NAME)
        count = int(source.frames.shape[0])
        if count < 3:
            raise ValueError(
                f"{NODE_NAME} compares each frame with the ones either side and the clip holds "
                f"{count}. Connect a clip of three frames or more."
            )
        mode = str(mode) if str(mode) in smooth_motion.MODES else "repair"
        how = str(new_frames) if str(new_frames) in smooth_motion.DRAW else "interpolate"
        net = None
        device = comfy.model_management.get_torch_device()
        if mode != "steady" and how == "interpolate":
            if ema_vfi_model is None:
                raise ValueError(
                    f"{NODE_NAME} draws new frames with EMA-VFI on 'interpolate'. Wire EMA-VFI "
                    f"Video Model Loader into ema_vfi_model, or choose 'motion' or 'blend'."
                )
            backend = ema_vfi_model.backend
            backend.load()
            net = backend.model
            device = next(net.parameters()).device

        step = clips.progress(2 * count)
        motion = clips.motion_for(source, motion, NODE_NAME, device, step)
        alpha = source.alpha
        if mode == "steady":
            frames, moved = smooth_motion.steady(source.frames, motion, device, step, NODE_NAME)
            report = f"{moved} of {count} frame(s) had pixels moved onto a steadier path"
        else:
            plan = smooth_motion.plan(motion, mode, float(source.rate), device, step)
            if net is not None:
                retime.check_network(
                    ema_vfi_model.name,
                    [share for first, second, share in plan.sources if first != second],
                )
            frames, alpha = smooth_motion.draw(
                source.frames, source.alpha, plan, motion, how, net, device, step, NODE_NAME
            )
            report = plan.describe()

        logger.info("%s on %s: %s", mode, motion.describe(), report.replace("\n", "; "))
        answer = clips.rebuild(source, frames, alpha=alpha)
        return io.NodeOutput(answer, report, ui=clips.compare(video, answer, PREFIX))
