"""MiniMax H3 sampled in chained context windows over a latent it is handed."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log
from ...modules.interface import run_result
from ...modules.latent import h3_extend, h3_windows
from ...modules.model import pika_h3
from ...modules.sampling import h3_window_chain

logger = log.get_logger("nodes.h3_context_windows")

NODE_NAME = "MiniMax H3 Context Windows"

#: How neighbouring windows are mixed where they overlap in steps sampled together.
FUSE_METHODS = [h3_windows.HANDOVER, "pyramid", "relative", "flat", "overlap-linear"]

#: The longest window or overlap offered, in frames.
LONGEST_WINDOW = 1025

#: The key the layout is handed to the node's chart under.
PLAN_KEY = "was_h3_windows"


def clock(frame: int) -> str:
    """A frame as minutes and seconds, as ``1:07.5``."""
    seconds = int(frame) / h3_extend.FPS
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def sampled_spans(latent: dict, latents: int) -> list[tuple[int, int]]:
    """``(first, end)`` latents the latent's noise mask samples, end exclusive; the whole clip with no mask."""
    mask = latent.get("noise_mask") if isinstance(latent, dict) else None
    tensors = getattr(mask, "tensors", None)
    video = tensors[0] if tensors else mask
    if video is None or getattr(video, "ndim", 0) != 5 or int(video.shape[2]) != latents:
        return [(0, latents)]
    live = (video.amax(dim=(0, 1, 3, 4)) > 0).tolist()
    spans, first = [], None
    for index, on in enumerate(live + [False]):
        if on and first is None:
            first = index
        elif not on and first is not None:
            spans.append((first, index))
            first = None
    return spans


class MiniMaxH3ContextWindows(io.ComfyNode):
    """Sample a long MiniMax H3 latent in chained context windows."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMiniMaxH3ContextWindows",
            display_name=NODE_NAME,
            search_aliases=[
                "WASMiniMaxH3ContextWindows", NODE_NAME, "minimax h3", "context windows", "long video",
                "upscale pass", "refine pass", "chained windows",
            ],
            category="WAS Suite/Latent/Video",
            is_output_node=True,
            description=(
                "Sample a MiniMax H3 latent too long for one pass in overlapping windows, each continuing "
                "from the finished frames of the one before. Wire the latent the sampler will take, such "
                "as an upscaled clip for a second pass, and the model out to the guider or sampler."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The MiniMax H3 model the latent is sampled with."),
                io.Latent.Input(
                    "latent",
                    tooltip="The H3 video and sound latent the sampler takes; windows are laid over its length.",
                ),
                io.Int.Input(
                    "context_length", default=158, min=22, max=LONGEST_WINDOW, step=17,
                    tooltip=(
                        "Frames in one window, on `17n + 5`: `158` = default, 6.6 s, as trained; `192` = 8 s, "
                        "fewer joins and more memory. A latent no longer than this samples in one pass."
                    ),
                ),
                io.Int.Input(
                    "context_overlap", default=22, min=5, max=LONGEST_WINDOW, step=17,
                    tooltip="Frames a window keeps from the one before, on `17n + 5`: `22` = default; `39` = a longer run-in.",
                ),
                io.Float.Input(
                    "chain_until", default=0.0, min=0.0, max=1.0, step=0.01,
                    tooltip=(
                        "Noise level down to which windows are sampled one after another, each continuing "
                        "the last; below it they are sampled together: `0` = default, every step chained; "
                        "`1` = never."
                    ),
                ),
                io.Combo.Input(
                    "fuse_method", options=FUSE_METHODS, default=FUSE_METHODS[0],
                    tooltip=(
                        "Who draws shared frames in the steps sampled together: `handover` = default, the "
                        "earlier window alone; `pyramid` = both, strongest at each centre; `flat` = an even "
                        "average."
                    ),
                ),
                io.Boolean.Input(
                    "anchor_frame", default=False,
                    tooltip=(
                        "`false` = default, a window sees only the frames it keeps from the one before; "
                        "`true` = each window also opens on the clip's first frame, held."
                    ),
                ),
                io.Float.Input(
                    "carry_noise", default=0.0, min=0.0, max=1.0, step=0.05,
                    tooltip=(
                        "Share of each chained step's noise put back on the frames a window keeps from the "
                        "one before: `0` = default, kept as made; `1` = the farthest kept frame drawn afresh."
                    ),
                ),
                io.Boolean.Input(
                    "clip_in_ram", default=False,
                    tooltip=(
                        "`false` = default, the whole latent stays on the GPU; `true` = it waits in system "
                        "RAM and only the window being sampled is on the GPU."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model", tooltip="The model set to sample in these windows."),
                io.String.Output(display_name="report", tooltip="Each window's frames and time, one a line."),
            ],
        )

    @classmethod
    def execute(cls, model, latent, context_length=158, context_overlap=22, chain_until=0.0,
                fuse_method=FUSE_METHODS[0], anchor_frame=False, carry_noise=0.0,
                clip_in_ram=False) -> io.NodeOutput:
        """Lay the windows over the latent and set the model to chain them.

        Raises:
            ValueError: The model or the latent is not MiniMax H3, or this ComfyUI has no
                MiniMax H3 context windows.
        """
        if not pika_h3.is_minimax_h3(model):
            raise ValueError(
                f"{NODE_NAME} takes a MiniMax H3 video model, and this one is "
                f"{type(getattr(model, 'model', None)).__name__}.")
        video, _ = h3_extend.split(latent)
        latents = int(video.shape[2])
        frames = h3_windows.frames_in(latents)
        plan = h3_windows.plan([frames], int(context_length), int(context_overlap))
        chained = float(chain_until) < 1.0 and len(plan.windows) > 1
        windowed = h3_windows.windowed(model, int(context_length), int(context_overlap), fuse_method,
                                       not chained, False, NODE_NAME)
        h3_window_chain.check_grid(windowed)
        if chained:
            h3_window_chain.install(windowed, h3_window_chain.Settings(
                latents=latents, chain_until=float(chain_until), opening={0: 0}, front=bool(anchor_frame),
                finish=True, carry_noise=float(carry_noise), in_ram=bool(clip_in_ram)))

        spans = [(h3_windows.frames_in(first), h3_windows.frames_in(end))
                 for first, end in sampled_spans(latent, latents)]
        sampled = sum(end - start for start, end in spans)
        lines = [
            f"{frames} frames ({clock(frames)}) in {len(plan.windows)} window"
            f"{'' if len(plan.windows) == 1 else 's'} of {h3_windows.frames_in(plan.length)} frames"
            + (f", {sampled} of them sampled" if sampled < frames else "")
        ]
        for window in plan.windows:
            lines.append(f"window {window.number}: frames {window.start}-{window.end - 1}, "
                         f"{clock(window.start)}-{clock(window.end)}")
        if chained:
            lines.append(("every step chained" if float(chain_until) <= 0
                          else f"chained down to noise level {float(chain_until):g}")
                         + (", anchored on the first frame" if anchor_frame else "")
                         + (f", carry noise {float(carry_noise):g}" if float(carry_noise) > 0 else "")
                         + (", clip in RAM" if clip_in_ram else ""))
        elif len(plan.windows) > 1:
            lines.append("every step sampled over all windows together")
        logger.info("%s: %s", NODE_NAME, lines[0])
        run_result.publish(
            status=run_result.OK,
            summary=lines[0],
            counts={"frames": frames, "windows": len(plan.windows), "sampled frames": sampled},
        )
        chart = {
            "frames": frames,
            "windows": [[window.start, window.end, 0] for window in plan.windows],
            "prompts": [[start, end] for start, end in spans],
            "unused": [],
            "noun": "sampled span",
        }
        return io.NodeOutput(windowed, "\n".join(lines), ui={PLAN_KEY: [chart]})
