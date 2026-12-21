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


#: The anchor step, attention, sound and resume inputs, last on the node.
CHAIN_INPUTS = [
    io.Int.Input(
        "anchor_frame_step", default=0, min=0, max=200,
        tooltip=(
            "The step anchor_frame is held from in each later window, counted from 0: `0` = default, from the "
            "first step; `2` = the window picks its own opening for two steps first."
        ),
    ),
    io.Int.Input(
        "back_anchor_step", default=4, min=0, max=200,
        tooltip=(
            "The step back_anchor is held from, counted from 0: `4` = default, the steps after the fourth; "
            "`0` = from the first step, which can freeze the action toward the first window's end."
        ),
    ),
    io.Combo.Input(
        "anchor_attention_from", options=list(h3_window_chain.TAKE_FROM), default=h3_window_chain.TAKE_FROM[0],
        advanced=True,
        tooltip=(
            "Which tokens give up attention when anchor_attention weighs the anchor frames up: `held frames` = "
            "default, only the frames kept from the window before; `everything` = every token a little."
        ),
    ),
    io.Latent.Input(
        "anchor_latent", optional=True,
        tooltip=(
            "Optional MiniMax H3 latent at the clip's size whose first frame is held as anchor_frame, in place of "
            "the first window's own first frame."
        ),
    ),
    io.Boolean.Input(
        "sound_first", default=False, advanced=True,
        tooltip=(
            "`false` = default, picture and sound are sampled together; `true` = every step is first run for the "
            "sound alone over a 64 pixel picture, then that sound is held while the picture is sampled."
        ),
    ),
    io.Boolean.Input(
        "resume", default=False, advanced=True,
        tooltip=(
            "`false` = default; `true` = each finished window is kept in output/was_window_director/resume until "
            "the run ends, so running the same graph again after a crash picks up from the last kept window."
        ),
    ),
]


def settings(latents, chain_until, anchor_frame, back_anchor, finished_handoff, carry_noise, carry_spread,
             anchor_attention, anchor_attention_blocks, voice_anchor, tone_hold, clip_in_ram, anchor_frame_step,
             back_anchor_step, freenoise, anchor_attention_from, anchor_latent, sound_first, resume,
             opening=None) -> h3_window_chain.Settings:
    """The chain settings the node's widgets stand for."""
    first = None
    if anchor_latent is not None:
        first, _ = h3_extend.split(anchor_latent)
    return h3_window_chain.Settings(
        latents=int(latents), chain_until=float(chain_until), opening=opening or {0: 0}, front=bool(anchor_frame),
        back=bool(back_anchor), finish=bool(finished_handoff), carry_noise=float(carry_noise),
        carry_spread=carry_spread if carry_spread in h3_window_chain.SPREADS else h3_window_chain.SPREADS[0],
        balance=float(anchor_attention), blocks=anchor_attention_blocks, voice=bool(voice_anchor),
        tone=float(tone_hold), in_ram=bool(clip_in_ram), front_step=int(anchor_frame_step),
        back_step=int(back_anchor_step), freenoise=bool(freenoise),
        take_from=(anchor_attention_from if anchor_attention_from in h3_window_chain.TAKE_FROM
                   else h3_window_chain.TAKE_FROM[0]),
        anchor_latent=None if first is None else first[:, :, :1].clone(), sound_first=bool(sound_first),
        resume=bool(resume))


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
                    "clip_in_ram", default=True,
                    tooltip=(
                        "`true` = default, the whole latent and every window's prompt wait in system RAM and "
                        "only the window being sampled is on the GPU; `false` = they stay on the GPU. The "
                        "result is the same either way."
                    ),
                ),
                io.Boolean.Input(
                    "back_anchor", default=False,
                    tooltip=(
                        "`false` = default; `true` = each window is also shown the last frame of the first window "
                        "after its own end, held then dropped, drawing its ending toward that frame, so a "
                        "moving shot turns back to it. Acts in the chained steps."
                    ),
                ),
                io.Boolean.Input(
                    "voice_anchor", default=False,
                    tooltip=(
                        "`false` = default; `true` = each window also hears the sound of the first window "
                        "after its own end, held and then dropped, so voices stay the same. Acts in the "
                        "chained steps."
                    ),
                ),
                io.Float.Input(
                    "anchor_attention", default=1.0, min=1.0, max=100.0, step=0.5,
                    tooltip=(
                        "How many times the anchor frames outweigh the frames kept from the window before "
                        "in attention: `1` = default, off; `4` = gentle; `10` = strong. Needs anchor_frame "
                        "or back_anchor."
                    ),
                ),
                io.Combo.Input(
                    "carry_spread", options=list(h3_window_chain.SPREADS), default=h3_window_chain.SPREADS[0],
                    tooltip=(
                        "Where carry_noise goes: `fade to the join` = default, most on the farthest kept "
                        "frame and none beside the new frames; `even` = the same on every kept frame."
                    ),
                ),
                io.Float.Input(
                    "tone_hold", default=0.0, min=0.0, max=1.0, step=0.05,
                    tooltip=(
                        "How far each window's closing frames are drawn back to the brightness of the first "
                        "window, eased in across its new frames: `0` = default, off; `1` = matched to it. "
                        "Acts in the chained steps."
                    ),
                ),
                io.Boolean.Input(
                    "finished_handoff", default=True, advanced=True,
                    tooltip=(
                        "`true` = default, a window continues from the finished frames of the one before, "
                        "sampled to the end for the purpose; `false` = from its last unfinished estimate, "
                        "which saves those steps and softens every later window."
                    ),
                ),
                io.String.Input(
                    "anchor_attention_blocks", default=h3_window_chain.BLOCKS, advanced=True,
                    tooltip="The model blocks anchor_attention acts in, as numbers and ranges: `31-33, 36-44, 47` = default.",
                ),
                io.Boolean.Input(
                    "freenoise", default=False,
                    tooltip=(
                        "`false` = default, every window draws its own starting noise; `true` = later windows "
                        "reuse the first window's noise, shuffled, for a steadier look and motion that can repeat."
                    ),
                ),
                *CHAIN_INPUTS,
            ],
            outputs=[
                io.Model.Output(display_name="model", tooltip="The model set to sample in these windows."),
                io.String.Output(display_name="report", tooltip="Each window's frames and time, one a line."),
            ],
        )

    @classmethod
    def execute(cls, model, latent, context_length=158, context_overlap=22, chain_until=0.0,
                fuse_method=FUSE_METHODS[0], anchor_frame=False, carry_noise=0.0,
                clip_in_ram=True, back_anchor=False, voice_anchor=False, anchor_attention=1.0,
                carry_spread=h3_window_chain.SPREADS[0], tone_hold=0.0, finished_handoff=True,
                anchor_attention_blocks=h3_window_chain.BLOCKS, anchor_frame_step=0, back_anchor_step=4,
                freenoise=False, anchor_attention_from=h3_window_chain.TAKE_FROM[0], anchor_latent=None,
                sound_first=False, resume=False) -> io.NodeOutput:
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
                                       bool(freenoise) and not chained, False, NODE_NAME)
        h3_window_chain.check_grid(windowed)
        if chained:
            h3_window_chain.install(windowed, settings(
                latents, chain_until, anchor_frame, back_anchor, finished_handoff, carry_noise, carry_spread,
                anchor_attention, anchor_attention_blocks, voice_anchor, tone_hold, clip_in_ram, anchor_frame_step,
                back_anchor_step, freenoise, anchor_attention_from, anchor_latent, sound_first, resume))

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
                         + (f" from step {int(anchor_frame_step) + 1}" if anchor_frame and anchor_frame_step else "")
                         + (", first window's last frame held after each window" if back_anchor else "")
                         + (f" from step {int(back_anchor_step) + 1}" if back_anchor and back_anchor_step else "")
                         + (f", attention x{float(anchor_attention):g} from {anchor_attention_from}"
                            if (anchor_frame or back_anchor) and float(anchor_attention) > 1 else "")
                         + (", freenoise" if freenoise else "")
                         + (", sound first" if sound_first else "")
                         + (", resumable" if resume else "")
                         + (", voices held from the first window" if voice_anchor else "")
                         + (f", tone held {float(tone_hold):g}" if float(tone_hold) > 0 else "")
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
