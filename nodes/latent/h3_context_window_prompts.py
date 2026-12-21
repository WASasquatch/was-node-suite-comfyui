"""One long MiniMax H3 clip sampled in context windows, each window given its own prompt."""

from __future__ import annotations

import torch
from comfy_api.latest import io

from ...modules import log
from ...modules.compat.types import H3_PROMPTS
from ...modules.latent import conditioning_stems, h3_conditioning, h3_extend, h3_parts, h3_windows
from ...modules.sampling import h3_stem_weight
from ...modules.sampling import h3_scene_attention, h3_window_chain
from . import h3_context_windows

logger = log.get_logger("nodes.h3_context_window_prompts")

NODE_NAME = "MiniMax H3 Context Window Prompts"

#: How neighbouring windows are mixed where they overlap, as ComfyUI names them.
FUSE_METHODS = [h3_windows.HANDOVER, "pyramid", "relative", "flat", "overlap-linear"]

#: The longest clip the node lays out, in frames: ten minutes.
MAX_FRAMES = 14400

#: The longest window or overlap offered, in frames.
LONGEST_WINDOW = 1025

#: The preset that leaves every setting as typed.
CUSTOM = "custom"

#: What each preset sets: window, overlap, fuse method, chain_until.
PRESETS = {
    CUSTOM: None,
    "long take": (192, 22, h3_windows.HANDOVER, 0.0),
}

#: The key the layout is handed to the node's chart under.
PLAN_KEY = "was_h3_windows"


#: The anchor step, attention, sound and resume inputs, last on the node.
CHAIN_INPUTS = [
    io.Int.Input(
        "anchor_frame_step", default=0, min=0, max=200,
        tooltip=(
            "The step anchor_frame is held from in each later window of its scene, counted from 0: `0` = default, "
            "from the first step; `2` = the window picks its own opening for two steps first."
        ),
    ),
    io.Int.Input(
        "back_anchor_step", default=4, min=0, max=200,
        tooltip=(
            "The step back_anchor is held from, counted from 0: `4` = default, the steps after the fourth; "
            "`0` = from the first step, which can freeze the action toward the scene's first window's end."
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
            "the first scene's own first frame."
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


def clock(frame: int) -> str:
    """A frame as minutes and seconds, as ``1:07.5``."""
    seconds = int(frame) / h3_extend.FPS
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def patched(model, context_length: int, context_overlap: int, fuse_method: str, freenoise: bool,
            moving: bool = False):
    """The model with ComfyUI's MiniMax H3 context windows set, prompts split across them.

    Args:
        moving: The joins fall on different latents each step sampled together.

    Raises:
        ValueError: This ComfyUI has no MiniMax H3 context windows.
    """
    return h3_windows.windowed(model, context_length, context_overlap, fuse_method, freenoise, moving, NODE_NAME)


class MiniMaxH3ContextWindowPrompts(io.ComfyNode):
    """Lay context windows over a long clip and hand each the prompt playing under it."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMiniMaxH3ContextWindowPrompts",
            display_name=NODE_NAME,
            search_aliases=[
                "WASMiniMaxH3ContextWindowPrompts", NODE_NAME, "minimax h3", "context windows",
                "long video", "prompt per window", "split conds to windows", "prompt timeline",
            ],
            category="WAS Suite/Latent/Video",
            is_output_node=True,
            description=(
                "Make one long MiniMax H3 clip in a single sampling pass with context windows. "
                "Takes the timed prompts of MiniMax H3 Conditioning, works out the windows, and "
                "gives each window the prompt playing at its centre. A scene set to cut on the "
                "Prompt Timeline cuts in; one set to carry continues the shot."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The MiniMax H3 model the whole clip is sampled with."),
                H3_PROMPTS.Input(
                    "prompts",
                    tooltip=(
                        "The timed prompts from MiniMax H3 Conditioning. Each row plays for the frames "
                        "the Prompt Timeline draws it over, and the clip is as long as all of them."
                    ),
                ),
                io.Combo.Input(
                    "preset", options=list(PRESETS), default=CUSTOM,
                    tooltip=(
                        "`custom` = default, the settings below as typed; `long take` = 192 window, 22 "
                        "overlap, every step chained."
                    ),
                ),
                io.Int.Input(
                    "context_length", default=192, min=22, max=LONGEST_WINDOW, step=17,
                    tooltip=(
                        "Frames in one window, on `17n + 5`: `192` = default, 8 seconds; `124` = about 5 "
                        "seconds. Prompts snapped by context_windows on MiniMax H3 Conditioning set it there."
                    ),
                ),
                io.Int.Input(
                    "context_overlap", default=22, min=5, max=LONGEST_WINDOW, step=17,
                    tooltip=(
                        "Frames neighbouring windows share, on `17n + 5`: `22` = default; `39` = more shared, "
                        "more windows. Prompts snapped by context_windows on MiniMax H3 Conditioning set it there."
                    ),
                ),
                io.Float.Input(
                    "chain_until", default=0.0, min=0.0, max=1.0, step=0.01,
                    tooltip=(
                        "Noise level down to which windows are sampled one after another, each "
                        "continuing the last; below it they are sampled together: `0` = default, "
                        "every step chained; `0.8` = chained while structure forms; `1` = never."
                    ),
                ),
                io.Combo.Input(
                    "fuse_method", options=FUSE_METHODS, default=FUSE_METHODS[0],
                    tooltip=(
                        "Who draws shared frames in the steps sampled together: `handover` = default, "
                        "the earlier window alone; `pyramid` = both, strongest at each centre; "
                        "`overlap-linear` = a straight fade; `flat` = an even average; `relative` = "
                        "by distance from the centre."
                    ),
                ),
                io.Boolean.Input(
                    "moving_joins", default=False,
                    tooltip=(
                        "Where windows join in the steps sampled together: `false` = default, the same "
                        "frames every step; `true` = different frames each step, so no frame is always "
                        "a join. Adds one window a step."
                    ),
                ),
                io.Boolean.Input(
                    "anchor_frame", default=False,
                    tooltip=(
                        "`false` = default, a window sees only the frames it shares with the one "
                        "before; `true` = each window also opens on its scene's first frame, held. "
                        "Acts in the chained steps."
                    ),
                ),
                io.Boolean.Input(
                    "back_anchor", default=False,
                    tooltip=(
                        "`false` = default; `true` = each window is also shown the last frame of its scene's first window "
                        "after its own end, held then dropped, drawing its ending toward that frame, so a "
                        "moving shot turns back to it. Acts in the chained steps."
                    ),
                ),
                io.Boolean.Input(
                    "voice_anchor", default=False,
                    tooltip=(
                        "`false` = default; `true` = each window also hears the sound of its scene's "
                        "first window after its own end, held and then dropped, so voices stay the "
                        "same. Acts in the chained steps."
                    ),
                ),
                io.Float.Input(
                    "anchor_attention", default=1.0, min=1.0, max=100.0, step=0.5,
                    tooltip=(
                        "How many times the anchor frames outweigh the frames shared with the window "
                        "before when attention is split between them: `1` = default, off; `4` = gentle; "
                        "`10` = strong. Fewer shared frames give anchors more; the log states the share. "
                        "Needs anchor_frame or back_anchor."
                    ),
                ),
                io.Float.Input(
                    "carry_noise", default=0.0, min=0.0, max=1.0, step=0.05,
                    tooltip=(
                        "Share of each chained step's noise put back on the frames a window keeps "
                        "from the one before, so they guide and are not copied: `0` = default, off; "
                        "`1` = the farthest kept frame is drawn afresh."
                    ),
                ),
                io.Combo.Input(
                    "carry_spread", options=list(h3_window_chain.SPREADS), default=h3_window_chain.SPREADS[0],
                    tooltip=(
                        "Where carry_noise goes: `fade to the join` = default, most on the farthest "
                        "kept frame and none beside the new frames; `even` = the same on every kept "
                        "frame."
                    ),
                ),
                io.Boolean.Input(
                    "blend_prompts", default=False,
                    tooltip=(
                        "`false` = default, each window takes one prompt; `true` = a window "
                        "spanning two prompts takes a blend of them, by how much of it each covers. "
                        "Prompts with references are not blended."
                    ),
                ),
                io.Boolean.Input(
                    "finished_handoff", default=True, advanced=True,
                    tooltip=(
                        "`true` = default, a window continues from the finished frames of the one "
                        "before, sampled to the end for the purpose; `false` = from its last "
                        "unfinished estimate, which saves those steps and softens every later window."
                    ),
                ),
                io.String.Input(
                    "anchor_attention_blocks", default=h3_window_chain.BLOCKS, advanced=True,
                    tooltip="The model blocks anchor_attention acts in, as numbers and ranges: `31-33, 36-44, 47` = default.",
                ),
                io.Boolean.Input(
                    "freenoise", default=False, advanced=True,
                    tooltip=(
                        "`false` = default, every window draws its own starting noise; `true` = later windows "
                        "reuse the first window's noise, shuffled, for a steadier look and motion that can repeat."
                    ),
                ),
                io.Float.Input(
                    "tone_hold", default=0.0, min=0.0, max=1.0, step=0.05,
                    tooltip=(
                        "How far each window's closing frames are drawn back to the brightness of its "
                        "scene's first window, eased in across its new frames; colours are left alone: "
                        "`0` = default, off; `1` = matched to it. Acts in the "
                        "chained steps."
                    ),
                ),
                io.Boolean.Input(
                    "clip_in_ram", default=True,
                    tooltip=(
                        "`true` = default, the whole clip's latents and every window's prompt wait in "
                        "system RAM and only the window being sampled is on the GPU; `false` = they stay "
                        "on the GPU. The result is the same either way. Acts in the chained steps."
                    ),
                ),
                *CHAIN_INPUTS,
            ],
            outputs=[
                io.Model.Output(display_name="model", tooltip="The model set to sample in these windows."),
                io.Conditioning.Output(
                    display_name="positive",
                    tooltip="The prompts in the order the windows take them, for a guider or a sampler.",
                ),
                io.Latent.Output(
                    display_name="latent",
                    tooltip="An empty H3 video and sound latent as long as the whole clip.",
                ),
                io.Int.Output(display_name="frames", tooltip="Frames in the whole clip, as `1688`."),
                io.String.Output(
                    display_name="report",
                    tooltip="Each window's frames and time and the prompt it takes, one a line.",
                ),
            ],
        )

    @classmethod
    def mixed(cls, entries, key, unblended: set, uncut: set):
        """One conditioning entry for a window: its prompt, cut into, or leant toward a second.

        Args:
            entries: The prompts.
            key: ``(row, second, mix, cut)``.
            unblended: Collects ``(row, second)`` of pairs that could not be blended.
            uncut: Collects rows whose prompt could not be encoded again with a cut.
        """
        row, second, mix, cut = key
        first = entries[row]["conditioning"][0]
        if cut:
            text = h3_conditioning.encoded_text(entries[row])
            fresh = (h3_conditioning.reencoded(
                entries[row], entries[row]["conditioning"], [], [],
                text=h3_conditioning.cut_in(text, cut / h3_extend.FPS)) if text.strip() else None)
            if fresh is None:
                uncut.add(row)
                return first
            fresh = h3_stem_weight.with_keys(fresh, h3_stem_weight.keys_levels(entries[row]["conditioning"]))
            return fresh[0]
        if second < 0:
            return first
        other = entries[second]["conditioning"][0]
        if (first[1].get("minimax_refs") or other[1].get("minimax_refs")
                or first[1].get(h3_stem_weight.COND_KEY) or other[1].get(h3_stem_weight.COND_KEY)
                or first[0].shape[2] != other[0].shape[2]):
            unblended.add((row, second))
            return first
        tokens = conditioning_stems.blended(first[0], other[0], mix)
        options = {name: value for name, value in first[1].items() if name != h3_scene_attention.STASH_KEY}
        options[h3_parts.TAGS] = torch.ones(1, tokens.shape[1], dtype=torch.long)
        return [tokens, options]

    @classmethod
    def execute(cls, model, prompts, preset=CUSTOM, context_length=192, context_overlap=22, chain_until=0.0,
                fuse_method=FUSE_METHODS[0], moving_joins=False, anchor_frame=False, back_anchor=False,
                voice_anchor=False, anchor_attention=1.0, carry_noise=0.0,
                carry_spread=h3_window_chain.SPREADS[0], blend_prompts=False, finished_handoff=True,
                anchor_attention_blocks=h3_window_chain.BLOCKS, freenoise=False, tone_hold=0.0,
                clip_in_ram=True, anchor_frame_step=0, back_anchor_step=4,
                anchor_attention_from=h3_window_chain.TAKE_FROM[0], anchor_latent=None, sound_first=False,
                resume=False) -> io.NodeOutput:
        """Plan the windows, order the prompts and size the latent.

        Raises:
            ValueError: There are no prompts, the clip is too long, the windows overlap too
                closely to prompt apart, or this ComfyUI has no MiniMax H3 context windows.
        """
        entries = [entry for entry in (prompts or []) if isinstance(entry, dict) and entry.get("conditioning")]
        if not entries:
            raise ValueError(
                f"{NODE_NAME} was given no prompts. Write at least one row on MiniMax H3 "
                "Conditioning and wire its prompts output in.")
        if PRESETS.get(preset):
            context_length, context_overlap, fuse_method, chain_until = PRESETS[preset]
        grid = next((entry[h3_conditioning.WINDOWS_KEY] for entry in entries
                     if entry.get(h3_conditioning.WINDOWS_KEY)), None)
        if grid:
            context_length, context_overlap = grid
        cut_rows = {index for index, entry in enumerate(entries)
                    if entry.get("continuity") in h3_conditioning.CUT_LIKE}
        plan = h3_windows.plan([int(entry["frames"]) for entry in entries], context_length, context_overlap,
                               bool(blend_prompts), cut_rows)
        if plan.frames > MAX_FRAMES:
            raise ValueError(
                f"{NODE_NAME} lays out at most {MAX_FRAMES} frames, and these prompts come to "
                f"{plan.frames}. Shorten the rows.")
        size = next((entry["latent"] for entry in entries if entry.get("latent") is not None), None)
        if size is None:
            raise ValueError(
                f"{NODE_NAME} could not read the clip's size from prompts. Re-run MiniMax H3 "
                "Conditioning.")
        video, audio = h3_extend.split(size)
        latent = h3_extend.join(
            torch.zeros([1, video.shape[1], plan.latents, video.shape[3], video.shape[4]], device=video.device),
            torch.zeros([1, audio.shape[1], audio.shape[2], h3_extend.audio_span(plan.frames)], device=audio.device))
        made, unblended, uncut = {}, set(), set()
        for key in plan.slots:
            if key not in made:
                made[key] = cls.mixed(entries, key, unblended, uncut)
        positive = [made[key] for key in plan.slots]

        chained = float(chain_until) < 1.0 and len(plan.windows) > 1
        windowed = patched(model, context_length, context_overlap, fuse_method, bool(freenoise) and not chained,
                           bool(moving_joins))
        if any(entry[1].get(h3_stem_weight.COND_KEY) for entry in positive):
            windowed = h3_stem_weight.apply(windowed)
        h3_window_chain.check_grid(windowed)
        if chained:
            opening = {0: 0}
            opening.update({window.number - 1: h3_extend.tokens_for(window.cut)
                            for window in plan.windows if window.cut})
            h3_window_chain.install(windowed, h3_context_windows.settings(
                plan.latents, chain_until, anchor_frame, back_anchor, finished_handoff, carry_noise, carry_spread,
                anchor_attention, anchor_attention_blocks, voice_anchor, tone_hold, clip_in_ram, anchor_frame_step,
                back_anchor_step, freenoise, anchor_attention_from, anchor_latent, sound_first, resume,
                opening=opening))

        lines = [
            f"{plan.frames} frames ({clock(plan.frames)}) in {len(plan.windows)} window"
            f"{'' if len(plan.windows) == 1 else 's'} of {h3_windows.frames_in(plan.length)} frames, "
            f"{len(entries)} prompt{'' if len(entries) == 1 else 's'}"
            + (f", windows of {grid[0]} sharing {grid[1]} set by context_windows on MiniMax H3 Conditioning"
               if grid else "")
        ]
        for window in plan.windows:
            lines.append(
                f"window {window.number}: frames {window.start}-{window.end - 1}, "
                f"{clock(window.start)}-{clock(window.end)}, prompt {window.row + 1}"
                + (f", cut at {clock(window.cut)}" if window.cut and window.row not in uncut else "")
                + (f" blended {round(window.mix * 100)}% toward prompt {window.second + 1}"
                   if window.second >= 0 and (window.row, window.second) not in unblended else ""))
        if chained:
            held = [name for name, on in (("first frame", anchor_frame), ("back frame", back_anchor)) if on]
            lines.append(
                ("every step chained" if float(chain_until) <= 0 else f"chained down to noise level {float(chain_until):g}")
                + (f", anchored on the scene's {' and '.join(held)}" if held else "")
                + (f", attention x{float(anchor_attention):g}" if held and float(anchor_attention) > 1 else "")
                + (f", carry noise {float(carry_noise):g}" if float(carry_noise) > 0 else "")
                + (", voices held from the scene's first window" if voice_anchor else "")
                + (f", tone held {float(tone_hold):g}" if float(tone_hold) > 0 else "")
                + (", clip in RAM" if clip_in_ram else ""))
        elif len(plan.windows) > 1:
            lines.append("every step sampled over all windows together")
        if moving_joins and len(plan.windows) > 1 and float(chain_until) > 0:
            lines.append("joins move each step sampled together")
        if uncut:
            lines.append(
                "no cut written, the prompt could not be encoded again: prompt "
                + ", ".join(str(row + 1) for row in sorted(uncut)))
        if unblended:
            lines.append(
                "not blended, a prompt carries references, weighted stems or another text encoder: "
                + ", ".join(f"{first + 1} with {second + 1}" for first, second in sorted(unblended)))
        unused = [index + 1 for index in range(len(entries)) if all(window.row != index for window in plan.windows)]
        if unused:
            lines.append(
                "no window is centred on prompt " + ", ".join(map(str, unused))
                + ", so it is not used. Lengthen its row, or shorten context_length.")
        step = plan.windows[1].start - plan.windows[0].start if len(plan.windows) > 1 else 0
        # A last window moved back to fit the clip is not counted as a window of its own.
        counted = (plan.windows[:-1] if len(plan.windows) > 2
                   and plan.windows[-1].start - plan.windows[-2].start < step else plan.windows)
        taken = [sum(window.row == index for window in counted) for index in range(len(entries))]
        repeated = [f"{index + 1} ({count} windows)" for index, count in enumerate(taken) if count > 1]
        if repeated:
            lines.append(
                "every window plays its whole prompt, so a story in one of these prompts plays once per "
                "window: " + ", ".join(repeated) + f". Split it into rows of {step / h3_extend.FPS:.2f} "
                "seconds, one beat each, unless it is one continuous action.")
        logger.info("%s: %s", NODE_NAME, lines[0])
        chart = {
            "frames": plan.frames,
            "windows": [
                [window.start, window.end, window.row,
                 -1 if (window.row, window.second) in unblended else window.second, window.mix,
                 0 if window.row in uncut else window.cut]
                for window in plan.windows],
            "prompts": [[start, end] for start, end in plan.spans],
            "unused": unused,
        }
        return io.NodeOutput(windowed, positive, latent, plan.frames, "\n".join(lines), ui={PLAN_KEY: [chart]})
