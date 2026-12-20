"""Time several prompts across one MiniMax H3 clip, each attended to only around its own frames."""

from __future__ import annotations

import numpy as np
import torch
from comfy_api.latest import io, ui

from ...modules.compat.types import BEAT_KEYS
from ...modules.sampling import h3_prompt_relay as relay

#: Fill of each local prompt's spans on the schedule strip, cycling.
COLOURS = ((236, 120, 72), (120, 200, 236), (180, 140, 236), (120, 236, 160), (236, 206, 92), (236, 110, 170))


def _plot(spec: relay.RelaySpec, frames: int, fps: float, width: int = 1280, height: int = 40):
    """One row per local prompt, its spans filled across the clip, or its envelope drawn."""
    from PIL import Image, ImageDraw

    rows = len(spec.spans)
    lane = 22
    picture = Image.new("RGB", (width, lane * rows + 22), (18, 20, 26))
    draw = ImageDraw.Draw(picture)
    span = max(1, frames)
    for p in range(rows):
        y = p * lane + 2
        colour = COLOURS[p % len(COLOURS)]
        draw.text((4, y + 4), f"{p + 1}", fill=colour)
        intervals = spec.intervals[p] if spec.intervals is not None else [
            (int(span * p / rows), int(span * (p + 1) / rows))]
        if spec.mode == "envelope":
            struck = [a for a, _ in intervals if a < span]
            level = relay.beat_keys.envelope(struck, [1.0] * len(struck), span, fps, spec.attack, spec.hold,
                                             spec.release, spec.curve)
            top, bottom = y, y + lane - 4
            for f, value in enumerate(level):
                if value > 0:
                    x = 24 + int(f / span * (width - 28))
                    draw.line([x, bottom, x, bottom - int(value * (bottom - top))], fill=colour)
            intervals = []
        for a, b in intervals:
            b = span if b is None else min(b, span)
            if a >= span:
                continue
            draw.rectangle([24 + int(a / span * (width - 28)), y, 24 + int(b / span * (width - 28)), y + lane - 4],
                           fill=colour)
        if spec.names:
            dark = spec.intervals is None and spec.mode != "envelope"
            draw.text((30, y + 4), spec.names[p][:150], fill=(18, 20, 26) if dark else (230, 230, 235))
    step = max(1, int(round(span / fps / 10)))
    for second in range(0, int(span / fps) + 1, step):
        x = 24 + int(second * fps / span * (width - 28))
        draw.text((x, rows * lane + 6), f"{second}s", fill=(150, 150, 160))
    return torch.from_numpy(np.asarray(picture, dtype=np.float32) / 255.0)[None]


class H3PromptRelay(io.ComfyNode):
    """Schedule local prompts over a MiniMax H3 clip under one global prompt."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3PromptRelay",
            display_name="MiniMax H3 Prompt Relay",
            search_aliases=[
                "WASH3PromptRelay", "MiniMax H3 Prompt Relay", "prompt relay", "temporal prompts",
                "prompt per beat", "style switch on beat", "music video", "multi event video",
            ],
            category="WAS Suite/Sampling",
            description=(
                "Play several prompts in turn inside one MiniMax H3 clip, each heard only around its own frames "
                "while a global prompt holds the clip together, so a shot changes action or look on cue with no cut. "
                "Time them by beat keys, seconds or evenly; switch softly, on the frame, or strike and release each one."
            ),
            inputs=[
                io.Model.Input("model", tooltip="The MiniMax H3 model, after any LoRA."),
                io.Clip.Input("clip", tooltip="The minimax CLIP the prompt is encoded with, for counting its tokens."),
                io.String.Input(
                    "global_prompt", multiline=True, default="",
                    tooltip="What every moment shares: the subject, place, camera and look, written as an H3 prompt.",
                ),
                io.String.Input(
                    "local_prompts", multiline=True, default="",
                    tooltip=(
                        "One prompt per line, each played in turn, as `The dancer spins.` then `The dancer freezes "
                        "mid-leap.` on the next line. With beat keys they cycle, one per key."
                    ),
                ),
                io.String.Input(
                    "footer", multiline=True, default="",
                    tooltip=(
                        "Text heard across the whole clip, placed after the local prompts, as `overall_soundscape: "
                        "...` and `non_diegetic_music: ...`: empty = default, none."
                    ),
                ),
                io.Combo.Input(
                    "mode", options=list(relay.MODES), default=relay.MODES[0],
                    tooltip=(
                        "`gaussian` = default, as published, each prompt fades out softly past its span; `hard` "
                        "= heard only inside its span, switching on the frame; `envelope` = struck at its span's "
                        "start, held, then released, as attack, hold, release and curve set."
                    ),
                ),
                io.Float.Input(
                    "sigma", default=0.932, min=0.05, max=20.0, step=0.001,
                    tooltip=(
                        "How slowly a prompt fades past its span, in latent frames of 4 video frames: `0.932` = "
                        "default, as published; `2.0` = softer blends between prompts."
                    ),
                ),
                io.Int.Input(
                    "inner_window_offset", default=0, min=0, max=64,
                    tooltip=(
                        "Latent frames taken off each span's fully heard middle before the fade starts: `0` = "
                        "default, as published; `2` = the paper's tighter window."
                    ),
                ),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=8.0, step=0.05,
                    tooltip=(
                        "How firmly prompts keep to their spans or envelopes: `1.0` = default, as published; `0.0` "
                        "= every prompt everywhere; `2.0` = sharper switches. `hard` mode ignores it."
                    ),
                ),
                io.String.Input(
                    "durations", default="",
                    tooltip=(
                        "Seconds each local prompt plays, cycling, when no keys are wired: empty = default, the clip "
                        "shared evenly; `2.5, 2.5, 5` = two short prompts then a long one."
                    ),
                ),
                io.Int.Input(
                    "start_frame", default=0, min=0, max=10000000,
                    tooltip="Frame of the beat map the clip's first frame is: `0` = default, the map's start.",
                ),
                io.Combo.Input(
                    "outside_mask", options=list(relay.OUTSIDE), default=relay.OUTSIDE[0],
                    tooltip=(
                        "What the frame outside the mask follows: `global only` = default, just the global prompt; "
                        "`every prompt` = all prompts at once. Read when a mask is wired."
                    ),
                ),
                io.Boolean.Input(
                    "sound", default=False,
                    tooltip=(
                        "`false` = default, as published, the soundtrack hears every prompt; `true` = the "
                        "soundtrack follows the schedule too."
                    ),
                ),
                BEAT_KEYS.Input(
                    "keys", optional=True,
                    tooltip="Beat keys from Beat Keys: each key starts the next local prompt, cycling through them.",
                ),
                io.Mask.Input(
                    "mask", optional=True,
                    tooltip="Where in the frame the prompts switch, white; one mask, or one per frame.",
                ),
                io.Float.Input(
                    "attack", default=0.0, min=0.0, max=10.0, step=0.01,
                    tooltip="`envelope` seconds a prompt rises before its key: `0.0` = default, it strikes on the key.",
                ),
                io.Float.Input(
                    "hold", default=0.25, min=0.0, max=30.0, step=0.01,
                    tooltip="`envelope` seconds a prompt stays at full after its key: `0.25` = default.",
                ),
                io.Float.Input(
                    "release", default=0.5, min=0.0, max=30.0, step=0.01,
                    tooltip=(
                        "`envelope` seconds a prompt falls after the hold, back to the global prompt alone: `0.5` = "
                        "default; `2.0` = a slow fade."
                    ),
                ),
                io.Combo.Input(
                    "curve", options=list(relay.CURVES), default="ease out",
                    tooltip=(
                        "Shape of the `envelope` rise and fall: `ease out` = default, fast then gentle; `linear`; "
                        "`ease in` = gentle then fast; `ease in-out` = gentle at both ends; `exponential` = a sharp "
                        "strike with a long tail."
                    ),
                ),
            ],
            outputs=[
                io.Model.Output(display_name="model", tooltip="The model with the schedule, for the sampler or guider."),
                io.String.Output(
                    display_name="prompt",
                    tooltip=(
                        "The joined prompt, global first. Wire it into the prompt of the node that encodes the "
                        "positive conditioning, with nothing after it."
                    ),
                ),
                io.String.Output(display_name="report", tooltip="Each local prompt, its tokens and when it plays."),
            ],
        )

    @classmethod
    def execute(cls, model, clip, global_prompt, local_prompts, footer, mode, sigma, inner_window_offset, strength,
                durations, start_frame, outside_mask, sound, keys=None, mask=None, attack=0.0, hold=0.25,
                release=0.5, curve="ease out") -> io.NodeOutput:
        """Count the prompt's tokens, lay out the schedule and patch the model.

        Raises:
            ValueError: A prompt is empty, a token crosses two prompts, or a duration is not a number.
        """
        locals_ = [line.strip() for line in (local_prompts or "").splitlines() if line.strip()]
        prompt, count, spans = relay.prompt_spans(clip, global_prompt, locals_, footer or "")
        clip_fps = float(relay.CLIP_FPS)
        source_fps = float(keys.fps) if keys is not None else clip_fps
        intervals = relay.intervals_from(len(locals_), keys, durations, source_fps, start_frame, clip_fps)
        fps = clip_fps
        spec = relay.RelaySpec(
            prompt=prompt, token_count=count, spans=spans, intervals=intervals, mode=mode, sigma=float(sigma),
            inner_window_offset=int(inner_window_offset), strength=float(strength), mask=mask, outside=outside_mask,
            sound=bool(sound), names=locals_, attack=float(attack), hold=float(hold), release=float(release),
            curve=curve,
        )
        patched = relay.apply(model, spec)
        if keys is not None:
            frames = max(1, int(round((keys.frame_count - int(start_frame)) * clip_fps / source_fps)))
        elif intervals is not None:
            frames = max([b if b is not None else a + int(fps * 4) for spans_ in intervals for a, b in spans_] or [1])
        else:
            frames = int(fps * 10)
        shape = (f"attack {attack:g}s, hold {hold:g}s, release {release:g}s, {curve}" if mode == "envelope"
                 else f"sigma {sigma:g}")
        lines = [f"{count} tokens, {len(locals_)} local prompts, {mode}, {shape}, strength {strength:g}"]
        for n, (text, (a, b)) in enumerate(zip(locals_, spans)):
            where = "an even share" if intervals is None else ", ".join(
                f"{x / fps:.2f}-{'end' if y is None else f'{y / fps:.2f}'}s" for x, y in intervals[n][:8])
            more = "" if intervals is None or len(intervals[n]) <= 8 else f" and {len(intervals[n]) - 8} more"
            lines.append(f"{n + 1}: tokens {a}-{b}, {where}{more}: {text[:80]}")
        picture = _plot(spec, frames, fps)
        return io.NodeOutput(patched, prompt, "\n".join(lines), ui=ui.PreviewImage(picture, cls=cls))
