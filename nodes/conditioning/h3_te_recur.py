"""H3 TE Recur: chosen blocks of a language-model text encoder run several times per encode."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.log import get_logger
from ...modules.model import h3_te_recur

logger = get_logger("nodes.conditioning.h3_te_recur")

NODE_NAME = "H3 TE Recur"


def _steer_inputs() -> list:
    """The toward, away and amount inputs of one steer schedule."""
    return [
        io.String.Input(
            "toward", multiline=True, default="black and white film noir, hard low-key light, deep shadows",
            tooltip="Words whose context the prompt is pushed toward, read as if written right after `[Shot 1]`, or "
                    "before the prompt when it has no shot marker.",
        ),
        io.String.Input(
            "away", multiline=True, default="colour digital video, flat even light",
            tooltip="Words whose context the prompt is pushed away from. Empty = push by toward alone.",
        ),
        io.Float.Input(
            "amount", default=16.0, min=-32.0, max=32.0, step=0.1,
            tooltip="Total push, shared by the passes: 16 = a strong look over 3 loops, the setting the words imply "
                    "included; 12 = lighter; below 8 = little shows; 0 = off; negative = toward away.",
        ),
    ]


class H3TERecur(io.ComfyNode):
    """Run a range of a text encoder's blocks again before the rest of it."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3TERecur",
            display_name=NODE_NAME,
            search_aliases=["WASH3TERecur", NODE_NAME, "TE Recur", "text encoder loop", "recurrence", "contrastive steer", "looped encoder"],
            category="WAS Suite/Conditioning",
            description=(
                "Gives MiniMax H3's text encoder more passes to work out what a prompt implies: a range of its "
                "blocks runs several times before the rest, and can steer the prompt toward chosen words as it "
                "does."
            ),
            inputs=[
                io.Clip.Input("clip", tooltip="The text encoder, from Load CLIP, such as the MiniMax H3 `minimax` one."),
                io.DynamicCombo.Input(
                    "blocks",
                    options=[
                        io.DynamicCombo.Option(key=preset, inputs=[]) for preset in h3_te_recur.PRESETS
                    ] + [
                        io.DynamicCombo.Option(key="manual", inputs=[
                            io.String.Input(
                                "ranges", default="27-30",
                                tooltip=(
                                    "Blocks to loop, counted from 0, each range or block looped on its own: "
                                    "`27-30` = one range; `16-27, 30, 33` = a range and two single blocks; "
                                    "`-10--1` = the last ten. Narrow ranges encode faster."
                                ),
                            ),
                        ]),
                    ],
                    tooltip=(
                        "Blocks to loop, of the encoder's 50: 27-30 = fixes details the prompt implies, framing kept; 24-27 = smaller "
                        "changes; 16-33 = larger changes; manual = type blocks and ranges."
                    ),
                ),
                io.Int.Input(
                    "loops", default=2, min=1, max=16,
                    tooltip="Times each range runs: 1 = off; 2 = one extra pass; 4 or 8 = more, slower to encode.",
                ),
                io.DynamicCombo.Input(
                    "blend_back",
                    options=[io.DynamicCombo.Option(key="off", inputs=[])] + [
                        io.DynamicCombo.Option(key=mode, inputs=[
                            io.Float.Input(
                                "amount", default=0.5, min=0.0, max=1.0, step=0.05,
                                tooltip=(
                                    "Share of the way back to the unlooped prompt: 0 = fully looped; 0.5 = halfway; "
                                    "1 = unlooped, or for pull back, every word drifted past the median brought "
                                    "back to it."
                                ),
                            ),
                        ])
                        for mode in h3_te_recur.BLENDS[1:]
                    ],
                    tooltip=(
                        "Optionally mix the unlooped prompt back in: off = keep the looped result; lerp = straight "
                        "mix; slerp = turns each word back, keeping its scale; pull back drifted tokens = only words "
                        "that moved more than most come back."
                    ),
                ),
                io.DynamicCombo.Input(
                    "steer",
                    options=[io.DynamicCombo.Option(key="off", inputs=[])] + [
                        io.DynamicCombo.Option(key=schedule, inputs=_steer_inputs())
                        for schedule in h3_te_recur.NAMED_SCHEDULES
                    ] + [
                        io.DynamicCombo.Option(key="manual", inputs=[
                            io.String.Input(
                                "passes", default="2",
                                tooltip="Passes to push on, counted from 1 up to loops: `2` = the second; `1-2, 4` = "
                                        "three passes.",
                            ),
                        ] + _steer_inputs()),
                    ],
                    tooltip=(
                        "Push each word of the prompt the way it would move with toward written into it instead of "
                        "away, on the passes picked: off; every pass; first pass; last pass; last 2 passes; all but "
                        "the last pass; manual = type passes."
                    ),
                ),
            ],
            outputs=[io.Clip.Output(display_name="clip", tooltip="The text encoder with looped blocks. Encode prompts with it.")],
        )

    @classmethod
    def execute(cls, clip, blocks=None, loops=2, blend_back=None, steer=None) -> io.NodeOutput:
        """Loop the chosen blocks.

        Args:
            clip: The text encoder.
            blocks: The preset picked, with ``ranges`` when it is ``manual``.
            loops: Damped steps per range.
            blend_back: The blend picked, with ``amount`` unless it is ``off``.
            steer: The schedule picked, with ``toward``, ``away``, ``amount`` and ``passes``.

        Returns:
            The patched CLIP.
        """
        first = next(iter(h3_te_recur.PRESETS))
        choice = blocks if isinstance(blocks, dict) else {"blocks": str(blocks or first)}
        key = str(choice.get("blocks", first))
        push = steer if isinstance(steer, dict) else {"steer": str(steer or "off")}
        schedule = str(push.get("steer", "off"))
        settings = None if schedule == "off" else {
            "schedule": schedule,
            "toward": str(push.get("toward", "")),
            "away": str(push.get("away", "")),
            "amount": float(push.get("amount", 16.0)),
            "passes": str(push.get("passes", "")),
        }
        mix = blend_back if isinstance(blend_back, dict) else {"blend_back": str(blend_back or "off")}
        mode = str(mix.get("blend_back", "off"))
        back = 0.0 if mode == "off" else float(mix.get("amount", 0.5))
        ranges_text = str(choice.get("ranges", "27-30")) if key == "manual" else ""
        patched, path, count, ranges = h3_te_recur.apply(
            clip, ranges_text, int(loops), preset=None if key == "manual" else key,
            mode=mode, back=back, steer=settings)
        logger.info("%s: blocks %s of %d, %d steps, blend back %s %g, steer %s", NODE_NAME,
                    ", ".join(f"{a}-{b}" for a, b in ranges), count, int(loops), mode, back, schedule)
        return io.NodeOutput(patched)
