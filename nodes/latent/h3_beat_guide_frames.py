"""Pin pictures into a MiniMax H3 clip on beat keys, each guide's strength, reach and mask set through RAMP."""

from __future__ import annotations

import numpy as np
import torch
from comfy_api.latest import io, ui

from ...modules.compat.types import BEAT_KEYS, H3_RAMP
from ...modules.latent import h3_beat_guides as guides


def _strip(placed: guides.Placed, frames: int, width: int = 1280, thumb: int = 72):
    """The clip as a line with each guide's picture above its frame."""
    from PIL import Image, ImageDraw

    height = thumb + 40
    picture = Image.new("RGB", (width, height), (18, 20, 26))
    draw = ImageDraw.Draw(picture)
    span = max(1, frames - 1)
    draw.line([(8, thumb + 18), (width - 8, thumb + 18)], fill=(90, 96, 110), width=2)
    last_right = -1
    for frame, image in zip(placed.frames, placed.pictures):
        x = 8 + int(frame / span * (width - 16))
        draw.line([(x, thumb + 10), (x, thumb + 26)], fill=(120, 236, 160), width=2)
        tile = image[0].clamp(0, 1).mul(255).byte().cpu().numpy()
        tile = Image.fromarray(tile)
        tile.thumbnail((thumb * 2, thumb))
        left = min(max(0, x - tile.width // 2), width - tile.width)
        if left > last_right:
            picture.paste(tile, (left, 4))
            last_right = left + tile.width
        draw.text((x + 2, thumb + 26), str(frame), fill=(150, 150, 160))
    return torch.from_numpy(np.asarray(picture, dtype=np.float32) / 255.0)[None]


class H3BeatGuideFrames(io.ComfyNode):
    """Place one guide frame per beat key into a MiniMax H3 clip."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASH3BeatGuideFrames",
            display_name="MiniMax H3 Beat Guide Frames",
            search_aliases=[
                "WASH3BeatGuideFrames", "MiniMax H3 Beat Guide Frames", "guide frames on beats", "keyframes on beats",
                "beat keyframes", "music video", "pose on beat", "add guide",
            ],
            category="WAS Suite/Latent/Video",
            description=(
                "Make a MiniMax H3 clip hit chosen pictures on the beat: one guide frame lands on each beat key, "
                "taken from a batch in turn, at random, or from a video. Each guide's strength, reach and mask go to "
                "H3 Apply RAMP. The strip shows each guide on the clip."
            ),
            inputs=[
                io.Conditioning.Input("positive", tooltip="The positive conditioning of the clip."),
                io.Vae.Input("vae", tooltip="The H3 video VAE, which encodes each guide picture."),
                io.Latent.Input("latent", tooltip="The clip's empty MiniMax H3 AV latent, as the sampler takes it."),
                io.Image.Input(
                    "images",
                    tooltip="Pictures for the guides: a batch used in turn, or a video read at each key's frame.",
                ),
                BEAT_KEYS.Input("keys", tooltip="The moments to land on, from Beat Keys."),
                io.Combo.Input(
                    "pick", options=list(guides.PICKS), default=guides.PICKS[0],
                    tooltip=(
                        "Which picture each key gets: `cycle` = default, the batch in order, starting again at its "
                        "end; `frame at key` = the batch's frame at the key's clip frame, for a video; `random`."
                    ),
                ),
                io.Int.Input(
                    "start_frame", default=0, min=0, max=10000000,
                    tooltip="Frame of the beat map the clip's first frame is: `0` = default, the map's start.",
                ),
                io.Int.Input(
                    "shift_frames", default=0, min=-240, max=240,
                    tooltip="Frames every guide moves: `0` = default, on the key; `-2` = two frames early.",
                ),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=16.0, step=0.01,
                    tooltip=(
                        "How firmly the clip holds each guide near its frame: `1.0` = default, as H3 holds any guide; "
                        "`0.5` = a suggestion; `2.0` = held harder."
                    ),
                ),
                io.Float.Input(
                    "late_strength", default=1.0, min=0.0, max=16.0, step=0.01,
                    tooltip=(
                        "Strength on the last step, moving in a straight line from strength: equal to strength = "
                        "constant; `0.3` = the guide sets the shape, then lets detail go."
                    ),
                ),
                io.Float.Input(
                    "outside_strength", default=1.0, min=0.0, max=16.0, step=0.01,
                    tooltip=(
                        "Strength beyond reach and outside the mask: `1.0` = default, unchanged; `0.0` = the guide is "
                        "kept out there."
                    ),
                ),
                io.Int.Input(
                    "reach", default=0, min=0, max=10000,
                    tooltip=(
                        "Frames either side of a guide its strength applies over: `0` = default, the whole clip; "
                        "`12` = half a second at 24 fps."
                    ),
                ),
                io.Int.Input(
                    "feather", default=0, min=0, max=10000,
                    tooltip="Frames the reach's edges fade over: `0` = default, a hard edge; `6` = a quarter second.",
                ),
                io.Boolean.Input(
                    "by_hit", default=False,
                    tooltip="`false` = default, every guide at strength; `true` = scaled by how hard its key hits.",
                ),
                io.Int.Input(
                    "seed", default=0, min=0, max=0xFFFFFFFF, control_after_generate=False,
                    tooltip="Seed of the `random` pick: `0` = default.",
                ),
                io.Mask.Input(
                    "mask", optional=True,
                    tooltip=(
                        "Where in the frame the guides hold, white: one mask for all; one per guide; or a mask per "
                        "clip frame, such as Beat Masks, read at each guide's frame."
                    ),
                ),
                H3_RAMP.Input(
                    "ramp", optional=True,
                    tooltip="Reference and guide settings before these, from H3 RAMP Reference or another of these.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="positive", tooltip="The conditioning with the guide frames."),
                H3_RAMP.Output(
                    display_name="ramp",
                    tooltip="Each guide's strength, reach and mask, for H3 Apply RAMP on the model.",
                ),
                io.String.Output(display_name="frames", tooltip="Each guide's clip frame, comma separated."),
                io.String.Output(display_name="report", tooltip="How many guides were placed, where and how strong."),
            ],
        )

    @classmethod
    def execute(cls, positive, vae, latent, images, keys, pick, start_frame, shift_frames, strength, late_strength,
                outside_strength, reach, feather, by_hit, seed, mask=None, ramp=None) -> io.NodeOutput:
        """Encode a guide per key inside the clip and build its anchor.

        Raises:
            ValueError: The latent is not an H3 AV latent, or no key falls inside the clip.
        """
        frames, _, _ = guides.clip_shape(latent)
        conditioned, placed = guides.place(positive, vae, latent, images, keys, start_frame, shift_frames, pick, seed)
        hits = placed.strengths if by_hit else None
        specs = guides.anchors(placed, frames, strength, late_strength, outside_strength, int(reach), int(feather),
                               mask, hits)
        report = (
            f"{len(placed.frames)} guide frames over {frames} frames, guides {placed.ordinals[0]} to "
            f"{placed.ordinals[-1]} of the conditioning; strength {strength:g} to {late_strength:g}, outside "
            f"{outside_strength:g}, reach {'whole clip' if not reach else f'{reach} frames'}; frames "
            f"{', '.join(str(f) for f in placed.frames[:24])}{' and more' if len(placed.frames) > 24 else ''}"
        )
        picture = _strip(placed, frames)
        return io.NodeOutput(conditioned, list(ramp or []) + specs, ", ".join(str(f) for f in placed.frames), report,
                             ui=ui.PreviewImage(picture, cls=cls))
