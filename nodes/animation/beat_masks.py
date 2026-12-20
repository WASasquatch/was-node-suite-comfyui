"""Masks that move with a song, one per video frame, from a beat map and its keys."""

from __future__ import annotations

from comfy_api.latest import io, ui

from ...modules.compat import limits
from ...modules.compat.types import BEAT_KEYS, BEATS
from ...modules.media import beat_masks


class BeatMasks(io.ComfyNode):
    """Draw a pattern mask for every frame of a beat map, moved by its keys or one of its curves."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASBeatMasks",
            display_name="Beat Masks",
            search_aliases=[
                "WASBeatMasks", "Beat Masks", "audio reactive mask", "music mask", "beat pattern mask",
                "pulsing mask", "visualizer", "denoise mask on beats",
            ],
            category="WAS Suite/Animation",
            is_output_node=True,
            description=(
                "Draw a mask for every frame of a song that pulses with it: noise, cells, rings, spirals, a "
                "tunnel, a lattice, stripes or a kaleidoscope, lit, grown or pumped by beat keys or a drum curve. "
                "Wire it into H3 Pin Video to redraw those shapes of a video on the beat."
            ),
            inputs=[
                BEATS.Input("beats", tooltip="The beat map, from Audio Beat Map; it sets the frame count and rate."),
                io.Combo.Input(
                    "pattern", options=list(beat_masks.PATTERNS), default="rings",
                    tooltip=(
                        "Shape of the mask: `noise` = soft blobs; `cells` = drifting round cells; `rings` = rings "
                        "running outward; `spiral`; `tunnel` = a checker rushing at the camera; `lattice` = a "
                        "honeycomb of spots; `stripes`; `kaleidoscope` = mirrored noise."
                    ),
                ),
                io.Combo.Input(
                    "drive", options=list(beat_masks.DRIVES), default="keys",
                    tooltip=(
                        "What moves the mask: `keys` = the wired Beat Keys' envelope; `loudness`; `onsets`; `kick`, "
                        "`snare`, `hi-hat`, `notes` = drum and note curves; `beat`, `downbeat` = the tracker's pulse; "
                        "`low`, `mid`, `high` = loudness bands. Scaled so its strongest frame is 1."
                    ),
                ),
                io.Combo.Input(
                    "react", options=list(beat_masks.REACTIONS), default="spread",
                    tooltip=(
                        "How the drive changes the mask: `strength` = the shapes light up with it; `spread` = they "
                        "grow from their cores until the frame fills; `zoom` = they stay lit and swell in size."
                    ),
                ),
                io.Float.Input(
                    "floor", default=0.0, min=0.0, max=1.0, step=0.01,
                    tooltip=(
                        "Mask value at rest: `0.0` = black between hits; `0.3` = a light redraw everywhere in H3 Pin "
                        "Video, so the held video still drifts toward the prompt."
                    ),
                ),
                io.Float.Input(
                    "peak", default=1.0, min=0.0, max=1.0, step=0.01,
                    tooltip="Mask value inside the shapes at full drive: `1.0` = white, a full redraw; `0.7` = most of one.",
                ),
                io.Float.Input(
                    "size", default=0.3, min=0.02, max=4.0, step=0.01,
                    tooltip="Size of the shapes as a share of the frame height: `0.3` = about three across; `0.1` = fine; `1.0` = one big form.",
                ),
                io.Float.Input(
                    "softness", default=0.3, min=0.0, max=1.0, step=0.01,
                    tooltip="Width of the shapes' edges: `0.0` = hard; `0.3` = soft; `1.0` = a smooth gradient with no edge.",
                ),
                io.Float.Input(
                    "motion", default=0.4, min=-20.0, max=20.0, step=0.01,
                    tooltip="Cycles a second the pattern travels at rest: `0.0` = still; `0.4` = a slow drift; negative runs it backward.",
                ),
                io.Float.Input(
                    "surge", default=2.0, min=-50.0, max=50.0, step=0.01,
                    tooltip=(
                        "Cycles a second of full drive adds: `0.0` = hits do not move it; `2.0` = each hit throws it "
                        "forward; `8.0` = it lurches on every beat."
                    ),
                ),
                io.Int.Input(
                    "seed", default=0, min=0, max=0xFFFFFFFFFFFFFFFF,
                    tooltip="Seed for the noise and the cells; `0` is as good as any. The other patterns ignore it.",
                ),
                io.Int.Input(
                    "width", default=512, min=8, max=limits.max_resolution(), step=8,
                    tooltip="Mask width in pixels: `512` = default; MiniMax H3 reads 16 pixel cells, so 336 covers a 1344 wide clip.",
                ),
                io.Int.Input(
                    "height", default=288, min=8, max=limits.max_resolution(), step=8,
                    tooltip="Mask height in pixels: `288` = default, 16:9 with 512; match the clip's shape.",
                ),
                BEAT_KEYS.Input(
                    "keys", optional=True,
                    tooltip="Keys from Beat Keys, read by the `keys` drive; their attack, hold and release shape each pulse.",
                ),
            ],
            outputs=[
                io.Mask.Output(
                    display_name="masks",
                    tooltip="One mask per frame of the beat map, at its frame rate, for H3 Pin Video's mask or any mask input.",
                ),
                io.Image.Output(display_name="plot", tooltip="The strip drawn on the node: the fullest frames, the drive and the mask's mean."),
                io.String.Output(display_name="report", tooltip="The pattern, frame count, size and how full the masks run."),
            ],
        )

    @classmethod
    def execute(cls, beats, pattern, drive, react, floor, peak, size, softness, motion, surge, seed, width,
                height, keys=None) -> io.NodeOutput:
        """Draw the masks and their strip."""
        import comfy.model_management

        from ...modules.interface import mask_report

        planes, curve = beat_masks.masks(beats, keys, pattern, drive, react, floor, peak, size, softness, motion,
                                         surge, seed, width, height, comfy.model_management.get_torch_device())
        picture = beat_masks.plot(planes, curve)
        report = beat_masks.describe(planes, curve, pattern, drive, react, float(beats.fps))
        mask_report.publish(None, planes)
        return io.NodeOutput(planes, picture, report, ui=ui.PreviewImage(picture, cls=cls))
