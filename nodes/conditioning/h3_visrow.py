"""Picture rows added to any MiniMax H3 conditioning, video or picture."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules.interface import run_result
from ...modules.sampling import h3_visrow

NODE_NAME = "MiniMax H3 VisRow"


class MiniMaxH3VisRow(io.ComfyNode):
    """Add picture rows to a MiniMax H3 conditioning."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASMiniMaxH3VisRow",
            display_name=NODE_NAME,
            search_aliases=[
                "WASMiniMaxH3VisRow", NODE_NAME, "visrow", "vision rows", "minimax h3", "h3 video",
                "picture rows", "blank picture", "clean detail",
            ],
            category="WAS Suite/Conditioning",
            description=(
                "Add vision rows to a MiniMax H3 conditioning, the rows its text encoder writes when it reads "
                "a blank picture or a few seconds of a clip, for cleaner detail and motion in video and "
                "pictures. Rows already held from reference pictures count toward the strength."
            ),
            inputs=[
                io.Conditioning.Input("conditioning", tooltip="A MiniMax H3 conditioning, video or picture."),
                io.Clip.Input(
                    "clip", tooltip="The MiniMax H3 text encoder that wrote the conditioning, from Load CLIP with type minimax."
                ),
                io.Float.Input(
                    "strength", default=1.0, min=0.0, max=8.0, step=0.05,
                    tooltip=(
                        "Picture rows wanted in the prompt, in pictures' worth, rows already held counted: "
                        "`1` = default, 1026 rows; `4` = 4104; `0` = none added."
                    ),
                ),
                io.Combo.Input(
                    "placement", options=list(h3_visrow.PLACEMENTS), default=h3_visrow.AFTER, advanced=True,
                    tooltip="`after prompt` = default, the rows follow the prompt; `before prompt` = ahead of it, after any references.",
                ),
                io.Image.Input(
                    "video", optional=True,
                    tooltip=(
                        "Optional frames of a clip at 24 fps. Wired, the rows are the ones the encoder writes reading "
                        "its first video_seconds as a video, in order, and strength is how many times they are added: "
                        "`1` = once."
                    ),
                ),
                io.Float.Input(
                    "video_seconds", default=2.0, min=1.0, max=30.0, step=0.5, advanced=True,
                    tooltip="Seconds of the wired video read for its rows, at 2 frames a second: `2` = default, four frames.",
                ),
            ],
            outputs=[
                io.Conditioning.Output(display_name="conditioning", tooltip="The conditioning with its picture rows."),
            ],
        )

    @classmethod
    def execute(cls, conditioning, clip, strength=1.0, placement=h3_visrow.AFTER, video=None,
                video_seconds=2.0) -> io.NodeOutput:
        """Add the picture rows, or the rows of a clip read as video.

        Raises:
            ValueError: The placement is unknown, the video holds no frames, or the text encoder is not MiniMax H3's.
        """
        if placement not in h3_visrow.PLACEMENTS:
            raise ValueError(f"{NODE_NAME} has no placement {placement!r}. Choose {' or '.join(h3_visrow.PLACEMENTS)}.")
        held = h3_visrow.held_rows(conditioning)
        if video is not None:
            block = h3_visrow.video_rows(clip, video, video_seconds)
            repeats = max(0, int(round(float(strength))))
            conditioning = h3_visrow.add_block(conditioning, block, repeats, placement)
            added = int(block.shape[1]) * repeats
            run_result.publish(
                summary=f"{added} video rows added from {float(video_seconds):g} s of the clip, {repeats} time(s)",
                counts={"video rows added": added, "vision rows held": held},
            )
            return io.NodeOutput(conditioning)
        count = h3_visrow.row_count(strength, held)
        if count:
            conditioning = h3_visrow.add_rows(conditioning, h3_visrow.picture_row(clip), count, placement)
        run_result.publish(
            summary=f"{count} picture rows added" + (f", {held} already held" if held else ""),
            counts={"picture rows added": count, "vision rows held": held},
        )
        return io.NodeOutput(conditioning)
