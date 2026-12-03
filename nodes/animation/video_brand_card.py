"""A logo, headline and smaller line drawn on a clip's opening or ending, or added as a bumper."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log
from ...modules.data import paths
from ...modules.image import burn_in, draw
from ...modules.io import picker
from ...modules.media import subtitles
from ...modules.util import easing

logger = log.get_logger("nodes.video_brand_card")

NODE_NAME = "Video Brand Card"

#: Where the card sits.
PLACEMENTS = ("lower third", "upper third", "centre", "full frame")

#: Which frames carry the card.
TIMINGS = ("over the ending", "over the opening", "after the clip", "before the clip")

#: Smaller line's size as a share of the headline's.
LINE_SCALE = 0.62

#: Smaller line's strength as a share of the headline colour's.
LINE_ALPHA = 0.82

#: Tallest a logo is drawn, as a share of the frame height.
LOGO_HEIGHT = 0.5


def _logo(logo, logo_mask, key: str, wide: int, tall: int):
    """The logo cut out and sized to ``wide`` pixels, no taller than ``tall``, or None."""
    import torch.nn.functional as functional

    if logo is None or int(logo.shape[0]) == 0:
        return None
    picture = logo[0]
    mask = None
    if logo_mask is not None and int(logo_mask.shape[0]):
        mask = logo_mask[0].float()
        if tuple(mask.shape) != tuple(picture.shape[:2]):
            mask = functional.interpolate(mask[None, None], size=tuple(picture.shape[:2]), mode="bilinear")[0, 0]
    color, cover = burn_in.unmatte(picture, key, mask)
    rows, cols = int(cover.shape[0]), int(cover.shape[1])
    scale = min(wide / cols, tall / rows)
    size = (max(1, round(rows * scale)), max(1, round(cols * scale)))
    color = functional.interpolate(color.permute(2, 0, 1)[None], size=size, mode="bicubic", antialias=True)[0]
    cover = functional.interpolate(cover[None, None], size=size, mode="bicubic", antialias=True)[0, 0].clamp(0.0, 1.0)
    return color.permute(1, 2, 0).clamp(0.0, 1.0).minimum(cover.unsqueeze(-1)), cover


def _silence(audio, before: float, after: float):
    """The sound with seconds of silence added at either end; None stays None."""
    import torch

    if audio is None or (before <= 0.0 and after <= 0.0):
        return audio
    waveform = audio["waveform"]
    rate = int(audio["sample_rate"])
    parts = []
    if before > 0.0:
        parts.append(torch.zeros((*waveform.shape[:-1], round(before * rate)), dtype=waveform.dtype, device=waveform.device))
    parts.append(waveform)
    if after > 0.0:
        parts.append(torch.zeros((*waveform.shape[:-1], round(after * rate)), dtype=waveform.dtype, device=waveform.device))
    return {**audio, "waveform": torch.cat(parts, dim=-1)}


class VideoBrandCard(io.ComfyNode):
    """Draw a logo, a headline and a smaller line on a clip, or add them as a bumper."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASVideoBrandCard",
            display_name=NODE_NAME,
            search_aliases=[
                "WASVideoBrandCard", NODE_NAME,
                "bumper",
                "end card",
                "end slate",
                "logo lockup",
                "logo sting",
                "tagline",
                "call to action",
                "title card",
            ],
            category="WAS Suite/Animation",
            description=(
                "Draw a brand card of a logo, a headline and a smaller line on a clip: over its closing "
                "or opening frames with the picture still showing, or as a full-frame bumper added before "
                "or after it. The card fades or cuts in, and wired audio gains matching silence."
            ),
            inputs=[
                io.Image.Input("images", tooltip="The frames to draw on, in playback order, frame 0 at 0 seconds."),
                io.Float.Input(
                    "fps",
                    default=0.0,
                    min=0.0,
                    max=1000.0,
                    step=0.001,
                    tooltip=(
                        "The clip's frame rate: 23.976, 24, 25. Sets how many frames duration and "
                        "transition last. Wire Video Metadata's fps; 0 = not set, refused."
                    ),
                ),
                io.String.Input(
                    "headline",
                    default="",
                    tooltip="The bold line under the logo: `Taste the sun.` Empty leaves it out.",
                ),
                io.String.Input(
                    "subline",
                    default="",
                    tooltip="The smaller line under the headline: `In stores now.` Empty leaves it out.",
                ),
                io.Combo.Input(
                    "placement",
                    options=list(PLACEMENTS),
                    default="lower third",
                    tooltip=(
                        "`lower third`, `upper third`, `centre` = a rounded panel fitted to its content, "
                        "the picture showing around it; `full frame` = the panel covers the frame, a bumper."
                    ),
                ),
                io.Combo.Input(
                    "timing",
                    options=list(TIMINGS),
                    default="over the ending",
                    tooltip=(
                        "`over the ending`, `over the opening` = drawn on the clip's own last or first "
                        "frames; `after the clip`, `before the clip` = frames added, holding the last or "
                        "first frame under the card."
                    ),
                ),
                io.Float.Input(
                    "duration",
                    default=2.0,
                    min=0.0,
                    max=3600.0,
                    step=0.01,
                    tooltip=(
                        "Seconds the card holds: 2 = 48 frames at 24 fps. `before the clip` and "
                        "`after the clip` add this many seconds to the clip; 0 = no card."
                    ),
                ),
                io.Float.Input(
                    "transition",
                    default=0.5,
                    min=0.0,
                    max=10.0,
                    step=0.01,
                    tooltip="Seconds the card takes to fade in or out against the moving picture: 0.5 = a brisk dissolve; 0 = a cut.",
                ),
                picker.path_input(io.Combo.Input(
                    "font",
                    options=list(paths.font_names()),
                    default=draw.DEFAULT_FONT,
                    tooltip=(
                        "Typeface, from the same menu as Image Draw Text. The headline uses the face's "
                        "Bold file where one exists."
                    ),
                )),
                io.Float.Input(
                    "size",
                    default=4.0,
                    min=1.0,
                    max=20.0,
                    step=0.1,
                    tooltip="Headline size as percent of the frame height: 4 = 43 px at 1080p. The smaller line is 62% of it.",
                ),
                io.Float.Input(
                    "logo_size",
                    default=40.0,
                    min=5.0,
                    max=100.0,
                    step=0.5,
                    tooltip=(
                        "Logo width as percent of the frame width, its empty border trimmed first: "
                        "40 = a clear mark in a panel; 70 = fills a bumper. Held to half the frame height."
                    ),
                ),
                io.Combo.Input(
                    "logo_key",
                    options=list(burn_in.CARD_KEYS),
                    default="white background",
                    tooltip=(
                        "How a logo with no mask is cut out: `white background` = white drops away; "
                        "`black background` = black drops away; `none` = the whole picture is laid down."
                    ),
                ),
                io.String.Input(
                    "text_color",
                    default="#111111",
                    advanced=True,
                    tooltip="Headline colour; the smaller line is drawn in it at 82%: #111111, #14532D, #FFFFFF.",
                ),
                io.String.Input(
                    "panel_color",
                    default="#FFFFFFEB",
                    advanced=True,
                    tooltip=(
                        "Panel colour, #RRGGBBAA for its strength: #FFFFFFEB = white at 92%; "
                        "#FFFFFFFF = solid white; #101318E0 = near black; #00000000 = no panel."
                    ),
                ),
                io.Float.Input(
                    "offset",
                    default=8.0,
                    min=0.0,
                    max=90.0,
                    step=0.5,
                    advanced=True,
                    tooltip=(
                        "Distance from the top or bottom frame edge to the panel, as percent of the "
                        "frame height: 8 = above a phone's controls. Read by `lower third` and `upper third`."
                    ),
                ),
                io.Float.Input(
                    "safe_margin",
                    default=5.0,
                    min=0.0,
                    max=25.0,
                    step=0.5,
                    advanced=True,
                    tooltip="Space kept clear at every edge, as percent of the frame: 5 = EBU R95 graphics safe; 10 = title safe.",
                ),
                io.Image.Input(
                    "logo",
                    optional=True,
                    tooltip="The logo picture, drawn above the lines. Leave empty for text alone.",
                ),
                io.Mask.Input(
                    "logo_mask",
                    optional=True,
                    tooltip="The logo's own coverage, white where it shows. Used in place of logo_key.",
                ),
                io.Audio.Input(
                    "audio",
                    optional=True,
                    tooltip="The clip's sound. `before the clip` and `after the clip` add silence to match the frames added.",
                ),
            ],
            outputs=[
                io.Image.Output(
                    display_name="images",
                    tooltip="The frames with the card drawn on. `before the clip` and `after the clip` add duration's frames.",
                ),
                io.Audio.Output(
                    display_name="audio",
                    tooltip="The sound, silent where frames were added. Empty when no audio is wired.",
                ),
                io.Image.Output(
                    display_name="still",
                    tooltip="One frame with the card fully shown.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls,
        images,
        fps=0.0,
        headline="",
        subline="",
        placement="lower third",
        timing="over the ending",
        duration=2.0,
        transition=0.5,
        font=draw.DEFAULT_FONT,
        size=4.0,
        logo_size=40.0,
        logo_key="white background",
        text_color="#111111",
        panel_color="#FFFFFFEB",
        offset=8.0,
        safe_margin=5.0,
        logo=None,
        logo_mask=None,
        audio=None,
    ) -> io.NodeOutput:
        """Draw the card on the frames its timing covers.

        Raises:
            ValueError: fps is not set, the batch is empty, there is nothing to draw, or a menu
                value is not one the node offers.
        """
        from ...modules.image import scratch
        from ...modules.interface import preview, run_result
        from ...modules.media import clip as clips

        rate = subtitles.clip_rate(fps, NODE_NAME)
        if images is None or int(images.shape[0]) == 0:
            raise ValueError(f"{NODE_NAME} was handed an empty frame batch. Wire in the clip's frames.")
        for label, value, options in (
            ("placement", placement, PLACEMENTS), ("timing", timing, TIMINGS), ("logo_key", logo_key, burn_in.CARD_KEYS),
        ):
            if value not in options:
                raise ValueError(f"{NODE_NAME} has no {label} {value!r}. Choose one of: {', '.join(options)}.")
        headline = " ".join(str(headline or "").split())[:200]
        subline = " ".join(str(subline or "").split())[:200]
        if logo is None and not headline and not subline:
            raise ValueError(f"{NODE_NAME} has nothing to show. Wire a logo, or type a headline or a subline.")

        count, height, width = (int(side) for side in images.shape[:3])
        full = placement == "full frame"
        margin_x = round(width * float(safe_margin) / 100.0)
        margin_y = round(height * float(safe_margin) / 100.0)
        reach = max(margin_y, round(height * float(offset) / 100.0))
        room = max(8, width - 2 * margin_x)
        fonts = burn_in.Fonts(font)
        fill = draw.parse_color(text_color, (17, 17, 17, 255))
        line_fill = fill[:3] + (round(fill[3] * LINE_ALPHA),)
        back = draw.parse_color(panel_color, (255, 255, 255, 235))

        wanted = max(burn_in.MIN_SIZE, round(float(size) / 100.0 * height))
        pixels = wanted
        while True:
            head_set = burn_in.Typesetter(fonts, pixels)
            line_set = burn_in.Typesetter(fonts, max(burn_in.MIN_SIZE, round(pixels * LINE_SCALE)))
            inner = room - 2 * round(0.9 * pixels)
            need = max(
                head_set.width([(character, (True, False, False, None)) for character in headline]) if headline else 0.0,
                line_set.width([(character, (False, False, False, None)) for character in subline]) if subline else 0.0,
            )
            if need <= inner or pixels <= burn_in.MIN_SIZE:
                break
            pixels = max(burn_in.MIN_SIZE, int(pixels * inner / need))
        art = _logo(
            logo, logo_mask, logo_key,
            max(8, min(inner, round(width * float(logo_size) / 100.0))), max(8, round(height * LOGO_HEIGHT)),
        )
        card = burn_in.brand_card(
            art, headline, subline, head_set, line_set, fill, line_fill, back, frame=(width, height) if full else (0, 0),
        )
        x = 0 if full else (width - card.width) // 2
        if full:
            y = 0
        elif placement == "lower third":
            y = max(0, height - reach - card.height)
        elif placement == "upper third":
            y = min(reach, max(0, height - card.height))
        else:
            y = max(0, (height - card.height) // 2)

        hold = subtitles.fade_frames(duration, rate)
        if not hold:
            run_result.publish(summary="duration is 0: the clip passes through unchanged")
            return io.NodeOutput(images, audio, images[:1])
        ramp = min(count, subtitles.fade_frames(transition, rate))
        added = hold if timing in ("after the clip", "before the clip") else 0
        total = count + added
        out = scratch.allocate(
            (total, *images.shape[1:]), dtype=images.dtype, node=NODE_NAME,
            advice="Passing fewer or smaller frames also fits it.",
        )
        if timing == "before the clip":
            out[:added] = images[0]
            out[added:].copy_(images)
        else:
            out[:count].copy_(images)
            if added:
                out[count:] = images[-1]

        def shown(frame: int) -> float:
            if timing == "before the clip":
                return 1.0 if frame < hold else max(0.0, 1.0 - (frame - hold + 1) / (ramp + 1.0))
            if timing == "after the clip":
                return 1.0 if frame >= count else max(0.0, (frame - (count - ramp) + 1) / (ramp + 1.0))
            if timing == "over the opening":
                return min(1.0, max(0.0, (hold - frame) / (ramp + 1.0)))
            return min(1.0, max(0.0, (frame - (count - hold) + 1) / (ramp + 1.0)))

        step = clips.progress(total)
        drawn = 0
        for frame in range(total):
            amount = shown(frame)
            if amount > 0.0:
                burn_in.lay(out[frame], card, x - card.left, y - card.top, easing.ease("ease_in_out_sine", amount))
                drawn += 1
            step(1)

        at = 0 if timing in ("before the clip", "over the opening") else total - 1
        still = out[at:at + 1].clone()
        seconds_added = float(added / rate)
        sound = _silence(
            audio, seconds_added if timing == "before the clip" else 0.0,
            seconds_added if timing == "after the clip" else 0.0,
        )
        preview.publish_output(still)
        run_result.publish(
            summary=f"{placement} {timing}, on {drawn} of {total} frame(s)" + (f", {added} added" if added else ""),
            counts={"frames drawn": drawn, "frames added": added, "transition frames": ramp},
            facts={
                "frame rate": f"{float(rate):.6g} fps",
                "card": f"{card.width}x{card.height} px at x {x}, y {y}",
                "headline size": f"{head_set.size} px" + (", shrunk to fit" if head_set.size < wanted else ""),
                "logo": f"{int(art[1].shape[1])}x{int(art[1].shape[0])} px" if art is not None else "none",
            },
        )
        logger.info("brand card on %d of %d frame(s), %s, %s, %d added", drawn, total, placement, timing, added)
        return io.NodeOutput(out, sound, still)
