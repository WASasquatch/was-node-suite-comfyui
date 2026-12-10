"""Key one colour out of a clip and recolour it, make it transparent, or put a background behind it."""

from __future__ import annotations

from comfy_api.latest import io

from ...modules import log
from ...modules.image import color_key

logger = log.get_logger("nodes.video_color_key")

NODE_NAME = "Video Color Key"

#: What both sides of the comparison on the node are written under in the temp folder.
PREFIX = "was.color_key"

#: Side, in pixels, of one square of the checkerboard transparency is previewed against.
CHECKER = 16

#: The two greys of that checkerboard, as picture codes.
CHECKER_LIGHT = 0.62
CHECKER_DARK = 0.38

#: Gaussian sigma, in frames, a tracked key is smoothed over.
TRACK_SMOOTH = 2.0


def _colour(text: str, name: str) -> tuple[float, float, float]:
    """A widget's colour as picture codes, or a refusal naming the widget."""
    from ...modules.image import draw

    value = (text or "").strip()
    parsed = draw.parse_color(value, None) if value else None
    if parsed is None:
        raise ValueError(
            f"{NODE_NAME} could not read {name} {text!r} as a colour. Use a hex colour such as "
            f"#00FF00, or a name such as green."
        )
    return tuple(channel / 255.0 for channel in parsed[:3])


class VideoColorKey(io.ComfyNode):
    """Find a colour in a clip and recolour it, cut it out, or replace it, frame by frame."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WASVideoColorKey",
            display_name=NODE_NAME,
            search_aliases=[
                "WASVideoColorKey", NODE_NAME,
                "chroma key",
                "green screen",
                "keyed recolor",
                "replace color",
                "color replace video",
                "transparent video",
            ],
            category="WAS Suite/Animation",
            is_output_node=True,
            description=(
                "Find one colour in a clip, with its shadows and highlights, and recolour it "
                "keeping its shading, cut it out to transparency, or put a background behind "
                "it. For effects a model will not draw, such as blood: generate them in a "
                "stand-in colour like green and recolour them here."
            ),
            inputs=[
                io.Video.Input("video", tooltip="The clip holding the colour to key."),
                io.Combo.Input(
                    "mode",
                    options=list(color_key.MODES),
                    default="recolor",
                    tooltip=(
                        "`recolor` = keyed area turns replace_color, keeping its shading and "
                        "texture; `transparent` = keyed area becomes see-through, for a WebM, "
                        "ProRes, WebP or GIF; `background` = background, or replace_color, "
                        "shows through."
                    ),
                ),
                io.Combo.Input(
                    "detect",
                    options=list(color_key.DETECTS),
                    default="near key_color",
                    tooltip=(
                        "`near key_color` = finds the clip's own shade of key_color, so plain "
                        "#00FF00 locks onto the green actually on screen; `exact key_color` = "
                        "keys key_color as typed; `dominant color` = keys the clip's strongest "
                        "colour, ignoring key_color."
                    ),
                ),
                io.String.Input(
                    "key_color",
                    default="#00FF00",
                    tooltip="The colour to key, as hex or a name: `#00FF00` or `green`, `#0000FF` or `blue`.",
                ),
                io.String.Input(
                    "replace_color",
                    default="#8A0303",
                    tooltip=(
                        "What the keyed colour becomes in `recolor`, and the backdrop in "
                        "`background` with no picture wired. `#8A0303` = blood red; `#000000` = "
                        "black."
                    ),
                ),
                io.Float.Input(
                    "hue_range",
                    default=0.0,
                    min=0.0,
                    max=90.0,
                    step=1.0,
                    tooltip=(
                        "Degrees of hue either side of the key that still key: 0 = measured "
                        "from the clip, out to where the next colour starts, so a red key stops "
                        "short of skin; 10 = that hue only; 30 = a broad family."
                    ),
                ),
                io.Float.Input(
                    "tone_range",
                    default=0.5,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=(
                        "Which tones of the key's hue key: 0 = the exact shade only; 0.5 = its "
                        "shadows, highlights and weaker tints; 1 = every lightness and strength "
                        "of that hue."
                    ),
                ),
                io.Float.Input(
                    "softness",
                    default=0.3,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    tooltip=(
                        "How gradually keyed meets kept: 0 = hard cut; 0.3 = default; 1 = wide "
                        "blend, for smoke, motion blur and translucent edges."
                    ),
                ),
                io.Image.Input(
                    "background",
                    optional=True,
                    tooltip=(
                        "Picture or clip shown through the key in `background` mode, scaled to "
                        "cover the frame. A clip shorter than the video holds its last frame."
                    ),
                ),
                io.Boolean.Input(
                    "track_key",
                    default=True,
                    advanced=True,
                    tooltip=(
                        "`true` = the key follows the colour as lighting or the model drifts it "
                        "through the clip; `false` = one key for every frame."
                    ),
                ),
                io.Int.Input(
                    "temporal_smooth",
                    default=2,
                    min=0,
                    max=8,
                    advanced=True,
                    tooltip=(
                        "Frames either side the matte is steadied over, where the picture holds "
                        "still: 0 = each frame alone; 2 = default, stops edge flicker; 6 = "
                        "noisy footage."
                    ),
                ),
                io.Int.Input(
                    "clean",
                    default=1,
                    min=0,
                    max=32,
                    advanced=True,
                    tooltip=(
                        "Pixels of specks removed and pinholes filled in the matte: 0 = none; "
                        "1 = default; 4 = grainy or compressed footage."
                    ),
                ),
                io.Int.Input(
                    "grow",
                    default=0,
                    min=-64,
                    max=64,
                    advanced=True,
                    tooltip="Pixels the keyed area is widened by: -2 = keeps more of the edge; 0 = as found; 2 = takes in a fringe.",
                ),
                io.Float.Input(
                    "feather",
                    default=1.0,
                    min=0.0,
                    max=64.0,
                    step=0.5,
                    advanced=True,
                    tooltip="Blur of the matte's edge in pixels: 0 = none; 1 = default; 4 = soft.",
                ),
                io.Boolean.Input(
                    "refine_edges",
                    default=True,
                    advanced=True,
                    tooltip=(
                        "`true` = the matte's edges are fitted to the picture's own edges, for "
                        "hair and fine detail; `false` = edges as the colour match drew them."
                    ),
                ),
                io.Float.Input(
                    "despill",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.01,
                    advanced=True,
                    tooltip=(
                        "How much of the key's cast is taken off what stays: 0 = none; 1 = a "
                        "green screen's glow gone from skin and hair. In `recolor` it reaches "
                        "only the edges around the keyed area."
                    ),
                ),
            ],
            outputs=[
                io.Video.Output(
                    display_name="video",
                    tooltip=(
                        "The keyed clip, same length, rate and audio. In `transparent` it "
                        "carries an alpha channel for Save Video with VP90, PRORES or FFV1."
                    ),
                ),
                io.Image.Output(
                    display_name="images",
                    tooltip=(
                        "The keyed frames. In `transparent` they are RGBA, for Fast Save "
                        "Animated WEBP, Save Animated GIF or Image Save as PNG."
                    ),
                ),
                io.Mask.Output(
                    display_name="matte",
                    tooltip="White where the key colour was found, one mask per frame.",
                ),
                io.String.Output(
                    display_name="key_color",
                    tooltip="The key colour found, as hex, averaged over the clip: `#3FB24A`.",
                ),
            ],
        )

    @classmethod
    def execute(
        cls, video, mode="recolor", detect="near key_color", key_color="#00FF00",
        replace_color="#8A0303", hue_range=0.0, tone_range=0.5, softness=0.3, background=None,
        track_key=True, temporal_smooth=2, clean=1, grow=0, feather=1.0, refine_edges=True,
        despill=1.0,
    ) -> io.NodeOutput:
        """Key the clip and replace the keyed colour.

        Raises:
            ValueError: A colour widget holds no colour, the mode or detect option is unknown,
                key_color is grey, or the clip holds no colour to key.
            MemoryError: Neither free memory nor a scratch drive can hold the result.
        """
        import torch

        import comfy.model_management

        from ...modules.image import scratch
        from ...modules.interface import run_result
        from ...modules.media import clip as clips

        if mode not in color_key.MODES:
            raise ValueError(f"{NODE_NAME} mode must be one of {', '.join(color_key.MODES)}, not {mode!r}.")
        if detect not in color_key.DETECTS:
            raise ValueError(f"{NODE_NAME} detect must be one of {', '.join(color_key.DETECTS)}, not {detect!r}.")
        hint = color_key.lab_of_code(_colour(key_color, "key_color")) if detect != "dominant color" \
            else color_key.lab_of_code((0.0, 1.0, 0.0))
        target = color_key.lab_of_code(_colour(replace_color, "replace_color"))

        source = clips.open_clip(video, NODE_NAME)
        frames = source.frames
        count, height, width = (int(v) for v in frames.shape[:3])
        device = comfy.model_management.get_torch_device()
        step = clips.progress(3 * count + 1)

        def floats(batch):
            batch = batch[..., :3].to(device)
            return batch.float() / 255.0 if batch.dtype == torch.uint8 else batch.float()

        key = color_key.detect_key(frames, detect, hint, device)
        if hue_range > 0:
            below = above = float(hue_range)
        else:
            below, above = color_key.measure_hue_range(frames, key, device)
        settings = color_key.KeySettings(below, above, float(tone_range), float(softness))
        step(1)
        if track_key and count > 1:
            keys = color_key.track_keys(frames, key, settings, TRACK_SMOOTH, device, step)
        else:
            keys = key.view(1, 3).expand(count, 3).clone()
            step(count)

        advice = "A shorter clip also fits it."
        raw_mattes = scratch.allocate((count, height, width), torch.float32, NODE_NAME, advice)
        for index in range(count):
            lab = color_key.frame_lab(floats(frames[index]))
            raw_mattes[index] = color_key.key_matte(lab, keys[index].to(device), settings).cpu()
            step(1)

        transparent = mode == "transparent"
        channels = 4 if transparent else 3
        out = scratch.allocate((count, height, width, channels), torch.float32, NODE_NAME, advice)
        mattes = scratch.allocate((count, height, width), torch.float32, NODE_NAME, advice)
        target_device = target.to(device)
        radius = int(temporal_smooth)
        held_background = None
        for index in range(count):
            frame = floats(frames[index])
            first, stop = max(0, index - radius), min(count, index + radius + 1)
            if radius > 0 and stop - first > 1:
                weights = color_key.temporal_weights(floats(frames[first:stop]), index - first, radius)
                matte = (weights * raw_mattes[first:stop].to(device)).sum(dim=0)
            else:
                matte = raw_mattes[index].to(device)
            lightness = color_key.frame_lab(frame)[..., 0]
            matte = color_key.refine_matte(matte, lightness, int(clean), int(grow), bool(refine_edges), float(feather))

            behind = None
            if mode == "background" and background is not None:
                pick = min(index, int(background.shape[0]) - 1)
                if held_background is None or int(background.shape[0]) > 1:
                    held_background = _cover(background[pick], height, width, device)
                behind = held_background
            result = color_key.replace(
                frame, matte, keys[index].to(device), mode, target_device, float(despill), behind,
            )
            if transparent and source.alpha is not None:
                result[..., 3] *= source.alpha[index].reshape(height, width).to(device, torch.float32)
            out[index] = result.to(out.dtype).cpu()
            mattes[index] = matte.cpu()
            step(1)

        if transparent:
            shown = clips.rebuild(source, out[..., :3], alpha=out[..., 3:4])
            preview = clips.rebuild(source, _checkered(out, NODE_NAME, advice))
        else:
            shown = clips.rebuild(source, out, alpha=source.alpha)
            preview = shown

        found = color_key.hex_of_lab(keys.mean(dim=0))
        coverage = float(mattes.mean())
        first_hex, last_hex = color_key.hex_of_lab(keys[0]), color_key.hex_of_lab(keys[-1])
        facts = {
            "key found": found if first_hex == last_hex else f"{found}, {first_hex} on the first frame to {last_hex} on the last",
            "hue range": (
                f"{below:g} degrees below, {above:g} above, measured" if hue_range <= 0
                else f"{below:g} degrees either side"
            ),
            "mode": mode,
            "detect": detect,
        }
        if mode == "recolor" or (mode == "background" and background is None):
            facts["replaced with"] = color_key.hex_of_lab(target)
        run_result.publish(
            status=run_result.OK if coverage > 0 else run_result.WARNING,
            summary=(
                f"keyed {100.0 * coverage:.1f}% of {count} frame(s) on {found}" if coverage > 0
                else f"nothing keyed: no pixel within the ranges of {found}; widen hue_range or tone_range"
            ),
            counts={"frames": count, "keyed %": round(100.0 * coverage, 2)},
            facts=facts,
        )
        logger.info("keyed %.1f%% of %d frame(s) on %s, hue %g below and %g above, %s", 100.0 * coverage, count, found, below, above, mode)
        return io.NodeOutput(shown, out, mattes, found, ui=clips.compare(video, preview, PREFIX))


def _cover(picture, height: int, width: int, device):
    """A picture scaled to cover ``height`` by ``width`` and centre-cropped, as float codes."""
    import torch
    import torch.nn.functional as F

    plane = picture[..., :3].to(device, torch.float32).permute(2, 0, 1)[None]
    source_height, source_width = plane.shape[-2:]
    scale = max(height / source_height, width / source_width)
    size = (max(height, round(source_height * scale)), max(width, round(source_width * scale)))
    if size != (source_height, source_width):
        plane = F.interpolate(plane, size=size, mode="bilinear", align_corners=False, antialias=True)
    top, left = (size[0] - height) // 2, (size[1] - width) // 2
    return plane[0, :, top:top + height, left:left + width].permute(1, 2, 0).clamp(min=0.0)


def _checkered(rgba, node: str, advice: str):
    """RGBA frames laid over a grey checkerboard, as RGB, for the comparison."""
    import torch

    from ...modules.image import scratch

    count, height, width = (int(v) for v in rgba.shape[:3])
    rows = (torch.arange(height) // CHECKER).view(-1, 1)
    columns = (torch.arange(width) // CHECKER).view(1, -1)
    board = torch.where((rows + columns) % 2 == 0, CHECKER_LIGHT, CHECKER_DARK).to(torch.float32)[..., None]
    shown = scratch.allocate((count, height, width, 3), torch.float32, node, advice)
    for index in range(count):
        alpha = rgba[index, ..., 3:4]
        shown[index] = rgba[index, ..., :3] * alpha + board * (1.0 - alpha)
    return shown
