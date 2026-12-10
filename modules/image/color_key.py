"""Colour keying for clips: the key colour, its matte, and its replacement.

Frames are ``(frames, height, width, 3)`` picture codes in ``[0, 1]``. Colours are Oklab of
linear light. A matte is 1 on the key.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from . import raw
from .develop import from_oklab, smoothstep, to_oklab

__all__ = [
    "KeySettings",
    "MODES",
    "DETECTS",
    "code_of_lab",
    "detect_key",
    "frame_lab",
    "hex_of_lab",
    "key_matte",
    "measure_hue_range",
    "lab_of_code",
    "refine_matte",
    "replace",
    "temporal_weights",
    "track_keys",
]

#: What the keyed colour becomes.
MODES = ("recolor", "transparent", "background")

#: How the key colour is found.
DETECTS = ("near key_color", "exact key_color", "dominant color")

#: Oklab chroma below which a pixel is grey and never keys.
MIN_CHROMA = 0.03

#: Long side, in pixels, frames are scaled to for finding and tracking the key.
ANALYSIS_SIDE = 256

#: Frames sampled, evenly through the clip, when finding the key.
DETECT_FRAMES = 24

#: Hue histogram bins over the full circle.
HUE_BINS = 90

#: Half-width, in degrees, of the hue window searched around a ``near`` key colour.
SEARCH_DEGREES = 45.0

#: Half-width, in degrees, of the hue band around the histogram peak the key is read from.
CORE_DEGREES = 12.0

#: Share of a frame's analysis pixels the key must cover to be tracked on that frame.
TRACK_SHARE = 0.001

#: Furthest a tracked key's hue may move from the starting key, as a share of the narrower hue side.
TRACK_HUE_SHARE = 0.5

#: Furthest a tracked key's lightness may move from the starting key, in Oklab L.
TRACK_LIGHTNESS = 0.25

#: Picture-code difference at which a neighbouring frame's matte stops counting.
TEMPORAL_COLOUR = 0.05

#: Chroma bisection steps when bringing a recoloured pixel inside the sRGB gamut.
GAMUT_STEPS = 10


#: Narrowest and widest a measured hue range may be on one side, in degrees.
MEASURED_DEGREES = (6.0, 60.0)

#: Share of the key's peak below which the hue histogram counts as empty.
FAMILY_FLOOR = 0.08

#: Rise over the lowest bin passed that marks the next colour family.
FAMILY_RISE = 1.15


@dataclass(frozen=True)
class KeySettings:
    """How tightly a matte follows the key colour.

    Attributes:
        hue_below: Degrees of hue below the key's that still key; the matte is 0 beyond.
        hue_above: Degrees of hue above the key's that still key; the matte is 0 beyond.
        tone_range: 0 = only the key's own shade; 1 = every lightness and strength of its hue.
        softness: 0 = hard edges between keyed and kept; 1 = wide, gradual ones.
    """

    hue_below: float = 30.0
    hue_above: float = 30.0
    tone_range: float = 0.5
    softness: float = 0.3


def lab_of_code(rgb) -> torch.Tensor:
    """Oklab of one picture-code colour.

    Args:
        rgb: ``(red, green, blue)`` in ``[0, 1]``.

    Returns:
        A ``(3,)`` float32 tensor.
    """
    code = torch.tensor([[[[float(value) for value in rgb[:3]]]]], dtype=torch.float32)
    return to_oklab(raw.linearise(code))[0, 0, 0]


def code_of_lab(lab: torch.Tensor) -> tuple[float, float, float]:
    """The picture-code colour of an Oklab colour, held inside the gamut.

    Args:
        lab: ``(3,)`` Oklab.

    Returns:
        ``(red, green, blue)`` in ``[0, 1]``.
    """
    mapped = _into_gamut(lab.detach().float().cpu().view(1, 1, 1, 3))
    code = raw.encode(from_oklab(mapped)).clamp(0.0, 1.0)[0, 0, 0]
    return tuple(float(value) for value in code)


def hex_of_lab(lab: torch.Tensor) -> str:
    """``#RRGGBB`` of an Oklab colour."""
    return "#" + "".join(f"{round(value * 255.0):02X}" for value in code_of_lab(lab))


def frame_lab(frames: torch.Tensor) -> torch.Tensor:
    """Oklab of picture codes.

    Args:
        frames: ``(..., height, width, 3+)`` codes, uint8 or float.

    Returns:
        ``(..., height, width, 3)`` float32 Oklab.
    """
    codes = frames[..., :3]
    codes = codes.float() / 255.0 if codes.dtype == torch.uint8 else codes.float()
    return to_oklab(raw.linearise(codes))


def _small(frame: torch.Tensor, device) -> torch.Tensor:
    """One frame scaled to :data:`ANALYSIS_SIDE` on its long side, as Oklab ``(height, width, 3)``."""
    codes = frame[..., :3].to(device)
    codes = codes.float() / 255.0 if codes.dtype == torch.uint8 else codes.float()
    height, width = codes.shape[:2]
    scale = ANALYSIS_SIDE / max(height, width)
    if scale < 1.0:
        size = (max(1, round(height * scale)), max(1, round(width * scale)))
        codes = F.interpolate(codes.permute(2, 0, 1)[None], size=size, mode="area")[0].permute(1, 2, 0)
    return to_oklab(raw.linearise(codes))


def _hue(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hue angle in radians, ``-pi`` to ``pi``."""
    return torch.atan2(b, a)


def _hue_gap(first: torch.Tensor, second) -> torch.Tensor:
    """Absolute angle between two hues, 0 to ``pi``."""
    gap = torch.remainder(first - second + math.pi, 2.0 * math.pi) - math.pi
    return gap.abs()


def _core_key(pixels: torch.Tensor, hue: float) -> torch.Tensor:
    """The key colour read from the strongest half of the pixels within :data:`CORE_DEGREES` of a hue.

    Args:
        pixels: ``(count, 3)`` Oklab, every one coloured.
        hue: Centre hue in radians.

    Returns:
        ``(3,)`` Oklab, each axis a median.
    """
    chroma = torch.hypot(pixels[:, 1], pixels[:, 2])
    near = _hue_gap(_hue(pixels[:, 1], pixels[:, 2]), hue) <= math.radians(CORE_DEGREES)
    core = pixels[near]
    if core.shape[0] == 0:
        core = pixels
        chroma_core = chroma
    else:
        chroma_core = chroma[near]
    strong = core[chroma_core >= chroma_core.median()]
    if strong.shape[0] == 0:
        strong = core
    return strong.median(dim=0).values


def detect_key(frames, detect: str, hint: torch.Tensor, device) -> torch.Tensor:
    """Find the key colour in a clip.

    Args:
        frames: ``(frames, height, width, channels)`` picture codes.
        detect: One of :data:`DETECTS`.
        hint: ``(3,)`` Oklab of the colour typed on the node.
        device: Where the analysis runs.

    Returns:
        ``(3,)`` Oklab on the CPU.

    Raises:
        ValueError: The typed colour is grey, or the clip holds no colour near it, or no
            coloured pixel at all.
    """
    hint_chroma = float(torch.hypot(hint[1], hint[2]))
    if detect != "dominant color" and hint_chroma < MIN_CHROMA:
        raise ValueError(
            f"key_color is a grey (Oklab chroma {hint_chroma:.3f}), and a key needs a colour to "
            f"find. Type a coloured key_color such as #00FF00, or set detect to 'dominant color'."
        )
    if detect == "exact key_color":
        return hint.float().cpu().clone()

    pixels, chroma, hue = _coloured(frames, device)
    keep = torch.ones_like(chroma, dtype=torch.bool)
    if detect == "near key_color":
        keep = _hue_gap(hue, float(_hue(hint[1], hint[2]))) <= math.radians(SEARCH_DEGREES)
    if int(keep.sum()) == 0:
        if detect == "near key_color":
            raise ValueError(
                f"The clip holds no colour within {SEARCH_DEGREES:g} degrees of hue of "
                f"key_color {hex_of_lab(hint)}. Pick a key_color closer to the one on screen, "
                f"or set detect to 'dominant color'."
            )
        raise ValueError(
            "The clip holds no coloured pixels to key: every one is grey. Connect a clip with "
            "a coloured area, or set detect to 'exact key_color'."
        )
    pixels, chroma, hue = pixels[keep], chroma[keep], hue[keep]
    peak = int(_hue_histogram(chroma, hue).argmax())
    centre = (peak + 0.5) / HUE_BINS * 2.0 * math.pi - math.pi
    return _core_key(pixels, centre).float().cpu()


def _coloured(frames, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Oklab, chroma and hue of the coloured pixels of up to :data:`DETECT_FRAMES` sampled frames."""
    count = int(frames.shape[0])
    picks = sorted({round(i * (count - 1) / max(1, DETECT_FRAMES - 1)) for i in range(min(count, DETECT_FRAMES))})
    pixels = torch.cat([_small(frames[index], device).reshape(-1, 3) for index in picks])
    chroma = torch.hypot(pixels[:, 1], pixels[:, 2])
    keep = chroma > 1.5 * MIN_CHROMA
    pixels, chroma = pixels[keep], chroma[keep]
    return pixels, chroma, _hue(pixels[:, 1], pixels[:, 2])


def _hue_histogram(chroma: torch.Tensor, hue: torch.Tensor) -> torch.Tensor:
    """Chroma-weighted hue histogram of :data:`HUE_BINS` bins from ``-pi``, smoothed around the circle."""
    bins = ((hue + math.pi) / (2.0 * math.pi) * HUE_BINS).long().clamp(0, HUE_BINS - 1)
    histogram = torch.bincount(bins, weights=chroma, minlength=HUE_BINS).float()
    for _ in range(2):
        histogram = 0.5 * histogram + 0.25 * (histogram.roll(1) + histogram.roll(-1))
    return histogram


def measure_hue_range(frames, key: torch.Tensor, device) -> tuple[float, float]:
    """Degrees from the key's hue to where the clip's hue histogram empties or meets the next colour.

    Args:
        frames: ``(frames, height, width, channels)`` picture codes.
        key: ``(3,)`` Oklab key.
        device: Where the analysis runs.

    Returns:
        ``(below, above)`` in degrees, each within :data:`MEASURED_DEGREES`.
    """
    pixels, chroma, hue = _coloured(frames, device)
    low, high = MEASURED_DEGREES
    if pixels.shape[0] == 0:
        return high / 2.0, high / 2.0
    histogram = _hue_histogram(chroma, hue).cpu()
    step = 360.0 / HUE_BINS
    start = int(((float(_hue(key[1], key[2])) + math.pi) / (2.0 * math.pi) * HUE_BINS)) % HUE_BINS
    peak = float(histogram[start])
    widths = []
    for direction in (-1, 1):
        lowest = peak
        reach = int(high // step)
        for offset in range(1, reach + 1):
            value = float(histogram[(start + direction * offset) % HUE_BINS])
            if value <= FAMILY_FLOOR * peak:
                reach = offset
                break
            if value > FAMILY_RISE * lowest:
                reach = offset - 1
                break
            lowest = min(lowest, value)
        widths.append(min(high, max(low, reach * step)))
    return widths[0], widths[1]


def key_matte(lab: torch.Tensor, key, settings: KeySettings) -> torch.Tensor:
    """How strongly each pixel is the key colour.

    Args:
        lab: ``(..., 3)`` Oklab.
        key: ``(3,)`` Oklab key, a tensor or a sequence.
        settings: The tolerances.

    Returns:
        ``(...)`` in ``[0, 1]``, 1 where the pixel is the key colour.
    """
    key = torch.as_tensor(key, dtype=lab.dtype, device=lab.device)
    key_chroma = torch.hypot(key[1], key[2]).clamp(min=1e-6)
    along_x, along_y = key[1] / key_chroma, key[2] / key_chroma
    a, b = lab[..., 1], lab[..., 2]
    along = a * along_x + b * along_y
    across = b * along_x - a * along_y

    tone = float(settings.tone_range)
    soft = float(settings.softness)
    angle = torch.atan2(across.abs(), along)
    width = torch.where(
        across >= 0,
        torch.full_like(angle, math.radians(float(settings.hue_above))),
        torch.full_like(angle, math.radians(float(settings.hue_below))),
    )
    hue_soft = torch.minimum(0.6 * width, math.radians(2.0) + 0.6 * soft * width)
    hue_part = 1.0 - ((angle - (width - hue_soft)) / hue_soft.clamp(min=1e-6)).clamp(0.0, 1.0)
    hue_part = hue_part * hue_part * (3.0 - 2.0 * hue_part)

    ratio = along / key_chroma
    chroma_soft = 0.05 + 0.4 * soft
    low = max(float(MIN_CHROMA / key_chroma), 1.0 - (0.15 + 0.8 * tone))
    chroma_part = smoothstep(low - chroma_soft, low, ratio)
    if tone < 1.0:
        high = 1.15 + 2.0 * tone
        chroma_part = chroma_part * (1.0 - smoothstep(high, high + chroma_soft, ratio))

    lightness_soft = 0.02 + 0.15 * soft
    lightness_room = 0.05 + 0.45 * tone
    lightness_part = 1.0 - smoothstep(lightness_room, lightness_room + lightness_soft, (lab[..., 0] - key[0]).abs())

    floor = smoothstep(0.5 * MIN_CHROMA, MIN_CHROMA, along)
    return (hue_part * chroma_part * lightness_part * floor).clamp(0.0, 1.0)


def track_keys(frames, key: torch.Tensor, settings: KeySettings, smooth: float, device, step=None) -> torch.Tensor:
    """The key colour on every frame, following the clip's lighting from a starting key.

    Args:
        frames: ``(frames, height, width, channels)`` picture codes.
        key: ``(3,)`` Oklab starting key.
        settings: The matte's tolerances.
        smooth: Gaussian sigma, in frames, the tracked keys are smoothed over; 0 for none.
        device: Where the analysis runs.
        step: Optional progress callable, called once per frame.

    Returns:
        ``(frames, 3)`` Oklab on the CPU. A frame where the key is too scarce to read takes
        its neighbours' key.
    """
    count = int(frames.shape[0])
    base = key.float().to(device)
    base_hue = float(_hue(base[1], base[2]))
    hue_limit = math.radians(min(float(settings.hue_below), float(settings.hue_above))) * TRACK_HUE_SHARE
    current = base.clone()
    found = torch.full((count, 3), float("nan"))
    for index in range(count):
        lab = _small(frames[index], device).reshape(-1, 3)
        matte = key_matte(lab, current, settings)
        core = lab[matte > 0.6]
        if core.shape[0] >= max(16, TRACK_SHARE * lab.shape[0]):
            chroma = torch.hypot(core[:, 1], core[:, 2])
            strong = core[chroma >= chroma.median()]
            seen = strong.median(dim=0).values
            hue = float(_hue(seen[1], seen[2]))
            gap = (hue - base_hue + math.pi) % (2.0 * math.pi) - math.pi
            if abs(gap) > hue_limit:
                hue = base_hue + math.copysign(hue_limit, gap)
            strength = float(torch.hypot(seen[1], seen[2]))
            lightness = float(seen[0].clamp(base[0] - TRACK_LIGHTNESS, base[0] + TRACK_LIGHTNESS))
            current = torch.tensor(
                [lightness, strength * math.cos(hue), strength * math.sin(hue)], device=device
            )
            found[index] = current.cpu()
        if step is not None:
            step(1)

    valid = ~torch.isnan(found[:, 0])
    if not bool(valid.any()):
        return base.cpu().expand(count, 3).clone()
    known = valid.nonzero().flatten()
    for index in range(count):
        if not bool(valid[index]):
            nearest = known[(known - index).abs().argmin()]
            found[index] = found[nearest]
    if smooth > 0 and count > 1:
        radius = max(1, int(math.ceil(3.0 * smooth)))
        offsets = torch.arange(-radius, radius + 1, dtype=torch.float32)
        weights = torch.exp(-0.5 * (offsets / smooth) ** 2)
        padded = F.pad(found.T[None], (radius, radius), mode="replicate")
        found = (F.conv1d(padded, (weights / weights.sum()).view(1, 1, -1).expand(3, 1, -1), groups=3))[0].T
    return found.contiguous()


def temporal_weights(window: torch.Tensor, centre: int, radius: int) -> torch.Tensor:
    """How much each frame of a window counts towards the centre frame's matte.

    Args:
        window: ``(frames, height, width, 3)`` picture codes on the working device.
        centre: Index of the centre frame within the window.
        radius: Smoothing radius in frames.

    Returns:
        ``(frames, height, width)``, each pixel's weights summing to 1. A pixel whose colour
        changed between frames gives that neighbour almost no weight.
    """
    sigma = max(0.5, radius / 2.0)
    offsets = torch.arange(window.shape[0], device=window.device, dtype=torch.float32) - centre
    timing = torch.exp(-0.5 * (offsets / sigma) ** 2).view(-1, 1, 1)
    difference = (window - window[centre:centre + 1]).pow(2).mean(dim=-1)
    weights = timing * torch.exp(-difference / (2.0 * TEMPORAL_COLOUR ** 2))
    return weights / weights.sum(dim=0, keepdim=True).clamp(min=1e-12)


def _box(plane: torch.Tensor, radius: int) -> torch.Tensor:
    """Mean over a ``2 * radius + 1`` square, edges averaged over what is inside."""
    return F.avg_pool2d(plane, 2 * radius + 1, stride=1, padding=radius, count_include_pad=False)


def _dilate(plane: torch.Tensor, radius: int) -> torch.Tensor:
    """Greyscale dilation by a square of side ``2 * radius + 1``."""
    return F.max_pool2d(plane, 2 * radius + 1, stride=1, padding=radius)


def _erode(plane: torch.Tensor, radius: int) -> torch.Tensor:
    """Greyscale erosion by a square of side ``2 * radius + 1``."""
    return -F.max_pool2d(-plane, 2 * radius + 1, stride=1, padding=radius)


def _gaussian(plane: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of ``(1, channels, height, width)``, edges held."""
    radius = max(1, int(math.ceil(3.0 * sigma)))
    radius = min(radius, plane.shape[-1] - 1, plane.shape[-2] - 1)
    if radius < 1:
        return plane
    offsets = torch.arange(-radius, radius + 1, device=plane.device, dtype=plane.dtype)
    kernel = torch.exp(-0.5 * (offsets / sigma) ** 2)
    kernel = kernel / kernel.sum()
    channels = plane.shape[1]
    across = kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1)
    down = kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1)
    plane = F.conv2d(F.pad(plane, (radius, radius, 0, 0), mode="replicate"), across, groups=channels)
    return F.conv2d(F.pad(plane, (0, 0, radius, radius), mode="replicate"), down, groups=channels)


def refine_matte(
    matte: torch.Tensor, lightness: torch.Tensor, clean: int = 1, grow: int = 0,
    refine_edges: bool = True, feather: float = 1.0,
) -> torch.Tensor:
    """Clean, grow, edge-fit and soften one frame's matte.

    Args:
        matte: ``(height, width)`` in ``[0, 1]``.
        lightness: ``(height, width)`` Oklab L of the frame, the guide edges are fitted to.
        clean: Radius, in pixels, of specks removed and pinholes filled; 0 for none.
        grow: Pixels the keyed area is widened by, or narrowed by where negative.
        refine_edges: Fit the matte's edges to the picture's own edges.
        feather: Gaussian sigma, in pixels, the edge is softened by; 0 for none.

    Returns:
        ``(height, width)`` in ``[0, 1]``.
    """
    plane = matte[None, None]
    if clean > 0:
        plane = _dilate(_erode(plane, clean), clean)
        plane = _erode(_dilate(plane, clean), clean)
    if grow > 0:
        plane = _dilate(plane, grow)
    elif grow < 0:
        plane = _erode(plane, -grow)
    if refine_edges:
        guide = lightness[None, None]
        radius = max(2, round(min(guide.shape[-2:]) / 240))
        epsilon = 1e-4
        mean_guide = _box(guide, radius)
        mean_matte = _box(plane, radius)
        variance = _box(guide * guide, radius) - mean_guide * mean_guide
        covariance = _box(guide * plane, radius) - mean_guide * mean_matte
        slope = covariance / (variance + epsilon)
        offset = mean_matte - slope * mean_guide
        plane = _box(slope, radius) * guide + _box(offset, radius)
    if feather > 0:
        plane = _gaussian(plane, float(feather))
    return plane[0, 0].clamp(0.0, 1.0)


def _into_gamut(lab: torch.Tensor) -> torch.Tensor:
    """Oklab with chroma reduced, keeping lightness and hue, until it fits linear sRGB ``[0, 1]``."""
    lightness = lab[..., :1].clamp(0.0, 1.0)
    chroma = lab[..., 1:]
    low = torch.zeros_like(lightness)
    high = torch.ones_like(lightness)
    inside = _fits(torch.cat([lightness, chroma], dim=-1))
    for _ in range(GAMUT_STEPS):
        middle = 0.5 * (low + high)
        fits = _fits(torch.cat([lightness, chroma * middle], dim=-1))
        low = torch.where(fits, middle, low)
        high = torch.where(fits, high, middle)
    scale = torch.where(inside, torch.ones_like(low), low)
    return torch.cat([lightness, chroma * scale], dim=-1)


def _fits(lab: torch.Tensor) -> torch.Tensor:
    """Whether each Oklab colour is inside linear sRGB, with a trailing axis of one."""
    light = from_oklab(lab)
    return ((light >= -1e-4) & (light <= 1.0 + 1e-4)).all(dim=-1, keepdim=True)


def _recolor(lab: torch.Tensor, key: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Turn hue, and scale chroma and lightness, by the key-to-target ratios, keeping shading."""
    key_chroma = torch.hypot(key[1], key[2]).clamp(min=1e-6)
    turn = torch.atan2(target[2], target[1]) - torch.atan2(key[2], key[1])
    gain = torch.hypot(target[1], target[2]) / key_chroma
    cos, sin = torch.cos(turn) * gain, torch.sin(turn) * gain
    a, b = lab[..., 1], lab[..., 2]
    lightness = lab[..., 0] * (target[0] / key[0].clamp(min=1e-3))
    moved = torch.stack([lightness, a * cos - b * sin, a * sin + b * cos], dim=-1)
    return _into_gamut(moved)


def _despill(lab: torch.Tensor, key: torch.Tensor, strength) -> torch.Tensor:
    """Hold each pixel's chroma towards the key to its chroma across it, lightness kept."""
    if isinstance(strength, (int, float)) and strength <= 0:
        return lab
    key_chroma = torch.hypot(key[1], key[2]).clamp(min=1e-6)
    along_x, along_y = key[1] / key_chroma, key[2] / key_chroma
    a, b = lab[..., 1], lab[..., 2]
    along = a * along_x + b * along_y
    side = (b * along_x - a * along_y).abs()
    excess = (along - side).clamp(min=0.0) * strength
    return torch.stack([lab[..., 0], a - along_x * excess, b - along_y * excess], dim=-1)


def _foreground(light: torch.Tensor, matte: torch.Tensor, key_light: torch.Tensor) -> torch.Tensor:
    """The colour in front of the key, with the key's share taken out of each edge pixel.

    Args:
        light: ``(height, width, 3)`` linear light.
        matte: ``(height, width)`` key coverage.
        key_light: ``(3,)`` linear light of the key, used where no nearby pixel is pure key.

    Returns:
        ``(height, width, 3)`` linear light.
    """
    height, width = matte.shape
    pure = ((matte - 0.8) / 0.2).clamp(0.0, 1.0)[None, None]
    sigma = max(4.0, min(height, width) / 100.0)
    planes = light.permute(2, 0, 1)[None]
    gathered = _gaussian(planes * pure, sigma)
    weight = _gaussian(pure, sigma)
    local = torch.where(weight > 1e-3, gathered / weight.clamp(min=1e-6), key_light.view(1, 3, 1, 1))
    local = local[0].permute(1, 2, 0)
    kept = (1.0 - matte)[..., None]
    unmixed = ((light - matte[..., None] * local) / kept.clamp(min=1e-3)).clamp(min=0.0)
    trust = smoothstep(0.05, 0.2, kept)
    return light + trust * (unmixed - light)


def replace(
    frame: torch.Tensor, matte: torch.Tensor, key: torch.Tensor, mode: str,
    target: torch.Tensor, despill: float = 1.0, background: torch.Tensor | None = None,
) -> torch.Tensor:
    """One frame with its keyed colour replaced.

    Args:
        frame: ``(height, width, 3)`` picture codes, float.
        matte: ``(height, width)`` key coverage in ``[0, 1]``.
        key: ``(3,)`` Oklab key on this frame.
        mode: One of :data:`MODES`.
        target: ``(3,)`` Oklab replacement colour, for ``recolor`` and a ``background`` with
            no picture.
        despill: 0 to 1, how much key cast is taken out of what stays; in ``recolor`` only
            around the keyed area.
        background: ``(height, width, 3)`` picture codes behind the subject, or ``None``.

    Returns:
        ``(height, width, 3)`` picture codes for ``recolor`` and ``background``,
        ``(height, width, 4)`` straight RGBA for ``transparent``. Pixels the matte leaves at 0
        keep their codes exactly, apart from despill.
    """
    light = raw.linearise(frame)
    lab = to_oklab(light)
    weight = matte[..., None]
    key_light = from_oklab(key.view(1, 3)).view(3).clamp(min=0.0)
    front = _foreground(light, matte, key_light)
    if mode == "recolor":
        if despill > 0:
            sigma = max(2.0, min(matte.shape) / 200.0)
            near = (3.0 * _gaussian(matte[None, None], sigma)[0, 0]).clamp(0.0, 1.0)
            front = from_oklab(_despill(to_oklab(front), key, despill * near)).clamp(min=0.0)
        moved = from_oklab(_recolor(lab, key, target)).clamp(min=0.0)
        mixed = raw.encode(front + weight * (moved - front))
        untouched = (weight <= 0) & ((front - light).abs().amax(dim=-1, keepdim=True) <= 1e-5)
        return torch.where(untouched, frame, mixed)

    if despill > 0:
        cleaned = from_oklab(_despill(to_oklab(front), key, despill)).clamp(min=0.0)
    else:
        cleaned = front
    untouched = (weight <= 0) & ((cleaned - light).abs().amax(dim=-1, keepdim=True) <= 1e-5)
    if mode == "transparent":
        codes = torch.where(untouched, frame, raw.encode(cleaned))
        return torch.cat([codes, 1.0 - weight], dim=-1)

    if background is None:
        behind = from_oklab(target.view(1, 1, 3)).clamp(min=0.0).expand_as(cleaned)
    else:
        behind = raw.linearise(background)
    mixed = raw.encode(cleaned + weight * (behind - cleaned))
    return torch.where(untouched, frame, mixed)
