"""Matching a batch's colour to one reference, by a single fixed transform.

Four methods: ``tonal`` (tone curve pinned at black and white, colour per tonal band),
``mkl`` (full covariance), ``reinhard`` (mean and spread per channel), ``histogram``
(whole curve per channel).
"""

# Nothing here is derived from or resembles the PyPI package `color-matcher`, which is
# GPL-3.0 and unusable in this MIT-licensed pack. Every function below is implemented
# straight from its published source: Reinhard, Adhikhmin, Gooch and Shirley 2001 for the
# mean/std transfer; Pitie, Kokaram and Dahyot, "Automated Colour Grading Using Colour
# Distribution Transfer", CVIU 2007, for the linear map and the regrain step.

from __future__ import annotations

from dataclasses import dataclass

import torch

from .blend_modes import ceiling_of

__all__ = [
    "COLOR_SPACES",
    "METHODS",
    "ReferenceStats",
    "color_match",
    "from_space",
    "map_pixels",
    "measure",
    "space_for",
    "to_space",
]

METHODS = ["tonal", "mkl", "reinhard", "histogram"]
COLOR_SPACES = ["RGB", "Lab"]

#: Added to a covariance's diagonal before the matrix square roots MKL takes, so a frame of
#: one flat colour, whose true covariance is singular, still has one to take a root of.
COVARIANCE_EPSILON = 1e-5

#: Points on the ``tonal`` lightness curve, black and white included.
TONE_KNOTS = 257

#: Lightness bands ``tonal`` matches colour in, darkest to brightest by rank.
TONE_BANDS = 24

#: Pixels ``tonal`` reads per picture for its curve and bands; larger pictures are sampled evenly.
TONE_SAMPLE = 1 << 22

#: Lab chroma variance added to every band, so a nearly grey band keeps its colour spread.
BAND_EPSILON = 0.5

#: Most a band may scale its chroma spread by, up or down.
BAND_GAIN = 3.0

#: sRGB primaries against D65, taking linear RGB to CIE XYZ.
_XYZ_FROM_RGB = torch.tensor(
    [
        [0.412453, 0.357580, 0.180423],
        [0.212671, 0.715160, 0.072169],
        [0.019334, 0.119193, 0.950227],
    ],
    dtype=torch.float64,
)

#: The same transform read backwards, taking CIE XYZ to linear RGB.
_RGB_FROM_XYZ = torch.linalg.inv(_XYZ_FROM_RGB)

#: CIE XYZ tristimulus values of D65 for a two degree observer.
_D65_WHITE = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float64)


@dataclass
class ReferenceStats:
    """One colour distribution's mean and covariance, measured once.

    Attributes:
        mean: ``(channels,)``.
        covariance: ``(channels, channels)``, only populated for ``mkl``.
        std: ``(channels,)``, only populated for ``reinhard``.
        sorted_pixels: Every pixel of every channel, sorted ascending, only populated for
            ``histogram``. Rank-interpolating into this is the distribution's inverse CDF.
        tone: ``(TONE_KNOTS,)`` lightness at evenly spaced ranks, darkest first, only
            populated for ``tonal``.
        band_mean: ``(TONE_BANDS, 2)`` chroma mean per lightness band, only for ``tonal``.
        band_covariance: ``(TONE_BANDS, 2, 2)`` chroma covariance per band, only for ``tonal``.
    """

    mean: torch.Tensor
    covariance: torch.Tensor | None = None
    std: torch.Tensor | None = None
    sorted_pixels: torch.Tensor | None = None
    tone: torch.Tensor | None = None
    band_mean: torch.Tensor | None = None
    band_covariance: torch.Tensor | None = None


def _wide_dtype(device: torch.device) -> torch.dtype:
    """The widest float ``device`` computes in.

    Args:
        device: Where the maths runs.

    Returns:
        ``torch.float32`` on Metal, which carries no double, ``torch.float64`` elsewhere.
    """
    return torch.float32 if device.type == "mps" else torch.float64


def _rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """sRGB to CIE Lab, against D65 and a two degree observer.

    Args:
        rgb: ``(..., 3)`` sRGB, 1.0 being white.

    Returns:
        ``(..., 3)`` holding L, a and b, L running 0 to 100 across a 0 to 1 input.
    """
    values = rgb.to(_wide_dtype(rgb.device))
    linear = torch.where(
        values > 0.04045,
        ((values + 0.055).clamp(min=0.0) / 1.055) ** 2.4,
        values / 12.92,
    )
    scaled = (linear @ _XYZ_FROM_RGB.to(values).T) / _D65_WHITE.to(values)
    curved = torch.where(
        scaled > 0.008856,
        scaled.clamp(min=0.0) ** (1.0 / 3.0),
        7.787 * scaled + 16.0 / 116.0,
    )
    x, y, z = curved.unbind(-1)
    return torch.stack([116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)], dim=-1)


def _lab_to_rgb(lab: torch.Tensor, ceiling: float) -> torch.Tensor:
    """CIE Lab back to sRGB, held inside 0 to ``ceiling``.

    Args:
        lab: ``(..., 3)`` holding L, a and b.
        ceiling: Highest value the result may carry.

    Returns:
        ``(..., 3)`` sRGB. A negative Z, which no colour has, is read as zero.
    """
    values = lab.to(_wide_dtype(lab.device))
    lightness, green_red, blue_yellow = values.unbind(-1)
    y = (lightness + 16.0) / 116.0
    x = green_red / 500.0 + y
    z = (y - blue_yellow / 200.0).clamp(min=0.0)
    curved = torch.stack([x, y, z], dim=-1)
    xyz = torch.where(curved > 0.2068966, curved ** 3.0, (curved - 16.0 / 116.0) / 7.787)
    linear = (xyz * _D65_WHITE.to(values)) @ _RGB_FROM_XYZ.to(values).T
    srgb = torch.where(
        linear > 0.0031308,
        1.055 * linear.clamp(min=0.0) ** (1.0 / 2.4) - 0.055,
        linear * 12.92,
    )
    return srgb.clamp(0.0, ceiling)


def space_for(method: str, color_space: str) -> str:
    """The space ``method`` matches in: ``Lab`` for ``tonal``, ``color_space`` for the rest.

    Args:
        method: One of :data:`METHODS`.
        color_space: One of :data:`COLOR_SPACES`.

    Returns:
        One of :data:`COLOR_SPACES`.
    """
    return "Lab" if method == "tonal" else color_space


def to_space(images_bhwc: torch.Tensor, color_space: str) -> torch.Tensor:
    """RGB in ``[0, 1]`` to the space a method measures in.

    Args:
        images_bhwc: ``(batch, height, width, 3)``, RGB in ``[0, 1]``.
        color_space: One of :data:`COLOR_SPACES`.

    Returns:
        The same shape, dtype and device, converted.
    """
    if color_space == "RGB":
        return images_bhwc
    return _rgb_to_lab(images_bhwc).to(images_bhwc.dtype)


def from_space(values_bhwc: torch.Tensor, color_space: str, ceiling: float = 1.0) -> torch.Tensor:
    """The inverse of :func:`to_space`, held inside the range the caller allows.

    Args:
        values_bhwc: A batch in the space named by ``color_space``.
        color_space: One of :data:`COLOR_SPACES`.
        ceiling: Highest value the result may carry. 1.0 for a picture that arrived
            inside 0 to 1, the picture's own peak for one carrying light above white.

    Returns:
        RGB in ``[0, ceiling]``, the same shape, dtype and device as ``values_bhwc``.
    """
    if color_space == "RGB":
        return values_bhwc.clamp(0.0, ceiling)
    return _lab_to_rgb(values_bhwc, ceiling).to(values_bhwc.dtype)


def measure(pixels: torch.Tensor, method: str) -> ReferenceStats:
    """The statistics one distribution's pixels are measured down to for ``method``.

    Args:
        pixels: ``(n, channels)``, every pixel of a batch or a reference, in whatever
            space the caller is matching in.
        method: One of :data:`METHODS`.

    Returns:
        Only the fields ``method`` reads are populated.
    """
    if method == "tonal":
        return _measure_tone(pixels)
    mean = pixels.mean(dim=0)
    if method == "mkl":
        centered = pixels - mean
        covariance = (centered.T @ centered) / max(pixels.shape[0] - 1, 1)
        return ReferenceStats(mean=mean, covariance=covariance)
    if method == "reinhard":
        return ReferenceStats(mean=mean, std=pixels.std(dim=0, unbiased=False))
    sorted_pixels, _ = torch.sort(pixels, dim=0)
    return ReferenceStats(mean=mean, sorted_pixels=sorted_pixels)


def _band_weights(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The two neighbouring bands each rank falls between, and its share of the upper one.

    Args:
        positions: Ranks in ``[0, 1]``, darkest ``0``.

    Returns:
        ``(lower, upper, share)``: band indices into :data:`TONE_BANDS` and the weight on
        ``upper``, ``1 - share`` going to ``lower``.
    """
    place = (positions * TONE_BANDS - 0.5).clamp(0.0, TONE_BANDS - 1.0)
    lower = place.floor().long()
    upper = (lower + 1).clamp(max=TONE_BANDS - 1)
    return lower, upper, place - lower.to(place.dtype)


def _measure_tone(pixels: torch.Tensor) -> ReferenceStats:
    """A ``tonal`` measurement: the lightness curve, and chroma mean and covariance per band.

    Args:
        pixels: ``(n, 3)`` Lab.

    Returns:
        A :class:`ReferenceStats` with ``mean``, ``tone``, ``band_mean`` and ``band_covariance``.
    """
    wide = pixels.to(_wide_dtype(pixels.device))
    lightness = wide[:, 0]
    step = -(-wide.shape[0] // TONE_SAMPLE)
    sample = wide[::step]
    ordered, order = torch.sort(sample[:, 0])
    count = ordered.shape[0]
    places = torch.linspace(0.0, count - 1, TONE_KNOTS, dtype=wide.dtype, device=wide.device)
    below = places.floor().long()
    above = (below + 1).clamp(max=count - 1)
    share = places - below.to(wide.dtype)
    tone = ordered[below] * (1.0 - share) + ordered[above] * share
    tone[0] = lightness.min()
    tone[-1] = lightness.max()

    chroma = sample[order, 1:]
    ranks = torch.arange(count, dtype=wide.dtype, device=wide.device) / max(count - 1, 1)
    lower, upper, share = _band_weights(ranks)
    weight = torch.zeros(TONE_BANDS, dtype=wide.dtype, device=wide.device)
    first = torch.zeros(TONE_BANDS, 2, dtype=wide.dtype, device=wide.device)
    second = torch.zeros(TONE_BANDS, 2, 2, dtype=wide.dtype, device=wide.device)
    outer = chroma[:, :, None] * chroma[:, None, :]
    for band, part in ((lower, 1.0 - share), (upper, share)):
        weight.index_add_(0, band, part)
        first.index_add_(0, band, chroma * part[:, None])
        second.index_add_(0, band, outer * part[:, None, None])
    weight = weight.clamp(min=1e-12)
    band_mean = first / weight[:, None]
    band_covariance = second / weight[:, None, None] - band_mean[:, :, None] * band_mean[:, None, :]
    return ReferenceStats(
        mean=wide.mean(dim=0), tone=tone, band_mean=band_mean, band_covariance=band_covariance,
    )


def _tone_knots(source: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """The lightness curve from one picture to another, with runs of equal lightness merged.

    Args:
        source: ``(TONE_KNOTS,)`` the batch's lightness by rank.
        target: ``(TONE_KNOTS,)`` the reference's.

    Returns:
        ``(inputs, outputs, ranks)``: strictly rising source lightness, the reference
        lightness each maps to, and each one's rank. A run of equal values sits at the dark
        end of its span near black, the bright end near white.
    """
    last = source.shape[0] - 1
    values, counts = torch.unique_consecutive(source, return_counts=True)
    ends = counts.cumsum(0) - 1
    starts = ends - counts + 1
    middle = (starts + ends).to(source.dtype) / (2.0 * last)
    places = starts.to(source.dtype) + middle * (ends - starts).to(source.dtype)
    below = places.floor().long()
    above = (below + 1).clamp(max=last)
    share = places - below.to(source.dtype)
    outputs = target[below] * (1.0 - share) + target[above] * share
    return values, outputs, places / last


def _interpolate(values: torch.Tensor, knots: torch.Tensor, answers: torch.Tensor) -> torch.Tensor:
    """``values`` read along a rising piecewise-linear curve, held at its ends.

    Args:
        values: Any shape.
        knots: ``(k,)`` strictly rising.
        answers: ``(k,)`` what each knot reads as.

    Returns:
        Same shape as ``values``.
    """
    if knots.shape[0] < 2:
        return torch.full_like(values, float(answers[0]))
    index = torch.searchsorted(knots, values.contiguous()).clamp(1, knots.shape[0] - 1)
    low, high = knots[index - 1], knots[index]
    share = ((values - low) / (high - low)).clamp(0.0, 1.0)
    return answers[index - 1] * (1.0 - share) + answers[index] * share


def _band_maps(source: ReferenceStats, target: ReferenceStats) -> tuple[torch.Tensor, torch.Tensor]:
    """Per band, the chroma map ``ab' = A ab + offset`` taking the batch's band onto the reference's.

    Args:
        source: The batch's ``tonal`` measurement.
        target: The reference's.

    Returns:
        ``(A, offset)``, ``(TONE_BANDS, 2, 2)`` and ``(TONE_BANDS, 2)``. Each ``A`` scales by
        no more than :data:`BAND_GAIN` either way.
    """
    eye = torch.eye(2, dtype=source.band_mean.dtype, device=source.band_mean.device)
    transforms = []
    for band in range(TONE_BANDS):
        source_cov = source.band_covariance[band] + BAND_EPSILON * eye
        target_cov = target.band_covariance[band].to(source_cov) + BAND_EPSILON * eye
        source_root = _matrix_sqrt(source_cov)
        source_root_inv = torch.linalg.inv(source_root)
        transform = source_root_inv @ _matrix_sqrt(source_root @ target_cov @ source_root) @ source_root_inv
        transform = (transform + transform.T) / 2.0
        gains, axes = torch.linalg.eigh(transform)
        gains = gains.clamp(1.0 / BAND_GAIN, BAND_GAIN)
        transforms.append(axes @ torch.diag(gains) @ axes.T)
    transform = torch.stack(transforms)
    target_mean = target.band_mean.to(source.band_mean)
    offset = target_mean - (transform @ source.band_mean[:, :, None])[..., 0]
    return transform, offset


def _apply_tonal(
    pixels: torch.Tensor, source: ReferenceStats, target: ReferenceStats, luminance_only: bool
) -> torch.Tensor:
    """Lightness through the rank curve, chroma through its lightness band's map.

    Args:
        pixels: ``(n, 3)`` Lab.
        source: The batch's ``tonal`` measurement.
        target: The reference's.
        luminance_only: Keep every pixel's own chroma.

    Returns:
        ``(n, 3)`` Lab. Lightness outside the batch's own range is scaled toward ``0`` below
        and ``100`` above.
    """
    wide = source.tone.dtype
    inputs, outputs, ranks = _tone_knots(source.tone, target.tone.to(source.tone))
    black_in, black_out = float(inputs[0]), float(outputs[0])
    white_in, white_out = float(inputs[-1]), float(outputs[-1])
    transform, offset = (None, None) if luminance_only else _band_maps(source, target)
    out = torch.empty_like(pixels)
    for start in range(0, pixels.shape[0], TONE_SAMPLE):
        chunk = pixels[start:start + TONE_SAMPLE].to(wide)
        lightness = chunk[:, 0]
        mapped = _interpolate(lightness, inputs, outputs)
        if black_in > 0.0:
            mapped = torch.where(lightness < black_in, lightness * (black_out / black_in), mapped)
        if white_in < 100.0:
            mapped = torch.where(
                lightness > white_in,
                white_out + (lightness - white_in) * ((100.0 - white_out) / (100.0 - white_in)),
                mapped,
            )
        result = torch.empty_like(chunk)
        result[:, 0] = mapped
        if transform is None:
            result[:, 1:] = chunk[:, 1:]
        else:
            lower, upper, share = _band_weights(_interpolate(lightness, inputs, ranks))
            keep = (1.0 - share)[:, None]
            matrix = transform[lower] * keep[:, :, None] + transform[upper] * share[:, None, None]
            shift = offset[lower] * keep + offset[upper] * share[:, None]
            result[:, 1:] = (matrix @ chunk[:, 1:, None])[..., 0] + shift
        out[start:start + TONE_SAMPLE] = result.to(pixels.dtype)
    return out


def _matrix_sqrt(matrix: torch.Tensor) -> torch.Tensor:
    """A symmetric positive-semidefinite matrix's principal square root.

    Args:
        matrix: ``(channels, channels)``, symmetric.

    Returns:
        ``root`` such that ``root @ root`` is ``matrix``, by eigendecomposition. A
        covariance is always symmetric, so this is exact where :func:`torch.linalg.sqrtm`
        would need a Schur form for a general matrix.
    """
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    root_eigenvalues = eigenvalues.clamp(min=0.0).sqrt()
    return eigenvectors @ torch.diag(root_eigenvalues) @ eigenvectors.T


def _mkl_map(source: ReferenceStats, target: ReferenceStats) -> tuple[torch.Tensor, torch.Tensor]:
    """The affine map ``x' = A(x - mean_s) + mean_t`` that moves one Gaussian onto another.

    Args:
        source: The batch's own statistics.
        target: The reference's statistics.

    Returns:
        ``(A, mean_t)``, the linear part and the offset, per Pitie, Kokaram and Dahyot
        2007's closed form for the optimal transport map between two Gaussians:
        ``A = Cs^-1/2 (Cs^1/2 Ct Cs^1/2)^1/2 Cs^-1/2``.
    """
    channels = source.mean.shape[0]
    eye = torch.eye(channels, dtype=source.mean.dtype, device=source.mean.device)
    source_cov = source.covariance + COVARIANCE_EPSILON * eye
    target_cov = target.covariance + COVARIANCE_EPSILON * eye

    source_root = _matrix_sqrt(source_cov)
    source_root_inv = torch.linalg.inv(source_root)
    inner = source_root @ target_cov @ source_root
    transform = source_root_inv @ _matrix_sqrt(inner) @ source_root_inv
    return transform, target.mean


def _apply_mkl(pixels: torch.Tensor, source: ReferenceStats, target: ReferenceStats) -> torch.Tensor:
    transform, target_mean = _mkl_map(source, target)
    centered = pixels - source.mean
    return centered @ transform.T + target_mean


def _apply_reinhard(
    pixels: torch.Tensor, source: ReferenceStats, target: ReferenceStats, luminance_only: bool
) -> torch.Tensor:
    """Match mean and standard deviation, per channel.

    Args:
        pixels: ``(n, channels)`` to transform.
        source: The batch's own mean and standard deviation.
        target: The reference's.
        luminance_only: Match only the first channel (``L`` in Lab, or ``R`` alone in
            plain RGB, which is of little use there) and pass the rest through, so a
            colour cast the batch already has is not corrected away along with the drift.

    Returns:
        The transformed pixels.
    """
    scale = (target.std / source.std.clamp(min=1e-6)).clone()
    if luminance_only:
        scale[1:] = 1.0
        target_mean = target.mean.clone()
        target_mean[1:] = source.mean[1:]
    else:
        target_mean = target.mean
    return (pixels - source.mean) * scale + target_mean


def _apply_histogram(pixels: torch.Tensor, source: ReferenceStats, target: ReferenceStats) -> torch.Tensor:
    """Remap every channel's whole distribution onto the reference's, by rank.

    Args:
        pixels: ``(n, channels)`` to transform.
        source: Carries the batch's own sorted pixels, used only to build the rank of
            each input value; the mapped-to values come from ``target``.
        target: Carries the reference's sorted pixels, the inverse CDF this maps onto.

    Returns:
        The transformed pixels. Each channel is handled independently, so a value's rank
        among its own channel's pixels is preserved and its channel's shape is what moves.
    """
    channels = pixels.shape[1]
    out = torch.empty_like(pixels)
    source_sorted = source.sorted_pixels
    target_sorted = target.sorted_pixels
    for channel in range(channels):
        # rank = the fraction of the source's own pixels at or below this value, i.e. the
        # source CDF; reading target_sorted at that same fraction is F_target^-1(F_source(x)).
        rank = torch.searchsorted(
            source_sorted[:, channel].contiguous(), pixels[:, channel].contiguous()
        )
        rank = rank.clamp(max=source_sorted.shape[0] - 1)
        fraction = rank.to(_wide_dtype(rank.device)) / max(source_sorted.shape[0] - 1, 1)
        target_index = (fraction * (target_sorted.shape[0] - 1)).round().long()
        out[:, channel] = target_sorted[target_index, channel]
    return out


def _regrain(original: torch.Tensor, matched: torch.Tensor, strength: float) -> torch.Tensor:
    """Restore local detail a per-channel remap can blotch, in one channel's ``(n,)`` values.

    Args:
        original: The source pixels before matching, ``(n,)``, one channel.
        matched: The same pixels after :func:`_apply_histogram`.
        strength: How much of the original's local value survives, 0 to 1.

    Returns:
        The blended values.
    """
    return matched * (1.0 - strength) + original * strength


def color_match(
    images_bhwc: torch.Tensor,
    reference_bhwc: torch.Tensor,
    method: str,
    color_space: str,
    strength: float,
    luminance_only: bool,
    regrain_strength: float,
) -> torch.Tensor:
    """Match a batch's colour to one reference, by one transform applied to every frame.

    Args:
        images_bhwc: ``(batch, height, width, 3)`` to correct, RGB in ``[0, 1]``.
        reference_bhwc: ``(ref_batch, height, width, 3)`` the batch is matched to. Every
            frame of it is pooled into one distribution, so a reference of more than one
            frame is a target grade rather than a single shot to copy.
        method: One of :data:`METHODS`.
        color_space: One of :data:`COLOR_SPACES`.
        strength: How much of the match is applied, 0 leaves the batch unchanged and 1 is
            the full transform.
        luminance_only: For ``tonal`` and ``reinhard``, match brightness only and leave
            chroma as the batch's own. Ignored by the other methods.
        regrain_strength: For ``histogram``, how much of each pixel's original local value
            is blended back in afterwards, 0 for none. Ignored by the other methods.

    Returns:
        The corrected batch, same shape and dtype as ``images_bhwc``. A batch or reference
        carrying light above white keeps that peak; one already inside 0 to 1 is held there.
    """
    ceiling = ceiling_of(images_bhwc, reference_bhwc)
    color_space = space_for(method, color_space)
    working = to_space(images_bhwc, color_space)
    reference = to_space(reference_bhwc, color_space)

    batch, height, width, channels = working.shape
    source_pixels = working.reshape(-1, channels)
    target_pixels = reference.reshape(-1, channels)

    source_stats = measure(source_pixels, method)
    target_stats = measure(target_pixels, method)

    flat = working.reshape(batch * height * width, channels)
    blended = map_pixels(
        flat, source_stats, target_stats, method, strength, luminance_only, regrain_strength
    )
    return from_space(blended.reshape(batch, height, width, channels), color_space, ceiling)


def map_pixels(
    pixels: torch.Tensor,
    source_stats: ReferenceStats,
    target_stats: ReferenceStats,
    method: str,
    strength: float,
    luminance_only: bool = False,
    regrain_strength: float = 0.0,
) -> torch.Tensor:
    """Carry pixels through one measured match, in whatever space they were measured in.

    Args:
        pixels: ``(n, 3)`` in the working colour space.
        source_stats: What :func:`measure` answered for the images being corrected.
        target_stats: What :func:`measure` answered for the reference.
        method: One of :data:`METHODS`.
        strength: How much of the match to apply, 0 leaves the pixels alone.
        luminance_only: For ``tonal`` and ``reinhard``, match brightness only.
        regrain_strength: For ``histogram``, how much local value to blend back.

    Returns:
        ``(n, 3)`` mapped pixels. Separate from :func:`color_match` so the same transform
        can be carried by something that is not an image, such as an identity cube being
        baked into a lookup table.
    """
    if method == "tonal":
        matched = _apply_tonal(pixels, source_stats, target_stats, luminance_only)
    elif method == "mkl":
        matched = _apply_mkl(pixels, source_stats, target_stats)
    elif method == "reinhard":
        matched = _apply_reinhard(pixels, source_stats, target_stats, luminance_only)
    else:
        matched = _apply_histogram(pixels, source_stats, target_stats)
        if regrain_strength > 0.0:
            for channel in range(pixels.shape[-1]):
                matched[:, channel] = _regrain(
                    pixels[:, channel], matched[:, channel], regrain_strength
                )
    return pixels * (1.0 - strength) + matched * strength
