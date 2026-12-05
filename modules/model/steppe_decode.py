"""A MiniMax H3 Image VAE that decodes through a Steppe latent translator and a FLUX.2 VAE.

Encoding and every other property stay the H3 VAE's; large latents translate in feathered tiles.
"""

from __future__ import annotations

import math

import torch

from .. import log

__all__ = ["SteppeDecodedVAE", "translate_tiled"]

logger = log.get_logger("model.steppe_decode")

#: Latent cells a translated tile spans, and the cells neighbouring tiles share.
TILE = 128
OVERLAP = 16


def _ramp(size: int, overlap: int, first: bool, last: bool) -> torch.Tensor:
    """A tile's blend weight along one axis: rising over the overlap at an inner start, falling at an inner end."""
    weight = torch.ones(size)
    if overlap > 0:
        edge = torch.linspace(0.0, 1.0, overlap + 2)[1:-1]
        if not first:
            weight[:overlap] = edge
        if not last:
            weight[-overlap:] = edge.flip(0)
    return weight


#: How far past the asked size a tile may grow, as a factor.
TILE_GROWTH = 1.1

#: Headroom over a FLUX.2 decode's estimate that free memory must hold for it to run in one pass.
WHOLE_DECODE_MARGIN = 1.15


def _tiles(length: int, tile: int, overlap: int) -> tuple[list[int], int]:
    """The fewest evenly spaced tiles covering ``length`` cells.

    Args:
        length: Cells along the side.
        tile: Asked tile size; a tile may grow to :data:`TILE_GROWTH` times it.
        overlap: Cells neighbouring tiles share at least.

    Returns:
        ``(starts, size)``: each tile's first cell, and the size every tile has.
    """
    limit = max(tile, math.ceil(tile * TILE_GROWTH))
    count = 1
    while math.ceil((length + (count - 1) * overlap) / count) > limit:
        count += 1
    size = min(length, math.ceil((length + (count - 1) * overlap) / count))
    if count == 1:
        return [0], size
    return [round(index * (length - size) / (count - 1)) for index in range(count)], size


def translate_tiled(translator_model, latent: torch.Tensor, seed: int = 0, tile: int = TILE,
                    overlap: int = OVERLAP) -> torch.Tensor:
    """An H3 Image latent translated to FLUX.2, a tile at a time, the tiles blended.

    Args:
        translator_model: A translator from ``steppe_models.load_translator``.
        latent: ``[B, 24, h, w]`` or ``[B, 24, 1, h, w]``.
        seed: Seed of the translator's noise, the same for every tile.
        tile: Latent cells a tile spans.
        overlap: Latent cells neighbouring tiles share.

    Returns:
        ``[B, 128, h, w]`` on the CPU, float32.
    """
    import dataclasses

    import comfy.model_management

    translator = translator_model.translator
    patcher = translator_model.patcher
    if latent.ndim == 5:
        latent = latent[:, :, 0]
    batch, _, height, width = latent.shape
    tile = max(32, int(tile))
    overlap = max(0, min(int(overlap), tile // 2))
    comfy.model_management.load_models_gpu([patcher])
    device = patcher.load_device
    defaults = translator.translate.__defaults__ or ()
    settings = next((value for value in defaults if dataclasses.is_dataclass(value)), None)
    if settings is not None and "seed" in {field.name for field in dataclasses.fields(settings)}:
        settings = dataclasses.replace(settings, seed=int(seed))
    out = None
    weights = torch.zeros(1, 1, height, width)
    (rows, tile_h), (cols, tile_w) = _tiles(height, tile, overlap), _tiles(width, tile, overlap)
    for top in rows:
        for left in cols:
            piece = latent[:, :, top:top + tile_h, left:left + tile_w]
            translated = (translator.translate(piece.float(), settings, device) if settings is not None
                          else translator.translate(piece.float(), device=device)).float().cpu()
            if out is None:
                out = torch.zeros(batch, translated.shape[1], height, width)
            h, w = translated.shape[-2:]
            mask = _ramp(h, overlap, top == rows[0], top == rows[-1])[:, None] * \
                _ramp(w, overlap, left == cols[0], left == cols[-1])[None, :]
            out[:, :, top:top + h, left:left + w] += translated * mask
            weights[:, :, top:top + h, left:left + w] += mask
            comfy.model_management.throw_exception_if_processing_interrupted()
    logger.info("translated a %dx%d latent in %d tiles", height, width, len(rows) * len(cols))
    return out / weights.clamp(min=1e-6)


#: Where a decode's colour comes from: the H3 decode, its fine detail from FLUX.2, or FLUX.2 alone.
COLOUR_SOURCES = ("H3", "FLUX.2")

#: Pixels below which the detail is FLUX.2's when the colour is the H3 decode's.
DETAIL_SCALE = 16


def _flat(images: torch.Tensor) -> torch.Tensor:
    """Pictures as ``[N, H, W, C]``."""
    return images.reshape(-1, *images.shape[-3:]) if images.ndim == 5 else images


def _broad(images: torch.Tensor, scale: int) -> torch.Tensor:
    """``[N, H, W, C]`` averaged over ``scale`` pixel cells, at that coarse size, channels first."""
    import torch.nn.functional as F

    return F.avg_pool2d(images.movedim(-1, 1).float(), scale, ceil_mode=True)


def colour_from_h3(detail: torch.Tensor, colour: torch.Tensor, scale: int = DETAIL_SCALE) -> torch.Tensor:
    """``detail``'s pictures with every feature broader than ``scale`` pixels taken from ``colour``.

    Args:
        detail: ``[N, H, W, C]`` FLUX.2 decode.
        colour: ``[N, H, W, C]`` H3 decode of the same latent.
        scale: Pixel size the two are split at.

    Returns:
        ``[N, H, W, C]`` on ``detail``'s device and dtype.
    """
    import torch.nn.functional as F

    height = min(detail.shape[1], colour.shape[1])
    width = min(detail.shape[2], colour.shape[2])
    detail, colour = detail[:, :height, :width], colour[:, :height, :width].to(detail.device)
    shift = _broad(colour, scale) - _broad(detail, scale)
    out = torch.empty_like(detail)
    rows = max(1, (1 << 24) // max(1, width * detail.shape[-1]))
    rows -= rows % scale
    rows = max(scale, rows)
    for top in range(0, height, rows):
        stop = min(height, top + rows)
        first, last = top // scale, -(-stop // scale)
        pad_top = max(0, first - 1)
        piece = F.interpolate(shift[:, :, pad_top:min(shift.shape[2], last + 1)],
                              scale_factor=scale, mode="bilinear", align_corners=False)
        offset = top - pad_top * scale
        piece = piece[:, :, offset:offset + (stop - top), :width]
        out[:, top:stop] = (detail[:, top:stop].float() + piece.movedim(1, -1)).clamp(0.0, 1.0).to(out.dtype)
    return out


class SteppeDecodedVAE:
    """The H3 Image VAE with its decode replaced by Steppe translation and a FLUX.2 decode."""

    def __init__(self, h3_vae, translator_model, flux_vae, seed: int = 0, tile: int = TILE, overlap: int = OVERLAP,
                 colour: str = COLOUR_SOURCES[0]):
        self._h3 = h3_vae
        self._translator = translator_model
        self._flux = flux_vae
        self._seed = int(seed)
        self._tile = int(tile)
        self._overlap = int(overlap)
        self._colour = colour

    def __getattr__(self, name):
        return getattr(self._h3, name)

    def _decode(self, samples, flux_decode, h3_decode):
        """Translate, decode with FLUX.2 and, for H3 colour, decode with H3 and merge, logging each stage's time."""
        import time

        marks = [time.perf_counter()]
        flux_latent = translate_tiled(self._translator, samples, self._seed, self._tile, self._overlap)
        marks.append(time.perf_counter())
        detail = flux_decode(flux_latent)
        marks.append(time.perf_counter())
        if self._colour != COLOUR_SOURCES[0]:
            logger.info("Steppe decode: translate %.2fs, FLUX.2 decode %.2fs", marks[1] - marks[0], marks[2] - marks[1])
            return detail
        colour = h3_decode()
        marks.append(time.perf_counter())
        merged = colour_from_h3(_flat(detail), _flat(colour))
        marks.append(time.perf_counter())
        logger.info("Steppe decode: translate %.2fs, FLUX.2 decode %.2fs, H3 decode %.2fs, colour %.2fs",
                    *(after - before for before, after in zip(marks, marks[1:])))
        return merged

    def decode(self, samples_in, *args, **kwargs):
        """Pictures ``[B, H, W, 3]`` from an H3 Image latent, through FLUX.2."""
        return self._decode(samples_in, self._flux.decode, lambda: self._h3.decode(samples_in, *args, **kwargs))

    def decode_tiled(self, samples, tile_x=None, tile_y=None, overlap=None, *args, **kwargs):
        """The same, both decodes themselves in tiles."""
        options = {key: value for key, value in (("tile_x", tile_x), ("tile_y", tile_y), ("overlap", overlap))
                   if value is not None}
        return self._decode(samples, lambda latent: self._flux_tiled(latent, options),
                            lambda: self._h3.decode_tiled(samples, **options))

    def _flux_tiled(self, latent: torch.Tensor, options: dict) -> torch.Tensor:
        """The FLUX.2 decode in one pass where its estimate fits the memory already free, else tiled as asked."""
        import comfy.model_management

        flux = self._flux
        try:
            need = flux.memory_used_decode(latent.shape, flux.vae_dtype)
            free = comfy.model_management.get_free_memory(flux.device)
        except Exception as error:
            logger.debug("no FLUX.2 decode estimate (%s); decoding in tiles", error)
            return flux.decode_tiled(latent, **options)
        if need * WHOLE_DECODE_MARGIN <= free:
            return flux.decode(latent)
        return flux.decode_tiled(latent, **options)
