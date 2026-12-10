"""Steppe latent upscalers and translators: files found or fetched, built, registered and run.

The networks live in ``modules/vendor/steppe``. Upscalers double Wan 2.1 and FLUX.2 latents;
translators turn MiniMax H3 Image latents into FLUX.2 latents.
"""

from __future__ import annotations

import dataclasses
import importlib
import os
from pathlib import Path

from .. import log
from . import (
    NETWORK_FEATURE,
    ModelUnavailable,
    managed_module,
    model_directories,
    model_file_path,
    model_files,
    network_enabled,
)

__all__ = [
    "CHECKPOINTS",
    "DTYPES",
    "FOLDER",
    "TRANSLATOR",
    "TRANSLATORS",
    "UPSCALER",
    "UPSCALERS",
    "LoadedTranslator",
    "LoadedUpscaler",
    "available",
    "load_translator",
    "load_upscaler",
    "measure_hff",
    "offered",
    "resolve",
    "translate",
    "upscale",
]

logger = log.get_logger("steppe")


#: The error for a pack whose own Steppe code cannot be imported.
MISSING = (
    "WAS Node Suite could not import its own Steppe code from the folder modules/vendor/steppe "
    "inside the pack ({error}). Steppe needs nothing but this pack: update or reinstall WAS Node "
    "Suite so that folder is restored, then restart ComfyUI."
)


def _steppe(module: str, *names: str):
    """Attributes of one module of the vendored Steppe package.

    Args:
        module: The module under ``modules/vendor/steppe``, such as ``model``.
        *names: Attribute names to read from it.

    Returns:
        The one attribute, or a tuple of them in order.

    Raises:
        ModelUnavailable: The vendored package is missing from this install.
    """
    target = f"{__package__.rpartition('.')[0]}.vendor.steppe.{module}"
    try:
        loaded = importlib.import_module(target)
    except ModuleNotFoundError as error:
        missing = str(error.name or "")
        if not missing.startswith(target.rpartition(".steppe.")[0]):
            raise
        raise ModelUnavailable(MISSING.format(error=f"no module {missing.rpartition('.modules.')[2]}")) from error
    values = tuple(getattr(loaded, name) for name in names)
    return values[0] if len(values) == 1 else values

#: ``folder_paths`` key, and the directory it names under ``models``.
FOLDER = "latent_upscale_models"

#: The two kinds of Steppe file.
UPSCALER = "upscaler"
TRANSLATOR = "translator"

#: Upscalers a run can fetch, by file name: the repository holding each.
UPSCALERS = {
    "steppe_wan_2_1_200M_1step.safetensors": "TensorForger/Steppe-Wan2.1",
    "steppe_wan_2_1_200M_base.safetensors": "TensorForger/Steppe-Wan2.1",
    "steppe_wan_2_1_20M_1step.safetensors": "TensorForger/Steppe-Wan2.1",
    "steppe_flux_2_200M_1step.safetensors": "TensorForger/Steppe-Flux.2",
    "steppe_flux_2_200M_base.safetensors": "TensorForger/Steppe-Flux.2",
    "steppe_flux_2_20M_1step.safetensors": "TensorForger/Steppe-Flux.2",
}

#: Translators a run can fetch, by file name: the repository holding each.
TRANSLATORS = {
    "steppe_h3_to_flux_2_200M_1step.safetensors": "TensorForger/Steppe-H3-to-Flux.2",
    "steppe_h3_to_flux_2_200M_base.safetensors": "TensorForger/Steppe-H3-to-Flux.2",
}

#: Every fetchable file, by file name: the repository holding it.
CHECKPOINTS = {**UPSCALERS, **TRANSLATORS}

#: Weight types a loader offers; ``auto`` is bfloat16 where the device supports it.
DTYPES = ("auto", "bfloat16", "float32")

#: Extensions a Steppe file carries.
SUFFIXES = (".safetensors",)

#: Activation memory per token and channel, and per chunk token and MLP channel, in elements.
BYTES_PER_TOKEN_FACTOR = 10
CHUNK_BYTES_FACTOR = 6


@dataclasses.dataclass(frozen=True)
class LoadedUpscaler:
    """An upscaler ready to run.

    Attributes:
        upscaler: The vendored ``SteppeUpscaler``.
        patcher: Its ComfyUI model patcher.
        name: The file name it was loaded from.
    """

    upscaler: object
    patcher: object
    name: str


@dataclasses.dataclass(frozen=True)
class LoadedTranslator:
    """A translator ready to run.

    Attributes:
        translator: The vendored ``SteppeTranslator``.
        patcher: Its ComfyUI model patcher.
        name: The file name it was loaded from.
    """

    translator: object
    patcher: object
    name: str


def _catalog(kind: str) -> dict:
    """The fetchable files of one kind."""
    return TRANSLATORS if kind == TRANSLATOR else UPSCALERS


def _info(path, kind: str):
    """The Steppe metadata of a file of ``kind``, or ``None`` for any other file."""
    parse_model_info, read_metadata = _steppe("model", "parse_model_info", "read_metadata")

    try:
        info = parse_model_info(str(path), read_metadata(str(path)))
    except Exception as error:
        logger.debug("%s carries no readable Steppe metadata (%s)", Path(path).name, error)
        return None
    if info is None or info.is_translator != (kind == TRANSLATOR):
        return None
    return info


_reported: set = set()


def _report_missing(error: ModelUnavailable) -> None:
    """Log a missing vendored package once per process."""
    text = str(error)
    if text not in _reported:
        _reported.add(text)
        logger.error("%s", text)


def available(kind: str = TRANSLATOR) -> list[str]:
    """Steppe files of one kind on disk, the released ones first in release order.

    Args:
        kind: :data:`UPSCALER` or :data:`TRANSLATOR`.

    Returns:
        Names relative to whichever model directory holds them.
    """
    found = []
    try:
        for name in model_files(FOLDER, suffixes=SUFFIXES):
            path = model_file_path(FOLDER, name)
            if path is not None and _info(path, kind) is not None:
                found.append(name)
    except ModelUnavailable as error:
        _report_missing(error)
        return []
    order = list(_catalog(kind))
    return sorted(found, key=lambda name: (order.index(Path(name).name) if Path(name).name in order
                                           else len(order), name))


def offered(kind: str = TRANSLATOR) -> list[str]:
    """What a menu of one kind lists: what is on disk, then what a run could fetch.

    Args:
        kind: :data:`UPSCALER` or :data:`TRANSLATOR`.

    Returns:
        Names on disk, followed by the fetchable ones not yet there when ``features.network``
        is on.
    """
    found = available(kind)
    if not network_enabled():
        return found
    on_disk = {Path(name).name for name in found}
    return found + [name for name in _catalog(kind) if name not in on_disk]


def _by_hand(name: str) -> str:
    """Where one of :data:`CHECKPOINTS` can be downloaded by hand, as a sentence."""
    return (
        f"Download {name} from https://huggingface.co/{CHECKPOINTS[name]} and save it in "
        f"ComfyUI/models/{FOLDER}."
    )


def resolve(name: str) -> Path:
    """Locate a Steppe file, fetching it when it is one of :data:`CHECKPOINTS`.

    Args:
        name: A name from :func:`offered`.

    Returns:
        The path to the file.

    Raises:
        ModelUnavailable: The file is not on disk and could not be fetched.
    """
    found = model_file_path(FOLDER, name)
    if found is not None:
        return found
    base = Path(str(name)).name
    directories = model_directories(FOLDER)
    if base in CHECKPOINTS and network_enabled() and directories:
        return _fetch(base, directories[0])
    searched = ", ".join(str(directory) for directory in directories) or "no directory at all"
    where = (
        f"{_by_hand(base)} Setting {NETWORK_FEATURE}: true in config.yaml fetches it on first use instead."
        if base in CHECKPOINTS
        else f"Put it in ComfyUI/models/{FOLDER}."
    )
    raise ModelUnavailable(f"The Steppe model {name} was not found. {where} Searched: {searched}.")


def _fetch(name: str, target: Path) -> Path:
    """Download one Steppe file into ``target``.

    Raises:
        DependencyError: ``huggingface_hub`` is not importable.
        ModelUnavailable: The download did not complete.
    """
    import shutil

    from .. import deps

    hub = deps.require("huggingface_hub", feature="features.network")
    repo_id = CHECKPOINTS[name]
    logger.info("fetching %s from %s into %s. This happens once; the file is kept.", name, repo_id, target)
    landing = target / f".{Path(name).stem}.download"
    try:
        target.mkdir(parents=True, exist_ok=True)
        fetched = hub.hf_hub_download(repo_id=repo_id, filename=name, local_dir=str(landing), token=False)
        final = target / name
        os.replace(fetched, final)
    except Exception as error:
        raise ModelUnavailable(
            f"The Steppe model {name} could not be fetched from https://huggingface.co/{repo_id} "
            f"({type(error).__name__}: {error}). {_by_hand(name)} Then restart ComfyUI."
        ) from error
    finally:
        shutil.rmtree(landing, ignore_errors=True)
    logger.info("%s is at %s", name, final)
    return final


def _dtype(name: str):
    """The torch dtype a :data:`DTYPES` name stands for on ComfyUI's compute device."""
    import torch

    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    import comfy.model_management

    try:
        bf16 = comfy.model_management.should_use_bf16(comfy.model_management.get_torch_device())
    except Exception:
        bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    return torch.bfloat16 if bf16 else torch.float32


def _wrong_kind(path: Path, kind: str) -> ValueError:
    """The error for a file that is not a Steppe file of ``kind``."""
    other = TRANSLATOR if kind == UPSCALER else UPSCALER
    loader = "Load Steppe Translator" if other == TRANSLATOR else "Load Steppe Upscaler"
    parse_model_info, read_metadata = _steppe("model", "parse_model_info", "read_metadata")

    try:
        info = parse_model_info(str(path), read_metadata(str(path)))
    except Exception:
        info = None
    if info is not None:
        return ValueError(f"{path.name} is a Steppe {other}; load it with {loader}.")
    return ValueError(f"{path.name} is not a Steppe {kind} (its file carries no Steppe metadata).")


def load_upscaler(name: str, dtype: str = "auto", device: str | None = None) -> LoadedUpscaler:
    """The upscaler in one file, built once and registered with ComfyUI's model management.

    Args:
        name: A name from :func:`offered` for :data:`UPSCALER`.
        dtype: One of :data:`DTYPES`.
        device: Device name for inference, or ``None`` for ComfyUI's compute device.

    Returns:
        The loaded upscaler.

    Raises:
        ModelUnavailable: The file is not on disk and could not be fetched.
        ValueError: The file is not a Steppe upscaler.
    """
    SteppeUpscaler, load_upscaler_file = _steppe("model", "SteppeUpscaler", "load_upscaler_file")

    path = resolve(name)
    info = _info(path, UPSCALER)
    if info is None:
        raise _wrong_kind(path, UPSCALER)
    weights = _dtype(dtype)
    key = ("steppe_upscaler", str(path), path.stat().st_mtime_ns, str(weights))
    backend = managed_module(key, lambda: load_upscaler_file(str(path), weights).model, device=device,
                             name="Steppe Upscaler")
    return LoadedUpscaler(SteppeUpscaler(backend.model, info), backend.patcher, path.name)


def load_translator(name: str, dtype: str = "auto", device: str | None = None) -> LoadedTranslator:
    """The translator in one file, built once and registered with ComfyUI's model management.

    Args:
        name: A name from :func:`offered` for :data:`TRANSLATOR`.
        dtype: One of :data:`DTYPES`.
        device: Device name for inference, or ``None`` for ComfyUI's compute device.

    Returns:
        The loaded translator.

    Raises:
        ModelUnavailable: The file is not on disk and could not be fetched.
        ValueError: The file is not a Steppe translator.
    """
    SteppeTranslator, load_translator_file = _steppe("translation", "SteppeTranslator", "load_translator_file")

    path = resolve(name)
    info = _info(path, TRANSLATOR)
    if info is None:
        raise _wrong_kind(path, TRANSLATOR)
    weights = _dtype(dtype)
    key = ("steppe_translator", str(path), path.stat().st_mtime_ns, str(weights))
    backend = managed_module(key, lambda: load_translator_file(str(path), weights).model, device=device,
                             name="Steppe Translator")
    return LoadedTranslator(SteppeTranslator(backend.model, info), backend.patcher, path.name)


def describe(loaded) -> dict:
    """What a loaded upscaler or translator is, as named strings.

    Args:
        loaded: A :class:`LoadedUpscaler` or :class:`LoadedTranslator`.

    Returns:
        ``file``, ``kind``, ``latent`` and ``parameters``, plus ``version`` where the file names one.
    """
    LATENT_SPACES = _steppe("latent_spaces", "LATENT_SPACES")

    model = getattr(loaded, "translator", None) or getattr(loaded, "upscaler", None)
    info = model.info
    target = LATENT_SPACES[info.latent_space].display_name if info.latent_space in LATENT_SPACES else info.latent_space
    if info.is_translator:
        source = LATENT_SPACES[info.source_latent_space].display_name \
            if info.source_latent_space in LATENT_SPACES else info.source_latent_space
        latent = f"{source} to {target}"
    else:
        latent = target
    count = sum(parameter.numel() for parameter in model.model.parameters())
    facts = {
        "file": loaded.name,
        "kind": "one step" if info.kind == "single_step" else "multi step",
        "latent": latent,
        "parameters": f"{count / 1e6:.0f} M",
        "dtype": str(next(model.model.parameters()).dtype).replace("torch.", ""),
    }
    if info.version:
        facts["version"] = info.version
    return facts


def _matches(samples, space) -> bool:
    """Whether a latent has the channel count and layout of a latent space."""
    if samples.shape[1] != space.channels:
        return False
    return samples.ndim == 4 or (samples.ndim == 5 and (space.video or samples.shape[2] == 1))


def _hint(samples, expected) -> str:
    """Advice for a latent of another latent space than ``expected``, or an empty string."""
    LATENT_SPACES = _steppe("latent_spaces", "LATENT_SPACES")

    if samples.ndim not in (4, 5):
        return ""
    for other in LATENT_SPACES.values():
        if other is expected or not _matches(samples, other):
            continue
        if any(name.startswith(f"steppe_{other.name}_") for name in UPSCALERS):
            return f" This looks like a {other.display_name} latent: load a steppe_{other.name}_* upscaler instead."
        if other.name == "h3_image":
            return (
                f" This looks like a {other.display_name} latent: translate it to FLUX.2 with "
                "Steppe Translate Latent first."
            )
    return ""


def _activation_bytes(model, tokens: int) -> float:
    """Rough peak activation memory of one pass over ``tokens`` output tokens, in bytes."""
    import torch

    config = model.config
    element = torch.finfo(model.dtype).bits // 8
    return element * (BYTES_PER_TOKEN_FACTOR * tokens * config.width
                      + CHUNK_BYTES_FACTOR * max(tokens, 65536) * config.mlp_hidden)


def _load_gpu(patcher, memory: float) -> None:
    """Move a patcher's model onto the compute device with ``memory`` bytes free beside it."""
    import comfy.model_management

    try:
        comfy.model_management.load_models_gpu([patcher], memory_required=memory, force_full_load=True)
    except TypeError:
        comfy.model_management.load_models_gpu([patcher], memory_required=memory)


def _progress(total: int):
    """A per-pass callback that advances ComfyUI's progress bar and honours a cancel."""
    import comfy.model_management
    import comfy.utils

    bar = comfy.utils.ProgressBar(max(1, int(total)))

    def on_pass() -> None:
        comfy.model_management.throw_exception_if_processing_interrupted()
        bar.update(1)

    return on_pass


def upscale(loaded, latent: dict, settings) -> tuple[dict, dict]:
    """A latent upscaled 2x in space, time or both by a Steppe upscaler.

    Args:
        loaded: A :class:`LoadedUpscaler`, or any object with ``upscaler`` and ``patcher``.
        latent: A ComfyUI LATENT.
        settings: A vendored ``UpscaleSettings``.

    Returns:
        ``(latent, facts)``: the upscaled LATENT, its noise mask dropped, and named strings
        saying what was done.

    Raises:
        ValueError: The latent is not of the upscaler's latent space.
    """
    import comfy.model_management

    count_model_passes, count_temporal_windows, target_size_of = _steppe(
        "sampling", "count_model_passes", "count_temporal_windows", "target_size_of"
    )

    upscaler = loaded.upscaler
    space = upscaler.latent_space
    samples = latent["samples"]
    if samples.ndim not in (4, 5) or not _matches(samples, space):
        raise ValueError(
            f"{upscaler.info.name} upscales {space.display_name} latents ({space.channels} channels; "
            f"{space.compatible_models}), got shape {tuple(samples.shape)}.{_hint(samples, space)}"
        )
    frames = samples.shape[2] if samples.ndim == 5 else 1
    temporal = settings.temporal and frames > 1 and upscaler.supports_temporal
    if settings.temporal and frames > 1 and not upscaler.supports_temporal:
        logger.info("%s upscales in space only; temporal is ignored", upscaler.info.name)
    if not settings.spatial and not temporal:
        logger.warning("Steppe: nothing to upscale (spatial off, and temporal off, one frame or an image model)")
        return latent, {"input": _shape(samples), "output": _shape(samples), "done": "nothing"}
    settings = upscaler.resolve_settings(dataclasses.replace(settings, temporal=temporal))
    patch = space.patch_size
    source = min(frames, settings.temporal_window + settings.temporal_context) if settings.temporal_window > 0 else frames
    size = target_size_of((source, samples.shape[-2] * patch, samples.shape[-1] * patch), settings.spatial, settings.temporal)
    _load_gpu(loaded.patcher, _activation_bytes(upscaler.model, size[0] * size[1] * size[2]))
    total = samples.shape[0] * count_temporal_windows(frames, settings) * count_model_passes(upscaler.model, settings)
    result = upscaler.upscale(samples, settings, loaded.patcher.load_device, _progress(total))
    output = {key: value for key, value in latent.items() if key != "noise_mask"}
    output["samples"] = result.to(comfy.model_management.intermediate_device())
    done = " and ".join(part for part, on in (("2x size", settings.spatial), ("2x frame rate", temporal)) if on)
    facts = {"input": _shape(samples), "output": _shape(result), "done": done,
             "steps": "1" if upscaler.is_single_step else str(settings.steps)}
    return output, facts


def translate(loaded, latent: dict, settings) -> tuple[dict, dict]:
    """A latent translated into another VAE's latent space by a Steppe translator.

    Args:
        loaded: A :class:`LoadedTranslator`, or any object with ``translator`` and ``patcher``.
        latent: A ComfyUI LATENT.
        settings: A vendored ``TranslateSettings``.

    Returns:
        ``(latent, facts)``: the translated LATENT, keeping ``batch_index``, and named strings
        saying what was done.

    Raises:
        ValueError: The latent is not of the translator's source latent space.
    """
    import comfy.model_management

    count_model_passes = _steppe("translation", "count_model_passes")

    translator = loaded.translator
    source, target = translator.source_space, translator.target_space
    samples = latent["samples"]
    if samples.ndim not in (4, 5) or not _matches(samples, source):
        hint = ""
        if samples.ndim in (4, 5) and _matches(samples, target):
            hint = f" This already is a {target.display_name} latent: decode or upscale it directly."
        raise ValueError(
            f"{translator.info.name} translates {source.display_name} latents ({source.channels} channels, "
            f"one picture; {source.compatible_models}) to {target.display_name} latents, got shape "
            f"{tuple(samples.shape)}.{hint}"
        )
    settings = translator.resolve_settings(settings)
    scale = source.spatial_compression // target.spatial_compression
    tokens = samples.shape[-2] * source.patch_size * scale * samples.shape[-1] * source.patch_size * scale
    _load_gpu(loaded.patcher, _activation_bytes(translator.model, tokens))
    total = samples.shape[0] * count_model_passes(translator.model, settings)
    result = translator.translate(samples, settings, loaded.patcher.load_device, _progress(total))
    output = {"samples": result.to(comfy.model_management.intermediate_device())}
    if "batch_index" in latent:
        output["batch_index"] = latent["batch_index"]
    facts = {"input": _shape(samples), "output": _shape(result),
             "done": f"{source.display_name} to {target.display_name}",
             "steps": "1" if translator.info.kind == "single_step" else str(settings.steps)}
    return output, facts


def _shape(samples) -> str:
    """A latent's shape as text."""
    return " x ".join(str(int(size)) for size in samples.shape)


def measure_hff(image) -> tuple[float, list[float]]:
    """The Steppe high frequency feature of an IMAGE batch, in ``[0, 1]``.

    Args:
        image: ``[N, H, W, C]`` in ``[0, 1]``.

    Returns:
        ``(mean, per_frame)``: the value of the batch's mean raw estimate, rounded to three
        places, and each frame's own value.
    """
    compute_raw_immerkaer, quantile_normalize = _steppe("hff", "compute_raw_immerkaer", "quantile_normalize")

    frames = image[..., :3].movedim(-1, 1).float()
    raw = compute_raw_immerkaer(frames)
    value = round(float(quantile_normalize(raw.mean(dim=0, keepdim=True)).item()), 3)
    return value, [round(float(item), 3) for item in quantile_normalize(raw)]
