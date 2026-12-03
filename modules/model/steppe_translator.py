"""The Steppe MiniMax H3 Image to FLUX.2 latent translator: files found or fetched, built and registered.

The network lives in ``modules/vendor/steppe``. Its ``translate`` takes ``[B, 24, h, w]`` H3 Image
latents.
"""

from __future__ import annotations

import dataclasses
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

__all__ = ["CHECKPOINTS", "FOLDER", "Loaded", "available", "load", "offered", "resolve"]

logger = log.get_logger("steppe_translator")

#: ``folder_paths`` key, and the directory it names under ``models``.
FOLDER = "latent_upscale_models"

#: Translators a run can fetch, by file name: the repository holding each.
CHECKPOINTS = {
    "steppe_h3_to_flux_2_200M_1step.safetensors": "TensorForger/Steppe-H3-to-Flux.2",
    "steppe_h3_to_flux_2_200M_base.safetensors": "TensorForger/Steppe-H3-to-Flux.2",
}

#: Extensions a translator file carries.
SUFFIXES = (".safetensors",)


@dataclasses.dataclass(frozen=True)
class Loaded:
    """A translator ready to run.

    Attributes:
        translator: The vendored ``SteppeTranslator``.
        patcher: Its ComfyUI model patcher.
        name: The file name it was loaded from.
    """

    translator: object
    patcher: object
    name: str


def _info(path):
    """The Steppe metadata of an H3 Image translator file, or ``None`` for any other file."""
    from ..vendor.steppe.model import parse_model_info, read_metadata

    try:
        info = parse_model_info(str(path), read_metadata(str(path)))
    except Exception as error:
        logger.debug("%s carries no readable Steppe metadata (%s)", Path(path).name, error)
        return None
    if info is None or info.source_latent_space != "h3_image" or info.latent_space != "flux_2":
        return None
    return info


def available() -> list[str]:
    """Translator files on disk, the released single-step one first.

    Returns:
        Names relative to whichever model directory holds them.
    """
    found = []
    for name in model_files(FOLDER, suffixes=SUFFIXES):
        path = model_file_path(FOLDER, name)
        if path is not None and _info(path) is not None:
            found.append(name)
    order = list(CHECKPOINTS)
    return sorted(found, key=lambda name: (order.index(Path(name).name) if Path(name).name in order
                                           else len(order), name))


def offered() -> list[str]:
    """What the translator menu lists: what is on disk, then what a run could fetch.

    Returns:
        Names on disk, followed by the fetchable ones not yet there when ``features.network``
        is on.
    """
    found = available()
    if not network_enabled():
        return found
    on_disk = {Path(name).name for name in found}
    return found + [name for name in CHECKPOINTS if name not in on_disk]


def _by_hand(name: str) -> str:
    """Where one of :data:`CHECKPOINTS` can be downloaded by hand, as a sentence."""
    return (
        f"Download {name} from https://huggingface.co/{CHECKPOINTS[name]} and save it in "
        f"ComfyUI/models/{FOLDER}."
    )


def resolve(name: str) -> Path:
    """Locate a translator file, fetching it when it is one of :data:`CHECKPOINTS`.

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
    raise ModelUnavailable(f"The Steppe translator {name} was not found. {where} Searched: {searched}.")


def _fetch(name: str, target: Path) -> Path:
    """Download one translator file into ``target``.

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
            f"The Steppe translator {name} could not be fetched from https://huggingface.co/{repo_id} "
            f"({type(error).__name__}: {error}). {_by_hand(name)} Then restart ComfyUI."
        ) from error
    finally:
        shutil.rmtree(landing, ignore_errors=True)
    logger.info("%s is at %s", name, final)
    return final


def load(name: str, device: str | None = None) -> Loaded:
    """The translator in one file, built once and registered with ComfyUI's model management.

    Args:
        name: A name from :func:`offered`.
        device: Device name for inference, or ``None`` for ComfyUI's compute device.

    Returns:
        The loaded translator.

    Raises:
        ModelUnavailable: The file is not on disk and could not be fetched.
        ValueError: The file is not a MiniMax H3 Image to FLUX.2 translator.
    """
    import torch

    from ..vendor.steppe.translation import SteppeTranslator, load_translator_file

    path = resolve(name)
    info = _info(path)
    if info is None:
        raise ValueError(
            f"{Path(path).name} is not a Steppe MiniMax H3 Image to FLUX.2 translator. Pick "
            f"steppe_h3_to_flux_2_200M_1step.safetensors from ComfyUI/models/{FOLDER}."
        )
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    key = ("steppe_translator", str(path), path.stat().st_mtime_ns)
    backend = managed_module(key, lambda: load_translator_file(str(path), dtype).model, device=device,
                             name="Steppe Translator")
    return Loaded(SteppeTranslator(backend.model, info), backend.patcher, Path(path).name)
