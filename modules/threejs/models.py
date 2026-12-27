"""A 3D model file carried to the browser for a Three.js scene."""

from __future__ import annotations

__all__ = [
    "FORMATS", "MAX_BYTES", "MAX_SIDECARS", "SIDECARS", "SUFFIXES", "Carried", "carried", "carried_bytes",
    "checked_suffix",
]

import json
import re
from pathlib import Path, PureWindowsPath
from typing import NamedTuple
from urllib.parse import unquote

from ..interface import three_asset
from ..log import get_logger
from ..util import sandbox

logger = get_logger("threejs.models")

#: Suffixes a loader in the browser can read, against the content type they are served as.
FORMATS = {
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".vrm": "model/gltf-binary",
    ".obj": "text/plain",
    ".stl": "model/stl",
    ".dae": "model/vnd.collada+xml",
    ".fbx": "model/fbx",
    ".ply": "model/ply",
    ".3mf": "model/3mf",
}

#: The suffixes above, for a file menu.
SUFFIXES = tuple(FORMATS)

#: Largest model accepted, so one file cannot fill the asset store on its own.
MAX_BYTES = 512 * 1024 * 1024

#: Files a model names by relative path, against the content type they are served as. Each
#: is read from inside the model's own folder, sub-folders included.
SIDECARS = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".bmp": "image/bmp",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".tga": "image/x-tga",
    ".bin": "application/octet-stream",
    ".mtl": "model/mtl",
}

#: Most sidecars held for one model, and the most bytes across them.
MAX_SIDECARS = 24
MAX_SIDECAR_BYTES = 96 * 1024 * 1024


#: Bytes of a model read while looking for the names it references.
MAX_SCAN_BYTES = 64 * 1024 * 1024

#: A Collada image reference, everything up to the next tag.
_COLLADA_IMAGE = re.compile(r"<init_from>([^<]*)</init_from>", re.I)

#: One run of characters that are not whitespace.
_WORD = re.compile(r"\S+")


def _obj_libraries(text: str) -> list[str]:
    """The material libraries a Wavefront model names on its ``mtllib`` lines.

    Args:
        text: The model's text.

    Returns:
        What follows ``mtllib`` on each line, stripped, in the order found.
    """
    names = []
    for line in text.split("\n"):
        words = line.strip().split(None, 1)
        if len(words) == 2 and words[0].lower() == "mtllib":
            names.append(words[1])
    return names


def _mtl_maps(text: str) -> list[str]:
    """The texture files a Wavefront material library names on its ``map_`` lines.

    Args:
        text: The library's text.

    Returns:
        What follows each ``map_Kd`` style keyword and its ``-option value`` pairs, stripped,
        in the order found.
    """
    names = []
    for line in text.split("\n"):
        words = line.strip().split(None, 1)
        if len(words) < 2:
            continue
        key, rest = words
        if key[:4].lower() != "map_" or len(key) == 4:
            continue
        if not all(char.isalnum() or char == "_" for char in key[4:]):
            continue
        spans = [found.span() for found in _WORD.finditer(rest)]
        index = 0
        while (
            index + 2 < len(spans)
            and rest.startswith("-", spans[index][0])
            and spans[index][1] - spans[index][0] > 1
        ):
            index += 2
        names.append(rest[spans[index][0]:])
    return names


def _cleaned(name: str) -> str:
    """One name as a model spells it, decoded and with ``/`` separators.

    Args:
        name: The name as written in the model.

    Returns:
        The name, percent-decoded, stripped and with every backslash turned to ``/``.
    """
    return unquote(name.strip()).replace("\\", "/")


def _within(model: Path, name: str, report: bool = True) -> Path | None:
    """One file a model names, found inside the model's own folder.

    Args:
        model: The model on disk, already resolved through the containment layer.
        name: The name, as :func:`_cleaned` gives it.
        report: Log why a name was not found.

    Returns:
        The resolved file, or None where it resolves outside every permitted read root or
        the folder, or names no file. A name that leaves the folder, such as an absolute path
        from the machine the model was exported on, is looked for by its file name alone,
        beside the model.
    """
    note = logger.warning if report else logger.debug
    folder = model.resolve(strict=False).parent
    reason = sandbox.leaves_folder(name)
    if reason is not None:
        leaf = PureWindowsPath(name).name
        if not leaf or sandbox.leaves_folder(leaf) is not None:
            note("%s names %s, which %s, so it is not read", model.name, name, reason)
            return None
        name = leaf
    try:
        item = sandbox.resolve_read(folder.joinpath(*PureWindowsPath(name).parts))
    except (OSError, ValueError) as error:
        note("%s names %s, which is not read: %s", model.name, name, error)
        return None
    if not sandbox.contains(folder, item):
        note("%s names %s, which leads out of the model's folder, so it is not read", model.name, name)
        return None
    if not item.is_file():
        note("%s names %s, which is not in its folder, so it will be missing", model.name, name)
        return None
    return item


def _referenced(path: Path) -> list[str]:
    """The file names a model names, read out of the model itself.

    Args:
        path: The model on disk, already resolved through the containment layer.

    Returns:
        Names as :func:`_cleaned` gives them, in the order found, without duplicates.
        ``data:`` addresses are left out.
    """
    suffix = path.suffix.lower()
    if suffix not in (".dae", ".gltf", ".obj"):
        return []
    if path.stat().st_size > MAX_SCAN_BYTES:
        logger.warning("%s is too large to scan for the files it names", path.name)
        return []

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        logger.warning("%s could not be read to find what it names: %s", path.name, error)
        return []

    names: list[str] = []
    if suffix == ".dae":
        names = [found.strip() for found in _COLLADA_IMAGE.findall(text)]
    elif suffix == ".gltf":
        try:
            document = json.loads(text)
        except ValueError:
            return []
        if not isinstance(document, dict):
            return []
        for group in ("images", "buffers"):
            for entry in document.get(group) or []:
                where = entry.get("uri") if isinstance(entry, dict) else None
                if isinstance(where, str):
                    names.append(where)
    else:
        for library in _obj_libraries(text):
            names.append(library)
            if _cleaned(library).lower().startswith("data:"):
                continue
            beside = _within(path, _cleaned(library), report=False)
            if beside is None or beside.stat().st_size > MAX_SCAN_BYTES:
                continue
            try:
                names.extend(_mtl_maps(beside.read_text(encoding="utf-8", errors="replace")))
            except OSError:
                continue

    seen: list[str] = []
    for name in names:
        cleaned = _cleaned(name)
        if cleaned and not cleaned.lower().startswith("data:") and cleaned not in seen:
            seen.append(cleaned)
    return seen


def _sidecars(path: Path) -> dict[str, str]:
    """Hold the files a model names and answer where each is fetched.

    Args:
        path: The model on disk, already resolved through the containment layer.

    Returns:
        ``{file name: url}``, keyed on each file's name without its folders. A name that
        does not resolve inside the model's folder is left out and logged.
    """
    found: dict[str, str] = {}
    total = 0
    for name in _referenced(path):
        if len(found) >= MAX_SIDECARS:
            logger.warning("%s names more than %d files; the rest are not held", path.name, MAX_SIDECARS)
            break
        leaf = PureWindowsPath(name).name
        if leaf in found:
            continue
        item = _within(path, name)
        if item is None:
            continue
        content_type = SIDECARS.get(item.suffix.lower())
        if content_type is None:
            continue
        size = item.stat().st_size
        if total + size > MAX_SIDECAR_BYTES:
            logger.warning(
                "the files %s names pass %d MB, so %s and any after it are not held",
                path.name, MAX_SIDECAR_BYTES // 1048576, item.name,
            )
            break
        key = three_asset.keep(item.read_bytes(), content_type)
        found[leaf] = "%s?key=%s" % (three_asset.ROUTE, key)
        total += size
    return found


class Carried(NamedTuple):
    """One model held for the browser.

    Attributes:
        url: The address the browser fetches it from.
        format: Its suffix without the dot, which picks the loader.
        resources: ``{file name: url}`` for the files beside it that it names.
        body: The file's bytes.
    """

    url: str
    format: str
    resources: dict
    body: bytes


def checked_suffix(name: str, suffix: str, size: int) -> str:
    """A model's suffix, lowercase with its dot, once a loader reads it and its size fits.

    Args:
        name: The file name, for the refusal.
        suffix: The suffix, with or without its dot.
        size: The file's size in bytes.

    Returns:
        The suffix as a key of :data:`FORMATS`.

    Raises:
        ValueError: No loader reads the suffix, or the file is larger than :data:`MAX_BYTES`.
    """
    suffix = str(suffix or "").strip().lower()
    if suffix and not suffix.startswith("."):
        suffix = "." + suffix
    if suffix not in FORMATS:
        raise ValueError(
            f"{name} is a {suffix or 'suffixless'} file and the viewer reads "
            f"{', '.join(SUFFIXES)}. Convert it, or load it with Load 3D and save a .glb."
        )
    if size > MAX_BYTES:
        raise ValueError(
            f"{name} is {size / 1048576:.0f} MB and the limit is "
            f"{MAX_BYTES // 1048576} MB. Thin its largest part with Mesh Decimate, grow fewer "
            f"strands with Mesh Hair, or draw them as `ribbons`."
        )
    return suffix


def carried(path: Path) -> Carried:
    """Hold one model file for the browser and answer where to fetch it.

    Args:
        path: The model on disk, already resolved through the containment layer.

    Returns:
        The model held, with the files inside its folder that it names.

    Raises:
        ValueError: The suffix has no loader, or the file is larger than :data:`MAX_BYTES`.
        OSError: The file could not be read.
    """
    suffix = checked_suffix(path.name, path.suffix, path.stat().st_size)
    body = path.read_bytes()
    key = three_asset.keep(body, FORMATS[suffix])
    sidecars = _sidecars(path) if suffix not in (".glb", ".vrm", ".fbx", ".stl", ".3mf") else {}
    logger.info(
        "%s is held for the browser as %s, %.1f KB, with %d file(s) beside it",
        path.name, key, len(body) / 1024.0, len(sidecars),
    )
    return Carried("%s?key=%s" % (three_asset.ROUTE, key), suffix.lstrip("."), sidecars, body)


def carried_bytes(body: bytes, suffix: str, name: str) -> Carried:
    """Hold a model that arrived as bytes, with no folder to find its other files in.

    Args:
        body: The model's bytes.
        suffix: Its format, with or without the dot, such as ``glb``.
        name: What to call it in a refusal and in the log.

    Returns:
        The model held, with no files beside it.

    Raises:
        ValueError: The format has no loader, or the bytes pass :data:`MAX_BYTES`.
    """
    suffix = checked_suffix(name, suffix, len(body))
    key = three_asset.keep(body, FORMATS[suffix])
    logger.info("%s is held for the browser as %s, %.1f KB", name, key, len(body) / 1024.0)
    return Carried("%s?key=%s" % (three_asset.ROUTE, key), suffix.lstrip("."), {}, body)
