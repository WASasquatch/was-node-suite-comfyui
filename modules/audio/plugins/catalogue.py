"""The audio plug-ins installed on this machine, and the presets that lie with them.

Only the folders plug-ins are installed in, and those ``plugins.folders`` in config.yaml names, are looked through.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ...config import load_config, state_file
from ...config.paths import env_value
from ...log import get_logger
from ...util.file_listing import linked

__all__ = ["Entry", "entries", "find", "folders", "labels", "learned", "preset_file", "presets"]

logger = get_logger("audio.plugins")

#: Endings of the plug-in files listed, and of the presets read.
SORTS = {".vst3": "vst3", ".clap": "clap"}
PRESETS = (".vstpreset", ".fxp")

#: Folders walked below each root, plug-ins listed, presets listed for one plug-in, and seconds a listing is good for.
MAX_DEPTH, MAX_FOLDERS, MAX_PLUGINS, MAX_PRESETS, FRESH = 6, 20_000, 4000, 20_000, 20.0

#: Bytes one preset may hold.
MAX_PRESET_BYTES = 128 * 1024 * 1024

#: The state file that remembers what each plug-in file holds.
KNOWN = "audio_plugins.json"


@dataclass(frozen=True)
class Entry:
    """One plug-in.

    Attributes:
        key: What menus call it.
        name: Its own name.
        sort: ``vst3`` or ``clap``.
        path: Its file.
        id: Its id inside the file, or empty until the file has been opened once.
        instrument: Whether it plays notes, or ``None`` until the file has been opened once.
        vendor: Who made it, or empty until the file has been opened once.
    """

    key: str
    name: str
    sort: str
    path: Path
    id: str = ""
    instrument: bool | None = field(default=None, compare=False)
    vendor: str = field(default="", compare=False)


def folders() -> list[Path]:
    """The folders plug-ins are looked for in."""
    home = Path.home()
    if sys.platform == "win32":
        shared = env_value("COMMONPROGRAMFILES") or r"C:\Program Files\Common Files"
        own = os.path.join(env_value("LOCALAPPDATA") or str(home / "AppData" / "Local"), "Programs", "Common")
        found = [Path(root, sort) for root in (shared, own) for sort in ("VST3", "CLAP")]
    elif sys.platform == "darwin":
        found = [root / "Library" / "Audio" / "Plug-Ins" / sort for root in (Path("/"), home) for sort in ("VST3", "CLAP")]
    else:
        found = [Path(root, sort) for sort in ("vst3", "clap") for root in ("/usr/lib", "/usr/local/lib")] + [home / ".vst3", home / ".clap"]
    named = (load_config().get("plugins") or {}).get("folders") or []
    return found + [Path(str(each)).expanduser() for each in named if str(each).strip()]


def _walked(root: Path, wanted):
    """Files and bundles below a folder with one of some endings, links and other plug-ins' insides left out."""
    waiting, seen = [(str(root), 0)], 0
    while waiting and seen < MAX_FOLDERS:
        folder, depth = waiting.pop()
        seen += 1
        try:
            held = sorted(os.scandir(folder), key=lambda each: each.name.lower())
        except OSError:
            continue
        for each in held:
            ending = os.path.splitext(each.name)[1].lower()
            try:
                if ending in wanted:
                    yield Path(each.path)
                elif not linked(each) and each.is_dir(follow_symlinks=False) and depth < MAX_DEPTH and ending not in SORTS:
                    waiting.append((each.path, depth + 1))
            except OSError:
                continue


_lock = threading.Lock()
_held: dict = {}


def _stamp(path: Path) -> list:
    try:
        about = path.stat()
        return [about.st_size, int(about.st_mtime)]
    except OSError:
        return []


def _known() -> dict:
    """What earlier openings learned of each plug-in file."""
    if "known" not in _held:
        try:
            read = json.loads(state_file(KNOWN).read_text(encoding="utf-8"))
            _held["known"] = read if isinstance(read, dict) else {}
        except (OSError, ValueError):
            _held["known"] = {}
    return _held["known"]


def learned(entry: Entry, classes: list[dict]) -> None:
    """Remember what a plug-in file holds, so menus can tell instruments from effects."""
    held = {"stamp": _stamp(entry.path), "classes": [
        {"id": str(each.get("id", ""))[:200], "name": str(each.get("name", ""))[:200], "vendor": str(each.get("vendor", ""))[:200],
         "instrument": bool(each.get("instrument"))} for each in classes[:512]]}
    with _lock:
        known = _known()
        if known.get(str(entry.path)) == held:
            return
        known[str(entry.path)] = held
        _held.pop("entries", None)
        target = state_file(KNOWN)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(known), encoding="utf-8")
        except OSError as error:
            logger.debug("what the plug-ins hold could not be kept (%s)", error)


def entries() -> list[Entry]:
    """Every plug-in installed, by name."""
    with _lock:
        held = _held.get("entries")
        if held and time.monotonic() - held[0] < FRESH:
            return held[1]
        known, found, taken = _known(), [], set()
        for root in folders():
            for path in _walked(root, SORTS):
                if len(found) >= MAX_PLUGINS or str(path) in taken:
                    continue
                taken.add(str(path))
                sort = SORTS[path.suffix.lower()]
                about = known.get(str(path)) or {}
                classes = about.get("classes") if about.get("stamp") == _stamp(path) else None
                for each in classes or [{"id": "", "name": path.stem, "instrument": None, "vendor": ""}]:
                    found.append((each["name"] or path.stem, sort, path, each["id"], each["instrument"], each["vendor"]))
        found.sort(key=lambda each: (each[0].lower(), each[1] != "vst3", str(each[2])))
        listed, keys = [], set()
        for name, sort, path, code, instrument, vendor in found:
            key, number = f"{name} ({sort.upper()})", 2
            while key in keys:
                key, number = f"{name} ({sort.upper()} {number})", number + 1
            keys.add(key)
            listed.append(Entry(key, name, sort, path, code, instrument, vendor))
        _held["entries"] = (time.monotonic(), listed)
        return listed


def labels(instrument: bool) -> list[str]:
    """What a menu offers: instruments or effects, and those not opened yet."""
    return [entry.key for entry in entries() if entry.instrument in (None, instrument)]


def find(key: str) -> Entry | None:
    """The plug-in a menu entry names, or ``None``. A name is only ever looked up, never read as a path."""
    return next((entry for entry in entries() if entry.key == key), None)


def _preset_roots(entry: Entry) -> list[Path]:
    """Folders a plug-in's presets may lie in."""
    home, roots = Path.home(), []
    if sys.platform == "win32":
        parents = [home / "Documents" / "VST3 Presets", Path(env_value("APPDATA") or home) / "VST3 Presets",
                   Path(env_value("PROGRAMDATA") or r"C:\ProgramData") / "VST3 Presets"]
    elif sys.platform == "darwin":
        parents = [home / "Library" / "Audio" / "Presets", Path("/Library/Audio/Presets")]
    else:
        parents = [home / ".vst3" / "presets", Path("/usr/share/vst3/presets"), Path("/usr/local/share/vst3/presets")]
    if entry.vendor:
        roots += [parent / entry.vendor / entry.name for parent in parents]
    # A plug-in unpacked into a folder of its own keeps its sounds beside it. Where an instrument stands there too, they are its.
    beside = [each for each in entries() if each.path.parent == entry.path.parent and each.instrument]
    if entry.path.parent not in folders() and (entry.instrument or not beside):
        roots.append(entry.path.parent)
    return roots


def _listed(entry: Entry) -> dict[str, Path]:
    held = _held.setdefault("presets", {}).get(entry.key)
    if held and time.monotonic() - held[0] < FRESH * 6:
        return held[1]
    found: dict[str, Path] = {}
    for root in _preset_roots(entry):
        if not root.is_dir():
            continue
        for path in _walked(root, PRESETS):
            if len(found) >= MAX_PRESETS:
                break
            parts = path.relative_to(root).with_suffix("").parts
            name = "/".join(parts[1:] if len(parts) > 2 and parts[0].lower().endswith("data") else parts)
            found.setdefault(name, path)
    found = dict(sorted(found.items(), key=lambda pair: pair[0].lower()))
    _held["presets"][entry.key] = (time.monotonic(), found)
    return found


def presets(entry: Entry) -> list[str]:
    """Names of the presets that lie with a plug-in."""
    return list(_listed(entry))


def preset_file(entry: Entry, name: str) -> bytes:
    """The bytes of a preset, by its name in the plug-in's list or as a file ComfyUI may read.

    Raises:
        ValueError: No such preset lies with the plug-in or in a folder that may be read, or it is too large.
        PathNotAllowed: The file named lies outside every folder that may be read.
    """
    found = _listed(entry).get(name)
    if found is None:
        from ...io import picker

        chosen = picker.resolve(name, PRESETS)
        if chosen is None:
            raise ValueError(f"no preset called '{str(name)[:120]}' lies with {entry.name}. Pick one from its list, or put a .vstpreset or "
                             ".fxp file in ComfyUI's input folder and name it")
        found = Path(chosen)
    with open(found, "rb") as handle:
        data = handle.read(MAX_PRESET_BYTES + 1)
    if len(data) > MAX_PRESET_BYTES:
        raise ValueError(f"the preset is larger than {MAX_PRESET_BYTES // 1048576} MB")
    return data
