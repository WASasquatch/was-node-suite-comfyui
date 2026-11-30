"""Conditioning stems: encoded prompt sections kept as files and joined into prompts.

A stem is a ``.safetensors`` file in ``models/conditioning_stems`` holding one section's tokens
and reference latents. Its key is its path below that folder, without the suffix.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F

from .. import log
from ..config import paths
from ..util import file_listing, sandbox
from ..util.kept import Kept
from . import h3_parts

__all__ = ["EXTENSION", "FOLDER", "KINDS", "LIBRARY_NAME", "NO_STEMS", "TAG", "Entry", "Piece", "Referencer", "blended", "build",
           "find", "has_marks", "invalidate", "join_pieces", "labels", "library_directories", "library_label",
           "load", "save",
           "scan", "split"]

logger = log.get_logger("latent.conditioning_stems")

#: The model folder stems are kept in, and the key an ``extra_model_paths`` entry uses for it.
FOLDER = "conditioning_stems"

#: The older library folder below the config directory, still read.
LIBRARY_NAME = "stems"

#: Suffix of a stem file.
EXTENSION = ".safetensors"

#: What a stem holds, in the order the widget offers them.
KINDS = ["subject", "scene", "look", "motion", "sound", "music", "other"]

#: The menu's only entry while the library is empty.
NO_STEMS = "No Conditioning Stems"

#: A stem named inside a prompt, as ``<stem:subjects/jason>``.
TAG = re.compile(r"<stem:\s*([^<>\r\n]{1,300}?)\s*>", re.IGNORECASE)

#: A stem named, or text saved as one, inside a prompt: ``<save:sound/rain>text</save>``. A
#: saved block lists its reference files after its key, as ``<save:subjects/Ann|ann.png [input]>``.
MARK = re.compile(
    r"<save:\s*(?P<save>[^<>\r\n]{1,4000}?)\s*>(?P<body>.*?)</save>"
    r"|<stem:\s*(?P<stem>[^<>:\r\n]{1,300}?)\s*(?::\s*(?P<weight>\d+(?:\.\d+)?)\s*)?>"
    r"|<blend:\s*(?P<first>[^<>:|\r\n]{1,300}?)\s*\|\s*(?P<second>[^<>:|\r\n]{1,300}?)\s*"
    r"(?::\s*(?P<bias>\d+(?:\.\d+)?)\s*)?>",
    re.IGNORECASE | re.DOTALL)

#: Metadata value marking a file as a stem, and the layout it was written in.
FORMAT = "1"

MAX_ENTRIES = 2000
MAX_DEPTH = 6
MAX_FILE_BYTES = 2 * 1024 * 1024 * 1024
MAX_TOKENS = 65536
MAX_WIDTH = 16384
MAX_REFERENCES = 16
MAX_NAME_CHARS = 120
MAX_DESCRIPTION_CHARS = 500
MAX_TEXT_CHARS = 20000
MAX_BLOCKS = 64

#: Largest strength a stem is placed at, as ``<stem:key:0.5>``.
MAX_WEIGHT = 1.0

#: What a reference block's description keeps besides its latents.
BLOCK_KEYS = ("kind", "latent_h", "latent_w", "latent_t", "ref_audio_t")

#: Longest edge of the picture a stem carries for the library.
THUMBNAIL_EDGE = 256

UNSAFE_NAME = frozenset('<>:"/\\|?*')


class Entry(NamedTuple):
    """One stem as the library lists it.

    Attributes:
        key: Path below the library without the suffix, ``/`` separated.
        path: The file.
        name: Its display name.
        kind: One of :data:`KINDS`.
        description: What it holds, as its author wrote it.
        tokens: Tokens it adds to a prompt.
        references: Reference pictures, clips and sounds it carries.
        has_text: Whether its prompt text is inside the file.
        digest: Hash of the text it was encoded from, or empty.
        stamp: Changes whenever the file does.
    """

    key: str
    path: str
    name: str
    kind: str
    description: str
    tokens: int
    references: int
    has_text: bool
    digest: str
    stamp: str


class Piece(NamedTuple):
    """One block of a built prompt.

    Attributes:
        stem: A stem's key, or empty for typed text.
        text: The typed text, or empty for a stem.
        save: Key the typed text is saved under as a stem, or empty.
        weight: Strength a stem is placed at, 0 to 1. For a blend, how far it leans from
            ``stem`` toward ``blend``.
        blend: Key of the second stem of a blend, or empty.
        files: Reference pictures, clips and sounds a saved block is encoded with, as file
            labels such as ``cast/ann.png [input]``.
    """

    stem: str
    text: str
    save: str = ""
    weight: float = 1.0
    blend: str = ""
    files: tuple = ()


class Referencer(NamedTuple):
    """How a saved block's reference files are read.

    Attributes:
        stamp: Called with the file labels; returns text that changes when a file does.
        encode: Called with the block's text and file labels; returns ``(conditioning,
            picture)``, the picture ``[B, H, W, C]`` for the library or None.
    """

    stamp: object
    encode: object


def _older() -> str:
    return os.path.join(os.fspath(paths.config_directory()), LIBRARY_NAME)


def library_directories() -> list[str]:
    """Folders stems are read from: each ``conditioning_stems`` model folder, then the older one."""
    try:
        from ..model import model_directories

        found = [os.fspath(folder) for folder in model_directories(FOLDER)]
    except Exception as error:
        logger.debug("the stem model folders could not be listed (%s)", type(error).__name__)
        found = []
    older = _older()
    if not found or os.path.isdir(older):
        found.append(older)
    return found


def library_directory() -> str:
    """The folder new stems are written to, which need not exist yet."""
    return library_directories()[0]


def _roots() -> list[str]:
    roots = []
    for folder in library_directories():
        try:
            roots.append(os.path.realpath(folder))
        except OSError:
            continue
    return roots


def library_label() -> str:
    """The library folder as users find it, such as ``ComfyUI/models/conditioning_stems``."""
    directory = library_directory()
    try:
        import folder_paths

        relative = os.path.relpath(os.path.realpath(directory), os.path.realpath(folder_paths.base_path))
    except Exception:
        return directory
    if relative == os.pardir or relative.startswith(os.pardir + os.sep):
        return directory
    return "ComfyUI/" + relative.replace(os.sep, "/")


def _header(path: str) -> dict:
    """A stem file's metadata, read without its tensors."""
    from safetensors import safe_open

    with safe_open(path, framework="pt") as handle:
        return dict(handle.metadata() or {})


def _number(value, most: int) -> int:
    try:
        return max(0, min(int(value), most))
    except (TypeError, ValueError):
        return 0


def _scan() -> tuple[Entry, ...]:
    found: list[Entry] = []
    for root in _roots():
        if os.path.isdir(root):
            _walk(root, found)
    first: dict[str, Entry] = {}
    for entry in found:
        first.setdefault(entry.key.casefold(), entry)
    return tuple(sorted(first.values(), key=lambda entry: entry.key.casefold()))


def _walk(root: str, found: list) -> None:
    """Add every stem below ``root`` to ``found``, up to :data:`MAX_ENTRIES` in all."""
    pending: list[tuple[str, str, int]] = [(root, "", 0)]
    while pending and len(found) < MAX_ENTRIES:
        directory, below, depth = pending.pop()
        try:
            with os.scandir(directory) as listing:
                items = sorted(listing, key=lambda item: item.name.casefold())
        except OSError:
            continue
        for item in items:
            if item.name.startswith("."):
                continue
            relative = f"{below}/{item.name}" if below else item.name
            try:
                if item.is_dir(follow_symlinks=False):
                    if depth < MAX_DEPTH and not file_listing.linked(item):
                        pending.append((item.path, relative, depth + 1))
                    continue
                if not item.name.lower().endswith(EXTENSION):
                    continue
                info = item.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_FILE_BYTES:
                    continue
                meta = _header(item.path)
            except Exception as error:
                logger.debug("a stem could not be listed (%s)", type(error).__name__)
                continue
            if meta.get("was_stem") != FORMAT:
                continue
            key = relative[: -len(EXTENSION)]
            kind = meta.get("kind", "")
            found.append(Entry(
                key=key,
                path=item.path,
                name=str(meta.get("name") or os.path.basename(key))[:MAX_NAME_CHARS],
                kind=kind if kind in KINDS else KINDS[-1],
                description=str(meta.get("description") or "")[:MAX_DESCRIPTION_CHARS],
                tokens=_number(meta.get("tokens"), MAX_TOKENS),
                references=_number(meta.get("references"), MAX_REFERENCES),
                has_text=bool(meta.get("text")),
                digest=str(meta.get("digest") or "")[:64],
                stamp=f"{info.st_size}:{info.st_mtime_ns}",
            ))


_library = Kept("conditioning stems", _scan, ())


def scan() -> tuple[Entry, ...]:
    """Every stem in the library, ordered by key."""
    return _library.get()


def invalidate() -> None:
    """Have the next request read the library again."""
    _library.expire()


def labels() -> list[str]:
    """The keys a menu offers, or ``[NO_STEMS]`` while the library is empty."""
    return [entry.key for entry in scan()] or [NO_STEMS]


def find(key: str, fresh: bool = False) -> Entry | None:
    """The stem a key names, or None.

    Args:
        key: A key from :func:`labels`, with or without the suffix, in either case.
        fresh: Read the folder again before giving up.
    """
    wanted = str(key or "").strip().replace("\\", "/").strip("/")
    if wanted.lower().endswith(EXTENSION):
        wanted = wanted[: -len(EXTENSION)]
    wanted = wanted.casefold()
    for listing in ((scan,) if not fresh else (scan, _library.read_now)):
        for entry in listing():
            if entry.key.casefold() == wanted:
                return entry
    return None


def _file_name(name: str) -> str:
    cleaned = "".join("_" if char in UNSAFE_NAME or ord(char) < 32 else char for char in name)
    cleaned = cleaned.strip(" .")[:MAX_NAME_CHARS].rstrip(" .")
    if not cleaned:
        raise ValueError(f"the name `{name}` leaves no usable file name. Use letters or numbers in it.")
    return cleaned


def _folder(folder: str) -> str:
    typed = str(folder or "").strip()
    if not typed.replace("\\", "/").strip("/"):
        return ""
    reason = sandbox.leaves_folder(typed)
    if reason is not None:
        raise sandbox.PathNotAllowed(
            f"refusing the folder `{folder}`: it {reason}. Type a folder inside the stem library, "
            "such as subjects/male")
    return "/".join(part.strip() for part in typed.replace("\\", "/").split("/") if part.strip())


def _thumbnail(image) -> torch.Tensor | None:
    """A picture's first frame as ``[h, w, 3]`` uint8, at most :data:`THUMBNAIL_EDGE` a side."""
    if not torch.is_tensor(image) or image.ndim != 4 or image.shape[-1] < 3:
        return None
    frame = image[:1, :, :, :3].movedim(-1, 1).float()
    scale = THUMBNAIL_EDGE / max(frame.shape[2], frame.shape[3])
    if scale < 1.0:
        size = (max(1, round(frame.shape[2] * scale)), max(1, round(frame.shape[3] * scale)))
        frame = torch.nn.functional.interpolate(frame, size=size, mode="area")
    return (frame[0].movedim(0, -1).clamp(0, 1) * 255).round().to(torch.uint8).cpu().contiguous()


def save(conditioning, name: str, folder: str = "", kind: str = KINDS[-1], description: str = "",
         text: str = "", image=None, overwrite: bool = False, digest: str = "") -> Entry:
    """Write a conditioning's first entry into the library as a stem.

    Args:
        conditioning: The encoded section.
        name: Display name, and the file's name.
        folder: Folder below the library, ``/`` separated, or empty.
        kind: One of :data:`KINDS`.
        description: What the stem holds.
        text: The prompt text to keep inside the file, or empty to leave it out.
        image: A picture for the library, ``[B, H, W, C]``, or None.
        overwrite: Replace a stem already at that key.
        digest: Hash of the text it was encoded from, to tell when that text changes.

    Returns:
        The stem as the library lists it.

    Raises:
        ValueError: The conditioning is empty or too large, the name is unusable, or a stem
            is already there and ``overwrite`` is off.
        PathNotAllowed: The folder leaves the library.
    """
    from safetensors.torch import save_file

    if not conditioning:
        raise ValueError("Save Conditioning Stem was given an empty conditioning. Wire an encoded prompt section.")
    tokens, options = conditioning[0][0], conditioning[0][1]
    if tokens.ndim != 3 or tokens.shape[0] != 1 or not 0 < tokens.shape[1] <= MAX_TOKENS:
        raise ValueError(
            f"Save Conditioning Stem takes one prompt of up to {MAX_TOKENS} tokens; this one is "
            f"{tuple(tokens.shape)}.")
    title = str(name or "").strip()
    if not title:
        raise ValueError("the stem has no name. Type one, such as Jason Duvall.")
    below = _folder(folder)
    relative = f"{below}/{_file_name(title)}{EXTENSION}" if below else f"{_file_name(title)}{EXTENSION}"
    root = Path(os.path.realpath(library_directory()))
    target = Path(os.path.realpath(os.path.join(os.fspath(root), *relative.split("/"))))
    if not sandbox.contains(root, target):
        raise sandbox.PathNotAllowed(f"refusing to write `{relative}`: it is outside the stem library.")
    if os.path.lexists(target) and not overwrite:
        raise ValueError(
            f"`{relative[: -len(EXTENSION)]}` is already in the stem library. Turn overwrite on, or "
            "type another name.")

    tensors = {
        "cond": tokens.detach().cpu().contiguous(),
        "tags": h3_parts.tags_of(conditioning[0]).to(torch.uint8).contiguous(),
    }
    blocks = []
    for index, block in enumerate(list(options.get("minimax_refs") or ())[:MAX_REFERENCES]):
        kept = {key: block[key] for key in BLOCK_KEYS if isinstance(block.get(key), (int, str))}
        for key in ("latent", "audio_latent"):
            if torch.is_tensor(block.get(key)):
                tensors[f"ref.{index}.{key}"] = block[key].detach().cpu().contiguous()
        blocks.append(kept)
    picture = _thumbnail(image)
    if picture is not None:
        tensors["thumbnail"] = picture
    meta = {
        "was_stem": FORMAT,
        "name": title[:MAX_NAME_CHARS],
        "kind": kind if kind in KINDS else KINDS[-1],
        "description": str(description or "").strip()[:MAX_DESCRIPTION_CHARS],
        "tokens": str(int(tokens.shape[1])),
        "width": str(int(tokens.shape[2])),
        "references": str(len(blocks)),
        "refs": json.dumps(blocks),
    }
    if digest:
        meta["digest"] = str(digest)[:64]
    kept_text = str(text or "").strip()[:MAX_TEXT_CHARS]
    if kept_text:
        meta["text"] = kept_text
    os.makedirs(os.path.dirname(target), exist_ok=True)
    partial = f"{target}.part"
    try:
        save_file(tensors, partial, metadata=meta)
        os.replace(partial, target)
    finally:
        if os.path.lexists(partial):
            os.remove(partial)
    invalidate()
    entry = find(relative, fresh=True)
    if entry is None:
        raise ValueError(f"`{relative}` was written but is not listed. Press R to refresh the menu.")
    return entry


def load(entry: Entry):
    """A stem's conditioning.

    Returns:
        ``(conditioning, text, thumbnail)``: one ``[tokens, options]`` entry, the prompt text
        the file carries or empty, and its picture as ``[h, w, 3]`` uint8 or None.

    Raises:
        ValueError: The file is not a stem, or what it holds is out of range.
    """
    from safetensors.torch import load_file

    path = Path(os.path.realpath(entry.path))
    if not any(sandbox.contains(Path(root), path) for root in _roots()):
        raise sandbox.PathNotAllowed(f"refusing to read the stem `{entry.key}`: it is outside the stem library.")
    if os.path.getsize(path) > MAX_FILE_BYTES:
        raise ValueError(f"the stem `{entry.key}` is larger than a stem can be, so it was not read.")
    meta = _header(os.fspath(path))
    if meta.get("was_stem") != FORMAT:
        raise ValueError(f"`{entry.key}` is not a conditioning stem. Save one with Save Conditioning Stem.")
    tensors = load_file(os.fspath(path))
    tokens = tensors.get("cond")
    if (tokens is None or tokens.ndim != 3 or tokens.shape[0] != 1
            or not 0 < tokens.shape[1] <= MAX_TOKENS or not 0 < tokens.shape[2] <= MAX_WIDTH):
        raise ValueError(f"the stem `{entry.key}` holds no usable prompt tokens. Save it again.")
    tags = tensors.get("tags")
    if tags is None or tags.numel() != tokens.shape[1]:
        tags = torch.ones(tokens.shape[1], dtype=torch.uint8)
    options = {h3_parts.TAGS: tags.reshape(1, -1).to(torch.long)}
    try:
        blocks = json.loads(meta.get("refs") or "[]")
    except ValueError:
        blocks = []
    references = []
    for index, block in enumerate(blocks[:MAX_REFERENCES] if isinstance(blocks, list) else ()):
        if not isinstance(block, dict):
            continue
        kept = {key: block[key] for key in BLOCK_KEYS if isinstance(block.get(key), (int, str))}
        latent = tensors.get(f"ref.{index}.latent")
        if latent is not None:
            if latent.ndim != 5 or latent.shape[0] != 1:
                raise ValueError(f"the stem `{entry.key}` carries a reference of the wrong shape. Save it again.")
            kept["latent"] = latent
            kept["latent_h"], kept["latent_w"] = int(latent.shape[3]), int(latent.shape[4])
            if "latent_t" in kept:
                kept["latent_t"] = int(latent.shape[2])
        sound = tensors.get(f"ref.{index}.audio_latent")
        if sound is not None:
            kept["audio_latent"] = sound
            if "ref_audio_t" in kept:
                kept["ref_audio_t"] = int(sound.shape[-1])
        elif "audio_latent" in block or kept.get("kind") in ("video", "video_audio"):
            kept.setdefault("audio_latent", None)
        references.append(kept)
    if references:
        options["minimax_refs"] = references
    return [[tokens, options]], str(meta.get("text") or ""), tensors.get("thumbnail")


def _digest(text: str) -> str:
    return hashlib.sha256(" ".join(str(text).split()).encode("utf-8")).hexdigest()


def _opening(text: str) -> str:
    """A text's first sentence without its section name, for a description."""
    body = " ".join(str(text).split())
    body = re.sub(r"^[a-z_]+:\s*", "", body)
    return re.split(r"(?<=[.!?])\s", body, maxsplit=1)[0][:MAX_DESCRIPTION_CHARS]


def _kind_of(key: str) -> str:
    """The kind the first folder naming one gives, as ``minimax-h3-video/sound/rain`` is a sound."""
    for folder in key.split("/")[:-1]:
        named = folder.strip().casefold().rstrip("s")
        if named in KINDS:
            return named
    return KINDS[-1]


def split(prompt: str) -> list[Piece]:
    """A prompt cut into typed text, the stems it names and the text it saves, in order."""
    pieces: list[Piece] = []
    at = 0
    text = str(prompt or "")
    for match in MARK.finditer(text):
        before = text[at:match.start()]
        if before.strip():
            pieces.append(Piece("", before.strip("\n"), ""))
        if match.group("save") is not None:
            key, *files = (part.strip() for part in match.group("save").split("|"))
            if match.group("body").strip() and key:
                pieces.append(Piece("", match.group("body").strip("\n"), key,
                                    files=tuple(name for name in files if name)[:MAX_REFERENCES]))
        elif match.group("first") is not None:
            bias = match.group("bias")
            pieces.append(Piece(match.group("first").strip(), "", "",
                                min(1.0, float(bias)) if bias else 0.5, match.group("second").strip()))
        else:
            weight = match.group("weight")
            pieces.append(Piece(match.group("stem").strip(), "", "",
                                min(MAX_WEIGHT, float(weight)) if weight else 1.0))
        at = match.end()
    if text[at:].strip():
        pieces.append(Piece("", text[at:].strip("\n"), ""))
    return pieces[:MAX_BLOCKS]


def _faded(tokens: torch.Tensor, weight: float) -> torch.Tensor:
    """A stem's tokens moved toward their own mean token: 1 = as saved, 0 = the mean alone."""
    centre = tokens.float().mean(dim=1, keepdim=True)
    return (centre + (tokens.float() - centre) * float(weight)).to(tokens.dtype)


def _resampled(tokens: torch.Tensor, count: int) -> torch.Tensor:
    """A ``[1, tokens, width]`` sequence stretched or squeezed to ``count`` tokens."""
    if tokens.shape[1] == count:
        return tokens
    return F.interpolate(tokens.transpose(1, 2), size=count, mode="linear", align_corners=True).transpose(1, 2)


def blended(first: torch.Tensor, second: torch.Tensor, bias: float) -> torch.Tensor:
    """Two stems' tokens mixed along the arc between them: 0 = the first, 1 = the second."""
    bias = min(1.0, max(0.0, float(bias)))
    count = max(1, round(first.shape[1] + (second.shape[1] - first.shape[1]) * bias))
    a = _resampled(first.float(), count)
    b = _resampled(second.float().to(first.device), count)
    size_a = a.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    size_b = b.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cosine = ((a / size_a) * (b / size_b)).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    angle = torch.acos(cosine)
    sine = torch.sin(angle)
    arc = (torch.sin((1.0 - bias) * angle) * a + torch.sin(bias * angle) * b) / sine.clamp_min(1e-6)
    straight = a + (b - a) * bias
    return torch.where(sine < 1e-4, straight, arc).to(first.dtype)


def _blend(piece: Piece):
    """The conditioning of a blend block.

    Raises:
        ValueError: A stem it names is missing, carries references, or the two come from
            different text encoders.
    """
    parts = []
    for key in (piece.stem, piece.blend):
        entry = find(key, fresh=True)
        if entry is None:
            raise ValueError(
                f"`<blend:{piece.stem}|{piece.blend}>` names `{key}`, which is not in "
                f"{library_label()}. Pick both stems on the builder.")
        part = load(entry)[0]
        if part[0][1].get("minimax_refs"):
            raise ValueError(
                f"`{entry.key}` carries reference pictures or sound, and a blend mixes text only. "
                "Blend two looks, sounds or scenes, and place the subject as its own block.")
        parts.append(part)
    first, second = parts[0][0][0], parts[1][0][0]
    if first.shape[2] != second.shape[2]:
        raise ValueError(
            f"`{piece.stem}` and `{piece.blend}` were made with different text encoders, so they "
            "cannot be blended.")
    tokens = blended(first, second, piece.weight)
    return [[tokens, {h3_parts.TAGS: torch.ones(1, tokens.shape[1], dtype=torch.long)}]]


def has_marks(prompt: str) -> bool:
    """Whether a prompt names or saves any stem."""
    return MARK.search(str(prompt or "")) is not None


def join_pieces(pieces, encode, conditioning=None, keep_text: bool = False, referencer=None):
    """One conditioning from blocks of typed text and stems.

    Args:
        pieces: The blocks, from :func:`split`.
        encode: Called with a piece of typed text; returns its conditioning.
        conditioning: A conditioning the blocks follow, or None.
        keep_text: A stem saved from typed text keeps that text and opens its description
            with it.
        referencer: A :class:`Referencer` for saved blocks that list reference files, or None.

    Returns:
        ``(conditioning, rows)``: the joined prompt, and one ``(what, name, tokens)`` row per
        block, ``what`` being ``stem``, ``saved``, ``text`` or ``conditioning``.

    Raises:
        ValueError: There is nothing to join, a block names a stem the library lacks, or a
            saved block lists reference files and ``referencer`` is None.
    """
    joined = conditioning or None
    rows = []
    if joined:
        rows.append(("conditioning", "wired in", h3_parts.tokens(joined)))
    for piece in pieces:
        if piece.blend:
            part = _blend(piece)
            rows.append(("blend", f"{piece.stem} + {piece.blend} at {piece.weight:g}", h3_parts.tokens(part)))
        elif piece.stem:
            entry = find(piece.stem, fresh=True)
            if entry is None:
                raise ValueError(
                    f"`<stem:{piece.stem}>` names no stem in {library_label()}. Pick one on the "
                    "builder, or save it with Save Conditioning Stem.")
            part = load(entry)[0]
            named = entry.key
            if piece.weight != 1.0:
                part = [[_faded(part[0][0], piece.weight), part[0][1]]]
                named = f"{entry.key} at {piece.weight:g}"
            rows.append(("stem", named, h3_parts.tokens(part)))
        elif piece.save:
            if piece.files and referencer is None:
                raise ValueError(
                    f"`<save:{piece.save}>` lists reference files, which this node cannot read. "
                    "Build it on Conditioning Stem Builder with the H3 video VAE wired into vae.")
            digest = _digest(piece.text + ("\n" + referencer.stamp(piece.files) if piece.files else ""))
            entry = find(piece.save, fresh=True)
            if entry is not None and entry.digest == digest:
                part = load(entry)[0]
                rows.append(("stem", entry.key, h3_parts.tokens(part)))
            else:
                picture = None
                if piece.files:
                    part, picture = referencer.encode("\n\n" + piece.text.lstrip("\n"), piece.files)
                else:
                    part = encode("\n\n" + piece.text.lstrip("\n"))
                folder, _, name = piece.save.replace("\\", "/").rpartition("/")
                entry = save(part, name, folder, _kind_of(piece.save), overwrite=True,
                             digest=digest, image=picture,
                             description=_opening(piece.text) if keep_text else "",
                             text=piece.text if keep_text else "")
                rows.append(("saved", entry.key, h3_parts.tokens(part)))
        else:
            text = piece.text if joined is None else "\n\n" + piece.text.lstrip("\n")
            part = encode(text)
            rows.append(("text", " ".join(piece.text.split())[:60], h3_parts.tokens(part)))
        joined = part if joined is None else h3_parts.join(joined, part)
    if joined is None:
        raise ValueError("the prompt is empty. Add a stem or type some text.")
    return joined, rows


def build(prompt: str, encode, conditioning=None, keep_text: bool = False, referencer=None):
    """One conditioning from a prompt's typed text and the stems it names or saves.

    Args:
        prompt: Text with ``<stem:key>`` tags and ``<save:key>text</save>`` blocks.
        encode: Called with a piece of typed text; returns its conditioning.
        conditioning: A conditioning the prompt follows, or None.
        keep_text: As :func:`join_pieces`.
        referencer: As :func:`join_pieces`.

    Returns:
        As :func:`join_pieces`.
    """
    return join_pieces(split(prompt), encode, conditioning, keep_text, referencer)
