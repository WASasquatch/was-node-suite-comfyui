"""Civitai's page for a LoRA file, found by the file's SHA-256, and up to four of its pictures.

``POST /was/lora/civitai`` looks one up while ``features.network`` is on; the ``GET`` routes
answer what ``civitai_cache`` in the state directory holds.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import threading
import time
from html.parser import HTMLParser
from urllib.parse import urlsplit

from .. import log
from .channel import NO_STORE

__all__ = ["IMAGE_ROUTE", "ROUTE", "cached", "image_path", "look_up", "register_routes"]

logger = log.get_logger("interface.civitai")

#: The routes answering lookups and pictures.
ROUTE = "/was/lora/civitai"
IMAGE_ROUTE = "/was/lora/civitai_image"

#: The one host asked about a file, the path it is asked on, and the path of a model's record.
API_HOST = "civitai.com"
API_PATH = "/api/v1/model-versions/by-hash/"
MODEL_PATH = "/api/v1/models/"

#: Characters of a model's description kept, and most tags and versions answered.
MOST_MODEL_DESCRIPTION = 6000
MOST_TAGS = 20
MOST_VERSIONS = 20

#: The host pictures are asked from, and the domain a redirect may land on.
IMAGE_HOST = "image.civitai.com"
CIVITAI_DOMAIN = "civitai.com"

#: Size options asked of Civitai's picture host: a still frame, and a short clip of a video.
STILL_OPTIONS = "anim=false,width=450"
CLIP_OPTIONS = "transcode=true,width=450"

#: Seconds a request to Civitai may take.
TIMEOUT = 20

#: Largest answer read from the lookup, largest picture and largest clip, in bytes.
MOST_ANSWER = 4 << 20
MOST_PICTURE = 8 << 20
MOST_CLIP = 16 << 20

#: Pictures kept per file.
MOST_PICTURES = 4

#: Characters of a description kept.
MOST_DESCRIPTION = 4000

#: Bytes read at a time while hashing.
CHUNK = 8 << 20

#: Largest request body the lookup route reads.
MOST_BODY = 4096

#: What the lookup asks Civitai as.
AGENT = "WAS-Node-Suite"

#: Picture types kept, by their first bytes.
PICTURE_KINDS = ((b"\xff\xd8\xff", "jpg"), (b"\x89PNG\r\n\x1a\n", "png"), (b"RIFF", "webp"))

#: A SHA-256 as hex.
HEX = re.compile(r"^[0-9a-f]{64}$")

_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()


class _Text(HTMLParser):
    """The text of a page fragment, its markup dropped."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in ("br", "p", "li", "div", "h1", "h2", "h3"):
            self.parts.append("\n")


def _plain(markup, most: int = MOST_DESCRIPTION) -> str:
    """Markup as plain text, blank lines collapsed, held to ``most`` characters."""
    if not isinstance(markup, str) or not markup:
        return ""
    reader = _Text()
    try:
        reader.feed(markup)
    except Exception:  # noqa: BLE001
        return ""
    text = re.sub(r"\n{3,}", "\n\n", "".join(reader.parts)).strip()
    return text[:most]


def _folder():
    """The cache folder, made when missing."""
    from ..config.paths import state_file

    folder = state_file("civitai_cache")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _resolve(name: str):
    """``(listed name, absolute path)`` of a LoRA file, or ``(None, message)``."""
    import folder_paths

    from ..io import picker
    from ..util import sandbox

    try:
        listed = picker.model_name(name, ("loras",))
    except sandbox.PathNotAllowed as refused:
        return None, str(refused)
    path = folder_paths.get_full_path("loras", listed) if listed else None
    if not path or not os.path.isfile(path):
        return None, f"`{listed}` is not a file in the LoRA folders."
    return listed, path


def _index_key(path: str) -> str:
    """A key naming one version of a file: its path, size and modification time."""
    stat = os.stat(path)
    return hashlib.sha256(f"{os.path.realpath(path)}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()


def _read_json(path) -> dict | None:
    """A JSON object from a file, or None."""
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _write_json(path, value: dict) -> None:
    """Write a JSON object, replacing the file whole."""
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle)
    os.replace(temporary, path)


def _sha256(path: str) -> str:
    """The SHA-256 of a file's whole contents, remembered for its path, size and time."""
    folder = _folder()
    index = _read_json(folder / "hashes.json") or {}
    key = _index_key(path)
    known = index.get(key)
    if isinstance(known, str) and HEX.match(known):
        return known
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(CHUNK)
            if not block:
                break
            digest.update(block)
    value = digest.hexdigest()
    index = _read_json(folder / "hashes.json") or {}
    index[key] = value
    _write_json(folder / "hashes.json", index)
    return value


def _get(host: str, path: str, limit: int) -> tuple[int, str, bytes]:
    """``(status, content type, body)`` of one HTTPS GET, no redirect followed."""
    connection = http.client.HTTPSConnection(host, timeout=TIMEOUT)
    try:
        connection.request("GET", path, headers={"User-Agent": AGENT, "Accept": "*/*"})
        answer = connection.getresponse()
        body = answer.read(limit + 1)
        if len(body) > limit:
            raise ValueError(f"{host} answered more than {limit >> 20} MB")
        return answer.status, answer.getheader("Content-Type", ""), body
    finally:
        connection.close()


def _civitai_host(parts) -> bool:
    """Whether a split address is ``https`` on Civitai's own domain."""
    host = parts.hostname or ""
    return (parts.scheme == "https" and parts.port in (None, 443)
            and (host == CIVITAI_DOMAIN or host.endswith("." + CIVITAI_DOMAIN)))


def _fetch(url: str, limit: int) -> bytes | None:
    """The body at an address on Civitai's domain, following one redirect within it, or None."""
    for _ in range(2):
        parts = urlsplit(str(url or ""))
        if not _civitai_host(parts):
            return None
        path = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        connection = http.client.HTTPSConnection(parts.hostname, timeout=TIMEOUT)
        try:
            connection.request("GET", path, headers={"User-Agent": AGENT, "Accept": "*/*"})
            answer = connection.getresponse()
            if answer.status in (301, 302, 303, 307, 308):
                url = answer.getheader("Location", "")
                continue
            if answer.status != 200:
                return None
            body = answer.read(limit + 1)
            return body if len(body) <= limit else None
        except (OSError, ValueError, http.client.HTTPException):
            return None
        finally:
            connection.close()
    return None


def _sized(url: str, options: str) -> str | None:
    """A picture host address with its size options replaced, or None for another address."""
    parts = urlsplit(str(url or ""))
    if parts.hostname != IMAGE_HOST or not _civitai_host(parts):
        return None
    segments = parts.path.split("/")
    if len(segments) < 4:
        return None
    segments[-2] = options
    return f"https://{IMAGE_HOST}{'/'.join(segments)}"


def _picture(url: str) -> tuple[bytes, str] | None:
    """A still of one preview, 450 pixels wide, as ``(bytes, extension)``, or None."""
    body = _fetch(_sized(url, STILL_OPTIONS), MOST_PICTURE)
    if body is None:
        return None
    for magic, kind in PICTURE_KINDS:
        if body.startswith(magic) and (kind != "webp" or body[8:12] == b"WEBP"):
            return body, kind
    return None


def _clip(url: str) -> bytes | None:
    """A short MP4 of one video preview, 450 pixels wide, or None."""
    body = _fetch(_sized(url, CLIP_OPTIONS), MOST_CLIP)
    return body if body is not None and body[4:8] == b"ftyp" else None


def _count(stats, key: str) -> int:
    """One whole count from a stats block, 0 where it is missing."""
    try:
        return max(0, int((stats or {}).get(key) or 0))
    except (TypeError, ValueError, AttributeError):
        return 0


def _words(values) -> list[str]:
    """Trigger words from a list, as text."""
    return [str(word)[:200] for word in (values if isinstance(values, list) else [])[:40] if str(word).strip()]


def _model_fields(answer: dict, record: dict, version_id) -> None:
    """Add a model record's description, tags, creator, stats, licence and versions to an answer."""
    model = answer["model"]
    model["description"] = _plain(record.get("description"), MOST_MODEL_DESCRIPTION)
    tags = record.get("tags") if isinstance(record.get("tags"), list) else []
    model["tags"] = [str(tag)[:60] for tag in tags[:MOST_TAGS] if str(tag).strip()]
    creator = record.get("creator") if isinstance(record.get("creator"), dict) else {}
    model["creator"] = str(creator.get("username") or "")[:80]
    stats = record.get("stats") if isinstance(record.get("stats"), dict) else {}
    model["stats"] = {"downloads": _count(stats, "downloadCount"), "likes": _count(stats, "thumbsUpCount"),
                      "dislikes": _count(stats, "thumbsDownCount"), "comments": _count(stats, "commentCount")}
    commercial = record.get("allowCommercialUse")
    model["license"] = {
        "commercial": [str(use)[:40] for use in (commercial if isinstance(commercial, list) else [])[:8]],
        "derivatives": bool(record.get("allowDerivatives")),
        "credit": not bool(record.get("allowNoCredit")),
    }
    versions = record.get("modelVersions") if isinstance(record.get("modelVersions"), list) else []
    listed = []
    for entry in versions[:MOST_VERSIONS]:
        if not isinstance(entry, dict):
            continue
        listed.append({
            "name": str(entry.get("name") or "")[:120],
            "published": str(entry.get("publishedAt") or entry.get("createdAt") or "")[:40],
            "baseModel": str(entry.get("baseModel") or "")[:120],
            "current": entry.get("id") == version_id,
            "trainedWords": _words(entry.get("trainedWords")),
            "description": _plain(entry.get("description")),
        })
    model["versions"] = listed
    place = next((index for index, entry in enumerate(listed) if entry["current"]), None)
    answer["newer"] = listed[0]["name"] if place not in (None, 0) and listed else ""


def _answer(record: dict, sha: str) -> dict:
    """The fields the window shows, from Civitai's model version record."""
    model = record.get("model") if isinstance(record.get("model"), dict) else {}
    words = record.get("trainedWords") if isinstance(record.get("trainedWords"), list) else []
    try:
        page = f"https://civitai.com/models/{int(record.get('modelId'))}?modelVersionId={int(record.get('id'))}"
    except (TypeError, ValueError):
        page = ""
    return {
        "found": True,
        "sha256": sha,
        "model": {
            "name": str(model.get("name") or "")[:300],
            "type": str(model.get("type") or "")[:60],
            "nsfw": bool(model.get("nsfw")),
        },
        "version": {
            "name": str(record.get("name") or "")[:300],
            "baseModel": str(record.get("baseModel") or "")[:120],
            "baseModelType": str(record.get("baseModelType") or "")[:60],
            "trainedWords": _words(words),
            "description": _plain(record.get("description")),
            "createdAt": str(record.get("createdAt") or "")[:40],
            "publishedAt": str(record.get("publishedAt") or "")[:40],
            "stats": {"downloads": _count(record.get("stats"), "downloadCount"),
                      "likes": _count(record.get("stats"), "thumbsUpCount"),
                      "dislikes": _count(record.get("stats"), "thumbsDownCount")},
        },
        "newer": "",
        "page": page,
        "images": [],
        "looked_up": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def cached(name: str) -> tuple[int, dict | None]:
    """The saved lookup of a file, never asking Civitai.

    Args:
        name: The file as a LoRA menu lists it.

    Returns:
        ``(200, answer)``, ``(204, None)`` with nothing saved, or ``(4xx, {"error": ...})``.
    """
    listed, path = _resolve(name)
    if listed is None:
        return 403, {"error": path}
    folder = _folder()
    index = _read_json(folder / "hashes.json") or {}
    sha = index.get(_index_key(path))
    if not isinstance(sha, str) or not HEX.match(sha):
        return 204, None
    saved = _read_json(folder / f"{sha}.json")
    return (200, saved) if saved else (204, None)


def look_up(name: str) -> tuple[int, dict]:
    """Hash a LoRA file and ask Civitai for its model version.

    Args:
        name: The file as a LoRA menu lists it.

    Returns:
        ``(status, answer)``: 200 with the fields shown, 404 with ``found`` false, 403 when the
        network switch is off or the name leaves the LoRA folders, 502 when Civitai could not
        be reached.
    """
    from ..model import network_enabled

    if not network_enabled():
        return 403, {"error": "Civitai Lookup asks civitai.com about the file, and the pack's network "
                              "switch is off. Set `network: true` under `features` in the pack's "
                              "config.yaml and restart ComfyUI."}
    listed, path = _resolve(name)
    if listed is None:
        return 403, {"error": path}
    with _guard:
        lock = _locks.setdefault(path, threading.Lock())
    with lock:
        sha = _sha256(path)
        try:
            status, _, body = _get(API_HOST, API_PATH + sha, MOST_ANSWER)
        except (OSError, ValueError, http.client.HTTPException) as error:
            logger.info("Civitai could not be reached for %s (%s)", listed, type(error).__name__)
            return 502, {"error": f"Civitai could not be reached ({type(error).__name__}). Try again later."}
        folder = _folder()
        if status == 404:
            answer = {"found": False, "sha256": sha,
                      "looked_up": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            _write_json(folder / f"{sha}.json", answer)
            return 404, answer
        if status != 200:
            return 502, {"error": f"Civitai answered {status}. Try again later."}
        try:
            record = json.loads(body)
        except ValueError:
            return 502, {"error": "Civitai's answer could not be read."}
        if not isinstance(record, dict):
            return 502, {"error": "Civitai's answer could not be read."}
        answer = _answer(record, sha)
        try:
            model_id = int(record.get("modelId"))
            status, _, body = _get(API_HOST, f"{MODEL_PATH}{model_id}", MOST_ANSWER)
            model_record = json.loads(body) if status == 200 else None
        except (TypeError, ValueError, OSError, http.client.HTTPException):
            model_record = None
        if isinstance(model_record, dict):
            _model_fields(answer, model_record, record.get("id"))
        pictures = record.get("images") if isinstance(record.get("images"), list) else []
        for entry in pictures:
            if len(answer["images"]) >= MOST_PICTURES:
                break
            if not isinstance(entry, dict):
                continue
            video = str(entry.get("type") or "image") == "video"
            got = _picture(entry.get("url"))
            if got is None:
                continue
            body, kind = got
            index = len(answer["images"])
            for other in ("jpg", "png", "webp", "mp4"):
                (folder / f"{sha}_{index}.{other}").unlink(missing_ok=True)
            with open(folder / f"{sha}_{index}.{kind}", "wb") as handle:
                handle.write(body)
            clip = _clip(entry.get("url")) if video else None
            if clip is not None:
                with open(folder / f"{sha}_{index}.mp4", "wb") as handle:
                    handle.write(clip)
            answer["images"].append({"index": index, "width": int(entry.get("width") or 0),
                                     "height": int(entry.get("height") or 0),
                                     "kind": "video" if video else "image", "clip": clip is not None})
        _write_json(folder / f"{sha}.json", answer)
        logger.info("Civitai Lookup found %s for %s", answer["model"]["name"] or "a model", listed)
        return 200, answer


def image_path(name: str, index: int, clip: bool = False):
    """The saved still, or with ``clip`` the saved MP4, of one preview of a file's lookup, or None."""
    status, answer = cached(name)
    if status != 200 or not answer or not HEX.match(str(answer.get("sha256", ""))):
        return None
    if not 0 <= int(index) < MOST_PICTURES:
        return None
    for kind in ("mp4",) if clip else ("jpg", "png", "webp"):
        path = _folder() / f"{answer['sha256']}_{int(index)}.{kind}"
        if path.is_file():
            return path
    return None


_registered = False


def register_routes() -> bool:
    """Register the lookup and picture routes.

    Returns:
        True when they were registered; False when they were already, or the server could not
        be reached, in which case the LoRA window's Civitai Lookup answers nothing.
    """
    global _registered
    if _registered:
        return False
    try:
        import asyncio

        from aiohttp import web
        from server import PromptServer

        @PromptServer.instance.routes.get(ROUTE)
        async def get_civitai(request):
            status, body = await asyncio.to_thread(cached, request.query.get("name", ""))
            if status == 204:
                return web.Response(status=204, headers=NO_STORE)
            return web.json_response(body, status=status, headers=NO_STORE)

        @PromptServer.instance.routes.post(ROUTE)
        async def post_civitai(request):
            if request.content_length is None or request.content_length > MOST_BODY:
                return web.json_response({"error": "The request has no length or is too long."},
                                         status=413, headers=NO_STORE)
            try:
                payload = json.loads(await request.read())
            except ValueError:
                payload = None
            name = payload.get("name") if isinstance(payload, dict) else None
            if not isinstance(name, str) or not name:
                return web.json_response({"error": "Name a LoRA file."}, status=400, headers=NO_STORE)
            status, body = await asyncio.to_thread(look_up, name)
            return web.json_response(body, status=status, headers=NO_STORE)

        @PromptServer.instance.routes.get(IMAGE_ROUTE)
        async def get_civitai_image(request):
            try:
                index = int(request.query.get("index", "0"))
            except ValueError:
                index = -1
            path = await asyncio.to_thread(image_path, request.query.get("name", ""), index,
                                           request.query.get("clip") == "1")
            if path is None:
                return web.Response(status=204, headers=NO_STORE)
            return web.FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})

    except Exception as error:
        logger.warning("%s was not registered (%s: %s), so Civitai Lookup answers nothing",
                       ROUTE, type(error).__name__, error)
        return False
    _registered = True
    return True
