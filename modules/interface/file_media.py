"""One clip or sound a menu lists, served whole for a node interface to play.

``GET /was/interface/api/file_media?label=<label>`` answers the file with byte ranges, or 204.
"""

from __future__ import annotations

import os

from .. import log
from ..media import references
from ..util import file_listing, sandbox
from .channel import NO_STORE

__all__ = ["EXTENSIONS", "ROUTE", "media_path", "register_routes"]

logger = log.get_logger("interface.file_media")

#: The one route serving the files.
ROUTE = "/was/interface/api/file_media"

#: Files the route serves: clips and sounds, never pictures or anything else.
EXTENSIONS = (*references.VIDEO_EXTENSIONS, *references.AUDIO_EXTENSIONS)

#: How long a browser keeps a file before asking again, in seconds.
CACHED = {"Cache-Control": "private, max-age=3600"}

_registered = False


def media_path(label: str) -> str | None:
    """The path of the clip or sound one menu label names.

    Never raises.

    Args:
        label: A label the file listing offers, as ``takes/shot_03.mp4 [input]``.

    Returns:
        The absolute path, or ``None`` where the label names no listed clip or sound, or the
        file is outside the folders the pack may read.
    """
    try:
        entry = file_listing.find(label, EXTENSIONS, file_listing.ROOTS)
        if entry is None:
            return None
        path = str(sandbox.resolve_read(entry.path))
        return path if os.path.isfile(path) else None
    except Exception as error:
        logger.debug("%s could not serve %r (%s)", ROUTE, label, type(error).__name__)
        return None


def register_routes() -> bool:
    """Register the route serving clips and sounds.

    Returns:
        True when the route was registered. False when it was registered already, or when the
        server could not be reached, in which case a card plays nothing on hover.
    """
    global _registered
    if _registered:
        return False
    try:
        import asyncio

        from aiohttp import web
        from server import PromptServer

        @PromptServer.instance.routes.get(ROUTE)
        async def get_file_media(request):
            path = await asyncio.to_thread(media_path, request.query.get("label", ""))
            if path is None:
                return web.Response(status=204, headers={**NO_STORE, "X-WAS-Refusal": "nothing to play"})
            return web.FileResponse(path, headers=CACHED)

    except Exception as error:
        logger.warning(
            "%s was not registered (%s: %s), so a card or a file tile plays nothing on hover",
            ROUTE, type(error).__name__, error,
        )
        logger.debug("%s could not be registered", ROUTE, exc_info=True)
        return False
    _registered = True
    logger.debug("%s is serving listed clips and sounds", ROUTE)
    return True
