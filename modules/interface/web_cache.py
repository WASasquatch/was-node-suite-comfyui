"""The header that makes browsers check this pack's scripts with the server on every page load.

An unchanged file answers 304 Not Modified, with no body.
"""

from __future__ import annotations

import os

from .. import log

logger = log.get_logger("interface.web_cache")

#: What ComfyUI sends no header for and this pack's scripts carry.
HEADER = ("Cache-Control", "no-cache")

#: Script suffixes the header is added to.
SCRIPTS = (".js", ".mjs")

_installed = False


def mount() -> str:
    """The URL path ComfyUI serves this pack's ``web/`` under, ending in a slash."""
    pack = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return f"/extensions/{os.path.basename(pack)}/"


def install() -> bool:
    """Add the header to every script served from this pack's ``web/``.

    Returns:
        True when the header was added. False when it was added already, or when the server
        had started or could not be reached.
    """
    global _installed
    if _installed:
        return False
    try:
        from aiohttp import web
        from server import PromptServer

        prefix = mount()

        @web.middleware
        async def check_scripts(request, handler):
            response = await handler(request)
            path = request.path
            if path.startswith(prefix) and path.endswith(SCRIPTS) and not response.prepared:
                response.headers.setdefault(*HEADER)
            return response

        PromptServer.instance.app.middlewares.append(check_scripts)
    except Exception as error:
        logger.debug("the script cache header could not be added (%s)", error)
        return False
    _installed = True
    return True
