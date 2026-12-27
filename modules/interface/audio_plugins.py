"""The knobs of an audio plug-in, for the panels of the nodes that use one."""

from __future__ import annotations

import asyncio
import math

from .. import log
from .channel import NO_STORE

__all__ = ["ROUTE", "register_routes"]

logger = log.get_logger("interface.audio_plugins")

ROUTE = "/was/interface/api/audio_plugin"

#: The longest request read, the most values of a knob asked about at once, and the most letters of one typed.
MAX_BODY, MAX_VALUES, MAX_WORDS = 256 * 1024, 64, 120

_registered = False


def _answer(body) -> dict:
    """What one request is told."""
    from ..audio.plugins import service

    key, preset = body.get("plugin"), body.get("preset") or ""
    if not isinstance(key, str) or not isinstance(preset, str) or len(key) > 400 or len(preset) > 1000:
        raise service.PluginError("the request could not be read")
    knobs, knob = body.get("knobs") or "", body.get("knob")
    if not isinstance(knobs, str):
        raise service.PluginError("the request could not be read")
    if body.get("op") in ("text", "place") and (not isinstance(knob, int) or isinstance(knob, bool) or not 0 <= knob < 2 ** 32):
        raise service.PluginError("the request could not be read")
    if body.get("op") == "text":
        values = body.get("values")
        if (not isinstance(values, list) or not 0 < len(values) <= MAX_VALUES
                or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)):
            raise service.PluginError("the request could not be read")
        return {"text": service.shown(key, knob, values, preset, knobs, wait=2.0)}
    if body.get("op") == "place":
        words = body.get("words")
        if not isinstance(words, str) or not 0 < len(words) <= MAX_WORDS:
            raise service.PluginError("the request could not be read")
        return service.typed(key, knob, words, preset, knobs, wait=2.0)
    return service.opened(key, preset, knobs, wait=2.0)


def register_routes() -> bool:
    """Register the route that answers for a plug-in, while plug-ins are on.

    Returns:
        True when it was registered. False when plug-ins are off, when it was already, or the server could not be reached.
    """
    global _registered
    from .. import config

    if _registered or not config.group_enabled("features.plugins"):
        return False
    try:
        from aiohttp import web
        from server import PromptServer

        gate = asyncio.Semaphore(1)

        @PromptServer.instance.routes.post(ROUTE)
        async def post_audio_plugin(request):
            from ..audio.plugins.holder import PluginError

            if request.content_length is None or request.content_length > MAX_BODY:
                return web.json_response({"error": "The request is too large"}, headers=NO_STORE)
            try:
                body = await request.json()
                if not isinstance(body, dict):
                    raise ValueError
            except Exception:
                return web.json_response({"error": "The request could not be read"}, headers=NO_STORE)
            async with gate:
                try:
                    return web.json_response(await asyncio.to_thread(_answer, body), headers=NO_STORE)
                except PluginError as error:
                    return web.json_response({"error": str(error)}, headers=NO_STORE)
                except Exception as error:
                    logger.warning("an audio plug-in could not be shown (%s)", type(error).__name__)
                    logger.debug("showing an audio plug-in failed", exc_info=True)
                    return web.json_response({"error": "The plugin or its preset could not be opened. ComfyUI's log names the reason"},
                                             headers=NO_STORE)

        _registered = True
        return True
    except Exception as error:
        logger.warning("%s was not registered (%s), so audio plugins show no knobs", ROUTE, type(error).__name__)
        return False
