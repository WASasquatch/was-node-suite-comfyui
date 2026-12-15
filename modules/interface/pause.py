"""Holding a run still until the browser that queued it resumes it.

``POST /was/interface/api/pause`` takes ``node_id``, ``action`` (``resume`` or ``cancel``),
``value``, the ``client_id`` the run was queued under and optionally ``workflow``. ``GET``
lists the waiting nodes.
"""

from __future__ import annotations

import threading
import time

from .. import log
from .channel import executing_workflow_id, scoped_key, workflow_param

__all__ = [
    "ROUTE",
    "TICK",
    "RESUMED",
    "CANCELLED",
    "TIMED_OUT",
    "waiting",
    "held_id",
    "wait_for_resume",
    "register_routes",
]

logger = log.get_logger("interface.pause")

#: The one route the browser resumes through.
ROUTE = "/was/interface/api/pause"

#: Seconds between checks while a node is held.
TICK = 0.1

#: How a hold ended.
RESUMED = "resumed"
CANCELLED = "cancelled"
TIMED_OUT = "timed out"

#: Node id scoped by the workflow it runs in -> what it is waiting for, while it waits.
#: Guarded by ``_lock``.
_holds: dict[str, dict] = {}
_lock = threading.Lock()

_registered = False


def waiting(client: str) -> list[dict]:
    """Every node holding a run queued from one browser tab.

    Args:
        client: The tab's client id. A hold queued from another tab, or with no client id,
            is left out, and an empty id gets nothing.

    Returns:
        One entry per held node, each ``{"node_id", "workflow", "message", "kind", "content",
        "timeout", "waited"}``, ``workflow`` None for a run queued without one.
    """
    asking = str(client or "").strip()
    if not asking:
        return []
    now = time.monotonic()
    with _lock:
        current = [hold for hold in _holds.values() if hold.get("client") == asking]
    return [
        {"node_id": hold["node_id"], "workflow": hold.get("workflow"),
         "message": hold.get("message", ""),
         "kind": hold.get("kind", "none"), "content": hold.get("content", ""),
         "timeout": hold.get("timeout", 0.0),
         "waited": round(now - hold["started"], 1)}
        for hold in current
    ]


def _find(node_id: str, workflow: str | None, asking: str) -> dict | None:
    """The hold a release names, with ``_lock`` held by the caller.

    Args:
        node_id: The held node's id.
        workflow: The workflow id the request names, or None.
        asking: The client id of the browser asking.

    Returns:
        With a workflow, the hold under the node in that workflow, else the one under the bare
        node id of a run queued without a workflow. Without one, the hold under the bare node
        id, else the hold of that node id in any workflow, the asking tab's first. None where
        there is none.
    """
    if workflow:
        return _holds.get(scoped_key(node_id, workflow)) or _holds.get(node_id)
    hold = _holds.get(node_id)
    if hold is not None:
        return hold
    matches = [hold for hold in _holds.values() if hold["node_id"] == node_id]
    if len(matches) > 1:
        matches = [hold for hold in matches if hold.get("client") == asking] or matches[:1]
    return matches[0] if len(matches) == 1 else None


def held_id(unique_id, dynprompt=None) -> str:
    """The id a node holds a run under: the canvas node it was drawn from.

    Args:
        unique_id: The executing node's id, a loop iteration's copy included.
        dynprompt: The run's ``DynamicPrompt``, or ``None``.

    Returns:
        The display id, such as ``12`` or ``30:55`` inside a subgraph, or ``unique_id`` itself
        where the run gives no display id.
    """
    key = str(unique_id)
    if dynprompt is None:
        return key
    try:
        return str(dynprompt.get_display_node_id(key) or key)
    except Exception:
        return key


def _queued_client() -> str:
    """The client id the running prompt was queued under, or ``""`` where it had none."""
    try:
        from server import PromptServer

        return str(getattr(PromptServer.instance, "client_id", "") or "")
    except Exception:
        return ""


def _announce(
    node_id: str, message: str, timeout: float, kind: str = "none", client: str = ""
) -> None:
    """Tell the browser a node is waiting.

    Args:
        node_id: The node holding the run.
        message: Text drawn beside the resume control.
        timeout: Seconds the hold lasts, or 0 for no limit.
        kind: What is on offer to edit.
        client: The client id to tell, or ``""`` to tell every open tab.
    """
    try:
        from server import PromptServer

        PromptServer.instance.send_sync(
            "was-pause",
            {"node_id": node_id, "message": message, "timeout": timeout, "kind": kind},
            client or None,
        )
    except Exception as error:
        logger.debug("a paused node could not be announced (%s)", error)


def _released(node_id: str, action: str, client: str = "") -> None:
    """Tell the browser a node is no longer waiting.

    Args:
        node_id: The node that held the run.
        action: How the hold ended.
        client: The client id to tell, or ``""`` to tell every open tab.
    """
    try:
        from server import PromptServer

        PromptServer.instance.send_sync(
            "was-pause-done", {"node_id": node_id, "action": action}, client or None
        )
    except Exception as error:
        logger.debug("a resumed node could not be announced (%s)", error)


def wait_for_resume(
    node_id: str, timeout: float = 0.0, message: str = "",
    kind: str = "none", content: str = "",
) -> tuple[str, str]:
    """Hold the run until the browser resumes it, cancels it, or the wait runs out.

    Args:
        node_id: The node holding the run, which is what the browser resumes by.
        timeout: Seconds to wait, or 0 to wait with no limit.
        message: Text drawn beside the resume control.
        kind: What is on offer to edit: ``"none"``, ``"text"`` or ``"canvas"``.
        content: What to edit, which the browser reads back from the route.

    Returns:
        How the hold ended, and the value the browser sent back, empty where it sent none.

    Raises:
        InterruptProcessingException: The run was cancelled, from the browser or from
            ComfyUI's own cancel.
        ValueError: The run was queued without a client id and ``timeout`` is 0.
    """
    import comfy.model_management

    shown = str(node_id)
    workflow = executing_workflow_id()
    key = scoped_key(shown, workflow)
    client = _queued_client()
    if not client:
        if not timeout:
            raise ValueError(
                f"Node {shown} would hold this run with no time limit, but the run was queued "
                f"without a client id, so no browser tab can resume it. Queue it from the "
                f"ComfyUI page, send the prompt with the client_id of an open tab, or give "
                f"the hold a timeout."
            )
        logger.warning(
            "%s is holding a run queued without a client id, so no browser tab can resume "
            "it; it carries on after %gs", shown, timeout,
        )
    with _lock:
        _holds[key] = {"node_id": shown, "workflow": workflow, "started": time.monotonic(),
                       "message": message, "kind": kind, "content": content, "timeout": timeout,
                       "client": client, "action": None, "value": ""}
    _announce(shown, message, timeout, kind, client)
    told = False
    try:
        while True:
            # Raises on a cancelled run and clears ComfyUI's interrupt flag as it does.
            comfy.model_management.throw_exception_if_processing_interrupted()
            with _lock:
                hold = dict(_holds.get(key) or {}) or None
            if hold is None:
                return RESUMED, ""
            action = hold.get("action")
            if action == CANCELLED:
                _released(shown, CANCELLED, client)
                told = True
                raise comfy.model_management.InterruptProcessingException()
            if action == RESUMED:
                _released(shown, RESUMED, client)
                told = True
                return RESUMED, hold.get("value") or ""
            if timeout and (time.monotonic() - hold["started"]) >= timeout:
                logger.info("%s waited %.0fs and carried on", shown, timeout)
                _released(shown, TIMED_OUT, client)
                told = True
                return TIMED_OUT, ""
            time.sleep(TICK)
    except comfy.model_management.InterruptProcessingException:
        logger.info("%s was cancelled, so the hold ended and the run stopped", shown)
        raise
    finally:
        with _lock:
            _holds.pop(key, None)
        # Tells the browser the hold ended, where nothing above already has.
        if not told:
            _released(shown, CANCELLED, client)


def release(node_id: str, action: str, value: str = "", client: str = "", workflow=None) -> bool:
    """Let a held node carry on.

    Args:
        node_id: The node to release.
        action: ``"resumed"`` or ``"cancelled"``.
        value: What the user edited, for a node that asked for one.
        client: The ComfyUI client id of the browser asking.
        workflow: The workflow id the node runs in, or None to find the hold by node id.

    Returns:
        True when a node was waiting under that id.

    Raises:
        PermissionError: ``client`` is not the client id the held run was queued under.
    """
    asking = str(client or "").strip()
    with _lock:
        hold = _find(str(node_id), workflow_param(workflow), asking)
        if hold is None:
            return False
        owner = hold.get("client") or ""
        if not owner:
            raise PermissionError(
                f"Node {node_id} is holding a run that was queued without a client id, so no "
                f"browser tab can resume it. It carries on when its timeout runs out, or "
                f"stops with ComfyUI's own Cancel."
            )
        if asking != owner:
            sender = "carried no client_id" if not asking else "came from another tab"
            raise PermissionError(
                f"Node {node_id} is holding a run queued from one ComfyUI tab, and this "
                f"request {sender}. Resume or cancel it from the tab that queued it, or "
                f"with ComfyUI's own Cancel."
            )
        hold["value"] = value
        hold["action"] = action
    return True


def register_routes() -> bool:
    """Register the route the browser resumes a held run through.

    Returns:
        True when the route was registered. False when it was registered already, or when the
        server could not be reached, in which case a Pause node waits out its timeout.
    """
    global _registered
    if _registered:
        return False
    try:
        from aiohttp import web
        from server import PromptServer

        from .channel import NO_STORE

        @PromptServer.instance.routes.get(ROUTE)
        async def get_pause(request):
            return web.json_response(
                {"waiting": waiting(request.query.get("client_id", ""))}, headers=NO_STORE
            )

        @PromptServer.instance.routes.post(ROUTE)
        async def post_pause(request):
            try:
                body = await request.json()
            except Exception:
                body = None
            if not isinstance(body, dict):
                return web.json_response({"released": False, "error": "unreadable body"},
                                         status=400, headers=NO_STORE)
            action = CANCELLED if body.get("action") == "cancel" else RESUMED
            client = str(body.get("client_id") or request.query.get("client_id") or "")
            workflow = body.get("workflow") or request.query.get("workflow")
            try:
                released = release(
                    body.get("node_id", ""), action, str(body.get("value") or ""), client,
                    workflow,
                )
            except PermissionError as error:
                return web.json_response(
                    {"released": False, "action": action, "error": str(error)},
                    status=403, headers=NO_STORE,
                )
            return web.json_response({"released": released, "action": action},
                                     headers=NO_STORE)

    except Exception as error:
        logger.warning(
            "%s was not registered (%s: %s), so a Pause node cannot be resumed from the "
            "browser and waits out its timeout",
            ROUTE, type(error).__name__, error,
        )
        logger.debug("%s could not be registered", ROUTE, exc_info=True)
        return False
    _registered = True
    logger.debug("%s is releasing held runs", ROUTE)
    return True
