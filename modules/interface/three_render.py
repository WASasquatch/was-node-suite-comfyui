"""Frames a browser draws for a Three.js node that is waiting on them.

A node files a job and blocks; a browser claims it, draws it and posts the PNG back.
"""

from __future__ import annotations

__all__ = [
    "DELIVERED",
    "FAILED",
    "MAX_BODY_BYTES",
    "MAX_FRAMES",
    "MAX_FRAME_BYTES",
    "ROUTE",
    "TIMED_OUT",
    "deliver",
    "file_job",
    "pending",
    "report",
    "register_routes",
    "wait_for_frames",
    "waiting",
]

import asyncio
import base64
import json
import re
import time
import uuid
from threading import Lock

from ..log import get_logger

logger = get_logger("interface.three_render")

#: Where a browser takes jobs from and posts frames back to.
ROUTE = "/was/threejs/api/render"

#: How the wait ended.
DELIVERED = "delivered"
FAILED = "failed"
TIMED_OUT = "timed_out"

#: Seconds between checks while a node is waiting.
TICK = 0.05

#: Seconds without a word from the page drawing a job before another page of the same tab may take it over.
SILENT = 2.0

#: Most jobs held at once. Filing one past it drops the oldest.
MAX_JOBS = 16

#: Most frames one job may ask for.
MAX_FRAMES = 512

#: Largest one delivered frame may be, in bytes.
MAX_FRAME_BYTES = 64 * 1024 * 1024

_jobs: dict[str, dict] = {}
_lock = Lock()


#: The pictures a browser draws per frame. ``png`` is the scene as it looks; the other two
#: are the same frame drawn with one override material over everything.
PASSES = ("png", "depth", "normal")

#: Largest one pass may be as posted, in base64 characters.
MAX_ENCODED_BYTES = 4 * -(-MAX_FRAME_BYTES // 3)

#: Largest body a frame post may declare, in bytes: every pass at :data:`MAX_ENCODED_BYTES`,
#: plus room for the data URL prefixes, the field names and the progress note.
MAX_BODY_BYTES = len(PASSES) * MAX_ENCODED_BYTES + 64 * 1024

#: Most bytes of a frame post read before its token is checked.
TOKEN_HEAD_BYTES = 512

#: Frame posts parsed and decoded at once, off the server's event loop.
WORKERS = 2

#: The opening of a frame post, ``{"token":"<token>"``, which names the job it answers.
TOKEN_HEAD = re.compile(rb'\A\s*\{\s*"token"\s*:\s*"([^"\\]{1,128})"')


def waiting(token: str) -> bool:
    """Whether a job is filed under a token.

    Args:
        token: The token a browser posted.

    Returns:
        True where a node is waiting under it.
    """
    with _lock:
        return token in _jobs


async def _opening(content) -> bytes:
    """The first bytes of a request body, read until the token closes.

    Args:
        content: The request's body stream.

    Returns:
        At most :data:`TOKEN_HEAD_BYTES` bytes.
    """
    head = b""
    while len(head) < TOKEN_HEAD_BYTES:
        chunk = await content.read(TOKEN_HEAD_BYTES - len(head))
        if not chunk:
            break
        head += chunk
        if TOKEN_HEAD.match(head):
            break
    return head


def file_job(
    app: dict, width: int, height: int, transparent: bool, times: list[float],
    supersample: int = 1, depth_near: float = 0.0, depth_far: float = 0.0,
    trace: dict | None = None, progress_total: int = 0,
) -> str:
    """Record the frames a browser is being asked to draw.

    Args:
        app: The app descriptor to render.
        width: Frame width in pixels.
        height: Frame height in pixels.
        transparent: Whether the background is left clear.
        times: Seconds into the animation each frame is taken at, in order.
        supersample: How many times oversize each frame is drawn before it is scaled
            back to ``width`` by ``height``.
        depth_near: Distance the depth pass calls white, or 0.0 to fit it to the scene.
        depth_far: Distance the depth pass calls black, or 0.0 to fit it to the scene.
        trace: Path tracer settings, or None to draw the frames the ordinary way.
        progress_total: Units of work the browser will report against, or 0 for the
            frame count.

    Returns:
        The token the job is claimed and answered by.

    Raises:
        ValueError: The scene carries browser code and ``threejs.allow_scripts`` is off, or
            the prompt was queued without a client id.
    """
    from ..model import network_enabled
    from ..threejs.spec import refuse_script

    refuse_script(app, "This render")
    network = network_enabled()
    client = _asking_client()
    if not client:
        raise ValueError(
            "This render was queued without a client id, so no ComfyUI tab can claim its "
            "frames. Queue it from the ComfyUI page in a browser, or send the prompt with "
            "the client_id of a ComfyUI tab that stays open on this server while it runs."
        )
    token = uuid.uuid4().hex
    with _lock:
        while len(_jobs) >= MAX_JOBS:
            oldest = min(_jobs, key=lambda key: _jobs[key]["filed"])
            _jobs.pop(oldest, None)
        _jobs[token] = {
            "filed": time.monotonic(),
            "app": app,
            "width": int(width),
            "height": int(height),
            "transparent": bool(transparent),
            "supersample": int(supersample),
            "depthNear": float(depth_near),
            "depthFar": float(depth_far),
            "times": [float(moment) for moment in times],
            "trace": dict(trace) if trace else None,
            "network": network,
            "total": int(progress_total) or len(times),
            "done": 0,
            "note": "",
            "client": client,
            "pages": [],
            "heard": 0.0,
            "frames": {kind: {} for kind in PASSES},
            "error": "",
        }
    return token


def _asking_client() -> str:
    """The client id of the prompt being run, or ``""`` outside one."""
    try:
        from server import PromptServer

        return str(getattr(PromptServer.instance, "client_id", "") or "")
    except Exception:
        return ""


def pending(client: str = "", page: str = "") -> list[dict]:
    """The jobs nobody is drawing for this browser, and claim them.

    Args:
        client: The asking browser's ComfyUI client id. Only jobs whose prompt was queued
            under that id are offered; an empty id is offered nothing.
        page: Which load of the page asks. A reloaded page takes over what the one before it
            left, once.

    Returns:
        One entry per job, each with its token, descriptor, frame size and moments, and
        ``network``: whether ``features.network`` was on when the job was filed.
    """
    taken = []
    asking, load = str(client or "").strip(), str(page or "")[:64]
    if not asking:
        return taken
    now = time.monotonic()
    with _lock:
        for token, job in _jobs.items():
            if job["client"] != asking or load in job["pages"]:
                continue
            if job["pages"] and now - job["heard"] < SILENT:
                continue
            job["pages"].append(load)
            job["heard"] = now
            taken.append({
                "token": token,
                "app": job["app"],
                "width": job["width"],
                "height": job["height"],
                "transparent": job["transparent"],
                "supersample": job["supersample"],
                "depthNear": job["depthNear"],
                "depthFar": job["depthFar"],
                "times": job["times"],
                "trace": job["trace"],
                "network": job["network"],
            })
    return taken


def deliver(
    token: str, index: int, bodies: dict[str, bytes], error: str = ""
) -> bool:
    """Record one frame a browser drew, or why the job could not be drawn.

    Args:
        token: The token the job was filed under.
        index: Which frame of the run this is, counting from 0.
        bodies: PNG bytes per pass name, keyed by one of :data:`PASSES`.
        error: What went wrong, for the message the node raises.

    Returns:
        True where a job was waiting under that token.
    """
    with _lock:
        job = _jobs.get(token)
        if job is None:
            return False
        if error:
            job["error"] = error
            return True
        job["heard"] = time.monotonic()
        place = int(index)
        # A frame belongs to a moment the job asked for, and is no larger than one frame.
        if place < 0 or place >= len(job["times"]):
            return False
        for kind, body in bodies.items():
            if kind not in job["frames"] or body is None:
                continue
            if len(body) > MAX_FRAME_BYTES:
                return False
            job["frames"][kind][place] = body
    return True


def report(token: str, done: int, note: str = "") -> bool:
    """Record how far along a browser says it is.

    Args:
        token: The token the job was filed under.
        done: Units of work finished, against the job's total.
        note: A short line naming what it is working on.

    Returns:
        True where a job was waiting under that token.
    """
    with _lock:
        job = _jobs.get(token)
        if job is None:
            return False
        job["heard"] = time.monotonic()
        job["done"] = max(int(job["done"]), int(done))
        if note:
            job["note"] = str(note)[:120]
    return True


def _progress_bar(node_id: str):
    """A progress bar for a node, where this ComfyUI offers one.

    Args:
        node_id: Which node the bar is drawn on.

    Returns:
        The bar, or None where it is unavailable.
    """
    if not node_id:
        return None
    try:
        from comfy.utils import ProgressBar

        return ProgressBar(1, node_id=node_id)
    except Exception:
        logger.debug("no progress bar is available", exc_info=True)
        return None


def _tell(node_id: str, note: str, client: str = "") -> None:
    """Put a line under a node's progress bar, where this ComfyUI offers one.

    Args:
        node_id: Which node the line is drawn on.
        note: The line.
        client: The tab that queued the run, or ``""`` to tell every tab.
    """
    if not node_id:
        return
    try:
        from server import PromptServer

        PromptServer.instance.send_progress_text(note, node_id, client or None)
    except Exception:
        logger.debug("no progress line is available", exc_info=True)


def wait_for_frames(
    token: str, timeout: float, node_id: str = ""
) -> tuple[str, dict[str, list[bytes]], str]:
    """Hold the run until every frame arrives, the wait runs out, or the run is cancelled.

    Args:
        token: The token :func:`file_job` answered.
        timeout: Seconds to wait before giving up.
        node_id: Which node the progress is drawn on, or empty for none.

    Returns:
        How it ended, ``{pass name: frames in order}`` where they all arrived, and the
        browser's message where it reported one.

    Raises:
        InterruptProcessingException: The run was cancelled.
    """
    import comfy.model_management

    bar, told = _progress_bar(node_id), ""
    started = time.monotonic()
    try:
        while True:
            # Raises on a cancelled run and clears ComfyUI's interrupt flag as it does.
            comfy.model_management.throw_exception_if_processing_interrupted()
            with _lock:
                job = _jobs.get(token)
                if job is None:
                    return FAILED, {}, "the render job went missing"
                wanted = len(job["times"])
                have = {kind: dict(frames) for kind, frames in job["frames"].items()}
                error = job["error"]
                standing, total, note = job["done"], job["total"], job["note"]
                client = job["client"]
            if bar is not None:
                bar.update_absolute(standing, total)
            if note and note != told:
                told = note
                _tell(node_id, note, client)
            if error:
                return FAILED, {}, error
            if all(len(frames) >= wanted for frames in have.values()):
                return DELIVERED, {
                    kind: [frames[index] for index in range(wanted)]
                    for kind, frames in have.items()
                }, ""
            if (time.monotonic() - started) >= timeout:
                return TIMED_OUT, {}, ""
            time.sleep(TICK)
    finally:
        with _lock:
            _jobs.pop(token, None)


def _decoded(sent: dict) -> tuple[dict[str, bytes], tuple[int, str] | None]:
    """The passes of a frame post decoded from base64, in :data:`PASSES` order.

    Args:
        sent: The parsed body.

    Returns:
        ``(bodies, refusal)``: the decoded bytes per pass, and None, or the ``(status, text)``
        answered for the first pass that is too large or not valid base64.
    """
    bodies: dict[str, bytes] = {}
    for kind in PASSES:
        encoded = str(sent.get(kind, ""))
        if not encoded:
            continue
        marker = "base64,"
        if marker in encoded:
            encoded = encoded.split(marker, 1)[1]
        if len(encoded) > MAX_ENCODED_BYTES:
            return {}, (413, f"The {kind} frame is larger than {MAX_FRAME_BYTES // 1048576} MB.")
        try:
            bodies[kind] = base64.b64decode(encoded, validate=True)
        except Exception:
            return {}, (400, f"The {kind} frame was not valid base64.")
    return bodies, None


def register_routes() -> bool:
    """Hand jobs to a browser and take frames back.

    Returns:
        True where the route was registered.
    """
    try:
        from aiohttp import web

        from server import PromptServer

        gate = asyncio.Semaphore(WORKERS)

        @PromptServer.instance.routes.get(ROUTE)
        async def get_render_jobs(request):
            asking = str(request.query.get("client_id", "")).strip()
            page = str(request.query.get("page", "")).strip()
            return web.json_response(
                {"jobs": pending(asking, page)}, headers={"Cache-Control": "no-store"}
            )

        @PromptServer.instance.routes.post(ROUTE)
        async def post_render_frame(request):
            # The declared length is checked before any of the body is read.
            length = request.content_length
            if length is None:
                return web.Response(status=411, text="The body has to state its length.")
            if length > MAX_BODY_BYTES:
                return web.Response(
                    status=413,
                    text=(
                        f"The body is {length} bytes and a frame post may be at most "
                        f"{MAX_BODY_BYTES} bytes, {MAX_FRAME_BYTES // 1048576} MB per pass."
                    ),
                )
            # The token is read and checked before the rest of the body.
            token = str(request.query.get("token", "")).strip()
            head = b""
            if not token:
                head = await _opening(request.content)
                opened = TOKEN_HEAD.match(head)
                if opened is None:
                    return web.Response(
                        status=400, text='The body has to open with {"token": "<token>".'
                    )
                token = opened.group(1).decode("utf-8", "replace").strip()
            if not waiting(token):
                return web.Response(status=404, text="No node is waiting under that token.")
            body = head + await request.read()
            async with gate:
                try:
                    sent = await asyncio.to_thread(json.loads, body)
                except Exception:
                    return web.Response(status=400, text="The body has to be JSON.")
            del body
            if not isinstance(sent, dict):
                return web.Response(status=400, text="The body has to be a JSON object.")
            if str(sent.get("token", token)).strip() != token:
                return web.Response(status=400, text="The body names a different token.")
            failure = str(sent.get("error", "")).strip()

            # A body carrying only how far along it is moves the bar and nothing else.
            if not failure and "done" in sent and not any(kind in sent for kind in PASSES):
                try:
                    done = int(sent.get("done", 0))
                except (TypeError, ValueError):
                    return web.Response(status=400, text="done has to be a whole number.")
                if not report(token, done, str(sent.get("note", ""))):
                    return web.Response(status=404, text="No node is waiting under that token.")
                return web.Response(status=204, headers={"Cache-Control": "no-store"})

            try:
                index = int(sent.get("index", 0))
            except (TypeError, ValueError):
                return web.Response(status=400, text="index has to be a whole number.")
            bodies: dict[str, bytes] = {}
            if not failure:
                async with gate:
                    bodies, refusal = await asyncio.to_thread(_decoded, sent)
                if refusal is not None:
                    return web.Response(status=refusal[0], text=refusal[1])
            if not deliver(token, index, bodies, failure):
                return web.Response(status=404, text="No node is waiting under that token.")
            if not failure:
                try:
                    report(token, int(sent.get("done", index + 1)), str(sent.get("note", "")))
                except (TypeError, ValueError):
                    pass
            return web.Response(status=204, headers={"Cache-Control": "no-store"})

    except Exception as error:
        logger.warning(
            "%s was not registered (%s), so Three Render cannot reach a browser and will "
            "time out",
            ROUTE, type(error).__name__,
        )
        logger.debug("%s could not be registered", ROUTE, exc_info=True)
        return False

    logger.debug("%s is carrying render jobs to the browser", ROUTE)
    return True
