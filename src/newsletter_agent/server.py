"""Local Agent Workbench server (`newsletter-agent ui [--demo]`).

Opt-in local Starlette + Uvicorn server bound strictly to 127.0.0.1.
Static HTML reports (`newsletter-agent report` and `brief`) remain zero-port;
this server powers the interactive React Agent Workbench with:

  - REST endpoints for inventory, briefings, and hybrid search
  - Server-Sent Events (SSE) streaming for the tool-using agent
  - Inline human-in-the-loop approval for `summarize_newsletters`

This module is routing and request safety only. What is shown and which agent
answers lives in workbench.py (demo or live), behind one interface.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
import webbrowser
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from . import config
from .chat import TOOLS
from .search import MAX_SEARCH_DAYS, SearchMode
from .workbench import DEFAULT_APPROVAL_TIMEOUT, Workbench, make_workbench

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_MESSAGE_CHARS = 4000
MAX_QUERY_CHARS = 500
MAX_BODY_BYTES = 64 * 1024
MAX_SEARCH_RESULTS = 30
LOCAL_ORIGINS = frozenset({"127.0.0.1", "localhost", "::1"})
# The React bundle is served from this server only: no inline scripts, no third-party hosts.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
    "font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
    "frame-ancestors 'none'"
)

UI_DIST_DIR = Path(__file__).parent / "ui_dist"


def _is_allowed_origin(origin: str) -> bool:
    parsed = urlparse(origin)
    return parsed.scheme in ("http", "https") and (parsed.hostname or "").lower() in LOCAL_ORIGINS


def _is_allowed_host(host: str | None) -> bool:
    """Only answer requests addressed to a loopback name. This blocks DNS-rebinding pages,
    which reach 127.0.0.1 through an attacker-controlled hostname and would otherwise be
    able to read /api/inventory and /api/search as same-origin."""
    if not host:
        return False
    try:
        hostname = urlparse(f"//{host}").hostname
    except ValueError:
        return False
    return (hostname or "").lower() in LOCAL_ORIGINS


class LocalSecurityMiddleware(BaseHTTPMiddleware):
    """Add strict security headers and reject non-local or cross-origin requests to the localhost API."""

    async def dispatch(self, request: Request, call_next) -> Response:
        if not _is_allowed_host(request.headers.get("host")):
            return JSONResponse({"error": "Unknown host. Open the workbench via 127.0.0.1 or localhost."},
                                status_code=421)
        if request.url.path.startswith("/api/"):
            # Another site's page cannot read our replies, but it must not make us do work either.
            origin = request.headers.get("origin")
            if (origin and not _is_allowed_origin(origin)) or request.headers.get("sec-fetch-site") == "cross-site":
                return JSONResponse({"error": "Cross-origin requests are not allowed."}, status_code=403)
            if request.method in ("POST", "PUT", "PATCH", "DELETE"):
                # Requiring JSON rules out "simple" cross-site form/text POSTs that skip CORS preflight.
                content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if content_type != "application/json":
                    return JSONResponse({"error": "Content-Type must be application/json."}, status_code=415)
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response


class BodyTooLarge(ValueError):
    pass


async def _read_json_body(request: Request) -> Any:
    """Read a JSON body, refusing anything larger than MAX_BODY_BYTES (even when chunked)."""
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY_BYTES:
        raise BodyTooLarge
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_BODY_BYTES:
            raise BodyTooLarge
        chunks.append(chunk)
    return json.loads(b"".join(chunks) or b"null")


def _sse_frame(event_type: str, payload: dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _placeholder_html(mode: str) -> str:
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Newsletter Agent Workbench</title></head>
<body style="font-family:system-ui,sans-serif;max-width:720px;margin:40px auto;padding:0 16px;">
<h1>Newsletter Agent Workbench API ({mode})</h1>
<p>The backend API is running on localhost. Build the React frontend in <code>web/</code> to load the full UI.</p>
<ul>
  <li><code>GET /api/status</code></li>
  <li><code>GET /api/inventory</code></li>
  <li><code>GET /api/briefings</code></li>
  <li><code>GET /api/search?q=otters&amp;mode=hybrid</code></li>
  <li><code>POST /api/chat/stream</code> (SSE)</li>
  <li><code>POST /api/chat/approve</code></li>
</ul>
</body></html>"""


def create_app(
    *,
    mode: Literal["demo", "live"] = "demo",
    state: Workbench | None = None,
    approval_timeout: float = DEFAULT_APPROVAL_TIMEOUT,
    now: datetime | None = None,
    openai_client_factory: Callable[[], Any] | None = None,
    ui_dist_dir: Path | None = None,
) -> Starlette:
    """Create the Starlette ASGI application for the local Agent Workbench."""
    if state is None:
        options: dict[str, Any] = {"approval_timeout": approval_timeout, "now": now}
        if mode == "live" and openai_client_factory is not None:
            options["openai_client_factory"] = openai_client_factory
        state = make_workbench(mode, **options)
    wb = state
    dist_dir = ui_dist_dir or UI_DIST_DIR

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        await wb.startup()
        try:
            yield
        finally:
            await wb.shutdown()

    async def api_status(_request: Request) -> JSONResponse:
        search = wb.search
        return JSONResponse({
            "mode": wb.mode,
            "model": wb.model_label,
            "has_api_key": config.has_api_key(),
            "has_inventory": wb.report is not None,
            "has_briefing": wb.briefing is not None,
            "indexed_documents": await asyncio.to_thread(search.count_documents) if search else 0,
            "embedding_models": await asyncio.to_thread(search.embedding_models) if search else {},
            "tools": [tool["name"] for tool in TOOLS],
        })

    async def api_inventory(_request: Request) -> JSONResponse:
        report = wb.report
        return JSONResponse({"available": report is not None, "report": report})

    async def api_briefings(_request: Request) -> JSONResponse:
        briefing = wb.briefing
        return JSONResponse({"available": briefing is not None, "latest": briefing, "history": wb.briefing_history})

    async def api_search(request: Request) -> JSONResponse:
        query = request.query_params.get("q", "").strip()
        raw_mode = request.query_params.get("mode", "hybrid").strip().lower()
        if raw_mode not in ("hybrid", "lexical", "vector"):
            return JSONResponse({"error": "mode must be hybrid, lexical, or vector."}, status_code=400)
        search_mode: SearchMode = raw_mode  # type: ignore[assignment]
        publication = request.query_params.get("publication", "").strip() or None
        raw_days = request.query_params.get("days", "").strip()
        raw_limit = request.query_params.get("limit", "10").strip()
        try:
            days = int(raw_days) if raw_days else None
            limit = int(raw_limit)
        except ValueError:
            return JSONResponse({"error": "days and limit must be integers."}, status_code=400)
        if days is not None and not 1 <= days <= MAX_SEARCH_DAYS:
            return JSONResponse({"error": f"days must be between 1 and {MAX_SEARCH_DAYS}."}, status_code=400)
        limit = min(max(limit, 1), MAX_SEARCH_RESULTS)

        if not query or wb.search is None:
            return JSONResponse({"query": query, "mode": search_mode, "total_results": 0, "results": []})
        if len(query) > MAX_QUERY_CHARS:
            return JSONResponse({"error": f"q exceeds {MAX_QUERY_CHARS} characters."}, status_code=400)

        hits = await wb.search.search_async(
            query, mode=search_mode, publication=publication, days=days, limit=limit,
            now_ms=int(wb.now.timestamp() * 1000) if wb.now is not None else None)
        return JSONResponse({
            "query": query,
            "mode": search_mode,
            "publication": publication,
            "days": days,
            "total_results": len(hits),
            "results": [hit.to_dict() for hit in hits],
        })

    async def read_body(request: Request) -> tuple[Any, JSONResponse | None]:
        try:
            return await _read_json_body(request), None
        except BodyTooLarge:
            return None, JSONResponse({"error": f"Request body exceeds {MAX_BODY_BYTES} bytes."}, status_code=413)
        except (ValueError, UnicodeDecodeError):
            return None, JSONResponse({"error": "Request body must be valid JSON."}, status_code=400)

    async def api_chat_stream(request: Request) -> Response:
        body, problem = await read_body(request)
        if problem is not None:
            return problem
        if not isinstance(body, dict):
            return JSONResponse({"error": "Request body must be a JSON object."}, status_code=400)
        message = str(body.get("message", "")).strip()
        if not message:
            return JSONResponse({"error": "message must not be empty."}, status_code=400)
        if len(message) > MAX_MESSAGE_CHARS:
            return JSONResponse({"error": f"message exceeds {MAX_MESSAGE_CHARS} characters."}, status_code=400)

        session_id = str(body.get("session_id") or f"sess_{uuid.uuid4().hex[:10]}")[:64]
        if session_id in wb.active_sessions:
            return JSONResponse({"error": "A response is already streaming for this session."}, status_code=409)
        conversation = wb.get_session(session_id)

        async def event_stream() -> AsyncIterator[str]:
            # Check-and-claim happens with no await in between, so it is atomic on the event loop.
            if session_id in wb.active_sessions:
                yield _sse_frame("error", {"message": "A response is already streaming for this session."})
                return
            wb.active_sessions.add(session_id)
            try:
                yield _sse_frame("session", {"session_id": session_id, "mode": wb.mode})
                async for event in wb.agent_turn(message, conversation):
                    yield _sse_frame(str(event.get("type", "message")), event)
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001
                yield _sse_frame("error", {"message": f"Agent stream failed: {type(error).__name__}"})
            finally:
                wb.active_sessions.discard(session_id)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    async def api_chat_approve(request: Request) -> JSONResponse:
        body, problem = await read_body(request)
        if problem is not None:
            return problem
        if not isinstance(body, dict) or "approval_id" not in body or "approved" not in body:
            return JSONResponse({"error": "approval_id and approved are required."}, status_code=400)
        approved = body["approved"]
        # A paid action needs an unambiguous yes: bool("false") would be True, so only accept real booleans.
        if not isinstance(approved, bool):
            return JSONResponse({"error": "approved must be a JSON boolean."}, status_code=400)
        approval_id = str(body["approval_id"])
        resolved = wb.resolve_approval(approval_id, approved)
        if not resolved:
            return JSONResponse({"error": "Unknown or expired approval_id."}, status_code=404)
        return JSONResponse({"ok": True, "approval_id": approval_id, "approved": approved})

    async def api_chat_reset(request: Request) -> JSONResponse:
        body, problem = await read_body(request)
        if problem is not None:
            return problem
        session_id = str(body.get("session_id", "")) if isinstance(body, dict) else ""
        if session_id in wb.active_sessions:
            return JSONResponse({"error": "Stop the current response before resetting."}, status_code=409)
        if session_id and session_id in wb.sessions:
            del wb.sessions[session_id]
        return JSONResponse({"ok": True})

    async def serve_spa(request: Request) -> Response:
        rel = request.path_params.get("path", "").lstrip("/")
        if rel == "api" or rel.startswith("api/"):
            return JSONResponse({"error": "Not found."}, status_code=404)
        dist = dist_dir.resolve()
        index_html = dist / "index.html"
        if not index_html.is_file():
            return HTMLResponse(_placeholder_html(wb.mode))
        if rel:
            candidate = (dist / rel).resolve()
            if candidate.is_relative_to(dist) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index_html)

    routes = [
        Route("/api/status", api_status, methods=["GET"]),
        Route("/api/inventory", api_inventory, methods=["GET"]),
        Route("/api/briefings", api_briefings, methods=["GET"]),
        Route("/api/search", api_search, methods=["GET"]),
        Route("/api/chat/stream", api_chat_stream, methods=["POST"]),
        Route("/api/chat/approve", api_chat_approve, methods=["POST"]),
        Route("/api/chat/reset", api_chat_reset, methods=["POST"]),
        Route("/", serve_spa, methods=["GET"]),
        Route("/{path:path}", serve_spa, methods=["GET"]),
    ]

    app = Starlette(routes=routes, lifespan=lifespan)
    app.add_middleware(LocalSecurityMiddleware)
    app.state.workbench = wb
    return app


def _open_browser_when_listening(server: Any, url: str, give_up_after: float = 120.0) -> None:
    """Open the page only once the server can answer; opening it sooner shows a connection error."""
    deadline = time.monotonic() + give_up_after
    while time.monotonic() < deadline and not server.should_exit:
        if server.started:
            webbrowser.open(url)
            return
        time.sleep(0.05)


def run_ui_command(demo: bool = False, port: int = DEFAULT_PORT, open_browser: bool = True) -> int:
    """CLI handler for `newsletter-agent ui [--demo] [--port 8765] [--no-open]`."""
    import uvicorn

    if not 1 <= port <= 65535:
        raise ValueError("--port must be between 1 and 65535")
    mode: Literal["demo", "live"] = "demo" if demo else "live"
    url = f"http://{DEFAULT_HOST}:{port}"
    print(f"Starting Newsletter Agent Workbench ({mode} mode) on {url}")
    if mode == "demo":
        print("Demo mode: synthetic mailbox, real local tools and in-memory MCP server. No Gmail or OpenAI key needed.")
    server = uvicorn.Server(uvicorn.Config(create_app(mode=mode), host=DEFAULT_HOST, port=port, log_level="warning"))
    if open_browser:
        threading.Thread(target=_open_browser_when_listening, args=(server, url), daemon=True).start()
    server.run()
    return 0
