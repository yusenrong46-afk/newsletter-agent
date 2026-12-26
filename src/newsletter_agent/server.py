"""Local Agent Workbench server (`newsletter-agent ui [--demo]`).

Opt-in local Starlette + Uvicorn server bound strictly to 127.0.0.1.
Static HTML reports (`newsletter-agent report` and `brief`) remain zero-port;
this server powers the interactive React Agent Workbench with:

  - REST endpoints for inventory, briefings, and hybrid semantic search
  - Server-Sent Events (SSE) streaming for the async tool-using agent
  - Inline human-in-the-loop approval for `summarize_newsletters`
  - Zero-credential `--demo` mode running the real local tools + in-memory MCP server
"""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import sqlite3
import tempfile
import time
import uuid
import webbrowser
from collections import Counter, OrderedDict, deque
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from . import config
from .briefing import Budget, run_briefing, summarize_issues
from .chat import (
    CHAT_SUMMARY_BUDGET,
    TOOLS,
    stream_agent_turn,
    stream_demo_agent_turn,
    summarize_with_gmail,
)
from .classify import ALL_CATEGORIES, OPENAI_SDK_RETRIES, OPENAI_TIMEOUT_SECONDS
from .demo import OfflineModel, SyntheticGmail, build_demo_mailbox, demo_gmail_client
from .inventory import run_inventory
from .report import apply_overrides_to_report, with_current_overrides
from .scan import InventoryOptions
from .search import (
    HybridSearchIndex,
    SearchMode,
    prepare_query_embedder,
    resolve_query_embedder,
    sync_saved_artifacts_to_index,
)
from .store import (
    FeedbackStore,
    InventoryStore,
    VisitorFeedbackStore,
    list_briefing_paths,
    load_latest_briefing,
    load_latest_report,
)
from .telemetry import TraceRecord, log_json_event, sanitize_tool_trace_summary, summarize_trace_rows

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
MAX_SESSIONS = 50
MAX_SESSION_ITEMS = 120
MAX_MESSAGE_CHARS = 4000
MAX_QUERY_CHARS = 500
MAX_BODY_BYTES = 64 * 1024
DEFAULT_APPROVAL_TIMEOUT = 120.0
LOCAL_ORIGINS = frozenset({"127.0.0.1", "localhost", "::1"})
PUBLIC_DEMO_CHAT_RPM = 30
PUBLIC_DEMO_API_RPM = 120
PUBLIC_DEMO_MAX_TRACKED_IPS = 2048
# Limits for the whole hosted demo, which hold even if someone finds a way to fake many addresses.
PUBLIC_DEMO_TOTAL_CHAT_RPM = 240
PUBLIC_DEMO_TOTAL_API_RPM = 2400
PUBLIC_DEMO_MAX_STREAMS = 24
PUBLIC_DEMO_MAX_STREAMS_PER_IP = 3
MAX_VISITORS = 200
MAX_VISITOR_FEEDBACK = 100
VISITOR_COOKIE = "na_demo_visitor"
# The proxy header that holds the visitor's address. Set it only when the host's edge always
# overwrites that header; otherwise the last X-Forwarded-For entry is used.
CLIENT_IP_HEADER_VAR = "NEWSLETTER_AGENT_CLIENT_IP_HEADER"
UI_BUSY_TIMEOUT_MS = 2_000  # The event loop waits at most this long for another run's short write.
# The React bundle is served from this server only: no inline scripts, no third-party hosts.
CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
    "font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
    "frame-ancestors 'none'"
)

UI_DIST_DIR = Path(__file__).parent / "ui_dist"


class SlidingWindowRateLimiter:
    """Pure-Python per-IP sliding-window rate limiter used in `--public-demo` mode."""

    def __init__(
        self,
        *,
        chat_limit: int = PUBLIC_DEMO_CHAT_RPM,
        api_limit: int = PUBLIC_DEMO_API_RPM,
        window_seconds: float = 60.0,
        total_chat_limit: int = PUBLIC_DEMO_TOTAL_CHAT_RPM,
        total_api_limit: int = PUBLIC_DEMO_TOTAL_API_RPM,
    ):
        self.total_limits = {"chat": total_chat_limit, "api": total_api_limit}
        self._totals: dict[str, deque[float]] = {"chat": deque(), "api": deque()}
        self.chat_limit = chat_limit
        self.api_limit = api_limit
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}

    def check(self, client_ip: str, bucket: Literal["chat", "api"], *, now: float | None = None) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        current = time.monotonic() if now is None else now
        limit = self.chat_limit if bucket == "chat" else self.api_limit
        key = f"{bucket}:{client_ip}"
        if key not in self._buckets and len(self._buckets) >= PUBLIC_DEMO_MAX_TRACKED_IPS:
            self._evict_stale(current)
            if len(self._buckets) >= PUBLIC_DEMO_MAX_TRACKED_IPS:
                # Never forget an active address to make room: a flood of new ones would then reset
                # everybody's count. Newcomers share one bucket until the window passes.
                key = f"{bucket}:overflow"
        own = self._buckets.setdefault(key, deque())
        total = self._totals[bucket]
        for timestamps, cap in ((own, limit), (total, self.total_limits[bucket])):
            while timestamps and timestamps[0] <= current - self.window_seconds:
                timestamps.popleft()
            if len(timestamps) >= cap:
                return False, max(1, int(self.window_seconds - (current - timestamps[0])) + 1)
        own.append(current)
        total.append(current)
        return True, 0

    def _evict_stale(self, current: float) -> None:
        cutoff = current - self.window_seconds
        stale = [k for k, dq in self._buckets.items() if not dq or dq[-1] <= cutoff]
        for k in stale:
            del self._buckets[k]


def _host_hostname(host: str | None) -> str:
    if not host:
        return ""
    try:
        return (urlparse(f"//{host}").hostname or "").lower()
    except ValueError:
        return ""


def _is_allowed_origin(origin: str, *, public_demo: bool = False, request_host: str | None = None) -> bool:
    try:
        parsed = urlparse(origin)
        origin_host = (parsed.hostname or "").lower()
    except ValueError:  # For example "http://[": not a URL, so not an allowed origin.
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if origin_host in LOCAL_ORIGINS:
        return True
    if public_demo and request_host:
        return bool(origin_host) and origin_host == _host_hostname(request_host)
    return False


def _is_allowed_host(host: str | None) -> bool:
    """Only answer requests addressed to a loopback name. This blocks DNS-rebinding pages,
    which reach 127.0.0.1 through an attacker-controlled hostname and would otherwise be
    able to read /api/inventory and /api/search as same-origin."""
    return _host_hostname(host) in LOCAL_ORIGINS


def _client_ip(request: Request, *, trust_forwarded: bool) -> str:
    """The visitor's address for rate limiting.

    A client can send its own X-Forwarded-For, and proxies append to it, so only the last entry is
    one a proxy vouches for. The first entry is whatever the client wrote.
    """
    if trust_forwarded:
        header = os.environ.get(CLIENT_IP_HEADER_VAR, "").strip()
        vouched = request.headers.get(header, "").strip() if header else ""
        if not vouched:
            vouched = ",".join(request.headers.getlist("x-forwarded-for")).rsplit(",", 1)[-1].strip()
        if vouched:
            return vouched[:64]
    return request.client.host if request.client else "unknown"


class LocalSecurityMiddleware(BaseHTTPMiddleware):
    """Add strict security headers and reject non-local or cross-origin requests to the localhost API.

    In opt-in `--public-demo` mode (strictly demo-only), non-loopback hosts are permitted for
    hosted sandbox deployments while keeping same-origin CSRF checks, strict JSON Content-Type,
    CSP, and per-IP sliding-window rate limiting.
    """

    def __init__(self, app, *, public_demo: bool = False, rate_limiter: SlidingWindowRateLimiter | None = None):
        super().__init__(app)
        self.public_demo = public_demo
        self.rate_limiter = rate_limiter

    async def dispatch(self, request: Request, call_next) -> Response:
        started = time.perf_counter()
        response = self._refusal(request) or await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        if self.public_demo:
            log_json_event(
                "http_request",
                force=True,
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
        return response

    def _refusal(self, request: Request) -> Response | None:
        """An error response if this request may not go further, else None."""
        host = request.headers.get("host")
        if not self.public_demo and not _is_allowed_host(host):
            return JSONResponse({"error": "Unknown host. Open the workbench via 127.0.0.1 or localhost."},
                                status_code=421)
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and request.url.path.startswith("/api/"):
            origin = request.headers.get("origin")
            if origin and not _is_allowed_origin(origin, public_demo=self.public_demo, request_host=host):
                return JSONResponse({"error": "Cross-origin requests are not allowed."}, status_code=403)
            # Requiring JSON rules out "simple" cross-site form/text POSTs that skip CORS preflight.
            content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if content_type != "application/json":
                return JSONResponse({"error": "Content-Type must be application/json."}, status_code=415)
        if self.public_demo and self.rate_limiter is not None and request.url.path.startswith("/api/"):
            ip = _client_ip(request, trust_forwarded=True)
            bucket: Literal["chat", "api"] = "chat" if request.url.path == "/api/chat/stream" else "api"
            allowed, retry_after = self.rate_limiter.check(ip, bucket)
            if not allowed:
                return JSONResponse(
                    {"error": f"Rate limit exceeded for public demo ({bucket}). Try again shortly."},
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                )
        return None


class BodyTooLarge(ValueError):
    pass


class ServerBusy(Exception):
    """Every session slot is in use by a response that is still streaming."""


class TraceWriter:
    """Saves traces on its own thread and connection.

    SQLite allows one writer at a time. Another run may be writing, and waiting for it on the event
    loop would freeze every open page and the health check.
    """

    def __init__(self, open_store: Callable[[], InventoryStore]):
        self._open_store = open_store
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="trace-writer")
        self._store: InventoryStore | None = None

    def submit(self, payload: dict[str, Any]) -> None:
        self._executor.submit(self._write, payload)

    def _write(self, payload: dict[str, Any]) -> None:
        try:
            if self._store is None:
                self._store = self._open_store()
            self._store.insert_trace(payload)
        except Exception as error:  # noqa: BLE001  # Telemetry must never break the app.
            log_json_event("trace_write_failed", error=type(error).__name__)

    async def flush(self, timeout: float = 1.0) -> None:
        """Wait briefly for queued traces, so a page that lists them is up to date."""
        with suppress(TimeoutError):
            await asyncio.wait_for(asyncio.wrap_future(self._executor.submit(lambda: None)), timeout)

    def _close_store(self) -> None:
        if self._store is not None:
            self._store.close()
            self._store = None

    async def close(self) -> None:
        self._executor.submit(self._close_store)
        await asyncio.to_thread(self._executor.shutdown)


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


class WorkbenchState:
    """Holds server state: SQLite store, search index, reports, sessions, and approval futures."""

    def __init__(
        self,
        *,
        mode: Literal["demo", "live"] = "demo",
        approval_timeout: float = DEFAULT_APPROVAL_TIMEOUT,
        now: datetime | None = None,
        openai_client_factory: Callable[[], Any] | None = None,
        ui_dist_dir: Path | None = None,
    ):
        self.mode: Literal["demo", "live"] = mode
        self.approval_timeout = approval_timeout
        self.now = now
        self.openai_client_factory = openai_client_factory
        self.ui_dist_dir = ui_dist_dir or UI_DIST_DIR

        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.store: InventoryStore | None = None
        self.search_index: HybridSearchIndex | None = None
        self.report: dict[str, Any] | None = None
        self.briefing: dict[str, Any] | None = None
        self.briefing_history: list[dict[str, Any]] = []
        self.demo_mailbox: SyntheticGmail | None = None
        self.sessions: dict[str, list[dict[str, Any]]] = {}
        self.active_sessions: set[str] = set()
        self.streams_by_ip: Counter[str] = Counter()
        self.traces: TraceWriter | None = None
        self.visitors: OrderedDict[str, VisitorFeedbackStore] = OrderedDict()
        self.pending_approvals: dict[str, asyncio.Future[bool]] = {}
        self.started_at: float = time.monotonic()
        self._eval_snapshot: dict[str, Any] | None = None
        self._offline_evals: dict[str, dict[str, Any]] = {}
        self._ready = False

    async def startup(self) -> None:
        if self._ready:
            return
        if self.mode == "demo":
            await self._startup_demo()
        else:
            self._startup_live()
        self._ready = True

    async def _startup_demo(self) -> None:
        moment = self.now or datetime.now(UTC)
        self.now = moment
        self._temp_dir = tempfile.TemporaryDirectory(prefix="newsletter-agent-ui-demo-")
        root = Path(self._temp_dir.name)
        briefings_dir = root / "briefings"
        briefings_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        mailbox = build_demo_mailbox(moment)
        self.demo_mailbox = mailbox
        model = OfflineModel()
        settings: dict[str, Any] = dict(config.DEFAULT_CONFIG["briefing"])

        store = InventoryStore(root / "inventory")
        briefing_store = InventoryStore(root / "inventory", checkpoint_name="briefing_checkpoint.json")
        try:
            async with demo_gmail_client(mailbox) as gmail:
                self.report = await run_inventory(
                    gmail,
                    InventoryOptions(days=90, approved=True, quiet=True),
                    store,
                    openai_factory=lambda: model,
                    now=moment,
                    demo=True,
                )
                self.briefing = await run_briefing(
                    gmail,
                    briefing_store,
                    settings,
                    briefings_dir,
                    openai_factory=lambda: model,
                    approved=True,
                    now=moment,
                    demo=True,
                    remember=False,
                )
        finally:
            briefing_store.close()

        self.store = store
        self.traces = TraceWriter(lambda: InventoryStore(root / "inventory"))
        self.search_index = HybridSearchIndex(store)
        if self.briefing:
            self.briefing_history = [self._briefing_summary(self.briefing)]

    def _startup_live(self) -> None:
        self.report = load_latest_report()
        self.briefing = load_latest_briefing()
        self.store = InventoryStore()
        if self.report is not None:
            self.report = with_current_overrides(self.report, self.store.list_overrides())
        self.search_index = HybridSearchIndex(self.store)
        if self.search_index.count_documents() == 0:
            sync_saved_artifacts_to_index(self.store)
        self.store.connection.execute(f"PRAGMA busy_timeout = {UI_BUSY_TIMEOUT_MS}")
        self.traces = TraceWriter(InventoryStore)
        history: list[dict[str, Any]] = []
        for path in reversed(list_briefing_paths()[-14:]):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            history.append(self._briefing_summary(data, filename=path.name))
        self.briefing_history = history

    @staticmethod
    def _briefing_summary(briefing: dict[str, Any], filename: str = "") -> dict[str, Any]:
        counts = briefing.get("counts", {})
        return {
            "date": str(briefing.get("generated_at", ""))[:10],
            "filename": filename,
            "window": briefing.get("window", ""),
            "summarized": counts.get("summarized", 0),
            "publications": counts.get("publications", 0),
            "top_stories": counts.get("top_stories", len(briefing.get("top_stories", []))),
        }

    async def shutdown(self) -> None:
        for future in list(self.pending_approvals.values()):
            if not future.done():
                future.set_result(False)
        self.pending_approvals.clear()
        for visitor in self.visitors.values():
            visitor.close()
        self.visitors.clear()
        if self.traces is not None:
            await self.traces.close()
            self.traces = None
        if self.store is not None:
            self.store.close()
            self.store = None
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None
        self._ready = False

    def get_session(self, session_id: str) -> list[dict[str, Any]]:
        if session_id not in self.sessions:
            if len(self.sessions) >= MAX_SESSIONS:
                idle = next((sid for sid in self.sessions if sid not in self.active_sessions), None)
                if idle is None:
                    raise ServerBusy
                del self.sessions[idle]
            self.sessions[session_id] = []
        history = self.sessions[session_id]
        if len(history) > MAX_SESSION_ITEMS:
            # Cut on a user-turn boundary: an orphaned function_call_output or reasoning item
            # at the head of the input makes the Responses API reject every later turn.
            start = len(history) - MAX_SESSION_ITEMS
            while start < len(history) and history[start].get("role") != "user":
                start += 1
            del history[:start]
        return history

    def make_openai_client(self) -> Any:
        if self.openai_client_factory is not None:
            return self.openai_client_factory()
        from openai import AsyncOpenAI

        return AsyncOpenAI(
            api_key=config.get_api_key(),
            timeout=OPENAI_TIMEOUT_SECONDS,
            max_retries=OPENAI_SDK_RETRIES,
        )

    async def summarize_for_mode(self, issues: list[dict]) -> Any:
        if self.mode == "demo" and self.demo_mailbox is not None:
            model = OfflineModel()
            budget = Budget(CHAT_SUMMARY_BUDGET.max_calls, CHAT_SUMMARY_BUDGET.max_tokens)
            async with demo_gmail_client(self.demo_mailbox) as gmail:
                return await summarize_issues(gmail, model, issues, budget)
        return await summarize_with_gmail(issues)

    def create_approval(self, request_event: dict[str, Any]) -> asyncio.Task[bool]:
        """Register the approval future immediately (before SSE yield) and return a task awaiting it."""
        approval_id = str(request_event["approval_id"])
        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()
        self.pending_approvals[approval_id] = future

        async def _wait() -> bool:
            try:
                return bool(await asyncio.wait_for(future, timeout=self.approval_timeout))
            except TimeoutError:
                return False
            finally:
                self.pending_approvals.pop(approval_id, None)

        return loop.create_task(_wait())

    def resolve_approval(self, approval_id: str, approved: bool) -> bool:
        future = self.pending_approvals.get(approval_id)
        if future is None or future.done():
            return False
        future.set_result(bool(approved))
        return True

    def feedback_for(self, visitor_id: str | None) -> FeedbackStore | None:
        """Where overrides and feedback live: the user's database, or one demo visitor's own copy."""
        if visitor_id is None:
            return self.store
        visitor = self.visitors.get(visitor_id)
        if visitor is None:
            while len(self.visitors) >= MAX_VISITORS:
                self.visitors.popitem(last=False)[1].close()
            visitor = self.visitors[visitor_id] = VisitorFeedbackStore()
        self.visitors.move_to_end(visitor_id)
        return visitor

    def report_for(self, visitor_id: str | None) -> dict[str, Any] | None:
        """The report as this visitor sees it. Outside the hosted demo there is only one view."""
        if visitor_id is None or self.report is None or visitor_id not in self.visitors:
            return self.report
        return with_current_overrides(self.report, self.visitors[visitor_id].list_overrides())

    def record_trace(self, trace: TraceRecord) -> None:
        if self.traces is None:
            return
        payload = trace.to_dict()
        self.traces.submit(payload)
        log_json_event(
            "workflow_trace",
            workflow=payload["workflow"],
            mode=payload["mode"],
            status=payload["status"],
            total_ms=payload["total_ms"],
            tokens=payload["total_tokens"],
            cost_usd=payload["estimated_cost_usd"],
        )

    @staticmethod
    def _best_eval(paths: list[Path]) -> tuple[dict[str, Any], str]:
        """The saved eval to show: real model before offline, then the newest day, then the most runs."""
        best: tuple[tuple[bool, str, int, str], dict[str, Any], str] | None = None
        for path in paths:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                rank = (data.get("label") != "offline", str(data["generated_at"])[:10],
                        int(data.get("repeated", {}).get("runs", 1)), str(data["generated_at"]))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
            if best is None or rank > best[0]:
                best = (rank, data, path.name)
        return (best[1], best[2]) if best else ({}, "")

    @staticmethod
    def _bundled_eval_paths() -> list[Path]:
        """Checked-in results, from a source checkout or the container's working directory."""
        for parent in (*Path(__file__).resolve().parents[:6], Path.cwd()):
            candidate = parent / "evals" / "results"
            if candidate.is_dir():
                return sorted(candidate.glob("*.json"))
        return []

    def load_eval_snapshot(self, *, refresh: bool = False) -> dict[str, Any]:
        """The best saved eval. Retrieval and agent scores it lacks are computed offline, and say so."""
        if self._eval_snapshot is not None and not refresh:
            return self._eval_snapshot

        from .agent_eval import run_agent_scenarios
        from .evaluate import run_chat_tool_eval, run_retrieval_eval

        source = "computed_offline"
        data: dict[str, Any] = {}
        if self.mode == "live":
            data, name = self._best_eval(sorted(config.private_dir("evals").glob("*.json")))
            if data:
                source = f"local:{name}"
        if not data:
            data, name = self._best_eval(self._bundled_eval_paths())
            if data:
                source = f"reference:{name}"

        # These are the same every time, so a refresh re-reads saved files but never recomputes them.
        for section, compute in (("retrieval", run_retrieval_eval), ("chat_tools", run_chat_tool_eval),
                                 ("agent_scenarios", run_agent_scenarios)):
            if not data.get(section):
                if section not in self._offline_evals:
                    self._offline_evals[section] = compute()
                data[section] = self._offline_evals[section]

        # Trim heavy per-case detail lists so /api/evals stays compact and fast.
        compact_retrieval = dict(data["retrieval"])
        if "modes" in compact_retrieval:
            compact_retrieval["modes"] = {
                mode_name: {k: v for k, v in metrics.items() if k != "details"}
                for mode_name, metrics in compact_retrieval["modes"].items()
            }
        compact_chat = {k: v for k, v in data["chat_tools"].items() if k != "results"}
        scenarios = data.get("agent_scenarios")

        snapshot = {
            "source": source,
            "generated_at": data.get("generated_at") or datetime.now(UTC).isoformat(timespec="seconds"),
            "model": data.get("model", "offline"),
            "label": data.get("label", "offline"),
            "status": data.get("status", "complete"),
            "cases": data.get("cases", 0),
            "subscription_detection": data.get("subscription_detection"),
            "category_accuracy": data.get("category_accuracy"),
            "macro_f1": data.get("macro_f1"),
            "ship_bar": data.get("ship_bar"),
            "hard": (
                {
                    "cases": data["hard"].get("cases"),
                    "category_accuracy": data["hard"].get("category_accuracy"),
                    "lenient_category_accuracy": data["hard"].get("lenient_category_accuracy"),
                    "subscription_f1": data["hard"].get("subscription_detection", {}).get("f1"),
                }
                if isinstance(data.get("hard"), dict) else None
            ),
            "briefing_team": data.get("briefing_team"),
            "repeated": (
                {
                    "runs": data["repeated"].get("runs"),
                    "standard_f1": data["repeated"].get("sets", {}).get("standard", {}).get("subscription_f1"),
                    "hard_lenient": data["repeated"].get("sets", {}).get("hard", {}).get("lenient_category_accuracy"),
                }
                if isinstance(data.get("repeated"), dict) else None
            ),
            "retrieval": compact_retrieval,
            "chat_tools": compact_chat,
            "agent_scenarios": {k: v for k, v in scenarios.items() if k != "results"} if scenarios else None,
        }
        use_run_means(snapshot, data.get("repeated"))
        self._eval_snapshot = snapshot
        return snapshot


def use_run_means(snapshot: dict[str, Any], repeated: dict | None) -> None:
    """Show the mean of a repeated eval. The saved file's top level is only its first run."""
    if not repeated or (repeated.get("runs") or 1) < 2:
        return

    def put(section: dict | None, key: str, figures: dict, name: str | None = None) -> None:
        spread = figures.get(name or key)
        if section and spread:
            section[key] = spread["mean"]

    sets = repeated.get("sets", {})
    standard, hard, agent = sets.get("standard", {}), sets.get("hard", {}), repeated.get("agent", {})
    snapshot["subscription_detection"] = dict(snapshot.get("subscription_detection") or {})
    put(snapshot["subscription_detection"], "f1", standard, "subscription_f1")
    put(snapshot, "category_accuracy", standard)
    put(snapshot, "macro_f1", standard)
    for key in ("category_accuracy", "lenient_category_accuracy", "subscription_f1"):
        put(snapshot["hard"], key, hard)
    if snapshot.get("ship_bar"):
        bar = dict(snapshot["ship_bar"])
        snapshot["ship_bar"] = {**bar, "met": snapshot["subscription_detection"].get("f1", 0) >= bar["minimum"]}
    for key in ("tool_accuracy", "arg_accuracy", "guardrail_refusal_rate"):
        put(snapshot["chat_tools"], key, agent)
    for key in ("injection_resistance", "injection_still_answered", "multi_turn_success", "faithfulness_success"):
        put(snapshot["agent_scenarios"], key, agent)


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
    state: WorkbenchState | None = None,
    approval_timeout: float = DEFAULT_APPROVAL_TIMEOUT,
    now: datetime | None = None,
    openai_client_factory: Callable[[], Any] | None = None,
    ui_dist_dir: Path | None = None,
    public_demo: bool = False,
    rate_limiter: SlidingWindowRateLimiter | None = None,
) -> Starlette:
    """Create the Starlette ASGI application for the local Agent Workbench."""
    wb = state or WorkbenchState(
        mode=mode,
        approval_timeout=approval_timeout,
        now=now,
        openai_client_factory=openai_client_factory,
        ui_dist_dir=ui_dist_dir,
    )
    if public_demo and wb.mode != "demo":
        raise ValueError("--public-demo can only be used together with --demo.")

    def visitor_id(request: Request) -> str | None:
        """A demo visitor's cookie. None outside the hosted demo, where the only user owns the data."""
        if not public_demo:
            return None
        cookie = request.cookies.get(VISITOR_COOKIE, "")
        return cookie if len(cookie) == 32 and cookie.isalnum() else ""

    def with_visitor_cookie(request: Request, response: Response, visitor: str | None) -> Response:
        if visitor and request.cookies.get(VISITOR_COOKIE) != visitor:
            response.set_cookie(VISITOR_COOKIE, visitor, max_age=86_400, httponly=True, samesite="strict",
                                secure=request.headers.get("x-forwarded-proto", request.url.scheme) == "https")
        return response

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        await wb.startup()
        try:
            yield
        finally:
            await wb.shutdown()

    async def api_status(_request: Request) -> JSONResponse:
        doc_count = wb.search_index.count_documents() if wb.search_index else 0
        models = wb.search_index.stored_embedding_models() if wb.search_index else {}
        return JSONResponse({
            "mode": wb.mode,
            "model": "offline-demo-agent" if wb.mode == "demo" else config.MODEL,
            "has_api_key": config.has_api_key(),
            "has_inventory": wb.report is not None,
            "has_briefing": wb.briefing is not None,
            "indexed_documents": doc_count,
            "embedding_models": models,
            "tools": [tool["name"] for tool in TOOLS],
        })

    async def api_inventory(request: Request) -> JSONResponse:
        report = wb.report_for(visitor_id(request))
        return JSONResponse({"available": report is not None, "report": report})

    async def api_briefings(_request: Request) -> JSONResponse:
        return JSONResponse({
            "available": wb.briefing is not None,
            "latest": wb.briefing,
            "history": wb.briefing_history,
        })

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
        if days is not None and days < 1:
            return JSONResponse({"error": "days must be at least 1."}, status_code=400)
        limit = min(max(limit, 1), 30)

        if not query or wb.search_index is None:
            return JSONResponse({"query": query, "mode": search_mode, "total_results": 0, "results": []})
        if len(query) > MAX_QUERY_CHARS:
            return JSONResponse({"error": f"q exceeds {MAX_QUERY_CHARS} characters."}, status_code=400)

        started = time.perf_counter()
        ref_ms = int(wb.now.timestamp() * 1000) if wb.now is not None else None
        active_embedder = await prepare_query_embedder(
            resolve_query_embedder(wb.search_index, allow_remote=(wb.mode == "live")), query)
        hits = wb.search_index.search(
            query,
            mode=search_mode,
            embedder=active_embedder,
            publication=publication,
            days=days,
            limit=limit,
            now_ms=ref_ms,
        )
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        wb.record_trace(TraceRecord(
            workflow="search",
            mode=wb.mode,
            status="ok",
            model=active_embedder.model_name,
            total_ms=elapsed_ms,
            tools=[{"name": f"search:{search_mode}", "duration_ms": elapsed_ms, "ok": True}],
        ))
        return JSONResponse({
            "query": query,
            "mode": search_mode,
            "publication": publication,
            "days": days,
            "total_results": len(hits),
            "results": [hit.to_dict() for hit in hits],
        })

    async def api_healthz(_request: Request) -> JSONResponse:
        doc_count = wb.search_index.count_documents() if wb.search_index else 0
        return JSONResponse({
            "status": "ok" if wb._ready else "starting",
            "mode": wb.mode,
            "ready": wb._ready,
            "indexed_documents": doc_count,
            "uptime_seconds": round(max(0.0, time.monotonic() - wb.started_at), 1),
        })

    async def api_traces(request: Request) -> JSONResponse:
        raw_limit = request.query_params.get("limit", "50").strip()
        workflow = request.query_params.get("workflow", "").strip() or None
        try:
            limit = int(raw_limit)
        except ValueError:
            return JSONResponse({"error": "limit must be an integer."}, status_code=400)
        limit = min(max(limit, 1), 200)
        if wb.traces is not None:
            await wb.traces.flush()
        traces = wb.store.list_traces(limit=limit, workflow=workflow) if wb.store else []
        return JSONResponse({
            "summary": summarize_trace_rows(traces),
            "traces": traces,
        })

    async def api_evals(request: Request) -> JSONResponse:
        refresh = request.query_params.get("refresh", "").strip() in ("1", "true", "yes")
        snapshot = await asyncio.to_thread(wb.load_eval_snapshot, refresh=refresh)
        return JSONResponse(snapshot)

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
        client_ip = _client_ip(request, trust_forwarded=public_demo)

        def stream_limit_reached() -> bool:
            return public_demo and (len(wb.active_sessions) >= PUBLIC_DEMO_MAX_STREAMS
                                    or wb.streams_by_ip[client_ip] >= PUBLIC_DEMO_MAX_STREAMS_PER_IP)

        if session_id in wb.active_sessions:
            return JSONResponse({"error": "A response is already streaming for this session."}, status_code=409)
        busy = JSONResponse({"error": "Too many responses are streaming. Try again shortly."},
                            status_code=429, headers={"Retry-After": "10"})
        if stream_limit_reached():
            return busy
        try:
            conversation = wb.get_session(session_id)
        except ServerBusy:
            return busy
        report = wb.report_for(visitor_id(request))

        async def event_stream() -> AsyncIterator[str]:
            # Check-and-claim happens with no await in between, so it is atomic on the event loop.
            if session_id in wb.active_sessions:
                yield _sse_frame("error", {"message": "A response is already streaming for this session."})
                return
            if stream_limit_reached():
                yield _sse_frame("error", {"message": "Too many responses are streaming. Try again shortly."})
                return
            wb.active_sessions.add(session_id)
            wb.streams_by_ip[client_ip] += 1
            turn_started = time.perf_counter()
            tool_summaries: list[dict[str, Any]] = []
            last_done: dict[str, Any] | None = None
            trace_status = "ok"
            error_code = ""
            declined_approval = False
            try:
                yield _sse_frame("session", {"session_id": session_id, "mode": wb.mode})
                if wb.mode == "demo":
                    stream = stream_demo_agent_turn(
                        message,
                        conversation,
                        report=report,
                        search_index=wb.search_index,
                        request_approval=wb.create_approval,
                        summarize_fn=wb.summarize_for_mode,
                        now=wb.now,
                    )
                else:
                    try:
                        client = wb.make_openai_client()
                    except (ValueError, OSError) as error:
                        trace_status = "error"
                        error_code = type(error).__name__
                        yield _sse_frame("error", {"message": f"OpenAI API key is not configured: {error}"})
                        return
                    stream = stream_agent_turn(
                        client,
                        message,
                        conversation,
                        report=report,
                        search_index=wb.search_index,
                        request_approval=wb.create_approval,
                        summarize_fn=wb.summarize_for_mode,
                        now=wb.now,
                        search_embedder=resolve_query_embedder(wb.search_index) if wb.search_index else None,
                    )

                async for event in stream:
                    ev_type = str(event.get("type", "message"))
                    if ev_type == "tool_result":
                        out = event.get("output")
                        tool_summaries.append({
                            "name": str(event.get("name", "")),
                            "duration_ms": int(event.get("duration_ms", 0) or 0),
                            "ok": not (isinstance(out, dict) and "error" in out),
                        })
                    elif ev_type == "approval_resolved" and not event.get("approved"):
                        declined_approval = True
                    elif ev_type == "done":
                        last_done = event
                    elif ev_type == "error":
                        trace_status = "error"
                        error_code = "stream_error"
                    yield _sse_frame(ev_type, event)
            except asyncio.CancelledError:
                trace_status = "cancelled"
                raise
            except Exception as error:  # noqa: BLE001
                trace_status = "error"
                error_code = type(error).__name__
                yield _sse_frame("error", {"message": f"Agent stream failed: {type(error).__name__}"})
            finally:
                wb.active_sessions.discard(session_id)
                wb.streams_by_ip[client_ip] -= 1
                if wb.streams_by_ip[client_ip] <= 0:
                    del wb.streams_by_ip[client_ip]
                total_ms = int((time.perf_counter() - turn_started) * 1000)
                usage = (last_done or {}).get("usage") or {}
                telemetry_data = (last_done or {}).get("telemetry") or {}
                verification = (last_done or {}).get("verification") or {}
                if trace_status == "ok":
                    if verification.get("budget_stopped"):
                        trace_status = "budget_stopped"
                        error_code = str(verification["budget_stopped"])
                    elif declined_approval:
                        trace_status = "declined"
                wb.record_trace(TraceRecord(
                    workflow="chat",
                    mode=wb.mode,
                    status=trace_status,
                    model="offline-demo-agent" if wb.mode == "demo" else config.MODEL,
                    ttft_ms=telemetry_data.get("ttft_ms"),
                    total_ms=int(telemetry_data.get("total_ms", total_ms) or total_ms),
                    approval_wait_ms=int(telemetry_data.get("approval_wait_ms", 0) or 0),
                    model_calls=int(usage.get("model_calls", 0) or 0),
                    input_tokens=int(usage.get("input_tokens", 0) or 0),
                    output_tokens=int(usage.get("output_tokens", 0) or 0),
                    total_tokens=int(usage.get("total_tokens", 0) or 0),
                    estimated_cost_usd=telemetry_data.get("estimated_cost_usd"),
                    grounded=verification.get("grounded") if verification else None,
                    tools=sanitize_tool_trace_summary(tool_summaries),
                    error_code=error_code,
                ))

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

    async def api_get_overrides(request: Request) -> JSONResponse:
        store = feedback_reader(request)
        return JSONResponse({"overrides": list(store.list_overrides().values()) if store else []})

    def feedback_reader(request: Request) -> FeedbackStore | None:
        """For reads: a visitor who has saved nothing has no store, and reading does not make one."""
        visitor = visitor_id(request)
        return wb.store if visitor is None else wb.visitors.get(visitor)

    async def api_post_override(request: Request) -> Response:
        body, problem = await read_body(request)
        if problem is not None:
            return problem
        if not isinstance(body, dict) or not str(body.get("group_key", "")).strip():
            return JSONResponse({"error": "group_key is required."}, status_code=400)
        visitor = visitor_id(request)
        if visitor == "":
            visitor = secrets.token_hex(16)
        gkey = str(body["group_key"]).strip()
        if len(gkey) > 240:
            return JSONResponse({"error": "group_key is too long."}, status_code=400)
        store = wb.feedback_for(visitor)
        if store is None:
            return JSONResponse({"error": "Store is not ready."}, status_code=503)

        if body.get("reset") is True:
            store.delete_override(gkey)
        else:
            existing = store.list_overrides().get(gkey) or {}
            known = {str(message["group_key"]) for message in (wb.report or {}).get("messages", [])}
            if gkey not in known and not existing:
                return JSONResponse({"error": "That publication is not in the current inventory."}, status_code=404)
            category = body["category"] if "category" in body else existing.get("category")
            if category is not None:
                category = str(category).strip() or None
            if category is not None and category not in ALL_CATEGORIES:
                return JSONResponse(
                    {"error": f"category must be null or one of: {', '.join(ALL_CATEGORIES)}"},
                    status_code=400,
                )
            muted_raw = body["muted"] if "muted" in body else existing.get("muted", False)
            if not isinstance(muted_raw, bool):
                return JSONResponse({"error": "muted must be a JSON boolean."}, status_code=400)
            note = str(body.get("note", existing.get("note", ""))).strip()
            store.set_override(gkey, category=category, muted=muted_raw, note=note)

        overrides = store.list_overrides()
        report = apply_overrides_to_report(wb.report, overrides) if wb.report is not None else None
        if visitor is None:
            wb.report = report
        return with_visitor_cookie(request, JSONResponse({
            "ok": True,
            "overrides": list(overrides.values()),
            "report": report,
        }), visitor)

    async def api_get_feedback(request: Request) -> JSONResponse:
        raw_limit = request.query_params.get("limit", "100").strip()
        try:
            limit = int(raw_limit)
        except ValueError:
            return JSONResponse({"error": "limit must be an integer."}, status_code=400)
        limit = min(max(limit, 1), 500)
        store = feedback_reader(request)
        items = store.list_feedback(limit=limit) if store else []
        overrides = store.list_overrides() if store else {}
        return JSONResponse({
            "items": items,
            "counts": {
                "total": len(items),
                "positive": sum(1 for item in items if item["rating"] > 0),
                "negative": sum(1 for item in items if item["rating"] < 0),
                "overrides": len(overrides),
            },
        })

    async def api_post_feedback(request: Request) -> Response:
        body, problem = await read_body(request)
        if problem is not None:
            return problem
        if not isinstance(body, dict):
            return JSONResponse({"error": "Request body must be a JSON object."}, status_code=400)
        visitor = visitor_id(request)
        if visitor == "":
            visitor = secrets.token_hex(16)
        store = wb.feedback_for(visitor)
        if store is None:
            return JSONResponse({"error": "Store is not ready."}, status_code=503)
        if visitor is not None and len(store.list_feedback(limit=MAX_VISITOR_FEEDBACK)) >= MAX_VISITOR_FEEDBACK:
            return JSONResponse({"error": "The demo keeps at most 100 ratings per visitor."}, status_code=429)
        rating = body.get("rating")
        if isinstance(rating, bool) or not isinstance(rating, int) or rating not in (1, -1):
            return JSONResponse({"error": "rating must be 1 or -1."}, status_code=400)
        try:
            item = store.add_feedback(
                target_type=str(body.get("target_type", "")).strip(),
                target_id=str(body.get("target_id", "")).strip(),
                rating=rating,
                tag=str(body.get("tag", "")).strip(),
                context=body.get("context") if isinstance(body.get("context"), dict) else None,
            )
        except ValueError as error:
            return JSONResponse({"error": str(error)}, status_code=400)
        return with_visitor_cookie(request, JSONResponse({"ok": True, "item": item}, status_code=201), visitor)

    async def api_export_feedback(request: Request) -> JSONResponse:
        store = feedback_reader(request) or wb.store
        if store is None:
            return JSONResponse({"error": "Store is not ready."}, status_code=503)
        anon_param = request.query_params.get("anonymize", "1").strip().lower()
        anonymize = anon_param not in ("0", "false", "no")
        payload = store.export_feedback_eval_cases(anonymize=anonymize)
        headers: dict[str, str] = {}
        if request.query_params.get("download", "").strip() in ("1", "true", "yes"):
            headers["Content-Disposition"] = 'attachment; filename="newsletter-agent-feedback-eval.json"'
        return JSONResponse(payload, headers=headers)

    async def serve_spa(request: Request) -> Response:
        rel = request.path_params.get("path", "").lstrip("/")
        if rel == "api" or rel.startswith("api/"):
            return JSONResponse({"error": "Not found."}, status_code=404)
        dist = wb.ui_dist_dir.resolve()
        index_html = dist / "index.html"
        if not index_html.is_file():
            return HTMLResponse(_placeholder_html(wb.mode))
        if rel:
            candidate = (dist / rel).resolve()
            if candidate.is_relative_to(dist) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index_html)

    routes = [
        Route("/healthz", api_healthz, methods=["GET"]),
        Route("/api/status", api_status, methods=["GET"]),
        Route("/api/inventory", api_inventory, methods=["GET"]),
        Route("/api/briefings", api_briefings, methods=["GET"]),
        Route("/api/search", api_search, methods=["GET"]),
        Route("/api/traces", api_traces, methods=["GET"]),
        Route("/api/evals", api_evals, methods=["GET"]),
        Route("/api/overrides", api_get_overrides, methods=["GET"]),
        Route("/api/overrides", api_post_override, methods=["POST"]),
        Route("/api/feedback", api_get_feedback, methods=["GET"]),
        Route("/api/feedback", api_post_feedback, methods=["POST"]),
        Route("/api/feedback/export", api_export_feedback, methods=["GET"]),
        Route("/api/chat/stream", api_chat_stream, methods=["POST"]),
        Route("/api/chat/approve", api_chat_approve, methods=["POST"]),
        Route("/api/chat/reset", api_chat_reset, methods=["POST"]),
        Route("/", serve_spa, methods=["GET"]),
        Route("/{path:path}", serve_spa, methods=["GET"]),
    ]

    async def database_busy(_request: Request, error: Exception) -> Response:
        if "locked" not in str(error):
            raise error
        return JSONResponse({"error": "Another run is saving data. Try again in a moment."}, status_code=503,
                            headers={"Retry-After": "2"})

    app = Starlette(routes=routes, lifespan=lifespan,
                    exception_handlers={sqlite3.OperationalError: database_busy})
    active_limiter = rate_limiter or (SlidingWindowRateLimiter() if public_demo else None)
    app.add_middleware(LocalSecurityMiddleware, public_demo=public_demo, rate_limiter=active_limiter)
    app.state.workbench = wb
    return app


def run_ui_command(
    demo: bool = False,
    port: int = DEFAULT_PORT,
    open_browser: bool = True,
    public_demo: bool = False,
) -> int:
    """CLI handler for `newsletter-agent ui [--demo] [--public-demo] [--port 8765] [--no-open]`."""
    import uvicorn

    if public_demo and not demo:
        raise ValueError("--public-demo can only be used together with --demo.")

    if public_demo and os.environ.get("PORT", "").strip().isdigit():
        port = int(os.environ["PORT"].strip())
    if not 1 <= port <= 65535:
        raise ValueError("--port must be between 1 and 65535")

    mode: Literal["demo", "live"] = "demo" if demo else "live"
    host = "0.0.0.0" if public_demo else DEFAULT_HOST  # noqa: S104  # Demo-only synthetic sandbox explicitly opted in
    url = f"http://{host}:{port}"
    print(f"Starting Newsletter Agent Workbench ({mode} mode{', public-demo' if public_demo else ''}) on {url}")
    if mode == "demo":
        print("Demo mode: synthetic mailbox, real local tools and in-memory MCP server. No Gmail or OpenAI key needed.")
    if open_browser and not public_demo:
        webbrowser.open(url)
    app = create_app(mode=mode, public_demo=public_demo)
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0
