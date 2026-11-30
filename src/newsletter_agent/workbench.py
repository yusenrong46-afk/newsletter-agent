"""What the local web workbench shows and runs, in its two forms.

`DemoWorkbench` builds a synthetic mailbox in a temporary folder and answers with the
offline agent. `LiveWorkbench` reads your saved report and briefings (again whenever the
files change) and answers with the OpenAI agent. The server in server.py talks to either
through the same few methods, so it never asks which one it has.

Neither keeps a database connection open: search opens a read-only one per query
(see search.SearchService), so the workbench never blocks, or is blocked by, a run.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from . import config
from .briefing import Budget, run_briefing, summarize_issues
from .chat import CHAT_SUMMARY_BUDGET, stream_agent_turn, stream_demo_agent_turn, summarize_with_gmail
from .classify import make_openai_client
from .demo import OfflineModel, SyntheticGmail, build_demo_mailbox, demo_gmail_client
from .inventory import run_inventory
from .scan import InventoryOptions
from .search import HybridSearchIndex, SearchService, ensure_index_built, resolve_embedder
from .store import InventoryStore, latest_briefing_path, latest_report_path, list_briefing_paths

MAX_SESSIONS = 50
MAX_SESSION_ITEMS = 120
DEFAULT_APPROVAL_TIMEOUT = 120.0
HISTORY_LENGTH = 14


class FreshJson:
    """A JSON file that is read again when it changes on disk.

    A file that cannot be read (half-written, damaged) leaves the last good copy in place.
    """

    def __init__(self, find_path: Callable[[], Path | None]):
        self._find_path = find_path
        self._stamp: tuple[str, int, int] | None = None
        self._value: dict[str, Any] | None = None

    def get(self) -> dict[str, Any] | None:
        try:
            path = self._find_path()
            if path is None:
                self._stamp, self._value = None, None
                return None
            status = path.stat()
            stamp = (str(path), status.st_mtime_ns, status.st_size)
            if stamp != self._stamp:
                self._stamp = stamp  # Remembered even on failure, so a bad file is not re-read every request.
                value = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(value, dict):
                    self._value = value
        except (OSError, json.JSONDecodeError):
            pass
        return self._value


def briefing_summary(briefing: dict[str, Any], filename: str = "") -> dict[str, Any]:
    counts = briefing.get("counts", {})
    return {
        "date": str(briefing.get("generated_at", ""))[:10],
        "filename": filename,
        "window": briefing.get("window", ""),
        "summarized": counts.get("summarized", 0),
        "publications": counts.get("publications", 0),
        "top_stories": counts.get("top_stories", len(briefing.get("top_stories", []))),
    }


class Workbench:
    """Chat sessions and approvals, shared by both forms. Subclasses supply the data and the agent."""

    mode: Literal["demo", "live"]
    model_label: str

    def __init__(self, *, approval_timeout: float = DEFAULT_APPROVAL_TIMEOUT, now: datetime | None = None):
        self.approval_timeout = approval_timeout
        self.now = now
        self.search: SearchService | None = None
        self.sessions: dict[str, list[dict[str, Any]]] = {}
        self.active_sessions: set[str] = set()
        self.pending_approvals: dict[str, asyncio.Future[bool]] = {}
        self._ready = False

    # --- What a subclass provides --------------------------------------------------

    async def _start(self) -> None:
        raise NotImplementedError

    async def _stop(self) -> None:
        return None

    @property
    def report(self) -> dict[str, Any] | None:
        raise NotImplementedError

    @property
    def briefing(self) -> dict[str, Any] | None:
        raise NotImplementedError

    @property
    def briefing_history(self) -> list[dict[str, Any]]:
        raise NotImplementedError

    def agent_turn(self, message: str, conversation: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        raise NotImplementedError

    # --- Lifecycle -----------------------------------------------------------------

    async def startup(self) -> None:
        if not self._ready:
            await self._start()
            self._ready = True

    async def shutdown(self) -> None:
        for future in list(self.pending_approvals.values()):
            if not future.done():
                future.set_result(False)
        self.pending_approvals.clear()
        await self._stop()
        self._ready = False

    # --- Sessions and approvals ----------------------------------------------------

    def get_session(self, session_id: str) -> list[dict[str, Any]]:
        if session_id not in self.sessions:
            if len(self.sessions) >= MAX_SESSIONS:
                idle = [sid for sid in self.sessions if sid not in self.active_sessions]
                if idle:
                    del self.sessions[idle[0]]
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


class DemoWorkbench(Workbench):
    """A synthetic mailbox, the offline model, and the rule-based agent. No Gmail, no API key."""

    mode = "demo"
    model_label = "offline-demo-agent"

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._mailbox: SyntheticGmail | None = None
        self._report: dict[str, Any] | None = None
        self._briefing: dict[str, Any] | None = None

    async def _start(self) -> None:
        moment = self.now or datetime.now(UTC)
        self.now = moment  # Fixed for the session, so "the last 7 days" keeps meaning the same days.
        self._temp_dir = tempfile.TemporaryDirectory(prefix="newsletter-agent-ui-demo-")
        root = Path(self._temp_dir.name)
        briefings_dir = root / "briefings"
        briefings_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._mailbox = build_demo_mailbox(moment)
        model = OfflineModel()

        store = InventoryStore(root / "inventory")
        briefing_store = InventoryStore(root / "inventory", checkpoint_name="briefing_checkpoint.json")
        try:
            async with demo_gmail_client(self._mailbox) as gmail:
                self._report = await run_inventory(
                    gmail, InventoryOptions(days=90, approved=True, quiet=True), store,
                    openai_factory=lambda: model, now=moment, demo=True)
                self._briefing = await run_briefing(
                    gmail, briefing_store, dict(config.DEFAULT_CONFIG["briefing"]), briefings_dir,
                    openai_factory=lambda: model, approved=True, now=moment, demo=True, remember=False)
        finally:
            briefing_store.close()
            store.close()
        self.search = SearchService(store.database_path, allow_remote=False)

    async def _stop(self) -> None:
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None

    @property
    def report(self) -> dict[str, Any] | None:
        return self._report

    @property
    def briefing(self) -> dict[str, Any] | None:
        return self._briefing

    @property
    def briefing_history(self) -> list[dict[str, Any]]:
        return [briefing_summary(self._briefing)] if self._briefing else []

    async def _summarize(self, issues: list[dict]) -> Any:
        assert self._mailbox is not None
        budget = Budget(CHAT_SUMMARY_BUDGET.max_calls, CHAT_SUMMARY_BUDGET.max_tokens)
        async with demo_gmail_client(self._mailbox) as gmail:
            return await summarize_issues(gmail, OfflineModel(), issues, budget)

    def agent_turn(self, message: str, conversation: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        return stream_demo_agent_turn(
            message, conversation, report=self.report, search=self.search,
            request_approval=self.create_approval, summarize_fn=self._summarize, now=self.now)


class LiveWorkbench(Workbench):
    """Your saved inventory and briefings, answered by the OpenAI agent."""

    mode = "live"
    model_label = config.MODEL

    def __init__(self, *, openai_client_factory: Callable[[], Any] = make_openai_client, **kwargs: Any):
        super().__init__(**kwargs)
        self.openai_client_factory = openai_client_factory
        self._report = FreshJson(latest_report_path)
        self._briefing = FreshJson(latest_briefing_path)
        self._history: tuple[tuple[tuple[str, int], ...], list[dict[str, Any]]] = ((), [])

    async def _start(self) -> None:
        store = InventoryStore()
        try:
            ensure_index_built(store)
            # Fill in vectors only when that is free; an index using OpenAI vectors waits for a run.
            if (embedder := resolve_embedder(allow_remote=False)) is not None:
                HybridSearchIndex(store).embed_missing(embedder)
        finally:
            store.close()
        self.search = SearchService(store.database_path)

    @property
    def report(self) -> dict[str, Any] | None:
        return self._report.get()

    @property
    def briefing(self) -> dict[str, Any] | None:
        return self._briefing.get()

    @property
    def briefing_history(self) -> list[dict[str, Any]]:
        paths = list_briefing_paths()[-HISTORY_LENGTH:]
        stamp = []
        for path in paths:
            try:
                stamp.append((path.name, path.stat().st_mtime_ns))
            except OSError:
                continue
        if tuple(stamp) != self._history[0]:
            history = []
            for path in reversed(paths):
                try:
                    history.append(briefing_summary(json.loads(path.read_text(encoding="utf-8")), filename=path.name))
                except (OSError, json.JSONDecodeError, AttributeError):
                    continue
            self._history = (tuple(stamp), history)
        return self._history[1]

    async def agent_turn(self, message: str, conversation: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
        try:
            client = self.openai_client_factory()
        except (ValueError, OSError):
            yield {"type": "error",
                   "message": "The OpenAI API key is not set up. Run `newsletter-agent setup`, then try again."}
            return
        try:
            async for event in stream_agent_turn(
                    client, message, conversation, report=self.report, search=self.search,
                    request_approval=self.create_approval, summarize_fn=summarize_with_gmail, now=self.now):
                yield event
        finally:
            close = getattr(client, "close", None)
            if close is not None:
                await close()


def make_workbench(mode: Literal["demo", "live"] = "demo", **kwargs: Any) -> Workbench:
    return DemoWorkbench(**kwargs) if mode == "demo" else LiveWorkbench(**kwargs)
