"""Local Agent Workbench server: REST API, SSE streaming, inline approvals, and security."""

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest
from starlette.testclient import TestClient

from newsletter_agent import config
from newsletter_agent.briefing import run_briefing
from newsletter_agent.demo import OfflineModel, build_demo_mailbox, demo_gmail_client
from newsletter_agent.inventory import run_inventory
from newsletter_agent.scan import InventoryOptions
from newsletter_agent.server import create_app
from newsletter_agent.store import InventoryStore
from newsletter_agent.workbench import DemoWorkbench

FIXED_NOW = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    event_type = "message"
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        data_lines = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_type = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((event_type, json.loads("\n".join(data_lines))))
    return events


LOCAL_URL = "http://127.0.0.1:8765"


def save_demo_inventory_and_briefing(moment: datetime = FIXED_NOW) -> None:
    """Fill the test's private data folder the way real `inventory` and `brief` runs would."""
    async def run():
        mailbox, model = build_demo_mailbox(moment), OfflineModel()
        store = InventoryStore()
        briefing_store = InventoryStore(checkpoint_name="briefing_checkpoint.json")
        try:
            async with demo_gmail_client(mailbox) as gmail:
                await run_inventory(gmail, InventoryOptions(days=90, approved=True), store,
                                    openai_factory=lambda: model, now=moment, demo=True)
                await run_briefing(gmail, briefing_store, dict(config.DEFAULT_CONFIG["briefing"]),
                                   config.briefings_dir(), openai_factory=lambda: model, approved=True,
                                   now=moment, demo=True, remember=False)
        finally:
            briefing_store.close()
            store.close()

    asyncio.run(run())


def test_demo_rest_endpoints_and_security_headers():
    app = create_app(mode="demo", now=FIXED_NOW)
    with TestClient(app, base_url=LOCAL_URL) as client:
        status = client.get("/api/status")
        assert status.status_code == 200
        assert status.headers["x-content-type-options"] == "nosniff"
        assert status.headers["x-frame-options"] == "DENY"
        assert status.headers["referrer-policy"] == "no-referrer"
        assert status.headers["cache-control"] == "no-store"
        csp = status.headers["content-security-policy"]
        assert "script-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "object-src 'none'" in csp
        body = status.json()
        assert body["mode"] == "demo"
        assert body["has_inventory"] is True and body["has_briefing"] is True
        assert body["indexed_documents"] > 0
        assert set(body["tools"]) == {
            "get_inventory_overview", "list_publications", "search_briefings", "summarize_newsletters",
        }

        inv = client.get("/api/inventory").json()
        assert inv["available"] is True
        assert inv["report"]["counts"]["publications_observed"] == 7

        brief = client.get("/api/briefings").json()
        assert brief["available"] is True
        assert brief["latest"]["counts"]["summarized"] > 0

        # Lexical + hybrid search
        res = client.get("/api/search", params={"q": "river otters", "mode": "hybrid"})
        assert res.status_code == 200
        hits = res.json()["results"]
        assert hits and hits[0]["publication"] == "Field Notes Daily"

        # Conceptual semantic search with zero exact keyword overlap
        sem = client.get("/api/search", params={"q": "central bank monetary policy cpi", "mode": "hybrid"})
        assert sem.status_code == 200
        assert any(hit["publication"] == "The Quiet Ledger" for hit in sem.json()["results"])

        # Bad search params & unknown API path
        assert client.get("/api/search", params={"q": "x", "mode": "bogus"}).status_code == 400
        assert client.get("/api/search", params={"q": "x", "days": "0"}).status_code == 400
        assert client.get("/api/search", params={"q": "x" * 600}).status_code == 400
        assert client.get("/api/does-not-exist").status_code == 404


def test_host_allowlist_csrf_content_type_and_input_validation():
    app = create_app(mode="demo", now=FIXED_NOW)
    with TestClient(app, base_url=LOCAL_URL) as client:
        # DNS rebinding defense: reject non-loopback Host headers on GET and POST
        assert client.get("/api/inventory", headers={"Host": "evil.example:8765"}).status_code == 421
        assert client.get("/api/status", headers={"Host": "testserver"}).status_code == 421
        assert client.get("/api/status", headers={"Host": "localhost:8765"}).status_code == 200

        # Cross-origin POST blocked
        blocked = client.post(
            "/api/chat/stream",
            json={"message": "hello"},
            headers={"Origin": "https://evil.example"},
        )
        assert blocked.status_code == 403

        # Simple cross-site Content-Type (text/plain) blocked even without Origin
        plain = client.post(
            "/api/chat/reset",
            content='{"session_id":"s1"}',
            headers={"Content-Type": "text/plain"},
        )
        assert plain.status_code == 415

        allowed = client.post(
            "/api/chat/stream",
            json={"message": "Give me an overview of my inventory"},
            headers={"Origin": "http://127.0.0.1:8765"},
        )
        assert allowed.status_code == 200

        # Oversized body rejected with 413
        huge = client.post(
            "/api/chat/stream",
            content='{"message":"' + ("a" * 70_000) + '"}',
            headers={"Content-Type": "application/json"},
        )
        assert huge.status_code == 413

        assert client.post("/api/chat/stream", json={"message": "   "}).status_code == 400
        # Non-boolean approved ("false") must NOT be coerced to True
        assert client.post(
            "/api/chat/approve",
            json={"approval_id": "apr_test", "approved": "false"},
        ).status_code == 400
        assert client.post("/api/chat/approve", json={"approval_id": "missing", "approved": True}).status_code == 404


def test_demo_chat_stream_emits_tool_trace_tokens_and_citations():
    app = create_app(mode="demo", now=FIXED_NOW)
    with TestClient(app, base_url=LOCAL_URL) as client:
        resp = client.post(
            "/api/chat/stream",
            json={"message": "Which newsletter mentioned solar sails?", "session_id": "s1"},
        )
        assert resp.status_code == 200
        events = parse_sse(resp.text)
        types = [ev_type for ev_type, _ in events]
        assert types[0] == "session"
        assert "tool_call" in types and "tool_result" in types
        assert "token" in types and types[-1] == "done"

        tool_call = dict(events)["tool_call"]
        assert tool_call["name"] == "search_briefings"
        done = dict(events)["done"]
        assert "Orbit Weekly" in done["answer"]
        assert any(c["publication"] == "Orbit Weekly" for c in done["citations"])

        assert client.post("/api/chat/reset", json={"session_id": "s1"}).status_code == 200


@pytest.mark.parametrize("decision", [True, False])
def test_inline_human_in_the_loop_approval_flow(decision):
    import socket

    import uvicorn

    async def run():
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen(16)
        port = sock.getsockname()[1]

        state = DemoWorkbench(now=FIXED_NOW, approval_timeout=10.0)
        app = create_app(mode="demo", state=state)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        server_task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                await asyncio.sleep(0.02)

            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=15.0) as client:
                collected: list[tuple[str, dict]] = []
                approval_posted = False

                async with client.stream(
                    "POST",
                    "/api/chat/stream",
                    json={"message": "Summarize Byte Garden from the last 7 days", "session_id": "apr-test"},
                ) as response:
                    assert response.status_code == 200
                    current_event = "message"
                    async for line in response.aiter_lines():
                        if line.startswith("event:"):
                            current_event = line.split(":", 1)[1].strip()
                        elif line.startswith("data:"):
                            payload = json.loads(line.split(":", 1)[1].strip())
                            collected.append((current_event, payload))
                            if current_event == "approval_required" and not approval_posted:
                                approval_posted = True
                                # Concurrent stream on the same session must be rejected with 409
                                busy_resp = await client.post(
                                    "/api/chat/stream",
                                    json={"message": "hello", "session_id": "apr-test"},
                                )
                                assert busy_resp.status_code == 409
                                assert len(payload["approval_id"]) >= 36  # "apr_" + 32 hex chars
                                ack = await client.post(
                                    "/api/chat/approve",
                                    json={"approval_id": payload["approval_id"], "approved": decision},
                                )
                                assert ack.status_code == 200 and ack.json()["approved"] is decision

                assert approval_posted is True
                by_type = {ev_type: payload for ev_type, payload in collected}
                assert by_type["approval_required"]["tool_name"] == "summarize_newsletters"
                assert by_type["approval_resolved"]["approved"] is decision
                assert by_type["tool_result"]["name"] == "summarize_newsletters"
                if decision:
                    assert len(by_type["tool_result"]["output"]["issues"]) >= 1
                    assert "Byte Garden" in by_type["done"]["answer"]
                    assert by_type["done"]["citations"]
                else:
                    assert "declined" in by_type["tool_result"]["output"]["result"].lower()
                    assert "declined" in by_type["done"]["answer"].lower()
                assert state.pending_approvals == {}
                assert "apr-test" not in state.active_sessions
        finally:
            server.should_exit = True
            await server_task
            sock.close()

    asyncio.run(run())


def test_disconnect_mid_approval_cleans_up_pending_approval_and_history():
    import socket

    import uvicorn

    async def run():
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen(16)
        port = sock.getsockname()[1]

        state = DemoWorkbench(now=FIXED_NOW, approval_timeout=30.0)
        app = create_app(mode="demo", state=state)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
        server_task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                await asyncio.sleep(0.02)

            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=15.0) as client:
                async with client.stream(
                    "POST",
                    "/api/chat/stream",
                    json={"message": "Summarize Byte Garden from the last 7 days", "session_id": "dc-test"},
                ) as response:
                    assert response.status_code == 200
                    current_event = "message"
                    async for line in response.aiter_lines():
                        if line.startswith("event:"):
                            current_event = line.split(":", 1)[1].strip()
                        elif line.startswith("data:") and current_event == "approval_required":
                            # Abort stream immediately before approving
                            break

                # Give the server loop a moment to process the socket close & cancel the stream
                for _ in range(50):
                    if not state.pending_approvals and "dc-test" not in state.active_sessions:
                        break
                    await asyncio.sleep(0.02)

                assert state.pending_approvals == {}
                assert "dc-test" not in state.active_sessions
                # Incomplete turn must be rolled back so history has no dangling user turn
                assert state.sessions.get("dc-test", []) == []
        finally:
            server.should_exit = True
            await server_task
            sock.close()

    asyncio.run(run())


def test_live_async_agent_streams_tokens_and_runs_tools():
    class FakeStreamingOpenAI:
        def __init__(self):
            self.turn = 0
            self.responses = self

        async def create(self, **kwargs):
            self.turn += 1
            if self.turn == 1:
                call = SimpleNamespace(
                    type="function_call",
                    call_id="call_live_1",
                    name="get_inventory_overview",
                    arguments="{}",
                    model_dump=lambda exclude_none=True: {
                        "type": "function_call",
                        "call_id": "call_live_1",
                        "name": "get_inventory_overview",
                        "arguments": "{}",
                    },
                )
                return SimpleNamespace(
                    output=[call],
                    output_text="",
                    usage=SimpleNamespace(input_tokens=20, output_tokens=10, total_tokens=30),
                )

            async def token_stream():
                for chunk in ("You have ", "7 observed ", "publications."):
                    yield SimpleNamespace(type="response.output_text.delta", delta=chunk)
                msg = SimpleNamespace(
                    type="message",
                    model_dump=lambda exclude_none=True: {"type": "message"},
                )
                yield SimpleNamespace(
                    type="response.completed",
                    response=SimpleNamespace(
                        output=[msg],
                        output_text="You have 7 observed publications.",
                        usage=SimpleNamespace(input_tokens=30, output_tokens=12, total_tokens=42),
                    ),
                )

            return token_stream()

    async def run():
        app = create_app(mode="live", openai_client_factory=FakeStreamingOpenAI)
        workbench = app.state.workbench
        await workbench.startup()
        try:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url=LOCAL_URL) as client:
                resp = await client.post("/api/chat/stream", json={"message": "How many publications?"})
                assert resp.status_code == 200
                events = parse_sse(resp.text)
                deltas = [payload["delta"] for ev_type, payload in events if ev_type == "token"]
                assert deltas == ["You have ", "7 observed ", "publications."]
                tool_result = next(payload for ev_type, payload in events if ev_type == "tool_result")
                assert tool_result["output"]["publications_observed"] == 7  # Read from the saved report.
                done = dict(events)["done"]
                assert done["answer"] == "You have 7 observed publications."
                assert done["usage"]["total_tokens"] == 72
        finally:
            await workbench.shutdown()

    save_demo_inventory_and_briefing()
    asyncio.run(run())


def test_live_agent_rejects_malformed_tool_args_and_rolls_back_on_failed_stream():
    from newsletter_agent.chat import stream_agent_turn

    summarize_called = False

    async def fake_summarize(_issues):
        nonlocal summarize_called
        summarize_called = True
        raise AssertionError("summarize must not be called on malformed JSON arguments")

    class MalformedThenFailClient:
        def __init__(self):
            self.turn = 0
            self.responses = self

        async def create(self, **kwargs):
            self.turn += 1
            if self.turn == 1:
                # Bad JSON args on a paid tool must return an error without invoking the tool
                call = SimpleNamespace(
                    type="function_call",
                    call_id="call_bad_1",
                    name="summarize_newsletters",
                    arguments="{not valid json",
                    model_dump=lambda exclude_none=True: {
                        "type": "function_call",
                        "call_id": "call_bad_1",
                        "name": "summarize_newsletters",
                        "arguments": "{not valid json",
                    },
                )
                return SimpleNamespace(output=[call], output_text="", usage=None)

            async def failing_stream():
                yield SimpleNamespace(type="response.failed")

            return failing_stream()

    async def run():
        history: list[dict] = [{"role": "user", "content": "prior"}, {"role": "assistant", "content": "ok"}]
        events = [
            ev
            async for ev in stream_agent_turn(
                MalformedThenFailClient(),
                "Summarize everything",
                history,
                report={"run": {"report_generated_at": "2026-06-01"}},
                summarize_fn=fake_summarize,
            )
        ]
        assert summarize_called is False
        tool_result = next(ev for ev in events if ev["type"] == "tool_result")
        assert "valid JSON object" in tool_result["output"]["error"]
        assert events[-1]["type"] == "error"
        # History must roll back to the prior completed turn (no dangling function_call)
        assert history == [{"role": "user", "content": "prior"}, {"role": "assistant", "content": "ok"}]

    asyncio.run(run())


def test_session_history_truncates_on_user_turn_boundary():
    state = DemoWorkbench(now=FIXED_NOW)
    items: list[dict] = []
    # 50 turns of 3 items each = 150 items (> MAX_SESSION_ITEMS = 120)
    for i in range(50):
        items.append({"role": "user", "content": f"q{i}"})
        items.append({"type": "function_call", "call_id": f"c{i}"})
        items.append({"type": "function_call_output", "call_id": f"c{i}", "output": "{}"})
    state.sessions["s-trim"] = items
    trimmed = state.get_session("s-trim")
    assert trimmed[0]["role"] == "user"
    assert len(trimmed) <= 120


def test_spa_serving_and_path_traversal_guard(tmp_path):
    dist = tmp_path / "ui_dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><div id='root'>OK</div>", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET", encoding="utf-8")
    # Symlink inside ui_dist pointing outside must also be refused
    (dist / "leak.txt").symlink_to(secret)

    app = create_app(mode="demo", now=FIXED_NOW, ui_dist_dir=dist)
    with TestClient(app, base_url=LOCAL_URL) as client:
        root = client.get("/")
        assert root.status_code == 200 and "id='root'" in root.text
        assert "script-src 'self'" in root.headers["content-security-policy"]

        # Traversal attempt falls back to index.html and never serves parent files
        escaped = client.get("/../secret.txt")
        assert escaped.status_code == 200 and "TOP SECRET" not in escaped.text

        # Symlink escape also blocked
        symlink_attempt = client.get("/leak.txt")
        assert symlink_attempt.status_code == 200 and "TOP SECRET" not in symlink_attempt.text



# --- Request limits, fresh data, and staying off the event loop ---------------------

def test_search_days_are_limited_instead_of_crashing_the_server():
    with TestClient(create_app(mode="demo", now=FIXED_NOW), base_url=LOCAL_URL) as client:
        huge = client.get("/api/search", params={"q": "otters", "days": "99999999999999"})
        assert huge.status_code == 400 and "between 1 and 3650" in huge.json()["error"]
        assert client.get("/api/search", params={"q": "otters", "days": "3650"}).status_code == 200


def test_another_sites_page_cannot_make_the_api_do_work():
    with TestClient(create_app(mode="demo", now=FIXED_NOW), base_url=LOCAL_URL) as client:
        assert client.get("/api/search", params={"q": "otters"},
                          headers={"Origin": "https://evil.example"}).status_code == 403
        assert client.get("/api/inventory", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        assert client.get("/api/search", params={"q": "otters"},
                          headers={"Origin": LOCAL_URL, "Sec-Fetch-Site": "same-origin"}).status_code == 200


def test_search_runs_in_a_worker_thread_on_a_read_only_connection():
    import sqlite3
    import threading

    from newsletter_agent.search import SearchService

    threads = []
    real_search = SearchService.search

    def recording_search(self, *args, **kwargs):
        threads.append(threading.get_ident())
        return real_search(self, *args, **kwargs)

    async def run():
        workbench = DemoWorkbench(now=FIXED_NOW)
        app = create_app(state=workbench)
        await workbench.startup()
        try:
            SearchService.search = recording_search
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url=LOCAL_URL) as client:
                found = await client.get("/api/search", params={"q": "river otters"})
                assert found.json()["total_results"] > 0
                answer = await client.post("/api/chat/stream", json={"message": "Which newsletter mentioned otters?"})
                assert "Field Notes Daily" in dict(parse_sse(answer.text))["done"]["answer"]
            assert len(threads) == 2 and threading.get_ident() not in threads  # The page search and the chat tool.
            connection = workbench.search._open()
            try:
                with pytest.raises(sqlite3.OperationalError, match="readonly"):
                    connection.execute("DELETE FROM search_docs")
            finally:
                connection.close()
        finally:
            SearchService.search = real_search
            await workbench.shutdown()

    asyncio.run(run())


def test_live_workbench_shows_new_files_without_a_restart_and_survives_a_damaged_one():
    save_demo_inventory_and_briefing()
    with TestClient(create_app(mode="live"), base_url=LOCAL_URL) as client:
        assert client.get("/api/inventory").json()["report"]["counts"]["publications_observed"] == 7
        first = client.get("/api/briefings").json()
        assert first["available"] is True and len(first["history"]) == 1
        assert client.get("/api/search", params={"q": "river otters"}).json()["total_results"] > 0

        # A newer briefing that is damaged: the good one stays on screen and the server keeps answering.
        damaged = config.briefings_dir() / "2026-06-02.json"
        damaged.write_text("{not json", encoding="utf-8")
        after_damage = client.get("/api/briefings").json()
        assert after_damage["available"] is True
        assert after_damage["latest"]["generated_at"] == first["latest"]["generated_at"]
        assert [entry["filename"] for entry in after_damage["history"]] == ["2026-06-01.json"]

        # A newer report written by a later run shows up on the next request.
        reports = config.inventory_dir() / "reports"
        newest = json.loads(sorted(reports.glob("inventory-*.json"))[-1].read_text(encoding="utf-8"))
        newest["counts"]["publications_observed"] = 99
        (reports / "inventory-99991231T000000000000Z.json").write_text(json.dumps(newest), encoding="utf-8")
        assert client.get("/api/inventory").json()["report"]["counts"]["publications_observed"] == 99


def test_live_workbench_starts_when_the_only_briefing_file_is_damaged():
    (config.briefings_dir() / "2026-06-01.json").write_text("{not json", encoding="utf-8")
    with TestClient(create_app(mode="live"), base_url=LOCAL_URL) as client:
        body = client.get("/api/briefings").json()
        assert body == {"available": False, "latest": None, "history": []}
        assert client.get("/api/status").json()["has_briefing"] is False


def test_the_browser_opens_only_after_the_server_is_listening(monkeypatch):
    import threading
    import time

    from newsletter_agent import server

    opened = []
    monkeypatch.setattr(server.webbrowser, "open", lambda url: opened.append((url, fake.started)))
    fake = SimpleNamespace(started=False, should_exit=False)
    waiter = threading.Thread(target=server._open_browser_when_listening, args=(fake, LOCAL_URL))
    waiter.start()
    time.sleep(0.15)
    assert opened == []  # Still starting: nothing opened yet.
    fake.started = True
    waiter.join(timeout=5)
    assert opened == [(LOCAL_URL, True)]

    # A server that gives up before it ever listens (port in use) opens nothing.
    failed = SimpleNamespace(started=False, should_exit=True)
    server._open_browser_when_listening(failed, LOCAL_URL)
    assert len(opened) == 1
