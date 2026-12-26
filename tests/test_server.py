"""Local Agent Workbench server: REST API, SSE streaming, inline approvals, and security."""

import asyncio
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import httpx
import pytest
from starlette.testclient import TestClient

from newsletter_agent.server import WorkbenchState, create_app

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

        state = WorkbenchState(mode="demo", now=FIXED_NOW, approval_timeout=10.0)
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

        state = WorkbenchState(mode="demo", now=FIXED_NOW, approval_timeout=30.0)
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
        demo_state = WorkbenchState(mode="demo", now=FIXED_NOW)
        await demo_state.startup()
        try:
            # Reuse the populated report/index in live mode with a mocked AsyncOpenAI client.
            demo_state.mode = "live"
            demo_state.openai_client_factory = FakeStreamingOpenAI
            app = create_app(mode="live", state=demo_state)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url=LOCAL_URL) as client:
                resp = await client.post("/api/chat/stream", json={"message": "How many publications?"})
                assert resp.status_code == 200
                events = parse_sse(resp.text)
                deltas = [payload["delta"] for ev_type, payload in events if ev_type == "token"]
                assert deltas == ["You have ", "7 observed ", "publications."]
                done = dict(events)["done"]
                assert done["answer"] == "You have 7 observed publications."
                assert done["usage"]["total_tokens"] == 72
        finally:
            await demo_state.shutdown()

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
    state = WorkbenchState(mode="demo", now=FIXED_NOW)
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


def test_healthz_traces_and_evals_endpoints_record_workflow_telemetry():
    app = create_app(mode="demo", now=FIXED_NOW)
    with TestClient(app, base_url=LOCAL_URL) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok" and hdata["ready"] is True and hdata["indexed_documents"] > 0

        # Startup already recorded inventory + briefing traces; trigger search and chat traces too.
        secret_sentinel = "SENSITIVE_QUERY_SENTINEL_NEVER_IN_TRACES"
        assert client.get(f"/api/search?q={secret_sentinel}&mode=hybrid").status_code == 200
        stream_resp = client.post(
            "/api/chat/stream",
            json={"message": f"Overview please {secret_sentinel}", "session_id": "ops-s1"},
        )
        assert stream_resp.status_code == 200
        events = parse_sse(stream_resp.text)
        done = next(p for name, p in events if name == "done")
        assert done["verification"]["grounded"] is True
        assert "total_ms" in done["telemetry"]

        traces_resp = client.get("/api/traces?limit=25")
        assert traces_resp.status_code == 200
        tdata = traces_resp.json()
        workflows = {row["workflow"] for row in tdata["traces"]}
        assert {"inventory", "briefing", "search", "chat"} <= workflows
        assert tdata["summary"]["count"] >= 4
        assert tdata["summary"]["p50_ms"] is not None
        # Privacy check: user query / body text must never leak into stored trace rows.
        assert secret_sentinel not in json.dumps(tdata)

        chat_only = client.get("/api/traces?workflow=chat")
        assert chat_only.status_code == 200
        assert all(row["workflow"] == "chat" for row in chat_only.json()["traces"])

        evals_resp = client.get("/api/evals")
        assert evals_resp.status_code == 200
        edata = evals_resp.json()
        assert edata["retrieval"]["queries"] >= 48
        assert edata["retrieval"]["modes"]["hybrid"]["ndcg_at_5"] >= 0.90
        assert edata["chat_tools"]["cases"] >= 30
        assert edata["chat_tools"]["guardrail_refusal_rate"] == 1.0


def test_overrides_and_feedback_flywheel_endpoints_and_cli(tmp_path, monkeypatch):
    from newsletter_agent import cli
    from newsletter_agent.store import InventoryStore

    app = create_app(mode="demo", now=FIXED_NOW)
    with TestClient(app, base_url=LOCAL_URL) as client:
        inv = client.get("/api/inventory").json()["report"]
        target_pub = inv["publications_observed"][0]
        gkey = target_pub["group_key"]
        orig_cat = target_pub["category"]
        new_cat = "promotional_subscription" if orig_cat != "promotional_subscription" else "product_update"

        # Invalid category rejected
        bad = client.post("/api/overrides", json={"group_key": gkey, "category": "not_a_real_category"})
        assert bad.status_code == 400

        # Valid category override + mute recomputes report with intact reconciliation
        res = client.post("/api/overrides", json={"group_key": gkey, "category": new_cat, "muted": True})
        assert res.status_code == 200
        updated_report = res.json()["report"]
        assert updated_report["reconciliation"]["ok"] is True
        groups = updated_report["publications_observed"] + updated_report["publications_provisional"]
        updated_pub = next(g for g in groups if g["group_key"] == gkey)
        assert updated_pub["category"] == new_cat and updated_pub["overridden"] is True and updated_pub["muted"] is True

        # Reset restores original model classification
        reset_res = client.post("/api/overrides", json={"group_key": gkey, "reset": True})
        assert reset_res.status_code == 200
        restored_groups = (
            reset_res.json()["report"]["publications_observed"]
            + reset_res.json()["report"]["publications_provisional"]
        )
        restored_pub = next(g for g in restored_groups if g["group_key"] == gkey)
        assert restored_pub["category"] == orig_cat and restored_pub["overridden"] is False

        # Feedback validation + privacy stripping + anonymized export
        assert client.post(
            "/api/feedback", json={"target_type": "invalid", "target_id": "x", "rating": 1}
        ).status_code == 400
        assert client.post(
            "/api/feedback", json={"target_type": "chat_turn", "target_id": "x", "rating": True}
        ).status_code == 400

        fb = client.post(
            "/api/feedback",
            json={
                "target_type": "search_hit",
                "target_id": "doc:secret-pub-123",
                "rating": -1,
                "tag": "poor_retrieval",
                "context": {
                    "publication": "Private Newsletter Name",
                    "query": "confidential query text",
                    "body": "RAW_BODY_MUST_BE_STRIPPED",
                    "mode": "hybrid",
                },
            },
        )
        assert fb.status_code == 201
        assert "body" not in fb.json()["item"]["context"]

        exported_anon = client.get("/api/feedback/export?anonymize=1").json()
        assert exported_anon["anonymized"] is True
        assert exported_anon["counts"]["feedback_cases"] == 1
        dumped_anon = json.dumps(exported_anon)
        assert "Private Newsletter Name" not in dumped_anon
        assert "confidential query text" not in dumped_anon
        assert "RAW_BODY_MUST_BE_STRIPPED" not in dumped_anon
        assert exported_anon["cases"][0]["tag"] == "poor_retrieval"

    # Verify `newsletter-agent feedback --export` CLI subcommand
    monkeypatch.setenv("NEWSLETTER_AGENT_HOME", str(tmp_path / "home"))
    store = InventoryStore()
    try:
        store.add_feedback(
            target_type="chat_turn", target_id="t1", rating=-1, tag="bad_tool_choice",
            context={"publication": "Secret Pub"},
        )
        store.set_override("list:secret.example", category="product_update", muted=True)
    finally:
        store.close()

    out_file = tmp_path / "exported_eval.json"
    assert cli.main(["feedback", "--list"]) == 0
    assert cli.main(["feedback", "--export", str(out_file)]) == 0
    exported_cli = json.loads(out_file.read_text(encoding="utf-8"))
    assert exported_cli["anonymized"] is True
    assert exported_cli["counts"]["feedback_cases"] == 1
    assert exported_cli["counts"]["overrides"] == 1
    assert "Secret Pub" not in out_file.read_text(encoding="utf-8")
    assert "secret.example" not in out_file.read_text(encoding="utf-8")


def test_public_demo_refuses_live_mode_and_enforces_rate_limits():
    from newsletter_agent.server import SlidingWindowRateLimiter, run_ui_command

    with pytest.raises(ValueError, match="--public-demo"):
        create_app(mode="live", public_demo=True)

    with pytest.raises(ValueError, match="--public-demo"):
        run_ui_command(demo=False, public_demo=True)

    limiter = SlidingWindowRateLimiter(chat_limit=2, api_limit=3, window_seconds=60.0)
    app = create_app(mode="demo", now=FIXED_NOW, public_demo=True, rate_limiter=limiter)
    with TestClient(app, base_url="https://newsletter-demo.onrender.com") as client:
        # Non-loopback Host is allowed in public_demo, and security headers remain strict.
        r1 = client.get("/api/status", headers={"x-forwarded-for": "203.0.113.10"})
        assert r1.status_code == 200
        assert "script-src 'self'" in r1.headers["content-security-policy"]
        assert client.get("/api/status", headers={"x-forwarded-for": "203.0.113.10"}).status_code == 200
        assert client.get("/api/status", headers={"x-forwarded-for": "203.0.113.10"}).status_code == 200

        # 4th API request within window from same IP returns 429 + Retry-After
        r4 = client.get("/api/status", headers={"x-forwarded-for": "203.0.113.10"})
        assert r4.status_code == 429
        assert int(r4.headers["retry-after"]) >= 1

        # Different IP still has its own clean bucket
        r_other = client.get("/api/status", headers={"x-forwarded-for": "203.0.113.99"})
        assert r_other.status_code == 200

        # Cross-origin POST from an unrelated origin is still rejected with 403 in public_demo
        cross = client.post(
            "/api/feedback",
            json={"target_type": "chat_turn", "target_id": "t1", "rating": 1},
            headers={"origin": "https://evil.example", "x-forwarded-for": "203.0.113.99"},
        )
        assert cross.status_code == 403




