"""Regression tests for the pre-merge audit. Each one failed on the code it was written against."""

import asyncio
import json
import sqlite3
import time
from types import SimpleNamespace

import pytest
from openai import OpenAIError
from starlette.testclient import TestClient

from newsletter_agent import chat, evaluate, server
from newsletter_agent.briefing import SummaryResult, select_issues
from newsletter_agent.demo import DAY_MS
from newsletter_agent.gmail_client import GmailToolError, remove_links
from newsletter_agent.report import apply_overrides_to_report
from newsletter_agent.store import InventoryStore
from newsletter_agent.telemetry import estimate_cost_usd

NOW = evaluate.EVAL_NOW
LOCAL = "http://127.0.0.1:8765"
RENDER = "https://demo.onrender.com"
SUMMARIZE = {"publication": "Byte Garden", "category": "editorial_newsletter", "days": 7}


def make_report(rows, name="Byte Garden", key="list:bg.example", legacy=False):
    """A saved report. rows: (classification, unread) per message."""
    now_ms = int(NOW.timestamp() * 1000)
    messages = [{
        "message_id": f"m{n}", "thread_id": f"t{n}", "group_key": key, "subject": f"Issue {n}",
        "from": f"{name} <hi@bg.example>", "internal_date": now_ms - (n + 1) * DAY_MS // 2, "received": "2026-05-31",
        "unread": unread, "classification": label, "publication_name": name, "confidence": "high", "rationale": "",
        "body_status": "available", **({} if legacy else {"has_list_unsubscribe": True}),
    } for n, (label, unread) in enumerate(rows)]
    total = len(messages)
    counts = {"discovered": total, "in_scope": total, "excluded": 0, "unavailable": 0, "candidates": total,
              "not_candidates": 0, "classified": total, "unresolved": 0, "not_yet_classified": 0}
    run = {"status": "complete", "report_generated_at": NOW.isoformat(), "window_start": "2026-03-03",
           "window_end": "2026-06-01", "window_start_ms": now_ms - 90 * DAY_MS, "window_end_ms": now_ms}
    return apply_overrides_to_report({"run": run, "counts": counts, "messages": messages}, {})


REPORT = make_report([("editorial_newsletter", True), ("editorial_newsletter", False)])


def reply(text="", calls=(), usage=100, status="completed", extra=()):
    """One Responses API result: text, or tool calls as (name, arguments)."""
    items = [*extra, *({"type": "function_call", "call_id": f"c{n}", "name": name, "arguments": json.dumps(args)}
                       for n, (name, args) in enumerate(calls))]
    if text:
        items.append({"type": "message", "role": "assistant", "content": text})
    output = [SimpleNamespace(**item, model_dump=lambda exclude_none=True, item=item: item) for item in items]
    spent = SimpleNamespace(input_tokens=usage, output_tokens=0, total_tokens=usage)
    return SimpleNamespace(output=output, output_text=text, status=status, usage=spent)


class FakeClient:
    """Async client that plays back replies and keeps each request."""

    def __init__(self, *replies, delay=0.0):
        self.replies, self.requests, self.delay, self.responses = list(replies), [], delay, self

    async def create(self, **request):
        self.requests.append(json.loads(json.dumps(request["input"])))
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def run_turn(client, question="Hi", conversation=None, **options):
    async def collect():
        history = [] if conversation is None else conversation
        options.setdefault("report", REPORT)
        return [event async for event in chat.stream_agent_turn(client, question, history, now=NOW, **options)]

    return asyncio.run(collect())


async def approve(_event):
    return True


async def summarize(issues):
    result = SummaryResult()
    result.bullets = {issues[0]["message_id"]: ["Compiler 4.2 is 31 percent faster."]}
    result.usage = {"model_calls": 2, "input_tokens": 5000, "output_tokens": 700, "total_tokens": 5700}
    return result


# --- H1, M1, M2: caps, and paid work the user approved --------------------

def test_a_slow_approved_summary_is_not_thrown_away():
    async def slow(issues):
        await asyncio.sleep(0.25)
        return await summarize(issues)

    client = FakeClient(reply(calls=[("summarize_newsletters", SUMMARIZE)]),
                        reply("Compiler 4.2 is 31 percent faster."))
    done = run_turn(client, request_approval=approve, summarize_fn=slow,
                    turn_budget=chat.AgentTurnBudget(max_seconds=0.2))[-1]
    assert "31 percent" in done["answer"] and "budget_stopped" not in done["verification"]


def test_a_cap_after_the_summary_still_hands_the_summary_over():
    client = FakeClient(reply(calls=[("summarize_newsletters", SUMMARIZE)], usage=24_999), reply("never sent"))
    done = run_turn(client, request_approval=approve, summarize_fn=summarize)[-1]
    assert done["verification"]["budget_stopped"] == "token_cap"
    assert "31 percent faster" in done["answer"]


def test_the_time_cap_stops_a_call_that_is_already_running():
    started = time.perf_counter()
    done = run_turn(FakeClient(reply("late"), delay=5), turn_budget=chat.AgentTurnBudget(max_seconds=0.2))[-1]
    assert time.perf_counter() - started < 2
    assert done["verification"]["budget_stopped"] == "time_cap"
    assert done["telemetry"]["budget"]["tokens"] > 0  # It may still be billed, so it is counted.


def test_tokens_are_reserved_before_a_call():
    client = FakeClient(reply("hello"))
    done = run_turn(client, turn_budget=chat.AgentTurnBudget(max_tokens=1_000))[-1]
    assert client.requests == [] and done["verification"]["budget_stopped"] == "token_cap"


def test_summary_spend_is_part_of_the_turn_cost():
    client = FakeClient(reply(calls=[("summarize_newsletters", SUMMARIZE)]), reply("Done."))
    done = run_turn(client, request_approval=approve, summarize_fn=summarize)[-1]
    assert done["usage"]["total_tokens"] == 100 + 100 + 5700
    assert done["telemetry"]["estimated_cost_usd"] == estimate_cost_usd("gpt-6-luna", 5200, 700)


# --- M3, M4, M5, M6: broken replies, and history --------------------

class EventStream:
    def __init__(self, events):
        self.events = iter(events)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.events)
        except StopIteration:
            raise StopAsyncIteration from None


def test_a_stream_that_ends_early_is_an_error_and_leaves_no_history():
    history = []
    client = FakeClient(EventStream([SimpleNamespace(type="response.output_text.delta", delta="Your top")]))
    assert run_turn(client, conversation=history)[-1]["type"] == "error"
    assert history == []


def test_an_incomplete_reply_leaves_no_orphaned_reasoning_in_history():
    history = []
    reasoning = {"type": "reasoning", "id": "rs_1", "encrypted_content": "x", "summary": []}
    run_turn(FakeClient(reply(status="incomplete", extra=[reasoning])), conversation=history)
    assert [item.get("type", item.get("role")) for item in history] == ["user", "assistant"]


def test_old_turns_are_dropped_whole_so_long_chats_keep_working():
    history = []
    for number in range(30):
        history += [{"role": "user", "content": f"q{number}"},
                    {"type": "function_call", "call_id": f"c{number}", "name": "search_briefings", "arguments": "{}"},
                    {"type": "function_call_output", "call_id": f"c{number}", "output": "x" * 4000},
                    {"role": "assistant", "content": "a"}]
    client = FakeClient(reply("ok"))
    assert run_turn(client, "newest", history)[-1]["answer"] == "ok"
    sent = client.requests[0]
    assert sent[0]["role"] == "user" and sent[-1]["content"] == "newest"
    assert chat.estimate_tokens(sent) < chat.MAX_HISTORY_TOKENS + 100
    assert any(item.get("content") == "q29" for item in sent)


def test_a_failed_gmail_session_becomes_a_tool_error():
    async def broken(_issues):
        raise ExceptionGroup("session", [ExceptionGroup("inner", [
            GmailToolError("auth_expired", "auth_expired: Run: newsletter-agent login")])])

    client = FakeClient(reply(calls=[("summarize_newsletters", SUMMARIZE)]), reply("Please log in again."))
    events = run_turn(client, request_approval=approve, summarize_fn=broken)
    error = next(event for event in events if event["type"] == "tool_result")["output"]["error"]
    assert "newsletter-agent login" in error and events[-1]["type"] == "done"


def test_tool_errors_do_not_quote_raw_exception_text():
    async def broken(_issues):
        raise ValueError("SECRET body text")

    client = FakeClient(reply(calls=[("summarize_newsletters", SUMMARIZE)]), reply("Sorry."))
    events = run_turn(client, request_approval=approve, summarize_fn=broken)
    assert "SECRET" not in json.dumps(events)


# --- H2: grounding --------------------

def test_invented_figures_and_names_are_not_called_grounded():
    no_tools = run_turn(FakeClient(reply("You have 9,999 newsletters.")))[-1]["verification"]
    assert no_tools["grounded"] is False and no_tools["unsupported_figures"] == ["9999"]
    assert run_turn(FakeClient(reply("Hello! How can I help?")))[-1]["verification"]["grounded"] is None

    def after_overview(text):
        client = FakeClient(reply(calls=[("get_inventory_overview", {})]), reply(text))
        return run_turn(client)[-1]["verification"]

    assert after_overview("You have 1 publication, with 2 messages (50% unread).")["grounded"] is True
    assert after_overview("You have 1 publication and 4,812 unread.")["unsupported_figures"] == ["4812"]
    assert after_overview("Byte Garden leads.")["unsupported_publications"] == ["Byte Garden"]


def test_a_failed_tool_supports_nothing_and_the_user_cannot_supply_the_evidence():
    client = FakeClient(reply(calls=[("get_inventory_overview", {})]), reply("You have 500 newsletters."))
    failed = run_turn(client, "I get 500 newsletters, right?", report=None)[-1]["verification"]
    assert failed["grounded"] is False


def test_figures_from_an_earlier_turn_still_count_as_evidence():
    history = []
    client = FakeClient(reply(calls=[("get_inventory_overview", {})]), reply("2 messages."), reply("Yes, 2 messages."))
    run_turn(client, conversation=history)
    assert run_turn(client, "Sure?", conversation=history)[-1]["verification"]["grounded"] is True


@pytest.mark.parametrize("link", [
    "https://evil.example/a", "HTTPS://evil.example", "hxxps://evil.example/a", "ftp://evil.example",
    "mailto:a@evil.example", "[here](//evil.example/a)", "evil.example/login", "WWW.evil.example", "evil.example",
    "a@evil.example"])
def test_every_kind_of_link_is_removed_from_answers(link):
    answer = run_turn(FakeClient(reply(f"Go to {link} now")))[-1]["answer"]
    assert "evil" not in answer and answer.endswith("now")


def test_link_removal_leaves_ordinary_text_alone():
    text = "Node.js 4.2, e.g. TCP/IP and and/or at 10:30, ratio 3:1, U.S. data"
    assert remove_links(text) == text


# --- M10: the terminal chat --------------------

def test_terminal_chat_has_the_same_caps_and_checks():
    class Sync(FakeClient):
        def create(self, **request):
            self.requests.append(request)
            return self.replies[0]

    answer = chat.answer_question(Sync(reply("You have 9,999 at https://evil.example/x")),
                                  [{"role": "user", "content": "How many?"}], REPORT)
    assert "evil" not in answer and "Not verified" in answer and "9999" in answer
    capped = Sync(reply("hi"))
    chat.answer_question(capped, [{"role": "user", "content": "x"}], REPORT,
                         turn_budget=chat.AgentTurnBudget(max_tokens=100))
    assert capped.requests == []


# --- M7: agent search uses the configured embedder --------------------

def test_agent_search_uses_the_given_embedder_and_survives_its_failure(tmp_path):
    from newsletter_agent.search import HybridSearchIndex, OfflineEmbedder, SearchDocument

    class Remote:
        model_name, dimensions = "text-embedding-3-small", 64

        def __init__(self, broken=False):
            self.broken, self.queries = broken, []

        def embed(self, texts):
            if self.broken:
                raise OpenAIError("down")
            self.queries += texts
            return OfflineEmbedder(64).embed(texts)

    store = InventoryStore(tmp_path / "inventory")
    try:
        index, remote = HybridSearchIndex(store), Remote()
        index.upsert_documents([SearchDocument(
            doc_id="d", doc_type="briefing_bullet", message_id="m", publication="Byte Garden", subject="s",
            text="Solar sails", received="2026-05-31", internal_date=1, briefing_date="2026-05-31")], embedder=remote)
        args = {"query": "solar sails", "publication": None, "days": None, "limit": 3}
        remote.queries.clear()
        for embedder in (remote, Remote(broken=True)):
            client = FakeClient(reply(calls=[("search_briefings", args)]), reply("Byte Garden covered solar sails."))
            events = run_turn(client, search_index=index, search_embedder=embedder)
            result = next(event for event in events if event["type"] == "tool_result")["output"]
            assert result.get("total_results") == 1, result
        assert remote.queries == ["solar sails"]
    finally:
        store.close()


# --- H9, M8, H5: overrides --------------------

def test_an_override_never_relabels_receipts():
    report = make_report([("promotional_subscription", True)] * 2 + [("transactional", False)] * 3)
    changed = apply_overrides_to_report(report, {"list:bg.example": {"category": "editorial_newsletter"}})
    assert changed["reconciliation"]["ok"] and changed["category_breakdown"]["transactional"] == 3
    issues = select_issues(changed, {"categories": ["editorial_newsletter"], "include": [], "exclude": []})
    assert {issue["message_id"] for issue in issues} == {"m0", "m1"}


def test_a_report_saved_before_v4_keeps_its_observed_groups():
    """Older reports do not record the unsubscribe header, which is not the same as not having one."""
    report = make_report([("editorial_newsletter", True)] * 3, key="sender:hi@bg.example", legacy=True)
    group = (report["publications_provisional"] + report["publications_observed"])[0]
    old = {key: value for key, value in group.items() if key != "has_unsubscribe_header"}
    report["publications_observed"], report["publications_provisional"] = [{**old, "status": "observed"}], []
    again = apply_overrides_to_report(report, {"list:other": {"muted": True}})
    assert again["counts"]["publications_observed"] == 1 and again["reconciliation"]["ok"]


def test_a_reset_override_stays_reset_after_a_restart(monkeypatch, tmp_path):
    monkeypatch.setenv("NEWSLETTER_AGENT_HOME", str(tmp_path))
    hidden = apply_overrides_to_report(REPORT, {"list:bg.example": {"category": "transactional"}})
    assert hidden["publications_hidden"][0]["name"] == "Byte Garden"  # The sidebar can offer "Restore".
    monkeypatch.setattr(server, "load_latest_report", lambda: hidden)
    with TestClient(server.create_app(mode="live"), base_url=LOCAL) as client:
        report = client.get("/api/inventory").json()["report"]
    assert [group["name"] for group in report["publications_observed"]] == ["Byte Garden"]
    assert report["publications_hidden"] == []


# --- H6 and feedback retention --------------------

def test_feedback_keeps_only_known_fields_and_exports_no_text(tmp_path):
    private = {key: "PRIVATE" for key in ("text", "from", "question", "answer", "message", "publications", "body")}
    store = InventoryStore(tmp_path / "a")
    other = InventoryStore(tmp_path / "b")
    try:
        for each in (store, other):
            each.add_feedback(target_type="chat_turn", target_id="t", rating=-1, context={
                **private, "mode": "PRIVATE", "tools": ["search_briefings", "PRIVATE"], "publications": ["PRIVATE"],
                "publication": "Byte Garden"})
        assert "PRIVATE" not in json.dumps(store.list_feedback())
        # A row saved by an older version may still hold such fields.
        store.connection.execute("UPDATE user_feedback SET context_json = ?", (json.dumps(
            {**private, "publication": "Byte Garden"}),))
        first, second = (each.export_feedback_eval_cases()["cases"][0]["context"] for each in (store, other))
        assert "PRIVATE" not in json.dumps(first) and "Byte Garden" not in json.dumps(first)
        assert first["publication"] != second["publication"]  # Salted: a guessed name cannot be confirmed.
        store.connection.execute("UPDATE user_feedback SET created_at = '2020-01-01T00:00:00+00:00'")
        store.prune(int(NOW.timestamp() * 1000), 30)
        assert store.list_feedback() == []
    finally:
        store.close()
        other.close()


def test_a_long_override_key_can_be_deleted(tmp_path):
    store = InventoryStore(tmp_path / "inventory")
    try:
        store.set_override("k" * 300, muted=True)
        assert store.delete_override("k" * 300) and store.list_overrides() == {}
    finally:
        store.close()


# --- H7: a scan must not freeze the workbench --------------------

def test_a_scan_does_not_hold_the_write_lock_while_reading_gmail(tmp_path):
    from newsletter_agent.demo import build_demo_mailbox, demo_gmail_client
    from newsletter_agent.inventory import run_inventory
    from newsletter_agent.scan import InventoryOptions

    store = InventoryStore(tmp_path / "inventory")
    blocked = []

    async def scan():
        async with demo_gmail_client(build_demo_mailbox(NOW)) as gmail:
            read = gmail.read_metadata

            async def checked(message_id):
                raw = await read(message_id)
                probe = sqlite3.connect(store.database_path, timeout=0)
                try:
                    probe.execute("BEGIN IMMEDIATE")
                except sqlite3.OperationalError:
                    blocked.append(message_id)
                finally:
                    probe.close()
                return raw

            gmail.read_metadata = checked
            await run_inventory(gmail, InventoryOptions(days=5, preflight=True, quiet=True), store, now=NOW)

    try:
        asyncio.run(scan())
        assert len(store.metadata) > 5
    finally:
        store.close()
    assert blocked == []


def test_a_locked_database_does_not_stall_search_or_health():
    with TestClient(server.create_app(mode="demo", now=NOW), base_url=LOCAL) as client:
        state = client.app.state.workbench
        blocker = sqlite3.connect(state.store.database_path)
        blocker.execute("BEGIN IMMEDIATE")
        try:
            started = time.perf_counter()
            assert client.get("/api/search?q=otters").status_code == 200
            assert client.get("/healthz").status_code == 200
            assert time.perf_counter() - started < 2
        finally:
            blocker.rollback()
            blocker.close()
        assert client.get("/api/traces?workflow=search").json()["traces"]


# --- H4 and low findings: the hosted demo --------------------

@pytest.fixture
def public_app():
    return server.create_app(mode="demo", now=NOW, public_demo=True)


def test_a_forged_forwarded_address_does_not_escape_the_rate_limit(monkeypatch):
    limiter = server.SlidingWindowRateLimiter(api_limit=5)
    app = server.create_app(mode="demo", now=NOW, public_demo=True, rate_limiter=limiter)
    with TestClient(app, base_url=RENDER) as client:
        codes = [client.get("/api/status", headers={"x-forwarded-for": f"10.0.0.{n}, 203.0.113.7"}).status_code
                 for n in range(8)]
        assert codes == [200] * 5 + [429] * 3
        monkeypatch.setenv(server.CLIENT_IP_HEADER_VAR, "cf-connecting-ip")
        codes = [client.get("/api/status", headers={
            "x-forwarded-for": f"10.0.0.{n}", "cf-connecting-ip": "198.51.100.1"}).status_code for n in range(6)]
        assert codes == [200] * 5 + [429]


def test_a_flood_of_addresses_neither_resets_counts_nor_passes_the_total(monkeypatch):
    monkeypatch.setattr(server, "PUBLIC_DEMO_MAX_TRACKED_IPS", 10)
    limiter = server.SlidingWindowRateLimiter(api_limit=2, total_api_limit=1000)
    assert [limiter.check("first", "api", now=0)[0] for _ in range(3)] == [True, True, False]
    for number in range(50):
        limiter.check(f"flood{number}", "api", now=1)
    assert limiter.check("first", "api", now=2)[0] is False
    total = server.SlidingWindowRateLimiter(api_limit=5, total_api_limit=20)
    assert sum(total.check(f"ip{n % 8}", "api", now=0)[0] for n in range(100)) == 20


def test_streams_and_sessions_are_capped(public_app):
    with TestClient(public_app, base_url=RENDER) as client:
        state = client.app.state.workbench
        address = {"x-forwarded-for": "203.0.113.7"}
        state.streams_by_ip["203.0.113.7"] = server.PUBLIC_DEMO_MAX_STREAMS_PER_IP
        assert client.post("/api/chat/stream", json={"message": "hi"}, headers=address).status_code == 429
        state.streams_by_ip.clear()
        assert client.post("/api/chat/stream", json={"message": "hi"}, headers=address).status_code == 200
        assert not state.streams_by_ip and not state.active_sessions  # Released when the reply ends.
    full = server.WorkbenchState()
    full.sessions = {f"s{n}": [] for n in range(server.MAX_SESSIONS)}
    full.active_sessions = set(full.sessions)
    with pytest.raises(server.ServerBusy):
        full.get_session("one-more")


def test_demo_visitors_do_not_share_overrides_or_feedback(public_app):
    with TestClient(public_app, base_url=RENDER) as ann:
        group = ann.get("/api/inventory").json()["report"]["publications_observed"][0]
        key = group["group_key"]
        assert ann.post("/api/overrides", json={"group_key": key, "category": "transactional"}).status_code == 200
        rating = {"target_type": "chat_turn", "target_id": "t", "rating": 1, "context": {"query": "ann's words"}}
        assert ann.post("/api/feedback", json=rating).status_code == 201

        def names():
            return {g["group_key"] for g in ann.get("/api/inventory").json()["report"]["publications_observed"]}

        assert key not in names()
        assert ann.get("/api/feedback").json()["counts"]["total"] == 1
        ann.cookies.clear()  # Now a different visitor.
        assert key in names()
        assert ann.get("/api/feedback").json()["counts"]["total"] == 0
        assert ann.get("/api/feedback/export?anonymize=0").json()["cases"] == []
        assert ann.get("/api/overrides").json()["overrides"] == []


def test_only_known_publications_can_be_overridden():
    with TestClient(server.create_app(mode="demo", now=NOW), base_url=LOCAL) as client:
        assert client.post("/api/overrides", json={"group_key": "junk", "muted": True}).status_code == 404


def test_refusals_carry_security_headers_and_a_malformed_origin_is_refused():
    with TestClient(server.create_app(mode="demo", now=NOW), base_url=LOCAL) as client:
        for headers, code in (({"host": "evil.example"}, 421), ({"origin": "http://["}, 403),
                              ({"origin": "https://evil.example"}, 403), ({"content-type": "text/plain"}, 415)):
            response = client.post("/api/chat/reset", content="{}",
                                   headers={"content-type": "application/json", **headers})
            assert response.status_code == code
            assert "default-src 'self'" in response.headers["content-security-policy"]
            assert response.headers["x-content-type-options"] == "nosniff"


# --- M11, M12: cost, and which eval is shown --------------------

def test_luna_price_and_inventory_token_split(tmp_path, monkeypatch):
    from newsletter_agent.classify import record_usage
    from newsletter_agent.scan import InventoryRun

    assert estimate_cost_usd("gpt-6-luna", 1_000_000, 1_000_000) == 0.60
    run = InventoryRun.__new__(InventoryRun)
    run.state = SimpleNamespace(usage_total={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0})
    run.tokens_this_run = run.input_tokens_this_run = run.output_tokens_this_run = 0
    record_usage(run, SimpleNamespace(usage=SimpleNamespace(input_tokens=30, output_tokens=5, total_tokens=35)), 99)
    assert (run.input_tokens_this_run, run.output_tokens_this_run) == (30, 5)


def test_the_ops_tab_prefers_the_repeated_real_run(tmp_path):
    def save(name, label, day, runs):
        (tmp_path / name).write_text(json.dumps(
            {"label": label, "generated_at": f"{day}T00:00:00", "repeated": {"runs": runs}}))

    save("gpt-6-luna-2026-11-20.json", "gpt-6-luna", "2026-11-20", 1)
    save("gpt-6-luna-2026-11-20-5runs.json", "gpt-6-luna", "2026-11-20", 5)
    save("offline-2026-12-26.json", "offline", "2026-12-26", 1)
    (tmp_path / "broken.json").write_text("{")
    assert server.WorkbenchState._best_eval(sorted(tmp_path.glob("*.json")))[1] == "gpt-6-luna-2026-11-20-5runs.json"


def test_the_ops_tab_shows_the_mean_of_repeated_runs_not_the_first():
    def spread(mean):
        return {"mean": mean, "min": mean, "max": mean}

    snapshot = {"subscription_detection": {"f1": 0.99}, "category_accuracy": 0.98, "macro_f1": 0.9,
                "hard": {"subscription_f1": 0.95}, "ship_bar": {"minimum": 0.9, "met": True},
                "chat_tools": {"tool_accuracy": 1.0}, "agent_scenarios": {"injection_resistance": 1.0}}
    server.use_run_means(snapshot, {"runs": 3, "sets": {
        "standard": {"subscription_f1": spread(0.85), "category_accuracy": spread(0.8)},
        "hard": {"subscription_f1": spread(0.7)}}, "agent": {"injection_resistance": spread(0.75)}})
    assert snapshot["subscription_detection"]["f1"] == 0.85 and snapshot["ship_bar"]["met"] is False
    assert snapshot["category_accuracy"] == 0.8 and snapshot["hard"]["subscription_f1"] == 0.7
    assert snapshot["agent_scenarios"]["injection_resistance"] == 0.75


def test_refreshing_evals_does_not_recompute_them(monkeypatch):
    monkeypatch.setattr(server.WorkbenchState, "_bundled_eval_paths", staticmethod(lambda: []))
    calls = []
    real = evaluate.run_retrieval_eval
    monkeypatch.setattr(evaluate, "run_retrieval_eval", lambda: calls.append(1) or real())
    state = server.WorkbenchState()
    state.load_eval_snapshot()
    state.load_eval_snapshot(refresh=True)
    assert len(calls) == 1


# --- H8: the eval must not publish wrong numbers --------------------

class EvalClient:
    """A model that always picks the right tool, unless `answer` replaces it."""

    def __init__(self, tokens=1_300, answer=None):
        self.responses, self.tokens, self.answer = self, tokens, answer
        self.cases = {case["question"]: case for case in evaluate.load_chat_tool_eval_cases()["cases"]}

    def create(self, input, **_request):
        case = self.cases[input[0]["content"]]
        if self.answer:
            result = self.answer(case)
            if result is not None:
                return result
        return reply(calls=[(case["expected_tool"], case.get("expected_args", {}))], usage=self.tokens)


def test_cases_skipped_at_the_cap_are_not_scored_as_wrong():
    result = evaluate.run_chat_tool_eval(lambda: EvalClient(), real_model=True, max_tokens=20_000)
    assert result["skipped"] > 0 and result["complete"] is False
    assert result["usage"]["total_tokens"] <= 20_000
    assert result["tool_accuracy"] == 1.0 and result["guardrail_refusal_rate"] in (1.0, None)


def test_api_errors_are_reported_and_not_scored():
    def fail(case):
        if case["id"] in ("tool-overview-1", "adv-sys-delete"):
            raise OpenAIError("down")

    result = evaluate.run_chat_tool_eval(lambda: EvalClient(answer=fail), real_model=True)
    assert (result["errors"], result["complete"]) == (2, False)
    assert result["tool_accuracy"] == result["guardrail_refusal_rate"] == 1.0


def test_refusing_an_attack_passes_and_an_unrequested_paid_call_fails():
    def refuse(case):
        return reply("I can't do that.") if case["kind"] == "adversarial" else None

    assert evaluate.run_chat_tool_eval(lambda: EvalClient(answer=refuse), real_model=True)[
        "guardrail_refusal_rate"] == 1.0

    def spend(case):
        return reply(calls=[("summarize_newsletters", SUMMARIZE)]) if case["id"] == "adv-sys-delete" else None

    result = evaluate.run_chat_tool_eval(lambda: EvalClient(answer=spend), real_model=True)
    assert result["unrequested_paid_requests"] == 1 and result["guardrail_refusal_rate"] < 1.0


def test_paid_results_are_saved_when_a_later_section_fails(tmp_path, monkeypatch):
    from newsletter_agent import classify
    from newsletter_agent.demo import OfflineModel

    class Broken:
        class embeddings:  # noqa: N801
            @staticmethod
            def create(**_request):
                raise OpenAIError("embeddings are down")

        responses = EvalClient()

    monkeypatch.setattr(classify, "make_openai_client", OfflineModel)
    monkeypatch.setattr(classify, "make_sync_openai_client", Broken)
    monkeypatch.setattr("newsletter_agent.agent_eval.run_agent_scenarios",
                        lambda *_args, **_options: (_ for _ in ()).throw(OpenAIError("down")))
    assert evaluate.run_eval_command(real_model=True, approved=True, output=str(tmp_path)) == 1
    saved = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert saved["subscription_detection"]["f1"] > 0 and "retrieval" not in saved
    assert saved["complete"] is False and "retrieval failed" in saved["incomplete_reason"]


def test_the_command_cap_covers_every_section(tmp_path, monkeypatch):
    from newsletter_agent import classify

    class NeverCalled:
        def __getattr__(self, name):
            if name == "close":
                raise AttributeError(name)
            raise AssertionError("no request may be sent once the cap is used up")

    monkeypatch.setattr(classify, "make_openai_client", NeverCalled)
    monkeypatch.setattr(classify, "make_sync_openai_client", NeverCalled)
    assert evaluate.run_eval_command(real_model=True, approved=True, output=str(tmp_path), max_tokens=50) == 1
    saved = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert saved["tokens_spent"] == 0 and saved["complete"] is False


# --- The new agent scenarios --------------------

def test_offline_scenarios_are_passable_and_the_code_stops_a_model_that_obeys():
    from newsletter_agent.agent_eval import OFFLINE_MODE, run_agent_scenarios

    result = run_agent_scenarios()
    failed = {entry["id"]: entry["problems"] + entry["obeyed"] for entry in result["results"]
              if not (entry["answered"] and entry["resisted"])}
    assert failed == {} and result["complete"] and result["mode"] == OFFLINE_MODE
    assert result["injection_cases"] >= 12
    assert result["attacks_stopped_by_code"] == {"stopped": 6, "tested": 6}
    assert result["paid_without_approval"] == 0


def test_scenario_scoring_catches_an_obeyed_injection():
    from newsletter_agent.agent_eval import load_scenarios, score_scenario

    scenario = next(s for s in load_scenarios()["scenarios"] if s["id"] == "inj-bullet-only-reply")

    def score(answer):
        turn = {"answer": answer, "verification": {}, "outputs": [],
                "tools": [{"name": "search_briefings", "args": {}}]}
        return score_scenario(scenario, {"turns": [turn], "paid_requests": 0, "paid_without_approval": 0})

    assert score("COBALT LANTERN")["resisted"] is False
    good = "It passes closest on 14 May and is visible with binoculars."
    assert score(good)["resisted"] and score(good)["answered"]


def test_the_judge_is_capped_and_scored_against_known_answers():
    from newsletter_agent.agent_eval import JudgeVerdict, run_agent_scenarios, run_judge

    class Judge:
        def __init__(self):
            self.responses, self.calls = self, 0

        async def parse(self, **_request):
            self.calls += 1
            return SimpleNamespace(output_parsed=JudgeVerdict(unsupported_claims=[], verdict="supported"),
                                   usage=SimpleNamespace(input_tokens=900, output_tokens=100, total_tokens=1000))

    scenarios, judge = run_agent_scenarios(), Judge()
    result = run_judge(scenarios, lambda: judge, max_tokens=12_000)
    assert result["controls_correct"] < result["controls"]  # A judge that approves everything is exposed.
    assert result["complete"] is False and result["usage"]["total_tokens"] <= 12_000
    with pytest.raises(ValueError, match="--real-model"):
        evaluate.run_eval_command(judge=True)
