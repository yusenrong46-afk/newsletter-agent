"""Hybrid semantic search: SQLite FTS5 + dense vectors + Reciprocal Rank Fusion."""

import json
import math
import sqlite3
from datetime import UTC, datetime

import httpx
import openai
import pytest

from newsletter_agent import cli
from newsletter_agent.search import (
    DAY_MS,
    EMBEDDING_DIMS,
    EMBEDDING_MODEL,
    HybridSearchIndex,
    OfflineEmbedder,
    OpenAIEmbedder,
    SearchDocument,
    cosine_similarity,
    extract_briefing_documents,
    extract_inventory_documents,
    pack_vector,
    sanitize_fts_query,
    unpack_vector,
)
from newsletter_agent.store import DATABASE_NAME, InventoryStore

NOW_MS = int(datetime(2026, 6, 1, 12, 0, tzinfo=UTC).timestamp() * 1000)


def sample_docs() -> list[SearchDocument]:
    return [
        SearchDocument(
            doc_id="bullet:m1:0",
            doc_type="briefing_bullet",
            message_id="m1",
            publication="Field Notes Daily",
            subject="Field Notes Daily: River otters return",
            text="Volunteers counted river otters returning across three rivers after cleanup.",
            received="2026-06-01 10:00 UTC",
            internal_date=NOW_MS - DAY_MS,
            briefing_date="2026-06-01",
        ),
        SearchDocument(
            doc_id="bullet:m2:0",
            doc_type="briefing_bullet",
            message_id="m2",
            publication="The Quiet Ledger",
            subject="The Quiet Ledger: Rates hold steady as inflation cools",
            text="Rates hold steady as inflation cools, easing pressure on mortgages.",
            received="2026-05-30 08:00 UTC",
            internal_date=NOW_MS - 3 * DAY_MS,
            briefing_date="2026-05-30",
        ),
        SearchDocument(
            doc_id="bullet:m3:0",
            doc_type="briefing_bullet",
            message_id="m3",
            publication="Byte Garden",
            subject="Byte Garden #120: Open-source editor 1.0",
            text="A new open-source editor reaches 1.0 with plugin sandboxing.",
            received="2026-05-01 09:00 UTC",
            internal_date=NOW_MS - 31 * DAY_MS,
            briefing_date="2026-05-01",
        ),
    ]


def test_vector_pack_unpack_roundtrip_and_cosine():
    raw = [0.6, 0.8, 0.0, -0.5]
    blob = pack_vector(raw)
    restored = unpack_vector(blob)
    assert len(restored) == len(raw)
    for expected, actual in zip(raw, restored, strict=True):
        assert math.isclose(expected, actual, rel_tol=1e-6, abs_tol=1e-6)
    assert math.isclose(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)


@pytest.mark.parametrize("nasty", [
    'what\'s "new" in C++ (4.0)?',
    "AND OR NOT NEAR/3 -hyphen:colon*star",
    "publication:Byte NEAR(foo bar, 2) ^caret",
    "null\x00byte\x00test",
    " ".join(f"tok{i}" for i in range(1200)),
    '"""unbalanced quotes',
    "   ",
    "!!! ??? ---",
])
def test_fts_query_sanitization_never_crashes_sqlite(tmp_path, nasty):
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        index.upsert_documents(sample_docs(), embedder=OfflineEmbedder())
        hits = index.search(nasty, mode="hybrid", now_ms=NOW_MS)
        assert isinstance(hits, list)
    finally:
        store.close()


def test_sanitize_fts_query_quotes_tokens_and_drops_stop_words():
    assert sanitize_fts_query("What did Byte Garden say about Rust?") == '"byte" OR "garden" OR "rust"'
    assert sanitize_fts_query("AND OR NOT") == '"not"'
    assert sanitize_fts_query("!!!") == ""


def test_upsert_is_idempotent_and_does_not_duplicate_fts_rows(tmp_path):
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        docs = sample_docs()
        index.upsert_documents(docs, embedder=OfflineEmbedder())
        index.upsert_documents(docs, embedder=OfflineEmbedder())
        assert index.count_documents() == len(docs)
        fts_count = store.connection.execute("SELECT COUNT(*) FROM search_fts").fetchone()[0]
        assert fts_count == len(docs)
    finally:
        store.close()


def test_fts5_bm25_weights_publication_above_subject_above_text(tmp_path):
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        docs = [
            SearchDocument(
                doc_id="match:text", doc_type="briefing_bullet", message_id="m1",
                publication="Alpha News", subject="General roundup", text="Mentions zephyr briefly",
                received="2026-06-01", internal_date=NOW_MS,
            ),
            SearchDocument(
                doc_id="match:subject", doc_type="briefing_bullet", message_id="m2",
                publication="Beta News", subject="Zephyr release", text="General commentary here",
                received="2026-06-01", internal_date=NOW_MS,
            ),
            SearchDocument(
                doc_id="match:pub", doc_type="briefing_bullet", message_id="m3",
                publication="Zephyr Weekly", subject="General roundup", text="General commentary here",
                received="2026-06-01", internal_date=NOW_MS,
            ),
        ]
        index.upsert_documents(docs, embedder=OfflineEmbedder())
        hits = index.search("zephyr", mode="lexical", now_ms=NOW_MS)
        assert [hit.doc_id for hit in hits] == ["match:pub", "match:subject", "match:text"]
    finally:
        store.close()


def test_hybrid_search_supports_modes_and_filters(tmp_path):
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        index.upsert_documents(sample_docs(), embedder=OfflineEmbedder())

        # Lexical exact match
        lex = index.search("river otters", mode="lexical", now_ms=NOW_MS)
        assert lex[0].doc_id == "bullet:m1:0"
        assert lex[0].lexical_rank == 1 and lex[0].vector_rank is None

        # Semantic query with zero exact keyword overlap
        lex_zero = index.search("central bank monetary policy cpi", mode="lexical", now_ms=NOW_MS)
        assert lex_zero == []
        hybrid = index.search("central bank monetary policy cpi", mode="hybrid", now_ms=NOW_MS)
        assert hybrid and hybrid[0].doc_id == "bullet:m2:0"
        assert hybrid[0].vector_score is not None and hybrid[0].vector_score > 0.1

        # Publication filter
        filtered_pub = index.search("editor", publication="Field Notes", mode="hybrid", now_ms=NOW_MS)
        assert all("Field Notes" in hit.publication for hit in filtered_pub)

        # Recency filter (m3 is 31 days old)
        recent = index.search("open-source editor", days=14, mode="hybrid", now_ms=NOW_MS)
        assert all(hit.doc_id != "bullet:m3:0" for hit in recent)
        older_ok = index.search("open-source editor", days=60, mode="hybrid", now_ms=NOW_MS)
        assert any(hit.doc_id == "bullet:m3:0" for hit in older_ok)
    finally:
        store.close()


def test_openai_embedder_batches_and_normalizes_over_real_sdk():
    requests = []

    def fake_api(request):
        body = json.loads(request.content)
        requests.append(body)
        data = [
            {"object": "embedding", "index": idx, "embedding": [3.0, 4.0] + [0.0] * (body["dimensions"] - 2)}
            for idx in range(len(body["input"]))
        ]
        return httpx.Response(200, json={
            "object": "list",
            "data": data,
            "model": body["model"],
            "usage": {"prompt_tokens": 12, "total_tokens": 12},
        })

    client = openai.OpenAI(api_key="test-key", http_client=httpx.Client(transport=httpx.MockTransport(fake_api)))
    embedder = OpenAIEmbedder(client, model_name=EMBEDDING_MODEL, dimensions=EMBEDDING_DIMS)
    vectors = embedder.embed(["hello world", "second doc"])
    assert len(vectors) == 2 and len(vectors[0]) == EMBEDDING_DIMS
    assert math.isclose(vectors[0][0], 0.6, rel_tol=1e-5)
    assert math.isclose(vectors[0][1], 0.8, rel_tol=1e-5)
    assert embedder.usage == {"calls": 1, "total_tokens": 12}
    assert requests[0]["model"] == EMBEDDING_MODEL and requests[0]["dimensions"] == EMBEDDING_DIMS


def test_multiple_embedding_models_coexist_without_overwriting(tmp_path):
    class SecondModelEmbedder:
        model_name = "alt-embed-v1"
        dimensions = 4

        def embed(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        docs = sample_docs()
        offline = OfflineEmbedder()
        alt = SecondModelEmbedder()

        index.upsert_documents(docs, embedder=offline)
        assert index.ensure_embeddings(alt) == len(docs)
        # Re-checking either model must find 0 missing embeddings (no overwrite/thrashing)
        assert index.ensure_embeddings(offline) == 0
        assert index.ensure_embeddings(alt) == 0
        assert index.stored_embedding_models() == {
            offline.model_name: len(docs),
            alt.model_name: len(docs),
        }
    finally:
        store.close()


def test_schema_v1_migrates_cleanly_to_v3_without_losing_data(tmp_path):
    directory = tmp_path / "inventory"
    directory.mkdir()
    db_path = directory / DATABASE_NAME
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE metadata (id TEXT PRIMARY KEY, internal_date INTEGER NOT NULL, record TEXT NOT NULL);
        CREATE TABLE classifications (key TEXT PRIMARY KEY, message_id TEXT NOT NULL, result TEXT NOT NULL);
        CREATE TABLE kv (name TEXT PRIMARY KEY, value TEXT NOT NULL);
        PRAGMA user_version = 1;
    """)
    conn.execute("INSERT INTO metadata VALUES ('m1', 1000, '{\"id\": \"m1\", \"internal_date\": 1000}')")
    conn.commit()
    conn.close()

    store = InventoryStore(directory)
    try:
        assert "m1" in store.metadata
        assert store.connection.execute("PRAGMA user_version").fetchone()[0] == 4
        tables = {row[0] for row in store.connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {"traces", "user_overrides", "user_feedback"} <= tables
        index = HybridSearchIndex(store)
        assert index.upsert_documents(sample_docs()[:1], embedder=OfflineEmbedder()) == 1
        assert index.count_documents() == 1
    finally:
        store.close()


def test_schema_v2_migrates_embeddings_pk_to_v4_preserving_vectors(tmp_path):
    directory = tmp_path / "inventory"
    directory.mkdir()
    db_path = directory / DATABASE_NAME
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE metadata (id TEXT PRIMARY KEY, internal_date INTEGER NOT NULL, record TEXT NOT NULL);
        CREATE TABLE classifications (key TEXT PRIMARY KEY, message_id TEXT NOT NULL, result TEXT NOT NULL);
        CREATE TABLE kv (name TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE search_docs (
            doc_id TEXT PRIMARY KEY, doc_type TEXT NOT NULL, message_id TEXT NOT NULL,
            publication TEXT NOT NULL, subject TEXT NOT NULL, text TEXT NOT NULL,
            received TEXT NOT NULL, internal_date INTEGER NOT NULL, briefing_date TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE search_fts USING fts5(doc_id UNINDEXED, publication, subject, text);
        CREATE TABLE search_embeddings (
            doc_id TEXT PRIMARY KEY, model TEXT NOT NULL, dims INTEGER NOT NULL, vector BLOB NOT NULL
        );
        PRAGMA user_version = 2;
    """)
    vec = pack_vector([1.0, 0.0, 0.0, 0.0])
    conn.execute(
        "INSERT INTO search_docs VALUES ('d1', 'briefing_bullet', 'm1', 'Pub', 'Subj', 'Text', '2026-06-01', 1000, '')"
    )
    conn.execute("INSERT INTO search_embeddings VALUES ('d1', 'offline-ngram-v1', 4, ?)", (vec,))
    conn.commit()
    conn.close()

    store = InventoryStore(directory)
    try:
        assert store.connection.execute("PRAGMA user_version").fetchone()[0] == 4
        pk_cols = {
            row[1]
            for row in store.connection.execute("PRAGMA table_info(search_embeddings)")
            if row[5] > 0
        }
        assert pk_cols == {"doc_id", "model"}
        # Existing v2 row preserved, and a second model can now be inserted for the same doc_id
        store.connection.execute(
            "INSERT INTO search_embeddings VALUES ('d1', 'text-embedding-3-small', 4, ?)", (vec,)
        )
        store.connection.commit()
        assert HybridSearchIndex(store).stored_embedding_models() == {
            "offline-ngram-v1": 1,
            "text-embedding-3-small": 1,
        }
    finally:
        store.close()


def test_schema_v3_migrates_to_v4_and_prunes_old_traces(tmp_path):
    from newsletter_agent.telemetry import TraceRecord, summarize_trace_rows

    directory = tmp_path / "inventory"
    directory.mkdir()
    db_path = directory / DATABASE_NAME
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE metadata (id TEXT PRIMARY KEY, internal_date INTEGER NOT NULL, record TEXT NOT NULL);
        CREATE TABLE classifications (key TEXT PRIMARY KEY, message_id TEXT NOT NULL, result TEXT NOT NULL);
        CREATE TABLE kv (name TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE search_docs (
            doc_id TEXT PRIMARY KEY, doc_type TEXT NOT NULL, message_id TEXT NOT NULL,
            publication TEXT NOT NULL, subject TEXT NOT NULL, text TEXT NOT NULL,
            received TEXT NOT NULL, internal_date INTEGER NOT NULL, briefing_date TEXT NOT NULL
        );
        CREATE VIRTUAL TABLE search_fts USING fts5(doc_id UNINDEXED, publication, subject, text);
        CREATE TABLE search_embeddings (
            doc_id TEXT NOT NULL, model TEXT NOT NULL, dims INTEGER NOT NULL, vector BLOB NOT NULL,
            PRIMARY KEY (doc_id, model)
        );
        PRAGMA user_version = 3;
    """)
    conn.execute("INSERT INTO metadata VALUES ('m3', 2000, '{\"id\": \"m3\", \"internal_date\": 2000}')")
    conn.commit()
    conn.close()

    store = InventoryStore(directory)
    try:
        assert store.connection.execute("PRAGMA user_version").fetchone()[0] == 4
        assert "m3" in store.metadata

        old_trace = TraceRecord(
            trace_id="tr_old",
            created_at="2020-01-01T00:00:00.000+00:00",
            workflow="chat", mode="live", status="ok", model="gpt-6-luna",
            ttft_ms=120, total_ms=450, input_tokens=500, output_tokens=100, total_tokens=600,
            grounded=True, tools=[{"name": "search_briefings", "duration_ms": 15, "ok": True}],
        )
        new_trace = TraceRecord(
            trace_id="tr_new",
            created_at="2026-11-05T12:00:00.000+00:00",
            workflow="search", mode="live", status="ok", model="offline-ngram-v1",
            total_ms=12, grounded=None, tools=[{"name": "search:hybrid", "duration_ms": 12, "ok": True}],
        )
        store.insert_trace(old_trace.to_dict())
        store.insert_trace(new_trace.to_dict())

        listed = store.list_traces(limit=10)
        assert [t["trace_id"] for t in listed] == ["tr_new", "tr_old"]
        summary = summarize_trace_rows(listed)
        assert summary["count"] == 2 and summary["total_tokens"] == 600 and summary["estimated_cost_usd"] > 0.0
        assert summary["grounded_rate"] == 1.0

        # Prune older than 30 days from NOW_MS (2026-11-06) removes tr_old but keeps tr_new
        store.prune(NOW_MS, retention_days=30)
        remaining = store.list_traces(limit=10)
        assert [t["trace_id"] for t in remaining] == ["tr_new"]
    finally:
        store.close()


def test_store_prune_removes_expired_search_documents(tmp_path):
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        old = SearchDocument(
            doc_id="bullet:old:0", doc_type="briefing_bullet", message_id="old",
            publication="Old News", subject="Ancient", text="Ancient archived bullet",
            received="2024-01-01", internal_date=NOW_MS - 400 * DAY_MS, briefing_date="2024-01-01",
        )
        fresh = sample_docs()[0]
        index.upsert_documents([old, fresh], embedder=OfflineEmbedder())
        assert index.count_documents() == 2

        store.prune(NOW_MS, retention_days=180)
        assert index.count_documents() == 1
        assert store.connection.execute("SELECT COUNT(*) FROM search_fts").fetchone()[0] == 1
        assert store.connection.execute("SELECT COUNT(*) FROM search_embeddings").fetchone()[0] == 1
        assert index.search("Ancient archived", mode="hybrid", now_ms=NOW_MS) == []
        assert index.search("river otters", mode="hybrid", now_ms=NOW_MS)[0].doc_id == fresh.doc_id
    finally:
        store.close()


def test_extractors_only_index_privacy_safe_fields():
    report = {
        "publications_observed": [{"group_key": "list:a", "name": "Byte Garden"}],
        "publications_provisional": [],
        "messages": [
            {
                "message_id": "m1", "group_key": "list:a", "classification": "editorial_newsletter",
                "publication_name": "Byte Garden", "subject": "Issue #1", "received": "2026-06-01",
                "internal_date": NOW_MS, "body": "SECRET BODY MUST NOT BE INDEXED",
            },
            {
                "message_id": "p1", "group_key": "sender:friend", "classification": "personal_or_other",
                "publication_name": None, "subject": "Private dinner", "received": "2026-06-01",
                "internal_date": NOW_MS,
            },
        ],
    }
    docs = extract_inventory_documents(report)
    assert len(docs) == 1
    assert docs[0].message_id == "m1"
    assert "SECRET BODY" not in docs[0].text

    briefing = {
        "generated_at": "2026-06-01T08:00:00+00:00",
        "window_end_ms": NOW_MS,
        "sections": [
            {
                "publication": "Byte Garden",
                "issues": [{"message_id": "m1", "subject": "Issue #1", "received": "2026-06-01",
                            "internal_date": NOW_MS, "bullets": ["Fact-checked summary bullet."]}],
            }
        ],
        "top_stories": [
            {
                "headline": "Big open-source release",
                "publications": ["Byte Garden"],
                "bullets": [{"source_message_id": "m1", "text": "Fact-checked summary bullet."}],
            }
        ],
    }
    b_docs = extract_briefing_documents(briefing)
    assert {d.doc_type for d in b_docs} == {"briefing_bullet", "top_story"}


def test_demo_pipeline_never_writes_raw_email_body_to_search_index_or_db(tmp_path):
    import asyncio
    import base64

    from newsletter_agent import config
    from newsletter_agent.briefing import run_briefing
    from newsletter_agent.demo import OfflineModel, build_demo_mailbox, demo_gmail_client
    from newsletter_agent.inventory import run_inventory
    from newsletter_agent.scan import InventoryOptions

    sentinel = "RAW_BODY_SENTINEL_NEVER_ON_DISK_987654321"
    moment = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    mailbox = build_demo_mailbox(moment)
    injected = False
    for msg in mailbox.messages_by_id.values():
        parts = msg.get("payload", {}).get("parts") or []
        if parts and parts[0].get("body", {}).get("data"):
            raw = base64.urlsafe_b64decode(parts[0]["body"]["data"] + "===").decode("utf-8")
            updated = raw + f"\n\nSecond paragraph secret token: {sentinel}"
            parts[0]["body"]["data"] = base64.urlsafe_b64encode(updated.encode("utf-8")).decode("ascii")
            injected = True
            break
    assert injected is True

    inv_dir = tmp_path / "inventory"
    brief_dir = tmp_path / "briefings"
    brief_dir.mkdir(mode=0o700, parents=True)

    async def run():
        store = InventoryStore(inv_dir)
        briefing_store = InventoryStore(inv_dir, checkpoint_name="briefing_checkpoint.json")
        model = OfflineModel()
        try:
            async with demo_gmail_client(mailbox) as gmail:
                await run_inventory(
                    gmail, InventoryOptions(days=90, approved=True, quiet=True),
                    store, openai_factory=lambda: model, now=moment, demo=True,
                )
                await run_briefing(
                    gmail, briefing_store, dict(config.DEFAULT_CONFIG["briefing"]), brief_dir,
                    openai_factory=lambda: model, approved=True, now=moment, demo=True, remember=False,
                )
        finally:
            briefing_store.close()
            store.close()

    asyncio.run(run())
    for suffix in ("", "-wal"):
        db_file = inv_dir / f"{DATABASE_NAME}{suffix}"
        if db_file.exists():
            assert sentinel.encode("utf-8") not in db_file.read_bytes()


def test_cli_search_command_json_and_empty_index(tmp_path, capsys):
    # Empty home returns exit code 1 with guidance
    assert cli.main(["search", "otters"]) == 1
    assert "No indexed briefings" in capsys.readouterr().out

    # Index sample docs and query via CLI --json
    store = InventoryStore()
    try:
        HybridSearchIndex(store).upsert_documents(sample_docs(), embedder=OfflineEmbedder())
    finally:
        store.close()

    assert cli.main(["search", "river otters", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "hybrid"
    assert payload["results"][0]["doc_id"] == "bullet:m1:0"

    assert cli.main(["search", "river otters", "--days", "0"]) == 1
    assert "--days must be at least 1" in capsys.readouterr().err


def test_opt_in_search_embedder_config_and_resolvers(tmp_path):
    from newsletter_agent import config
    from newsletter_agent.search import resolve_embedder, resolve_query_embedder

    # Default is strictly offline
    settings = config.load_config()
    assert settings["search"]["embedder"] == "offline"
    assert isinstance(resolve_embedder(allow_remote=True, client_factory=lambda: object()), OfflineEmbedder)

    # Opt-in to openai persists across save/load, but still never runs when allow_remote=False
    settings["search"]["embedder"] = "openai"
    config.save_config(settings)
    assert config.load_config()["search"]["embedder"] == "openai"
    assert isinstance(resolve_embedder(allow_remote=False, client_factory=lambda: object()), OfflineEmbedder)

    resolved = resolve_embedder(allow_remote=True, client_factory=lambda: object())
    assert isinstance(resolved, OpenAIEmbedder)
    assert resolved.model_name == EMBEDDING_MODEL

    # Query embedder stays offline until OpenAI vectors are actually present in the index
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        index.upsert_documents(sample_docs()[:1], embedder=OfflineEmbedder())
        assert isinstance(resolve_query_embedder(index, client_factory=lambda: object()), OfflineEmbedder)

        vec = pack_vector([1.0, 0.0, 0.0, 0.0])
        store.connection.execute(
            "INSERT INTO search_embeddings VALUES ('bullet:m1:0', ?, 4, ?)", (EMBEDDING_MODEL, vec),
        )
        store.connection.commit()
        assert isinstance(resolve_query_embedder(index, client_factory=lambda: object()), OpenAIEmbedder)

        # Verify model index exists on search_embeddings
        indexes = {
            row[0]
            for row in store.connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'search_embeddings'"
            )
        }
        assert "search_embeddings_by_model" in indexes
    finally:
        store.close()

    # Invalid embedder value is rejected on load
    (config.app_home() / "config.toml").write_text('[search]\nembedder = "bogus"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="search.embedder"):
        config.load_config()


