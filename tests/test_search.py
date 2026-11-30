"""Hybrid semantic search: SQLite FTS5 + dense vectors + Reciprocal Rank Fusion."""

import json
import math
import sqlite3
from datetime import UTC, datetime

import httpx
import openai
import pytest

from newsletter_agent import cli, config, search
from newsletter_agent.search import (
    DAY_MS,
    EMBEDDING_DIMS,
    EMBEDDING_MODEL,
    OFFLINE_EMBEDDING_MODEL,
    HybridSearchIndex,
    OfflineEmbedder,
    OpenAIEmbedder,
    SearchDocument,
    SearchService,
    cosine_similarity,
    ensure_index_built,
    extract_briefing_documents,
    extract_inventory_documents,
    pack_vector,
    resolve_embedder,
    resolve_query_embedder,
    sanitize_fts_query,
    unpack_vector,
    update_index,
    update_index_safely,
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
                "bullets": [{"bullet_id": "b1", "message_id": "m1", "text": "Fact-checked summary bullet."}],
            }
        ],
    }
    b_docs = extract_briefing_documents(briefing)
    assert {d.doc_type for d in b_docs} == {"briefing_bullet", "top_story"}
    assert next(d for d in b_docs if d.doc_type == "top_story").message_id == "m1"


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
    store = InventoryStore(inv_dir)
    try:
        # Top stories built by the real briefing team keep the IDs of the issues they came from.
        story_sources = [row[0] for row in store.connection.execute(
            "SELECT message_id FROM search_docs WHERE doc_type = 'top_story'")]
        assert story_sources and all(story_sources)
    finally:
        store.close()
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
    assert "--days must be between 1 and 3650" in capsys.readouterr().err
    assert cli.main(["search", "river otters", "--days", "99999999999999"]) == 1
    assert "--days must be between 1 and 3650" in capsys.readouterr().err
    assert cli.main(["search"]) == 1
    assert "--reindex" in capsys.readouterr().err


def test_an_unknown_embedder_setting_is_rejected():
    assert config.load_config()["search"]["embedder"] == "offline"
    config.app_home().mkdir(parents=True, exist_ok=True)
    (config.app_home() / "config.toml").write_text('[search]\nembedder = "bogus"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="search.embedder"):
        config.load_config()




# --- The index as a rebuildable cache ---------------------------------------------

class CountingEmbedder(OfflineEmbedder):
    def __init__(self):
        super().__init__()
        self.embedded: list[str] = []

    def embed(self, texts):
        self.embedded += texts
        return super().embed(texts)


class FakeRemoteEmbedder:
    """Stands in for the OpenAI model: its own name, tiny vectors, a token count."""

    model_name = EMBEDDING_MODEL
    dimensions = 4

    def __init__(self):
        self.usage = {"calls": 0, "total_tokens": 0}

    def embed(self, texts):
        self.usage["calls"] += 1
        self.usage["total_tokens"] += 10 * len(texts)
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


def write_statements(connection):
    seen: list[str] = []
    connection.set_trace_callback(
        lambda sql: seen.append(sql) if sql.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE")) else None)
    return seen


def briefing_with(bullets_by_message: dict[str, list[str]], stories: list[str], day: str = "2026-06-01") -> dict:
    return {
        "generated_at": f"{day}T08:00:00+00:00", "window_end_ms": NOW_MS,
        "sections": [{"publication": "Byte Garden", "issues": [
            {"message_id": message_id, "subject": f"Issue {message_id}", "received": day,
             "internal_date": NOW_MS, "bullets": bullets}
            for message_id, bullets in bullets_by_message.items()]}],
        "top_stories": [{"headline": headline, "publications": ["Byte Garden"],
                         "bullets": [{"bullet_id": "b1", "message_id": "m1", "text": "Detail."}]}
                        for headline in stories],
    }


def test_unchanged_entries_are_skipped_and_changed_ones_are_replaced_by_row(tmp_path):
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        embedder = CountingEmbedder()
        docs = sample_docs()
        assert index.upsert_documents(docs, embedder=embedder) == 3
        assert len(embedder.embedded) == 3

        # Nothing changed: no row is written and nothing is embedded again.
        writes = write_statements(store.connection)
        assert index.upsert_documents(docs, embedder=embedder) == 0
        assert writes == [] and len(embedder.embedded) == 3

        # One entry changed: only that row is rewritten, found by row number (no scan of the text table).
        changed = SearchDocument(**{**docs[0].__dict__, "text": "Beavers were counted instead this year."})
        assert index.upsert_documents([changed, *docs[1:]], embedder=embedder) == 1
        store.connection.set_trace_callback(None)
        assert len(embedder.embedded) == 4
        fts_deletes = [sql for sql in writes if sql.startswith("DELETE FROM search_fts")]
        assert len(fts_deletes) == 1 and fts_deletes[0].startswith("DELETE FROM search_fts WHERE rowid = ")
        assert index.count_documents() == 3
        assert store.connection.execute("SELECT COUNT(*) FROM search_fts").fetchone()[0] == 3
        assert store.connection.execute("SELECT COUNT(*) FROM search_embeddings").fetchone()[0] == 3
        assert index.search("beavers", mode="lexical", now_ms=NOW_MS)[0].doc_id == "bullet:m1:0"
        assert index.search("volunteers cleanup", mode="lexical", now_ms=NOW_MS) == []
    finally:
        store.close()


def test_a_rerun_briefing_replaces_its_old_bullets_and_stories(tmp_path):
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        index.index_briefing(briefing_with({"m1": ["First.", "Second.", "Third."], "m2": ["Other."]},
                                           ["Story one", "Story two"]), embedder=OfflineEmbedder())
        yesterday = briefing_with({"m9": ["Older bullet."]}, ["Older story"], day="2026-05-31")
        index.index_briefing(yesterday, embedder=OfflineEmbedder())
        assert index.count_documents() == 8

        update = index.index_briefing(briefing_with({"m1": ["First."]}, ["Story one"]), embedder=OfflineEmbedder())
        assert update.removed == 3 and update.written == 0
        ids = {row[0] for row in store.connection.execute("SELECT doc_id FROM search_docs")}
        # m1 lost two bullets and the day lost a story; m2 (not in this run) and yesterday are untouched.
        assert ids == {"bullet:m1:0", "bullet:m2:0", "story:2026-06-01:0", "bullet:m9:0", "story:2026-05-31:0"}
        assert store.connection.execute("SELECT COUNT(*) FROM search_fts").fetchone()[0] == 5
        assert store.connection.execute("SELECT COUNT(*) FROM search_embeddings").fetchone()[0] == 5
    finally:
        store.close()


def test_searching_never_writes_to_the_database(tmp_path):
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        index.upsert_documents(sample_docs())  # Indexed for keywords, no vectors yet.
        before = store.connection.total_changes
        assert index.search("river otters", mode="hybrid", now_ms=NOW_MS)[0].doc_id == "bullet:m1:0"
        assert index.search("monetary policy", mode="vector", now_ms=NOW_MS) == []
        assert store.connection.total_changes == before
        assert store.connection.execute("SELECT COUNT(*) FROM search_embeddings").fetchone()[0] == 0

        service = SearchService(store.database_path)
        assert service.count_documents() == 3
        assert service.search("river otters", now_ms=NOW_MS)[0].doc_id == "bullet:m1:0"
        connection = service._open()
        try:
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                connection.execute("DELETE FROM search_docs")
        finally:
            connection.close()
    finally:
        store.close()
    assert SearchService(tmp_path / "missing" / DATABASE_NAME).count_documents() == 0


def test_the_index_holds_one_embedding_model_and_never_mixes_two(tmp_path):
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        docs = sample_docs()
        index.upsert_documents(docs[:2], embedder=OfflineEmbedder())
        assert index.stored_embedding_models() == {OFFLINE_EMBEDDING_MODEL: 2}

        # Switching model drops the old vectors and embeds every entry with the new one.
        remote = FakeRemoteEmbedder()
        index.upsert_documents(docs, embedder=remote)
        assert index.stored_embedding_models() == {EMBEDDING_MODEL: 3}
        assert remote.usage["total_tokens"] == 30
        assert len(index.search("anything at all", mode="vector", embedder=remote, now_ms=NOW_MS)) == 3

        # A query embedded with a different model is not compared with these vectors.
        assert index.search("river otters", mode="vector", embedder=OfflineEmbedder(), now_ms=NOW_MS) == []
        keyword_only = index.search("river otters", mode="hybrid", embedder=OfflineEmbedder(), now_ms=NOW_MS)
        assert keyword_only[0].doc_id == "bullet:m1:0" and keyword_only[0].vector_rank is None
    finally:
        store.close()


def test_accented_and_non_latin_text_is_searchable(tmp_path):
    assert sanitize_fts_query("café résumé") == '"café" OR "résumé"'
    assert sanitize_fts_query("東京の天気") == '"東京の天気"'
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        docs = [
            SearchDocument("bullet:u1:0", "briefing_bullet", "u1", "Le Monde du Café", "Café culture in Zürich",
                           "Zürich cafés are serving more filter coffee.", "2026-06-01", NOW_MS),
            SearchDocument("bullet:u2:0", "briefing_bullet", "u2", "Tokyo Weekly", "東京の天気",
                           "今週 東京 は 晴れ です", "2026-06-01", NOW_MS),
        ]
        index.upsert_documents(docs, embedder=OfflineEmbedder())
        for query in ("café", "cafe", "Zürich", "zurich"):
            assert index.search(query, mode="lexical", now_ms=NOW_MS)[0].doc_id == "bullet:u1:0", query
        assert index.search("東京", mode="lexical", now_ms=NOW_MS)[0].doc_id == "bullet:u2:0"
        assert index.search("東京の天気", mode="hybrid", now_ms=NOW_MS)[0].doc_id == "bullet:u2:0"
        # The offline embedder folds accents too, so the vector half agrees with the keyword half.
        accented, plain = OfflineEmbedder().embed(["Café Zürich", "cafe zurich"])
        assert math.isclose(cosine_similarity(accented, plain), 1.0, rel_tol=1e-6)
    finally:
        store.close()


@pytest.mark.parametrize("query", ["zzqx vvkpw", "blorptastic fizzwhomp", "medieval castle architecture"])
def test_a_query_about_nothing_in_the_index_returns_nothing(tmp_path, query):
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        index.upsert_documents(sample_docs(), embedder=OfflineEmbedder())
        assert index.search(query, mode="hybrid", now_ms=NOW_MS) == []
        assert index.search("central bank monetary policy cpi", mode="hybrid", now_ms=NOW_MS)[0].doc_id == "bullet:m2:0"
    finally:
        store.close()


def test_filters_reject_out_of_range_days_and_treat_wildcards_as_text(tmp_path):
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        index.upsert_documents(sample_docs(), embedder=OfflineEmbedder())
        for days in (0, -3, 3651, 10**13):
            with pytest.raises(ValueError, match="between 1 and 3650"):
                index.search("otters", days=days, now_ms=NOW_MS)
        assert index.search("otters rates editor", publication="%", mode="lexical", now_ms=NOW_MS) == []
        assert index.search("otters rates editor", publication="_", mode="lexical", now_ms=NOW_MS) == []
        assert len(index.search("otters rates editor", publication="field notes", mode="lexical", now_ms=NOW_MS)) == 1
    finally:
        store.close()


# --- Embedder choice ------------------------------------------------------------------

def choose_openai_embedder():
    settings = config.load_config()
    settings["search"]["embedder"] = "openai"
    config.save_config(settings)


def test_the_openai_embedder_is_given_the_blocking_client(monkeypatch):
    """The async client would hand embed() a coroutine: every index update and search then failed."""
    assert isinstance(resolve_embedder(allow_remote=True), OfflineEmbedder)  # Default: offline, no key needed.
    choose_openai_embedder()
    assert isinstance(resolve_embedder(allow_remote=True), OfflineEmbedder)  # Chosen, but there is no key.

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert resolve_embedder(allow_remote=False) is None  # May not call OpenAI now: leave vectors alone.
    embedder = resolve_embedder(allow_remote=True)
    assert isinstance(embedder, OpenAIEmbedder) and embedder.model_name == EMBEDDING_MODEL
    assert isinstance(embedder._client, openai.OpenAI) and not isinstance(embedder._client, openai.AsyncOpenAI)

    def fake_api(request):
        count = len(json.loads(request.content)["input"])
        return httpx.Response(200, json={
            "object": "list", "model": EMBEDDING_MODEL, "usage": {"prompt_tokens": 3, "total_tokens": 3},
            "data": [{"object": "embedding", "index": i, "embedding": [1.0] + [0.0] * (EMBEDDING_DIMS - 1)}
                     for i in range(count)]})

    embedder._client = embedder._client.with_options(http_client=httpx.Client(transport=httpx.MockTransport(fake_api)))
    assert len(embedder.embed(["hello"])[0]) == EMBEDDING_DIMS


def test_query_embedder_follows_the_index_and_falls_back_to_keywords(tmp_path, monkeypatch):
    store = InventoryStore(tmp_path / "inventory")
    try:
        index = HybridSearchIndex(store)
        index.upsert_documents(sample_docs(), embedder=OfflineEmbedder())
        assert isinstance(resolve_query_embedder(index), OfflineEmbedder)

        index.embed_missing(FakeRemoteEmbedder())
        service = SearchService(store.database_path, client_factory=lambda: object())
        # The index holds OpenAI vectors, but OpenAI is not the chosen embedder: keywords only.
        assert resolve_query_embedder(index, client_factory=lambda: object()) is None
        hits = service.search("river otters", now_ms=NOW_MS)
        assert hits[0].doc_id == "bullet:m1:0" and hits[0].vector_rank is None
        assert service.search("river otters", mode="vector", now_ms=NOW_MS) == []

        choose_openai_embedder()
        assert resolve_query_embedder(index, allow_remote=False, client_factory=lambda: object()) is None
        assert isinstance(resolve_query_embedder(index, client_factory=lambda: object()), OpenAIEmbedder)
    finally:
        store.close()


def test_entries_indexed_while_openai_is_off_limits_are_embedded_by_the_next_allowed_run(tmp_path, monkeypatch):
    choose_openai_embedder()
    remote = FakeRemoteEmbedder()
    monkeypatch.setattr(search, "OpenAIEmbedder", lambda client: remote)
    report = {"publications_observed": [], "publications_provisional": [], "messages": [
        {"message_id": f"m{i}", "group_key": "list:a", "classification": "editorial_newsletter",
         "publication_name": "Byte Garden", "subject": f"Issue {i}", "received": "2026-06-01",
         "internal_date": NOW_MS} for i in range(3)]}
    store = InventoryStore(tmp_path / "inventory")
    try:
        # A preflight or demo run: entries become keyword-searchable, no OpenAI call is made.
        first = update_index(store, report=report, allow_remote=False, client_factory=lambda: object())
        assert (first.written, first.embedded, remote.usage["calls"]) == (3, 0, 0)
        assert HybridSearchIndex(store).search("issue", mode="lexical", now_ms=NOW_MS)

        second = update_index(store, report=report, allow_remote=True, client_factory=lambda: object())
        assert (second.written, second.embedded, second.embedding_tokens) == (0, 3, 30)
        third = update_index(store, report=report, allow_remote=True, client_factory=lambda: object())
        assert (third.written, third.embedded) == (0, 0) and remote.usage["calls"] == 1  # Nothing new to buy.
    finally:
        store.close()


# --- A failing index never fails a run ---------------------------------------------

class BrokenEmbedder:
    model_name = "broken"
    dimensions = 4

    def embed(self, texts):
        raise RuntimeError("Subject: private text that must not be printed")


def run_demo_inventory_and_briefing(inventory_dir, briefings_dir, moment, *, quiet, remember=False):
    import asyncio

    from newsletter_agent.briefing import run_briefing
    from newsletter_agent.demo import OfflineModel, build_demo_mailbox, demo_gmail_client
    from newsletter_agent.inventory import run_inventory
    from newsletter_agent.scan import InventoryOptions

    async def run():
        mailbox, model = build_demo_mailbox(moment), OfflineModel()
        store = InventoryStore(inventory_dir)
        briefing_store = InventoryStore(inventory_dir, checkpoint_name="briefing_checkpoint.json")
        try:
            async with demo_gmail_client(mailbox) as gmail:
                report = await run_inventory(gmail, InventoryOptions(days=90, approved=True, quiet=quiet), store,
                                             openai_factory=lambda: model, now=moment, demo=True)
                briefing = await run_briefing(gmail, briefing_store, dict(config.DEFAULT_CONFIG["briefing"]),
                                              briefings_dir, openai_factory=lambda: model, approved=True,
                                              now=moment, demo=True, remember=remember)
            return report, briefing
        finally:
            briefing_store.close()
            store.close()

    return asyncio.run(run())


def test_a_failing_search_index_never_loses_the_report_or_the_briefing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(search, "resolve_embedder", lambda **kwargs: BrokenEmbedder())
    moment = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    inventory_dir, briefings_dir = tmp_path / "inventory", tmp_path / "briefings"
    briefings_dir.mkdir()

    report, briefing = run_demo_inventory_and_briefing(inventory_dir, briefings_dir, moment, quiet=False,
                                                       remember=True)
    assert report["run"]["status"] == "complete" and briefing["counts"]["summarized"] > 0
    saved = sorted(path.suffix for path in (inventory_dir / "reports").glob("inventory-*"))
    assert saved == [".html", ".json", ".md"]
    assert (briefings_dir / "2026-06-01.json").exists()
    # The briefing still counts as done, so the next one does not repeat this window.
    assert json.loads((briefings_dir / "briefing_state.json").read_text())["last_success_end_ms"] > 0

    errors = capsys.readouterr().err
    assert "Search index not updated (RuntimeError)" in errors and "--reindex" in errors
    assert "private text" not in errors

    # The entries themselves were saved before the failure, so keyword search still works.
    store = InventoryStore(inventory_dir)
    try:
        assert update_index_safely(store, report=report) is None
        assert HybridSearchIndex(store).search("river otters", mode="lexical", now_ms=NOW_MS)
    finally:
        store.close()


# --- Upgrades and rebuilding from saved files -----------------------------------------

V3_SCHEMA = """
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
"""


def test_upgrading_keeps_the_caches_and_rebuilds_the_search_index_from_saved_files(capsys):
    moment = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_demo_inventory_and_briefing(config.inventory_dir(), config.briefings_dir(), moment, quiet=False)
    capsys.readouterr()
    database = config.inventory_dir() / DATABASE_NAME
    store = InventoryStore()
    expected = HybridSearchIndex(store).count_documents()
    cached_messages = len(store.metadata)
    store.close()
    assert expected > 100 and cached_messages > 100

    # Put the database back into the previous version's layout, with one old-style search row.
    conn = sqlite3.connect(database)
    for table in ("search_fts", "search_embeddings", "search_docs"):
        conn.execute(f"DROP TABLE {table}")
    conn.execute("DELETE FROM kv WHERE name LIKE 'search_%'")
    conn.executescript(V3_SCHEMA.split("CREATE TABLE kv (name TEXT PRIMARY KEY, value TEXT NOT NULL);")[1])
    conn.execute("INSERT INTO search_docs VALUES ('old', 'briefing_bullet', 'm', 'P', 'S', 'gone', '', 1, '')")
    conn.commit()
    conn.close()

    store = InventoryStore()
    try:
        assert store.connection.execute("PRAGMA user_version").fetchone()[0] == 4
        assert len(store.metadata) == cached_messages  # Caches that cost Gmail reads and model calls are kept.
        index = HybridSearchIndex(store)
        assert index.count_documents() == 0  # The old search rows are dropped, not converted...
        ensure_index_built(store)
        assert index.count_documents() == expected  # ...and come back from the saved report and briefing.
        assert ensure_index_built(store).written == 0
    finally:
        store.close()

    # `search --reindex` does the same on demand, and the next search finds vectors again.
    assert cli.main(["search", "--reindex"]) == 0
    assert f"Search index rebuilt: {expected} entries" in capsys.readouterr().out
    assert cli.main(["search", "central bank monetary policy cpi", "--json"]) == 0
    results = json.loads(capsys.readouterr().out)["results"]
    assert results and results[0]["publication"] == "The Quiet Ledger" and results[0]["vector_score"]


def test_a_store_outside_the_normal_folder_never_pulls_in_your_saved_files(tmp_path, capsys):
    moment = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_demo_inventory_and_briefing(config.inventory_dir(), config.briefings_dir(), moment, quiet=False)
    capsys.readouterr()
    store = InventoryStore(tmp_path / "elsewhere")  # A demo or test folder.
    try:
        ensure_index_built(store)
        assert HybridSearchIndex(store).count_documents() == 0
    finally:
        store.close()


def test_schema_v1_migrates_cleanly_without_losing_data(tmp_path):
    directory = tmp_path / "inventory"
    directory.mkdir()
    conn = sqlite3.connect(directory / DATABASE_NAME)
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
        index = HybridSearchIndex(store)
        assert index.upsert_documents(sample_docs()[:1], embedder=OfflineEmbedder()) == 1
        assert index.count_documents() == 1
    finally:
        store.close()


def test_a_demo_store_does_not_create_your_data_folder(tmp_path):
    store = InventoryStore(tmp_path / "demo-inventory")
    try:
        update_index(store, report={"publications_observed": [], "publications_provisional": [], "messages": []})
    finally:
        store.close()
    assert not config.app_home().exists()


def test_reindex_reports_an_embedding_failure_without_its_text(monkeypatch, capsys):
    moment = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_demo_inventory_and_briefing(config.inventory_dir(), config.briefings_dir(), moment, quiet=False)
    monkeypatch.setattr(search, "resolve_embedder", lambda **kwargs: BrokenEmbedder())
    capsys.readouterr()
    assert cli.main(["search", "--reindex"]) == 1
    errors = capsys.readouterr().err
    assert "embedding failed (RuntimeError)" in errors and "private text" not in errors
    # A plain search still answers from keywords, with a one-line note.
    assert cli.main(["search", "river otters", "--mode", "lexical", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["results"][0]["publication"] == "Field Notes Daily"
    assert "Search index not updated (RuntimeError)" in captured.err


# --- Review findings on the first version of this change ----------------------------

def save_report_file(name: str, subjects: list[str]) -> None:
    reports = config.inventory_dir() / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    report = {"publications_observed": [], "publications_provisional": [], "messages": [
        {"message_id": f"{name}-{i}", "group_key": "list:a", "classification": "editorial_newsletter",
         "publication_name": "Byte Garden", "subject": subject, "received": "2026-06-01",
         "internal_date": NOW_MS} for i, subject in enumerate(subjects)]}
    (reports / f"inventory-{name}.json").write_text(json.dumps(report), encoding="utf-8")


def test_rebuilding_uses_every_saved_inventory_report_not_only_the_newest(capsys):
    # A long inventory, then a short one: the live index keeps both, so a rebuild must too.
    save_report_file("20260601T000000000000Z", ["Old long-window issue", "Another old issue"])
    save_report_file("20260602T000000000000Z", ["Recent short-window issue"])
    assert cli.main(["search", "--reindex"]) == 0
    assert "Search index rebuilt: 3 entries" in capsys.readouterr().out
    assert cli.main(["search", "old", "--mode", "lexical", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["results"]) == 2


def test_search_json_output_stays_valid_json_when_entries_get_embedded(monkeypatch, capsys):
    choose_openai_embedder()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(search, "OpenAIEmbedder", lambda client: FakeRemoteEmbedder())
    monkeypatch.setattr(search, "_openai_embedder", lambda factory: FakeRemoteEmbedder())
    store = InventoryStore()
    try:
        # Indexed while OpenAI was off limits (a preflight): waiting to be embedded.
        update_index(store, report={"publications_observed": [], "publications_provisional": [], "messages": [
            {"message_id": "m1", "group_key": "list:a", "classification": "editorial_newsletter",
             "publication_name": "Byte Garden", "subject": "Issue one", "received": "2026-06-01",
             "internal_date": NOW_MS}]}, allow_remote=False)
    finally:
        store.close()
    capsys.readouterr()
    assert cli.main(["search", "issue", "--json"]) == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out)["results"]  # stdout is only the JSON...
    assert "embedded with OpenAI" in captured.err  # ...and the progress note went to stderr.


def test_chat_and_workbench_start_with_offline_vectors_after_an_upgrade(monkeypatch):
    """After the schema upgrade the rebuilt entries have no vectors; the read-only search never adds them."""
    moment = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    run_demo_inventory_and_briefing(config.inventory_dir(), config.briefings_dir(), moment, quiet=False)
    database = config.inventory_dir() / DATABASE_NAME
    conn = sqlite3.connect(database)
    conn.execute("DELETE FROM search_embeddings")
    conn.execute("DELETE FROM kv WHERE name = 'search_embedding_model'")
    conn.commit()
    conn.close()

    store = InventoryStore()
    try:
        search.prepare_index(store)
    finally:
        store.close()
    hits = SearchService(database).search("central bank monetary policy cpi", now_ms=int(moment.timestamp() * 1000))
    assert hits and hits[0].publication == "The Quiet Ledger" and hits[0].vector_rank is not None
