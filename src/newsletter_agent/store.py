"""Private storage: caches, checkpoints, and reports, all owner-only.

Caches and checkpoints live in one SQLite database, inventory/newsletter.db:

    metadata         message ID -> header record (never bodies)
    classifications  cache key  -> model label, name, confidence, rationale
    kv               checkpoint name -> saved run state

`store.metadata` and `store.classifications` behave like dicts. Writes become
durable when the matching save_*() method commits, which the scan and the
classifier do after every page and every batch, so an interruption loses at
most one page or batch. Reports stay as separate JSON/Markdown/HTML files.

Version 0.1 kept the caches in JSON files. They are imported once, then
renamed to *.migrated and kept as a backup.
"""

import hashlib
import json
import os
import secrets
import sqlite3
import sys
import uuid
from collections.abc import Iterator, MutableMapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

from . import config

DATABASE_NAME = "newsletter.db"
SCHEMA_VERSION = 4
LEGACY_JSON_FILES = ("metadata_cache.json", "classification_cache.json", "checkpoint.json",
                     "briefing_checkpoint.json")
# A checkpoint's listing query reaches one day past its window, so keep two days of margin.
RETENTION_MARGIN_MS = 2 * 86_400_000
BUSY_TIMEOUT_SECONDS = 30
TABLES = ("metadata", "classifications", "kv")
SEARCH_TABLES = ("search_docs", "search_fts", "search_embeddings")
OPS_TABLES = ("traces", "user_overrides", "user_feedback")
EXPORT_SALT_NAME = "feedback_export_salt"
# Feedback context is an allow-list. These values are fixed words, so they are safe to export as they are.
OPERATIONAL_CONTEXT_VALUES: dict[str, frozenset[str]] = {
    "mode": frozenset({"demo", "live", "hybrid", "lexical", "vector"}),
    "tools": frozenset({
        "get_inventory_overview", "list_publications", "search_briefings", "summarize_newsletters"}),
    "category": frozenset({
        "editorial_newsletter", "promotional_subscription", "product_update", "transactional",
        "personal_or_other", "uncertain"}),
}
OPERATIONAL_CONTEXT_NUMBERS = ("grounded", "rank", "score", "received", "unread")
# These can identify a person or a sender. They are kept locally and replaced by tokens in an export.
IDENTIFYING_CONTEXT_KEYS = ("publication", "group_key", "sender", "subject", "query", "message_id", "doc_id", "note")
IN_USE = "Another newsletter-agent run is using this data. Try again when it finishes."

SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (
    id TEXT PRIMARY KEY,
    internal_date INTEGER NOT NULL,
    record TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS metadata_by_date ON metadata (internal_date);
CREATE TABLE IF NOT EXISTS classifications (
    key TEXT PRIMARY KEY,
    message_id TEXT NOT NULL,
    result TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS classifications_by_message ON classifications (message_id);
CREATE TABLE IF NOT EXISTS kv (
    name TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS search_docs (
    doc_id TEXT PRIMARY KEY,
    doc_type TEXT NOT NULL,
    message_id TEXT NOT NULL,
    publication TEXT NOT NULL,
    subject TEXT NOT NULL,
    text TEXT NOT NULL,
    received TEXT NOT NULL,
    internal_date INTEGER NOT NULL,
    briefing_date TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS search_docs_by_date ON search_docs (internal_date);
CREATE INDEX IF NOT EXISTS search_docs_by_pub ON search_docs (publication);
CREATE VIRTUAL TABLE IF NOT EXISTS search_fts USING fts5(
    doc_id UNINDEXED,
    publication,
    subject,
    text,
    tokenize='porter unicode61'
);
CREATE TABLE IF NOT EXISTS search_embeddings (
    doc_id TEXT NOT NULL,
    model TEXT NOT NULL,
    dims INTEGER NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (doc_id, model)
);
CREATE INDEX IF NOT EXISTS search_embeddings_by_model ON search_embeddings (model);
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    workflow TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    model TEXT NOT NULL,
    ttft_ms INTEGER,
    total_ms INTEGER NOT NULL,
    approval_wait_ms INTEGER NOT NULL DEFAULT 0,
    model_calls INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
    cache_hits INTEGER NOT NULL DEFAULT 0,
    cache_misses INTEGER NOT NULL DEFAULT 0,
    grounded INTEGER,
    tools_json TEXT NOT NULL DEFAULT '[]',
    error_code TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS traces_by_created ON traces (created_at DESC);
CREATE TABLE IF NOT EXISTS user_overrides (
    group_key TEXT PRIMARY KEY,
    category TEXT,
    muted INTEGER NOT NULL DEFAULT 0,
    note TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS user_feedback (
    feedback_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    rating INTEGER NOT NULL,
    tag TEXT NOT NULL DEFAULT '',
    context_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS feedback_by_created ON user_feedback (created_at DESC);
"""


class SqliteCache(MutableMapping[str, dict]):
    """A dict-like view of one table. Values are JSON objects."""

    def __init__(self, connection: sqlite3.Connection, table: str, key_column: str, value_column: str,
                 extra_column: str, extra_value):
        self._connection = connection
        self._table, self._key, self._value = table, key_column, value_column
        self._extra_column, self._extra_value = extra_column, extra_value

    def __getitem__(self, key: str) -> dict:
        row = self._connection.execute(
            f"SELECT {self._value} FROM {self._table} WHERE {self._key} = ?", (key,),  # noqa: S608
        ).fetchone()
        if row is None:
            raise KeyError(key)
        return json.loads(row[0])

    def __setitem__(self, key: str, value: dict):
        self._connection.execute(
            f"INSERT OR REPLACE INTO {self._table} ({self._key}, {self._extra_column}, {self._value}) "  # noqa: S608
            "VALUES (?, ?, ?)",
            (key, self._extra_value(key, value), json.dumps(value, ensure_ascii=False, separators=(",", ":"))),
        )

    def __delitem__(self, key: str):
        cursor = self._connection.execute(
            f"DELETE FROM {self._table} WHERE {self._key} = ?", (key,),  # noqa: S608
        )
        if cursor.rowcount == 0:
            raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return self._connection.execute(
            f"SELECT 1 FROM {self._table} WHERE {self._key} = ?", (key,),  # noqa: S608
        ).fetchone() is not None

    def __iter__(self) -> Iterator[str]:
        keys = [
            row[0] for row in self._connection.execute(f"SELECT {self._key} FROM {self._table}")  # noqa: S608
        ]
        return iter(keys)

    def __len__(self) -> int:
        return self._connection.execute(f"SELECT COUNT(*) FROM {self._table}").fetchone()[0]  # noqa: S608


def _create_private_file(path: Path):
    """Create an empty owner-only file if it does not exist yet."""
    refusal = f"Refusing to use a symlink for private data: {path}"
    if path.is_symlink():
        raise ValueError(refusal)
    try:
        # O_NOFOLLOW also refuses a symlink swapped in after the check above (where the OS supports it).
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600))
    except OSError as error:
        if path.is_symlink():
            raise ValueError(refusal) from None
        raise ValueError(f"Could not create {path.name}: {error.strerror or error}") from None
    os.chmod(path, 0o600)


def sqlite_error_code(error: sqlite3.Error) -> int:
    """The primary SQLite result code (extended codes carry extra detail in the higher bits)."""
    return (getattr(error, "sqlite_errorcode", 0) or 0) & 0xFF


class FeedbackStore:
    """User overrides and feedback over one SQLite connection.

    `InventoryStore` uses it on the user's own database. The hosted demo gives every visitor a
    private in-memory copy, so one visitor never sees or undoes another's choices.
    """

    _connection: sqlite3.Connection

    # --- Human-in-the-loop overrides (v4) -------------------------------------------

    def list_overrides(self) -> dict[str, dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT group_key, category, muted, note, updated_at FROM user_overrides ORDER BY updated_at DESC"
        ).fetchall()
        return {
            row[0]: {
                "group_key": row[0],
                "category": row[1],
                "muted": bool(row[2]),
                "note": row[3],
                "updated_at": row[4],
            }
            for row in rows
        }

    def set_override(
        self,
        group_key: str,
        *,
        category: str | None = None,
        muted: bool = False,
        note: str = "",
    ) -> dict[str, Any] | None:
        key = group_key.strip()[:240]
        if not key:
            raise ValueError("group_key must not be empty.")
        clean_note = note.strip()[:240]
        if category is None and not muted and not clean_note:
            self.delete_override(key)
            return None
        updated_at = datetime.now(UTC).isoformat(timespec="seconds")
        self._connection.execute(
            """
            INSERT OR REPLACE INTO user_overrides (group_key, category, muted, note, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (key, category, int(bool(muted)), clean_note, updated_at),
        )
        self._connection.commit()
        return {
            "group_key": key,
            "category": category,
            "muted": bool(muted),
            "note": clean_note,
            "updated_at": updated_at,
        }

    def delete_override(self, group_key: str) -> bool:
        cursor = self._connection.execute(
            "DELETE FROM user_overrides WHERE group_key = ?", (group_key.strip()[:240],))
        self._connection.commit()
        return cursor.rowcount > 0

    # --- User feedback & anonymized eval export (v4) --------------------------------

    VALID_FEEDBACK_TARGETS = frozenset({"chat_turn", "search_hit", "briefing_bullet", "publication"})
    VALID_FEEDBACK_TAGS = frozenset({
        "", "helpful", "wrong_category", "unsupported_bullet", "poor_retrieval",
        "bad_tool_choice", "hallucination", "too_verbose", "missing_citation",
    })

    @staticmethod
    def _sanitize_feedback_context(context: dict[str, Any] | None) -> dict[str, Any]:
        """Keep only known fields. An unknown field is dropped, because it could hold email text."""
        if not isinstance(context, dict):
            return {}
        clean = FeedbackStore._operational_context(context)
        for key in IDENTIFYING_CONTEXT_KEYS:
            value = context.get(key)
            if isinstance(value, str) and value.strip():
                clean[key] = " ".join(value.split())[:200]
        return clean

    @staticmethod
    def _operational_context(context: dict[str, Any]) -> dict[str, Any]:
        """The fields that describe what the app did, never what an email or the user said."""
        clean: dict[str, Any] = {}
        for key, allowed in OPERATIONAL_CONTEXT_VALUES.items():
            value = context.get(key)
            if isinstance(value, str) and value in allowed:
                clean[key] = value
            elif isinstance(value, list):
                clean[key] = [item for item in value[:8] if isinstance(item, str) and item in allowed]
        for key in OPERATIONAL_CONTEXT_NUMBERS:
            if key in context and (context[key] is None or isinstance(context[key], (bool, int, float))):
                clean[key] = context[key]
        return clean

    def add_feedback(
        self,
        *,
        target_type: str,
        target_id: str,
        rating: int,
        tag: str = "",
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if target_type not in self.VALID_FEEDBACK_TARGETS:
            raise ValueError(f"target_type must be one of: {', '.join(sorted(self.VALID_FEEDBACK_TARGETS))}")
        tid = target_id.strip()[:160]
        if not tid:
            raise ValueError("target_id must not be empty.")
        if rating not in (1, -1):
            raise ValueError("rating must be 1 or -1.")
        clean_tag = tag.strip().lower()[:48]
        if clean_tag not in self.VALID_FEEDBACK_TAGS:
            raise ValueError(f"Unsupported feedback tag: {clean_tag}")
        clean_context = self._sanitize_feedback_context(context)
        feedback_id = f"fb_{uuid.uuid4().hex[:14]}"
        created_at = datetime.now(UTC).isoformat(timespec="seconds")
        self._connection.execute(
            """
            INSERT INTO user_feedback (feedback_id, created_at, target_type, target_id, rating, tag, context_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                feedback_id, created_at, target_type, tid, int(rating), clean_tag,
                json.dumps(clean_context, ensure_ascii=False, separators=(",", ":")),
            ),
        )
        self._connection.commit()
        return {
            "feedback_id": feedback_id,
            "created_at": created_at,
            "target_type": target_type,
            "target_id": tid,
            "rating": int(rating),
            "tag": clean_tag,
            "context": clean_context,
        }

    def list_feedback(self, limit: int = 100) -> list[dict[str, Any]]:
        capped = min(max(int(limit), 1), 500)
        rows = self._connection.execute(
            """
            SELECT feedback_id, created_at, target_type, target_id, rating, tag, context_json
            FROM user_feedback
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (capped,),
        ).fetchall()
        items: list[dict[str, Any]] = []
        for row in rows:
            try:
                ctx = json.loads(row[6] or "{}")
            except json.JSONDecodeError:
                ctx = {}
            items.append({
                "feedback_id": row[0],
                "created_at": row[1],
                "target_type": row[2],
                "target_id": row[3],
                "rating": int(row[4]),
                "tag": row[5],
                "context": ctx if isinstance(ctx, dict) else {},
            })
        return items

    def _export_salt(self) -> bytes:
        """A random secret for this database, so an exported token cannot be matched to a guessed sender."""
        row = self._connection.execute("SELECT value FROM kv WHERE name = ?", (EXPORT_SALT_NAME,)).fetchone()
        if row is None:
            self._connection.execute("INSERT OR IGNORE INTO kv (name, value) VALUES (?, ?)",
                                     (EXPORT_SALT_NAME, json.dumps(secrets.token_hex(32))))
            self._connection.commit()
            row = self._connection.execute("SELECT value FROM kv WHERE name = ?", (EXPORT_SALT_NAME,)).fetchone()
        return bytes.fromhex(json.loads(row[0]))

    def export_feedback_eval_cases(self, anonymize: bool = True, limit: int = 500) -> dict[str, Any]:
        """Export user feedback + overrides into an eval-ready JSON payload."""
        items = self.list_feedback(limit=limit)
        overrides = self.list_overrides()
        salt = self._export_salt() if anonymize else b""

        def token(value: str, prefix: str) -> str:
            return f"{prefix}_{hashlib.blake2b(value.encode('utf-8'), key=salt, digest_size=8).hexdigest()}"

        exported_cases: list[dict[str, Any]] = []
        for item in items:
            ctx = dict(item["context"])
            target_id = item["target_id"]
            if anonymize:
                target_id = token(target_id, "target")
                # Rebuilt from the allow-list, so rows saved by older versions cannot leak either.
                ctx = self._operational_context(ctx) | {
                    key: token(str(ctx[key]), key[:4]) for key in IDENTIFYING_CONTEXT_KEYS if ctx.get(key)}
            exported_cases.append({
                "case_id": item["feedback_id"],
                "created_at": item["created_at"],
                "target_type": item["target_type"],
                "target_id": target_id,
                "rating": item["rating"],
                "tag": item["tag"],
                "context": ctx,
            })

        exported_overrides: list[dict[str, Any]] = []
        for ov in overrides.values():
            exported_overrides.append({
                "group_key": token(ov["group_key"], "pub") if anonymize else ov["group_key"],
                "category": ov["category"],
                "muted": ov["muted"],
                "updated_at": ov["updated_at"],
            })

        return {
            "schema": "newsletter-agent-feedback-export-v1",
            "exported_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "anonymized": bool(anonymize),
            "counts": {
                "feedback_cases": len(exported_cases),
                "positive": sum(1 for c in exported_cases if c["rating"] > 0),
                "negative": sum(1 for c in exported_cases if c["rating"] < 0),
                "overrides": len(exported_overrides),
            },
            "cases": exported_cases,
            "overrides": exported_overrides,
        }


class VisitorFeedbackStore(FeedbackStore):
    """Overrides and feedback for one hosted-demo visitor. In memory only, and gone when closed."""

    def __init__(self) -> None:
        self._connection = sqlite3.connect(":memory:")
        self._connection.executescript(SCHEMA)

    def close(self) -> None:
        self._connection.close()


class InventoryStore(FeedbackStore):
    """Private data for one folder. Normal runs use ~/.newsletter-agent/inventory."""

    def __init__(self, directory: Path | None = None, checkpoint_name: str = "checkpoint.json"):
        self.directory = directory or config.inventory_dir()
        self.reports_directory = self.directory / "reports"
        self.checkpoint_name = checkpoint_name
        for folder in (self.directory, self.reports_directory):
            if folder.is_symlink():
                raise ValueError(f"Refusing to use a symlink for private data: {folder}")
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(folder, 0o700)
        self._lock_file: TextIO | None = None
        self.database_path = self.directory / DATABASE_NAME
        self._connection = self._open_database()
        try:
            self._migrate_legacy_json()
        except BaseException:
            self._connection.close()
            raise
        self.metadata = SqliteCache(self._connection, "metadata", "id", "record", "internal_date",
                                    lambda key, record: int(record.get("internal_date", 0)))
        self.classifications = SqliteCache(self._connection, "classifications", "key", "result", "message_id",
                                           lambda key, result: result.get("message_id") or key.split("|")[0])

    # --- Opening, corruption, and migration -----------------------------------------

    def _open_database(self) -> sqlite3.Connection:
        """Open the database. Only a file SQLite itself calls damaged is moved aside.

        "Busy" means another run holds the database mid-write: that file is healthy and in
        use, so it is left alone. Any other failure (disk full, no permission) is reported
        as it is; moving the caches aside would not help and would lose them.
        """
        try:
            return self._connect()
        except sqlite3.DatabaseError as error:
            code = sqlite_error_code(error)
            if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise ValueError(IN_USE) from None
            if code not in (sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_CORRUPT):
                raise ValueError(f"Could not open {DATABASE_NAME}: {error}") from None
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            aside = self.database_path.with_name(f"{DATABASE_NAME}.corrupt-{stamp}")
            for suffix in ("", "-wal", "-shm"):
                path = Path(f"{self.database_path}{suffix}")
                if path.exists():
                    os.replace(path, Path(f"{aside}{suffix}"))
            print(f"Warning: {DATABASE_NAME} was unreadable and was moved to {aside.name}; "
                  "caches will be rebuilt.", file=sys.stderr)
            return self._connect()

    def _connect(self) -> sqlite3.Connection:
        _create_private_file(self.database_path)
        connection = sqlite3.connect(self.database_path, timeout=BUSY_TIMEOUT_SECONDS)
        try:
            # Everything here only reads when the database is already set up, so opening it
            # never waits on (or disturbs) a run that is in the middle of writing a page.
            if connection.execute("PRAGMA journal_mode").fetchone()[0].lower() != "wal":
                connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = FULL")
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            required = set(TABLES) | set(SEARCH_TABLES) | set(OPS_TABLES)
            if version < SCHEMA_VERSION or not required <= tables:
                self._migrate_schema(connection, version)
        except sqlite3.DatabaseError:
            connection.close()
            raise
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{self.database_path}{suffix}")
            if sidecar.exists():
                os.chmod(sidecar, 0o600)
        return connection

    @staticmethod
    def _migrate_schema(connection: sqlite3.Connection, version: int) -> None:
        """Create missing tables and atomically upgrade search_embeddings from single to composite PK."""
        connection.executescript(SCHEMA)
        pk_cols = {
            row[1]
            for row in connection.execute("PRAGMA table_info(search_embeddings)")
            if row[5] > 0
        }
        connection.execute("BEGIN IMMEDIATE")
        try:
            if pk_cols != {"doc_id", "model"}:
                connection.execute("DROP TABLE IF EXISTS search_embeddings_v3")
                connection.execute(
                    """
                    CREATE TABLE search_embeddings_v3 (
                        doc_id TEXT NOT NULL,
                        model TEXT NOT NULL,
                        dims INTEGER NOT NULL,
                        vector BLOB NOT NULL,
                        PRIMARY KEY (doc_id, model)
                    )
                    """
                )
                connection.execute(
                    """
                    INSERT OR IGNORE INTO search_embeddings_v3 (doc_id, model, dims, vector)
                    SELECT doc_id, model, dims, vector FROM search_embeddings
                    """
                )
                connection.execute("DROP TABLE search_embeddings")
                connection.execute("ALTER TABLE search_embeddings_v3 RENAME TO search_embeddings")
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS search_embeddings_by_model ON search_embeddings (model)"
                )
            if version < SCHEMA_VERSION:
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            connection.commit()
        except BaseException:
            connection.rollback()
            raise

    def _is_empty(self) -> bool:
        return not any(
            self._connection.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()  # noqa: S608
            for table in TABLES
        )

    def _migrate_legacy_json(self):
        """Import v0.1 JSON caches once, so an upgrade never re-reads Gmail or re-bills the model."""
        legacy = [self.directory / name for name in LEGACY_JSON_FILES if (self.directory / name).exists()]
        if not legacy:
            return
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            if self._is_empty():
                for path in legacy:
                    data = self._read_legacy_json(path)
                    if path.name == "metadata_cache.json":
                        self._connection.executemany(
                            "INSERT OR REPLACE INTO metadata (id, internal_date, record) VALUES (?, ?, ?)",
                            [(key, int(value.get("internal_date", 0)), json.dumps(value, ensure_ascii=False))
                             for key, value in (data or {}).items()])
                    elif path.name == "classification_cache.json":
                        self._connection.executemany(
                            "INSERT OR REPLACE INTO classifications (key, message_id, result) VALUES (?, ?, ?)",
                            [(key, value.get("message_id") or key.split("|")[0], json.dumps(value, ensure_ascii=False))
                             for key, value in (data or {}).items()])
                    elif data is not None:
                        self._connection.execute("INSERT OR REPLACE INTO kv (name, value) VALUES (?, ?)",
                                                 (path.name, json.dumps(data, ensure_ascii=False)))
            self._connection.commit()
        except BaseException:
            self._connection.rollback()
            raise
        for path in legacy:
            if path.exists():
                os.replace(path, path.with_name(path.name + ".migrated"))

    @staticmethod
    def _read_legacy_json(path: Path):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            print(f"Warning: ignoring unreadable file {path.name}; it will be rebuilt.", file=sys.stderr)
            return None

    # --- Locking ---------------------------------------------------------------------

    def lock(self):
        """Stop two runs (say, a scheduled briefing and a manual inventory) sharing the caches."""
        # Kept open on purpose: the lock lasts until unlock() closes the file.
        lock_file = open(self.directory / ".lock", "w")  # noqa: SIM115
        if not try_lock(lock_file):
            lock_file.close()
            raise ValueError(IN_USE)
        self._lock_file = lock_file

    def unlock(self):
        if self._lock_file:
            self._lock_file.close()
            self._lock_file = None

    @property
    def connection(self) -> sqlite3.Connection:
        """The open SQLite connection, shared with the search index."""
        return self._connection

    def close(self):
        """Commit nothing further and release the database."""
        self._connection.close()

    # --- Saving ----------------------------------------------------------------------

    def save_metadata(self):
        self._connection.commit()

    def save_classifications(self):
        self._connection.commit()

    def load_checkpoint(self) -> dict | None:
        row = self._connection.execute("SELECT value FROM kv WHERE name = ?", (self.checkpoint_name,)).fetchone()
        return json.loads(row[0]) if row else None

    def save_checkpoint(self, state_dict: dict):
        self._connection.execute("INSERT OR REPLACE INTO kv (name, value) VALUES (?, ?)",
                                 (self.checkpoint_name, json.dumps(state_dict, ensure_ascii=False)))
        self._connection.commit()

    # --- Retention -------------------------------------------------------------------

    def retention_cutoff_ms(self, now_ms: int, retention_days: int) -> int:
        """Rows older than this may go. Never inside any saved checkpoint's window."""
        cutoff = now_ms - retention_days * 86_400_000
        for (value,) in self._connection.execute("SELECT value FROM kv"):
            try:
                window_start = int(json.loads(value).get("window_start_ms"))
            except (TypeError, ValueError, AttributeError):
                continue
            cutoff = min(cutoff, window_start - RETENTION_MARGIN_MS)
        return cutoff

    def prune(self, now_ms: int, retention_days: int) -> int:
        """Delete header records (and their labels and search docs) older than the retention window."""
        cutoff = self.retention_cutoff_ms(now_ms, retention_days)
        self._connection.execute(
            "DELETE FROM classifications WHERE message_id IN (SELECT id FROM metadata WHERE internal_date < ?)",
            (cutoff,))
        removed = self._connection.execute("DELETE FROM metadata WHERE internal_date < ?", (cutoff,)).rowcount
        old_docs = [
            row[0]
            for row in self._connection.execute(
                "SELECT doc_id FROM search_docs WHERE internal_date > 0 AND internal_date < ?", (cutoff,))
        ]
        if old_docs:
            for start in range(0, len(old_docs), 500):
                batch = old_docs[start:start + 500]
                placeholders = ",".join("?" for _ in batch)
                self._connection.execute(
                    f"DELETE FROM search_fts WHERE doc_id IN ({placeholders})", batch,  # noqa: S608
                )
                self._connection.execute(
                    f"DELETE FROM search_embeddings WHERE doc_id IN ({placeholders})", batch,  # noqa: S608
                )
                self._connection.execute(
                    f"DELETE FROM search_docs WHERE doc_id IN ({placeholders})", batch,  # noqa: S608
                )
        cutoff_iso = datetime.fromtimestamp(max(0, cutoff) / 1000.0, tz=UTC).isoformat(timespec="milliseconds")
        self._connection.execute("DELETE FROM traces WHERE created_at < ?", (cutoff_iso,))
        self._connection.execute("DELETE FROM user_feedback WHERE created_at < ?", (cutoff_iso,))
        self._connection.commit()
        return removed

    # --- Operational traces (v4) -----------------------------------------------------

    def insert_trace(self, trace: dict[str, Any]) -> None:
        """Persist one privacy-safe operational trace row (never raw email text)."""
        grounded_raw = trace.get("grounded")
        grounded_val = None if grounded_raw is None else int(bool(grounded_raw))
        tools_payload = json.dumps(trace.get("tools") or [], ensure_ascii=False, separators=(",", ":"))
        self._connection.execute(
            """
            INSERT OR REPLACE INTO traces (
                trace_id, created_at, workflow, mode, status, model, ttft_ms, total_ms,
                approval_wait_ms, model_calls, input_tokens, output_tokens, total_tokens,
                estimated_cost_usd, cache_hits, cache_misses, grounded, tools_json, error_code
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(trace.get("trace_id") or f"tr_{uuid.uuid4().hex[:16]}"),
                str(trace.get("created_at") or datetime.now(UTC).isoformat(timespec="milliseconds")),
                str(trace.get("workflow", "other"))[:32],
                str(trace.get("mode", "live"))[:16],
                str(trace.get("status", "ok"))[:32],
                str(trace.get("model", ""))[:64],
                int(trace["ttft_ms"]) if trace.get("ttft_ms") is not None else None,
                int(trace.get("total_ms", 0) or 0),
                int(trace.get("approval_wait_ms", 0) or 0),
                int(trace.get("model_calls", 0) or 0),
                int(trace.get("input_tokens", 0) or 0),
                int(trace.get("output_tokens", 0) or 0),
                int(trace.get("total_tokens", 0) or 0),
                float(trace.get("estimated_cost_usd", 0.0) or 0.0),
                int(trace.get("cache_hits", 0) or 0),
                int(trace.get("cache_misses", 0) or 0),
                grounded_val,
                tools_payload,
                str(trace.get("error_code", ""))[:64],
            ),
        )
        self._connection.commit()

    def list_traces(self, limit: int = 50, workflow: str | None = None) -> list[dict[str, Any]]:
        capped = min(max(int(limit), 1), 200)
        if workflow:
            rows = self._connection.execute(
                """
                SELECT trace_id, created_at, workflow, mode, status, model, ttft_ms, total_ms,
                       approval_wait_ms, model_calls, input_tokens, output_tokens, total_tokens,
                       estimated_cost_usd, cache_hits, cache_misses, grounded, tools_json, error_code
                FROM traces
                WHERE workflow = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (workflow, capped),
            ).fetchall()
        else:
            rows = self._connection.execute(
                """
                SELECT trace_id, created_at, workflow, mode, status, model, ttft_ms, total_ms,
                       approval_wait_ms, model_calls, input_tokens, output_tokens, total_tokens,
                       estimated_cost_usd, cache_hits, cache_misses, grounded, tools_json, error_code
                FROM traces
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (capped,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            try:
                tools = json.loads(row[17] or "[]")
            except json.JSONDecodeError:
                tools = []
            result.append({
                "trace_id": row[0],
                "created_at": row[1],
                "workflow": row[2],
                "mode": row[3],
                "status": row[4],
                "model": row[5],
                "ttft_ms": row[6],
                "total_ms": row[7],
                "approval_wait_ms": row[8],
                "model_calls": row[9],
                "input_tokens": row[10],
                "output_tokens": row[11],
                "total_tokens": row[12],
                "estimated_cost_usd": round(float(row[13] or 0.0), 6),
                "cache_hits": row[14],
                "cache_misses": row[15],
                "grounded": None if row[16] is None else bool(row[16]),
                "tools": tools if isinstance(tools, list) else [],
                "error_code": row[18],
            })
        return result

    # --- Reports ---------------------------------------------------------------------

    def save_report(self, report: dict, text: str, html: str) -> list[Path]:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        paths = []
        for suffix, content in (
            ("json", json.dumps(report, ensure_ascii=False, indent=1)),
            ("md", text),
            ("html", html),
        ):
            path = self.reports_directory / f"inventory-{stamp}.{suffix}"
            config.write_private_file(path, content)
            paths.append(path)
        return paths


def try_lock(lock_file: TextIO) -> bool:
    """Take an exclusive, non-blocking lock on an open file. Released when the file closes."""
    if os.name == "nt":
        import msvcrt

        try:
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined,unused-ignore]
        except OSError:
            return False
        return True
    import fcntl

    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)  # type: ignore[attr-defined,unused-ignore]
    except BlockingIOError:
        return False
    return True


def latest_report_path(suffix: str = "json") -> Path | None:
    """The newest saved inventory report, or None if there is none yet."""
    reports = sorted((config.inventory_dir() / "reports").glob(f"inventory-*.{suffix}"))
    return reports[-1] if reports else None


def load_latest_report() -> dict | None:
    path = latest_report_path()
    return json.loads(path.read_text(encoding="utf-8")) if path else None


def list_briefing_paths(directory: Path | None = None) -> list[Path]:
    """Saved dated JSON briefings, oldest first."""
    folder = directory or config.briefings_dir()
    if not folder.exists():
        return []
    return sorted(path for path in folder.glob("????-??-??.json") if path.is_file())


def latest_briefing_path(directory: Path | None = None) -> Path | None:
    paths = list_briefing_paths(directory)
    return paths[-1] if paths else None


def load_latest_briefing(directory: Path | None = None) -> dict | None:
    path = latest_briefing_path(directory)
    return json.loads(path.read_text(encoding="utf-8")) if path else None


def database_rows(directory: Path) -> dict[str, Any]:
    """Row counts per table, for `newsletter-agent setup` and tests."""
    connection = sqlite3.connect(directory / DATABASE_NAME)
    try:
        return {
            table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]  # noqa: S608
            for table in TABLES
        }
    finally:
        connection.close()
