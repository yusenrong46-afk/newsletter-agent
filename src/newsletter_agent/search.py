"""Hybrid search over indexed briefing bullets, top stories, and subjects.

Combines SQLite FTS5 (BM25 keyword ranking) with vector similarity using
Reciprocal Rank Fusion (RRF).

The index is a cache. Everything in it comes from saved reports and briefings, so:

  - it is updated after those files are saved, and a failure here never fails a run;
  - unchanged entries are skipped (each row stores a hash of its content);
  - it holds vectors from exactly one embedding model at a time;
  - searching only reads; `newsletter-agent search --reindex` rebuilds it from the files.

Privacy invariant: raw email bodies are never written to disk or indexed here.
Only fact-checked briefing bullets, top stories, and subscription subject/header
metadata enter the search index.

The default `OfflineEmbedder` is a deterministic, zero-dependency stand-in built
from hashed words, character n-grams, and topic clusters. Setting
`[search] embedder = "openai"` switches the index to `text-embedding-3-small`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import operator
import re
import sqlite3
import sys
import unicodedata
from array import array
from collections.abc import Callable, Iterable, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from . import config
from .classify import SUBSCRIPTION_CATEGORIES
from .store import (
    BUSY_TIMEOUT_SECONDS,
    InventoryStore,
    delete_search_rows,
    list_briefing_paths,
    list_report_paths,
)

EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMS = 512
EMBEDDING_BATCH_SIZE = 64

OFFLINE_EMBEDDING_MODEL = "offline-ngram-v1"
OFFLINE_EMBEDDING_DIMS = 384

RRF_K = 60
MIN_VECTOR_SIMILARITY = 0.05
MAX_VECTOR_SCAN_DOCS = 20_000
MAX_SEARCH_DAYS = 3650
DAY_MS = 86_400_000
EMBED_CHUNK = 512
KV_EMBEDDING_MODEL = "search_embedding_model"
KV_INDEX_BUILT = "search_index_built"

SearchMode = Literal["hybrid", "lexical", "vector"]
DocType = Literal["briefing_bullet", "top_story", "issue_subject"]

DOC_COLUMNS = "d.doc_id, d.doc_type, d.message_id, d.publication, d.subject, d.text, d.received, d.internal_date, d.briefing_date"  # noqa: E501
WORD = re.compile(r"[^\W_]+")

STOP_WORDS = frozenset({
    "a", "about", "an", "and", "any", "are", "as", "at", "be", "been", "by",
    "did", "do", "does", "for", "from", "had", "has", "have", "how", "i", "in",
    "into", "is", "it", "its", "me", "my", "of", "on", "or", "our", "say",
    "said", "show", "some", "tell", "that", "the", "their", "them", "there",
    "these", "they", "this", "those", "to", "us", "was", "we", "were", "what",
    "when", "where", "which", "who", "why", "will", "with", "you", "your",
})

# Lightweight concept anchors for the deterministic offline embedder.
# Live runs use OpenAI text-embedding-3-small; these clusters give `--demo` and
# offline CI meaningful conceptual recall beyond exact lexical overlap.
OFFLINE_CONCEPT_CLUSTERS: dict[str, frozenset[str]] = {
    "monetary_policy": frozenset({
        "rate", "rates", "interest", "inflation", "inflationary", "fed", "central",
        "bank", "banks", "yield", "yields", "bond", "bonds", "treasury", "monetary",
        "economy", "economic", "cpi", "deflation", "hike", "cut", "cuts",
    }),
    "personal_finance": frozenset({
        "budget", "budgets", "household", "savers", "saving", "savings", "spending",
        "debt", "mortgage", "retirement", "income", "ladders", "ladder", "portfolio",
        "equities", "stocks", "small", "caps", "jobs", "employment", "payrolls",
    }),
    "software_dev": frozenset({
        "open", "source", "opensource", "editor", "ide", "code", "coding", "rust",
        "embedded", "firmware", "microcontroller", "microcontrollers", "compiler",
        "release", "notes", "version", "export", "preview", "previews", "bug",
        "bugs", "update", "software", "developer", "tools", "programming",
    }),
    "ai_hardware": frozenset({
        "gpu", "gpus", "chip", "chips", "silicon", "ai", "model", "models", "llm",
        "inference", "training", "hobby", "local", "compute", "hardware", "cuda",
        "neural", "machine", "learning",
    }),
    "privacy_web": frozenset({
        "browser", "browsers", "privacy", "tracking", "cookies", "api", "web",
        "standards", "vendors", "security", "encryption", "consent", "surveillance",
    }),
    "ecology_wildlife": frozenset({
        "wetland", "wetlands", "river", "rivers", "otter", "otters", "wildlife",
        "habitat", "restoration", "ecosystem", "species", "birds", "migrating",
        "migration", "nature", "trail", "conservation", "volunteers", "ecology",
    }),
    "climate_agriculture": frozenset({
        "climate", "heat", "urban", "warming", "drought", "dry", "spring", "farm",
        "farms", "farming", "agriculture", "crops", "weather", "temperature",
        "rainfall", "citizen", "scientists", "map",
    }),
    "space_astronomy": frozenset({
        "space", "spacecraft", "orbit", "orbital", "lander", "lunar", "moon",
        "water", "ice", "launch", "rocket", "rockets", "telescope", "deep",
        "field", "galaxy", "solar", "sail", "sails", "propulsion", "mission",
        "astronomy", "satellite", "satellites",
    }),
    "retail_commerce": frozenset({
        "sale", "sales", "discount", "off", "deal", "deals", "shipping", "coffee",
        "beans", "roast", "gear", "shells", "rain", "runners", "packs", "shop",
        "arrivals", "weekend", "promo", "promotion", "order", "receipt",
    }),
}

_WORD_TO_CONCEPTS: dict[str, tuple[str, ...]] = {}
for _concept, _words in OFFLINE_CONCEPT_CLUSTERS.items():
    for _word in _words:
        _WORD_TO_CONCEPTS[_word] = (*_WORD_TO_CONCEPTS.get(_word, ()), _concept)


# --- Text handling ------------------------------------------------------------

def fold_text(text: str) -> str:
    """Lower-case and strip accents, so "Café" and "cafe" are the same word to the offline embedder."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char)).casefold()


def sanitize_fts_query(query: str) -> str:
    """Turn arbitrary user text into a safe FTS5 MATCH expression.

    Every word is double-quoted, so punctuation, hyphens, or FTS5 operators
    (AND/OR/NOT/NEAR) can never cause a syntax error or change the query. Words are
    Unicode letters and digits; the FTS5 tokenizer does its own accent folding.
    """
    tokens = WORD.findall(query.lower())
    if not tokens:
        return ""
    meaningful = [tok for tok in tokens if tok not in STOP_WORDS and len(tok) >= 2]
    chosen = meaningful or tokens
    deduped = list(dict.fromkeys(chosen))[:64]
    return " OR ".join(f'"{token}"' for token in deduped)


# --- Data structures ----------------------------------------------------------

@dataclass(frozen=True)
class SearchDocument:
    """One privacy-safe searchable unit (never a raw email body)."""

    doc_id: str
    doc_type: DocType
    message_id: str
    publication: str
    subject: str
    text: str
    received: str
    internal_date: int
    briefing_date: str = ""

    @property
    def embedding_text(self) -> str:
        return embedding_text(self.publication, self.subject, self.text)

    @property
    def content_hash(self) -> str:
        """Changes when anything stored or searched for this entry changes."""
        fields = (self.doc_type, self.message_id, self.publication, self.subject, self.text,
                  self.received, str(self.internal_date), self.briefing_date)
        return hashlib.blake2b("\x1f".join(fields).encode("utf-8"), digest_size=16).hexdigest()


def embedding_text(publication: str, subject: str, text: str) -> str:
    return "\n".join(part for part in (publication, subject, text) if part)


@dataclass(frozen=True)
class SearchHit:
    """One ranked result returned by HybridSearchIndex.search()."""

    doc_id: str
    doc_type: str
    message_id: str
    publication: str
    subject: str
    text: str
    received: str
    internal_date: int
    briefing_date: str
    score: float
    rrf_score: float
    lexical_rank: int | None
    vector_rank: int | None
    vector_score: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "doc_type": self.doc_type,
            "message_id": self.message_id,
            "publication": self.publication,
            "subject": self.subject,
            "text": self.text,
            "received": self.received,
            "internal_date": self.internal_date,
            "briefing_date": self.briefing_date,
            "score": round(self.score, 6),
            "rrf_score": round(self.rrf_score, 6),
            "lexical_rank": self.lexical_rank,
            "vector_rank": self.vector_rank,
            "vector_score": round(self.vector_score, 4) if self.vector_score is not None else None,
        }


@dataclass
class IndexUpdate:
    """What one index update did."""

    written: int = 0
    removed: int = 0
    embedded: int = 0
    embedding_tokens: int = 0


# --- Vector helpers -----------------------------------------------------------

def normalize(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 0.0:
        return [0.0] * len(vector)
    return [value / norm for value in vector]


def pack_vector(vector: Sequence[float]) -> bytes:
    buf = array("f", vector)
    if sys.byteorder != "little":
        buf.byteswap()
    return buf.tobytes()


def unpack_array(blob: bytes) -> array[float]:
    buf = array("f")
    buf.frombytes(blob)
    if sys.byteorder != "little":
        buf.byteswap()
    return buf


def unpack_vector(blob: bytes) -> list[float]:
    return list(unpack_array(blob))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Dot product for L2-normalized vectors of equal dimension."""
    if len(a) != len(b) or not a:
        return 0.0
    return sum(map(operator.mul, a, b))


# --- Embedders ----------------------------------------------------------------

class Embedder(Protocol):
    model_name: str
    dimensions: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OfflineEmbedder:
    """Zero-dependency deterministic embedder for `--demo`, offline CLI, and tests.

    Projects word unigrams, character 3/4-grams, and lightweight concept anchors
    into a fixed L2-normalized vector via signed feature hashing (blake2b).
    """

    # Below this, a vector-only match is noise. On the bundled retrieval set, made-up words
    # score up to 0.06 and unrelated real topics up to 0.18 (shared character n-grams), while
    # every relevant semantic match scores above 0.5. The retrieval eval checks both sides.
    min_similarity = 0.2

    def __init__(self, dimensions: int = OFFLINE_EMBEDDING_DIMS):
        self.model_name = OFFLINE_EMBEDDING_MODEL
        self.dimensions = dimensions

    def _hash_feature(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % self.dimensions
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        return index, sign

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        tokens = [tok for tok in WORD.findall(fold_text(text)) if len(tok) >= 2]
        if not tokens:
            return vec

        content = [tok for tok in tokens if tok not in STOP_WORDS] or tokens
        concepts_seen: dict[str, int] = {}

        for token in content:
            idx, sign = self._hash_feature(f"w:{token}")
            vec[idx] += sign * 1.4

            # Character n-grams capture morphology, compounds, and minor typos.
            padded = f"^{token}$"
            for n in (3, 4):
                if len(padded) >= n:
                    for start in range(len(padded) - n + 1):
                        gram = padded[start:start + n]
                        g_idx, g_sign = self._hash_feature(f"c{n}:{gram}")
                        vec[g_idx] += g_sign * 0.45

            for concept in _WORD_TO_CONCEPTS.get(token, ()):
                concepts_seen[concept] = concepts_seen.get(concept, 0) + 1

        # Add concept anchors with diminishing weight per repeat so domain themes cluster cleanly.
        for concept, count in concepts_seen.items():
            weight = 2.6 * (1.0 + math.log1p(count))
            for slot in range(3):
                c_idx, c_sign = self._hash_feature(f"concept:{concept}:{slot}")
                vec[c_idx] += c_sign * weight

        return normalize(vec)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]


class OpenAIEmbedder:
    """OpenAI `text-embedding-3-small` embedder with batching and token tracking.

    `client` must be the synchronous OpenAI client (see classify.make_sync_openai_client).
    """

    def __init__(self, client: Any, model_name: str = EMBEDDING_MODEL, dimensions: int = EMBEDDING_DIMS):
        self._client = client
        self.model_name = model_name
        self.dimensions = dimensions
        self.usage: dict[str, int] = {"calls": 0, "total_tokens": 0}

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = [text.strip() or " " for text in texts[start:start + EMBEDDING_BATCH_SIZE]]
            response = self._client.embeddings.create(
                model=self.model_name,
                input=batch,
                dimensions=self.dimensions,
            )
            self.usage["calls"] += 1
            actual = getattr(response, "usage", None)
            if actual is not None:
                self.usage["total_tokens"] += int(getattr(actual, "total_tokens", 0) or 0)
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(normalize(list(item.embedding)) for item in ordered)
        return vectors


def _openai_embedder(client_factory: Callable[[], Any] | None) -> OpenAIEmbedder:
    if client_factory is None:
        from .classify import make_sync_openai_client

        client_factory = make_sync_openai_client
    return OpenAIEmbedder(client_factory())


def resolve_embedder(
    *,
    allow_remote: bool = False,
    client_factory: Callable[[], Any] | None = None,
) -> Embedder | None:
    """The embedder the index should hold vectors for, or None to leave vectors alone this time.

    Offline unless `[search] embedder = "openai"` is set and an API key exists. With OpenAI
    chosen, a run that may not call OpenAI (a demo, a preflight, an unapproved run) gets None:
    its entries are indexed for keyword search now and embedded by the next run that may.
    """
    mode = config.load_config().get("search", {}).get("embedder", "offline")
    if mode != "openai" or (client_factory is None and not config.has_api_key()):
        return OfflineEmbedder()
    return _openai_embedder(client_factory) if allow_remote else None


def resolve_query_embedder(
    index: HybridSearchIndex,
    *,
    allow_remote: bool = True,
    client_factory: Callable[[], Any] | None = None,
) -> Embedder | None:
    """The embedder that matches the vectors in the index, or None when it cannot be used now.

    None means the search falls back to keywords only; it never mixes models.
    """
    model = index.embedding_model()
    if model in (None, OFFLINE_EMBEDDING_MODEL):
        return OfflineEmbedder()
    still_chosen = config.load_config().get("search", {}).get("embedder", "offline") == "openai"
    if model != EMBEDDING_MODEL or not allow_remote or not still_chosen:
        return None
    if client_factory is None and not config.has_api_key():
        return None
    return _openai_embedder(client_factory)


# --- Document extraction (privacy-safe) ---------------------------------------

def extract_briefing_documents(briefing: dict) -> list[SearchDocument]:
    """Extract fact-checked bullets and top stories from a saved briefing dict."""
    docs: list[SearchDocument] = []
    briefing_date = str(briefing.get("generated_at", ""))[:10]
    window_end_ms = int(briefing.get("window_end_ms", 0) or 0)

    for section in briefing.get("sections", []):
        publication = str(section.get("publication", ""))
        for issue in section.get("issues", []):
            message_id = str(issue.get("message_id", ""))
            subject = str(issue.get("subject", ""))
            received = str(issue.get("received", ""))
            internal_date = int(issue.get("internal_date", 0) or window_end_ms)
            for idx, bullet in enumerate(issue.get("bullets", [])):
                text = str(bullet).strip()
                if not text:
                    continue
                docs.append(SearchDocument(
                    doc_id=f"bullet:{message_id}:{idx}",
                    doc_type="briefing_bullet",
                    message_id=message_id,
                    publication=publication,
                    subject=subject,
                    text=text,
                    received=received,
                    internal_date=internal_date,
                    briefing_date=briefing_date,
                ))

    for idx, story in enumerate(briefing.get("top_stories", [])):
        headline = str(story.get("headline", "")).strip()
        if not headline:
            continue
        pubs = [str(p) for p in story.get("publications", []) if p]
        bullets = story.get("bullets", [])
        bullet_texts = [str(b.get("text", "")).strip() for b in bullets if b.get("text")]
        msg_ids = sorted({str(b["message_id"]) for b in bullets if b.get("message_id")})
        combined = headline
        if bullet_texts:
            combined = f"{headline} — {' '.join(bullet_texts)}"
        docs.append(SearchDocument(
            doc_id=f"story:{briefing_date}:{idx}",
            doc_type="top_story",
            message_id=",".join(msg_ids),
            publication=", ".join(pubs),
            subject=headline,
            text=combined,
            received=briefing_date,
            internal_date=window_end_ms,
            briefing_date=briefing_date,
        ))
    return docs


def extract_inventory_documents(report: dict) -> list[SearchDocument]:
    """Extract subscription issue subjects/headers from an inventory report (no email bodies)."""
    from .briefing import publication_names  # Imported here: briefing builds on inventory, which updates the index.

    names = publication_names(report)
    docs: list[SearchDocument] = []
    for message in report.get("messages", []):
        if message.get("classification") not in SUBSCRIPTION_CATEGORIES:
            continue
        message_id = str(message.get("message_id", ""))
        subject = str(message.get("subject", "")).strip()
        if not message_id or not subject:
            continue
        publication = str(
            names.get(message.get("group_key", ""))
            or message.get("publication_name")
            or message.get("from", "")
        )
        docs.append(SearchDocument(
            doc_id=f"subject:{message_id}",
            doc_type="issue_subject",
            message_id=message_id,
            publication=publication,
            subject=subject,
            text=f"{publication}: {subject}" if publication else subject,
            received=str(message.get("received", "")),
            internal_date=int(message.get("internal_date", 0) or 0),
            briefing_date="",
        ))
    return docs


# --- Hybrid search index ------------------------------------------------------

def _chunks(items: Sequence[Any], size: int = 500) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start:start + size]


class HybridSearchIndex:
    """SQLite FTS5 + dense vector index fused with Reciprocal Rank Fusion."""

    def __init__(self, store_or_connection: InventoryStore | sqlite3.Connection):
        if isinstance(store_or_connection, InventoryStore):
            self._conn = store_or_connection.connection
        else:
            self._conn = store_or_connection

    # --- Bookkeeping -------------------------------------------------------------

    def _kv_get(self, name: str) -> Any:
        row = self._conn.execute("SELECT value FROM kv WHERE name = ?", (name,)).fetchone()
        if row is None:
            return None
        try:
            return json.loads(row[0])
        except json.JSONDecodeError:
            return None

    def _kv_set(self, name: str, value: Any) -> None:
        self._conn.execute("INSERT OR REPLACE INTO kv (name, value) VALUES (?, ?)", (name, json.dumps(value)))

    def count_documents(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM search_docs").fetchone()[0])

    def embedding_model(self) -> str | None:
        """The one model whose vectors the index holds, or None before anything was embedded."""
        value = self._kv_get(KV_EMBEDDING_MODEL)
        return value if isinstance(value, str) else None

    def stored_embedding_models(self) -> dict[str, int]:
        count = int(self._conn.execute("SELECT COUNT(*) FROM search_embeddings").fetchone()[0])
        model = self.embedding_model()
        return {model: count} if model and count else {}

    # --- Writing -----------------------------------------------------------------

    def upsert_documents(self, docs: list[SearchDocument], embedder: Embedder | None = None) -> int:
        """Add new entries and rewrite changed ones; unchanged entries are not touched.

        Returns how many rows were written. With an embedder, also fills in missing vectors.
        """
        written = 0
        latest = {doc.doc_id: doc for doc in docs}  # A repeated ID keeps its last version.
        existing: dict[str, tuple[int, str]] = {}
        for batch in _chunks(list(latest)):
            marks = ",".join("?" for _ in batch)
            for row_id, doc_id, content_hash in self._conn.execute(
                    f"SELECT id, doc_id, content_hash FROM search_docs WHERE doc_id IN ({marks})", batch):
                existing[doc_id] = (row_id, content_hash)
        for doc in latest.values():
            content_hash = doc.content_hash
            known = existing.get(doc.doc_id)
            if known and known[1] == content_hash:
                continue
            values = (doc.doc_type, doc.message_id, doc.publication, doc.subject, doc.text,
                      doc.received, doc.internal_date, doc.briefing_date, content_hash)
            if known:
                row_id = known[0]
                self._conn.execute(
                    "UPDATE search_docs SET doc_type = ?, message_id = ?, publication = ?, subject = ?, text = ?, "
                    "received = ?, internal_date = ?, briefing_date = ?, content_hash = ? WHERE id = ?",
                    (*values, row_id))
                self._conn.execute("DELETE FROM search_fts WHERE rowid = ?", (row_id,))
                self._conn.execute("DELETE FROM search_embeddings WHERE id = ?", (row_id,))
            else:
                row_id = self._conn.execute(
                    "INSERT INTO search_docs (doc_id, doc_type, message_id, publication, subject, text, received, "
                    "internal_date, briefing_date, content_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (doc.doc_id, *values)).lastrowid
            self._conn.execute("INSERT INTO search_fts (rowid, publication, subject, text) VALUES (?, ?, ?, ?)",
                               (row_id, doc.publication, doc.subject, doc.text))
            written += 1
        self._conn.commit()
        if embedder is not None:
            self.embed_missing(embedder)
        return written

    def embed_missing(self, embedder: Embedder) -> int:
        """Give every entry a vector from `embedder`. Vectors from a different model are dropped first."""
        if self.embedding_model() != embedder.model_name:
            self._conn.execute("DELETE FROM search_embeddings")
            self._kv_set(KV_EMBEDDING_MODEL, embedder.model_name)
            self._conn.commit()
        rows = self._conn.execute(
            "SELECT d.id, d.publication, d.subject, d.text FROM search_docs d "
            "LEFT JOIN search_embeddings e ON e.id = d.id WHERE e.id IS NULL").fetchall()
        for batch in _chunks(rows, EMBED_CHUNK):
            vectors = embedder.embed([embedding_text(pub, subject, text) for _, pub, subject, text in batch])
            self._conn.executemany(
                "INSERT OR REPLACE INTO search_embeddings (id, vector) VALUES (?, ?)",
                [(row[0], pack_vector(vector)) for row, vector in zip(batch, vectors, strict=True)])
            self._conn.commit()  # Per chunk, so an interrupted run keeps (and never re-buys) finished chunks.
        return len(rows)

    def clear(self) -> None:
        """Empty the index. Only `--reindex` does this; the entries come back from saved files."""
        for table in ("search_fts", "search_embeddings", "search_docs"):
            self._conn.execute(f"DELETE FROM {table}")
        self._conn.execute("DELETE FROM kv WHERE name IN (?, ?)", (KV_EMBEDDING_MODEL, KV_INDEX_BUILT))
        self._conn.commit()

    def index_briefing(self, briefing: dict, embedder: Embedder | None = None) -> IndexUpdate:
        """Make the index match this briefing: its entries replace what an earlier run of the
        same day's stories, or the same issues' bullets, left behind."""
        docs = extract_briefing_documents(briefing)
        keep = {doc.doc_id for doc in docs}
        briefing_date = str(briefing.get("generated_at", ""))[:10]
        stale: list[int] = []
        if briefing_date:
            stale += [row_id for row_id, doc_id in self._conn.execute(
                "SELECT id, doc_id FROM search_docs WHERE doc_type = 'top_story' AND briefing_date = ?",
                (briefing_date,)) if doc_id not in keep]
        message_ids = sorted({str(issue.get("message_id", "")) for section in briefing.get("sections", [])
                              for issue in section.get("issues", [])} - {""})
        for batch in _chunks(message_ids):
            marks = ",".join("?" for _ in batch)
            stale += [row_id for row_id, doc_id in self._conn.execute(
                f"SELECT id, doc_id FROM search_docs WHERE doc_type = 'briefing_bullet' AND message_id IN ({marks})",
                batch) if doc_id not in keep]
        delete_search_rows(self._conn, stale)
        return IndexUpdate(written=self.upsert_documents(docs, embedder=embedder), removed=len(stale))

    def index_inventory(self, report: dict, embedder: Embedder | None = None) -> IndexUpdate:
        """Add the report's subscription subjects. Nothing is removed: a short-window run (a
        briefing) must not drop the subjects of a longer inventory; retention prunes old ones."""
        return IndexUpdate(written=self.upsert_documents(extract_inventory_documents(report), embedder=embedder))

    # --- Reading -----------------------------------------------------------------

    def _filter_clauses(
        self,
        *,
        publication: str | None,
        since_ms: int | None,
        doc_types: tuple[str, ...] | None,
    ) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if publication and publication.strip():
            escaped = publication.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append("d.publication LIKE ? ESCAPE '\\'")
            params.append(f"%{escaped}%")
        if since_ms is not None:
            clauses.append("d.internal_date >= ?")
            params.append(since_ms)
        if doc_types:
            placeholders = ",".join("?" for _ in doc_types)
            clauses.append(f"d.doc_type IN ({placeholders})")
            params.extend(doc_types)
        return ("".join(f" AND {clause}" for clause in clauses), params)

    def _lexical_candidates(
        self, query: str, where_extra: str, extra_params: list[Any], pool_size: int,
    ) -> tuple[dict[str, int], dict[str, tuple[Any, ...]]]:
        fts_query = sanitize_fts_query(query)
        if not fts_query:
            return {}, {}
        # bm25() takes one weight per column: publication, subject, text.
        rows = self._conn.execute(
            f"""
            SELECT {DOC_COLUMNS}
            FROM search_fts
            JOIN search_docs d ON d.id = search_fts.rowid
            WHERE search_fts MATCH ?{where_extra}
            ORDER BY bm25(search_fts, 2.0, 1.5, 1.0) ASC, d.internal_date DESC
            LIMIT ?
            """,
            [fts_query, *extra_params, pool_size],
        ).fetchall()
        ranks: dict[str, int] = {}
        docs_by_id: dict[str, tuple[Any, ...]] = {}
        for rank, row in enumerate(rows, start=1):
            doc_id = str(row[0])
            ranks[doc_id] = rank
            docs_by_id[doc_id] = row
        return ranks, docs_by_id

    def _vector_candidates(
        self, query: str, embedder: Embedder, where_extra: str, extra_params: list[Any], pool_size: int,
    ) -> tuple[dict[str, int], dict[str, float], dict[str, tuple[Any, ...]]]:
        if embedder.model_name != self.embedding_model():
            return {}, {}, {}  # Vectors from another model cannot be compared with this query.
        query_vec = array("f", embedder.embed([query])[0])
        floor = float(getattr(embedder, "min_similarity", MIN_VECTOR_SIMILARITY))
        rows = self._conn.execute(
            f"""
            SELECT {DOC_COLUMNS}, e.vector
            FROM search_embeddings e
            JOIN search_docs d ON d.id = e.id
            WHERE 1 = 1{where_extra}
            ORDER BY d.internal_date DESC
            LIMIT ?
            """,
            [*extra_params, MAX_VECTOR_SCAN_DOCS],
        ).fetchall()
        scored: list[tuple[float, tuple[Any, ...]]] = []
        for row in rows:
            sim = cosine_similarity(query_vec, unpack_array(row[9]))
            if sim >= floor:
                scored.append((sim, row[:9]))
        scored.sort(key=lambda item: (-item[0], -int(item[1][7]), str(item[1][0])))
        ranks: dict[str, int] = {}
        scores: dict[str, float] = {}
        docs_by_id: dict[str, tuple[Any, ...]] = {}
        for rank, (sim, doc_row) in enumerate(scored[:pool_size], start=1):
            doc_id = str(doc_row[0])
            ranks[doc_id] = rank
            scores[doc_id] = sim
            docs_by_id[doc_id] = doc_row
        return ranks, scores, docs_by_id

    def search(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        embedder: Embedder | None = None,
        publication: str | None = None,
        days: int | None = None,
        doc_types: tuple[str, ...] | None = None,
        limit: int = 8,
        now_ms: int | None = None,
    ) -> list[SearchHit]:
        """Search indexed documents using lexical BM25, dense vectors, or hybrid RRF. Read-only.

        Without an `embedder`, the offline one is used when the index holds offline vectors.
        If the index holds another model's vectors, the vector half is skipped.
        """
        cleaned = query.strip()
        if not cleaned or limit < 1:
            return []
        if mode not in ("hybrid", "lexical", "vector"):
            raise ValueError(f"Unknown search mode: {mode!r}. Choose hybrid, lexical, or vector.")
        if days is not None and not 1 <= days <= MAX_SEARCH_DAYS:
            raise ValueError(f"days must be between 1 and {MAX_SEARCH_DAYS}.")

        ref_ms = now_ms if now_ms is not None else int(datetime.now(UTC).timestamp() * 1000)
        since_ms = ref_ms - days * DAY_MS if days is not None else None
        pool_size = max(limit * 5, 40)
        where_extra, extra_params = self._filter_clauses(
            publication=publication, since_ms=since_ms, doc_types=doc_types)

        lex_ranks: dict[str, int] = {}
        vec_ranks: dict[str, int] = {}
        vec_scores: dict[str, float] = {}
        docs_by_id: dict[str, tuple[Any, ...]] = {}

        if mode in ("hybrid", "lexical"):
            lex_ranks, lex_docs = self._lexical_candidates(cleaned, where_extra, extra_params, pool_size)
            docs_by_id.update(lex_docs)

        if mode in ("hybrid", "vector"):
            vec_ranks, vec_scores, vec_docs = self._vector_candidates(
                cleaned, embedder or OfflineEmbedder(), where_extra, extra_params, pool_size)
            docs_by_id.update(vec_docs)

        hits: list[SearchHit] = []
        for doc_id, row in docs_by_id.items():
            l_rank = lex_ranks.get(doc_id)
            v_rank = vec_ranks.get(doc_id)
            v_score = vec_scores.get(doc_id)
            rrf = (1.0 / (RRF_K + l_rank) if l_rank is not None else 0.0) + (
                1.0 / (RRF_K + v_rank) if v_rank is not None else 0.0
            )
            if mode == "lexical":
                primary = 1.0 / (RRF_K + l_rank) if l_rank is not None else 0.0
            elif mode == "vector":
                primary = v_score if v_score is not None else 0.0
            else:
                primary = rrf

            hits.append(SearchHit(
                doc_id=doc_id,
                doc_type=str(row[1]),
                message_id=str(row[2]),
                publication=str(row[3]),
                subject=str(row[4]),
                text=str(row[5]),
                received=str(row[6]),
                internal_date=int(row[7]),
                briefing_date=str(row[8]),
                score=primary,
                rrf_score=rrf,
                lexical_rank=l_rank,
                vector_rank=v_rank,
                vector_score=v_score,
            ))

        # Slight deterministic tie-break preferring richer briefing bullets over raw subjects, then newer docs.
        type_priority = {"briefing_bullet": 2, "top_story": 1, "issue_subject": 0}
        hits.sort(
            key=lambda hit: (
                -hit.score,
                -type_priority.get(hit.doc_type, 0),
                -hit.internal_date,
                hit.doc_id,
            )
        )
        return hits[:limit]


# --- Keeping the index in step with saved files --------------------------------

def _is_default_store(store: InventoryStore) -> bool:
    # Compared by path only: asking config for the folder would create it, even during a demo.
    return store.directory.resolve() == (config.app_home() / "inventory").resolve()


def _index_saved_files(index: HybridSearchIndex) -> IndexUpdate:
    """Index every saved inventory report (oldest first) and every saved briefing.

    All reports, not only the newest: a long-window inventory followed by a short one leaves
    subjects in the live index that only the older report still holds. Damaged files are skipped.
    """
    total = IndexUpdate()
    updates = []
    for path in list_report_paths():
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(report, dict):
                updates.append(index.index_inventory(report))
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
    for path in list_briefing_paths():
        try:
            briefing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(briefing, dict):
            updates.append(index.index_briefing(briefing))
    for update in updates:
        total.written += update.written
        total.removed += update.removed
    return total


def ensure_index_built(store: InventoryStore) -> IndexUpdate:
    """Once per database (a new one, or one whose search tables an upgrade dropped), index the
    files already saved. Only the normal data folder has saved files; any other store (a demo,
    a test) starts empty."""
    index = HybridSearchIndex(store)
    if index._kv_get(KV_INDEX_BUILT):
        return IndexUpdate()
    update = _index_saved_files(index) if _is_default_store(store) else IndexUpdate()
    index._kv_set(KV_INDEX_BUILT, True)
    store.connection.commit()
    return update


def prepare_index(store: InventoryStore) -> None:
    """Ready the index for read-only searching (chat, the workbench): build it from saved files
    if this database never was, and give every entry a vector, when that costs nothing. An index
    that uses OpenAI vectors waits for a run that may call OpenAI."""
    ensure_index_built(store)
    if (embedder := resolve_embedder(allow_remote=False)) is not None:
        HybridSearchIndex(store).embed_missing(embedder)


def _embed(index: HybridSearchIndex, embedder: Embedder | None, update: IndexUpdate) -> IndexUpdate:
    if embedder is not None:
        update.embedded = index.embed_missing(embedder)
        update.embedding_tokens = int(getattr(embedder, "usage", {}).get("total_tokens", 0))
    return update


def update_index(
    store: InventoryStore,
    *,
    report: dict | None = None,
    briefing: dict | None = None,
    allow_remote: bool = False,
    client_factory: Callable[[], Any] | None = None,
) -> IndexUpdate:
    """Bring the index up to date with a report and/or briefing that was just saved."""
    index = HybridSearchIndex(store)
    total = ensure_index_built(store)
    for update in ([index.index_inventory(report)] if report else []) + (
            [index.index_briefing(briefing)] if briefing else []):
        total.written += update.written
        total.removed += update.removed
    store.connection.commit()
    return _embed(index, resolve_embedder(allow_remote=allow_remote, client_factory=client_factory), total)


def update_index_safely(store: InventoryStore, **kwargs: Any) -> IndexUpdate | None:
    """update_index for the end of a run. The index is a cache that can be rebuilt, so no
    failure here may fail the run or hide its report: say so in one line and carry on."""
    try:
        update = update_index(store, **kwargs)
    except Exception as error:  # noqa: BLE001
        with suppress(sqlite3.Error):
            store.connection.rollback()
        print(f"Search index not updated ({type(error).__name__}). "
              "Rebuild it any time with: newsletter-agent search --reindex", file=sys.stderr)
        return None
    if update.embedding_tokens:
        # stderr: `search --json` and other output that programs read must stay clean.
        print(f"Search index: {update.embedded} new entries embedded with OpenAI "
              f"({update.embedding_tokens:,} tokens).", file=sys.stderr)
    return update


def rebuild_index(store: InventoryStore, *, allow_remote: bool = True,
                  client_factory: Callable[[], Any] | None = None) -> IndexUpdate:
    """Throw the index away and build it again from the saved report and briefings."""
    index = HybridSearchIndex(store)
    index.clear()
    update = ensure_index_built(store)
    return _embed(index, resolve_embedder(allow_remote=allow_remote, client_factory=client_factory), update)


# --- Read-only search for servers and agents -----------------------------------

class SearchService:
    """Search a store's database from any thread, without ever writing to it.

    Each call opens its own read-only connection, so it is safe to run in a worker thread
    while another connection (a run in progress, the server itself) writes.
    """

    def __init__(self, database_path: Path, *, allow_remote: bool = True,
                 client_factory: Callable[[], Any] | None = None):
        self.database_path = Path(database_path)
        self.allow_remote = allow_remote
        self.client_factory = client_factory

    def _open(self) -> sqlite3.Connection:
        uri = f"{self.database_path.resolve().as_uri()}?mode=ro"
        return sqlite3.connect(uri, uri=True, timeout=BUSY_TIMEOUT_SECONDS)

    def count_documents(self) -> int:
        try:
            with closing(self._open()) as connection:
                return HybridSearchIndex(connection).count_documents()
        except sqlite3.Error:
            return 0

    def embedding_models(self) -> dict[str, int]:
        try:
            with closing(self._open()) as connection:
                return HybridSearchIndex(connection).stored_embedding_models()
        except sqlite3.Error:
            return {}

    def search(self, query: str, *, mode: SearchMode = "hybrid", publication: str | None = None,
               days: int | None = None, limit: int = 8, now_ms: int | None = None) -> list[SearchHit]:
        with closing(self._open()) as connection:
            index = HybridSearchIndex(connection)
            embedder = None
            if mode != "lexical":
                embedder = resolve_query_embedder(
                    index, allow_remote=self.allow_remote, client_factory=self.client_factory)
                if embedder is None:
                    if mode == "vector":
                        return []
                    mode = "lexical"
            return index.search(query, mode=mode, embedder=embedder, publication=publication,
                                days=days, limit=limit, now_ms=now_ms)

    async def search_async(self, query: str, **kwargs: Any) -> list[SearchHit]:
        """Run the search in a worker thread, so a slow scan never stalls the event loop."""
        return await asyncio.to_thread(lambda: self.search(query, **kwargs))


# --- CLI ----------------------------------------------------------------------

def run_search_command(
    query: str | None,
    publication: str | None = None,
    days: int | None = None,
    mode: SearchMode = "hybrid",
    limit: int = 8,
    as_json: bool = False,
    reindex: bool = False,
) -> int:
    """CLI handler for `newsletter-agent search`."""
    store = InventoryStore()
    hits: list[SearchHit] = []
    try:
        index = HybridSearchIndex(store)
        if reindex:
            try:
                update = rebuild_index(store)
            except Exception as error:  # noqa: BLE001 - say what happened without echoing private text
                print(f"The index was rebuilt for keyword search, but embedding failed ({type(error).__name__}). "
                      "Run `newsletter-agent search --reindex` again to finish.", file=sys.stderr)
                return 1
            print(f"Search index rebuilt: {index.count_documents()} entries"
                  + (f", {update.embedding_tokens:,} OpenAI embedding tokens." if update.embedding_tokens else "."))
            if not query:
                return 0
        else:
            # Also embeds entries added while OpenAI was off limits (a preflight, say). Never fatal.
            update_index_safely(store, allow_remote=True)
        if index.count_documents() == 0:
            print("No indexed briefings or inventory yet. Run `newsletter-agent inventory`, `brief`, or `demo`.")
            return 1
        hits = SearchService(store.database_path).search(
            query or "", mode=mode, publication=publication, days=days, limit=limit)
    finally:
        store.close()

    if as_json:
        print(json.dumps({"query": query, "mode": mode, "results": [h.to_dict() for h in hits]},
                         ensure_ascii=False, indent=2))
        return 0

    if not hits:
        print(f"No matches for {query!r} (mode={mode}).")
        return 0

    print(f"Search results for {query!r} (mode={mode}, {len(hits)} shown):")
    for idx, hit in enumerate(hits, start=1):
        meta = [hit.publication or "Unknown", hit.doc_type.replace("_", " ")]
        if hit.received:
            meta.append(hit.received)
        scores = [f"rrf={hit.rrf_score:.4f}"]
        if hit.lexical_rank is not None:
            scores.append(f"bm25=#{hit.lexical_rank}")
        if hit.vector_score is not None:
            scores.append(f"cos={hit.vector_score:.3f}")
        print(f"\n{idx}. {hit.text}")
        print(f"   {' · '.join(meta)}  [{', '.join(scores)}]")
        if hit.subject and hit.subject not in hit.text:
            print(f"   Subject: {hit.subject}")
    return 0
