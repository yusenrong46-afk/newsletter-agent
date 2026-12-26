"""Scale, latency, disk-size, and cost benchmark for Newsletter Agent hybrid search & storage.

Measures SQLite database footprint, indexing throughput (docs/sec), and query latency
(p50/p95 ms) for BM25 (FTS5), dense vector cosine, and Hybrid RRF across 100 / 1,000 / 5,000
synthetic newsletter documents, plus projected OpenAI token and USD costs.

Usage:
    uv run python bench/bench_scale_and_search.py            # full 100 / 1,000 / 5,000 run
    uv run python bench/bench_scale_and_search.py --quick    # fast 100 / 500 smoke check
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

from newsletter_agent.search import HybridSearchIndex, OfflineEmbedder, SearchDocument, SearchMode
from newsletter_agent.store import DATABASE_NAME, InventoryStore
from newsletter_agent.telemetry import estimate_cost_usd, percentile

PUBLICATIONS = [
    "Byte Garden", "Field Notes Daily", "The Quiet Ledger", "Orbit Weekly",
    "Pixel Forge", "Grid Dispatch", "Clinical Pulse", "Transit Ledger",
    "Kernel Weekly", "Cloud Craft", "Signal Craft", "Civic Almanac",
]

TOPIC_SNIPPETS = [
    "SQLite WAL mode and FTS5 BM25 ranking keep local search queries under ten milliseconds on desktop SSDs.",
    "Central bank policy rates held steady while core consumer inflation cooled across shelter and energy.",
    "Solar sail photon pressure tests demonstrated propellant-free orbit raising for lightweight deep-space probes.",
    "Rust compiler incremental borrow checker reductions cut continuous integration build times by thirty percent.",
    "Wetland habitat restoration along urban estuaries brought river otters and native salmon runs back.",
    "Grid-scale iron-air and sodium-ion storage deployments lowered evening peak wholesale electricity prices.",
    "Hardware passkeys and WebAuthn attestation reduced phishing credential compromises across engineering teams.",
    "Randomized clinical screening trials showed earlier biomarker detection improved five-year patient survival.",
    "Bus rapid transit dedicated lanes and signal priority reduced crosstown commuter delays by twenty percent.",
    "Zero-copy serialization and structured JSON outputs eliminated schema drift in production LLM pipelines.",
]

BENCH_QUERIES = [
    "central bank monetary policy cpi",
    "SQLite WAL FTS5 ranking",
    "solar sail spacecraft propulsion",
    "wildlife habitat estuary otters",
    "battery storage electricity grid peak",
    "phishing hardware passkeys WebAuthn",
    "Rust compiler build performance",
    "clinical biomarker screening survival",
    "bus rapid transit commuter lanes",
    "structured JSON LLM schema",
    "inflation rates housing",
    "deep-space probe orbit",
    "estuary salmon conservation",
    "credential security authentication",
    "renewable grid dispatch",
]


def generate_docs(count: int, now_ms: int) -> list[SearchDocument]:
    docs: list[SearchDocument] = []
    for i in range(count):
        pub = PUBLICATIONS[i % len(PUBLICATIONS)]
        snippet = TOPIC_SNIPPETS[i % len(TOPIC_SNIPPETS)]
        day_offset = i % 90
        ts = now_ms - day_offset * 86_400_000
        received = datetime.fromtimestamp(ts / 1000.0, tz=UTC).strftime("%Y-%m-%d")
        docs.append(SearchDocument(
            doc_id=f"bench:{i}",
            doc_type="briefing_bullet" if i % 3 else "issue_subject",
            message_id=f"msg_{i}",
            publication=pub,
            subject=f"{pub} Issue #{100 + i}: Weekly engineering and policy briefing",
            text=f"{snippet} (Synthetic benchmark issue #{i} from {pub}.)",
            received=received,
            internal_date=ts,
            briefing_date=received,
        ))
    return docs


def project_costs(message_count: int) -> dict[str, dict[str, float | int]]:
    """Transparent token and USD projections for first scan, cached rerun, and daily briefing."""
    # ~65% bulk/candidate messages, ~450 input + ~70 output tokens per candidate in batches of 25.
    candidates = int(message_count * 0.65)
    first_in = candidates * 450
    first_out = candidates * 70
    # Cached rerun only classifies ~5% new arrivals.
    rerun_in = max(1, int(candidates * 0.05)) * 450
    rerun_out = max(1, int(candidates * 0.05)) * 70
    # Optional OpenAI embeddings on ~30% indexed bullets/subjects (~45 tokens/doc).
    embed_tokens = int(message_count * 0.30) * 45
    return {
        "first_scan_classification": {
            "estimated_tokens": first_in + first_out,
            "estimated_usd": estimate_cost_usd("gpt-6-luna", first_in, first_out),
        },
        "cached_rerun": {
            "estimated_tokens": rerun_in + rerun_out,
            "estimated_usd": estimate_cost_usd("gpt-6-luna", rerun_in, rerun_out),
        },
        "optional_openai_embeddings": {
            "estimated_tokens": embed_tokens,
            "estimated_usd": estimate_cost_usd("text-embedding-3-small", embed_tokens, 0),
        },
    }


def run_scale_point(doc_count: int, now_ms: int) -> dict:
    embedder = OfflineEmbedder()
    docs = generate_docs(doc_count, now_ms)
    modes: tuple[SearchMode, ...] = ("lexical", "vector", "hybrid")

    with tempfile.TemporaryDirectory(prefix="na-scale-bench-") as tmp:
        inv_dir = Path(tmp) / "inventory"
        store = InventoryStore(inv_dir)
        try:
            index = HybridSearchIndex(store)
            t0 = time.perf_counter()
            index.upsert_documents(docs, embedder=embedder)
            index_seconds = max(1e-6, time.perf_counter() - t0)
            # Checkpoint WAL so database file size reflects full durable storage cleanly.
            store.connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db_bytes = (inv_dir / DATABASE_NAME).stat().st_size

            latency_by_mode: dict[str, dict[str, float | None]] = {}
            for mode in modes:
                # Warm query cache once before sampling.
                index.search(BENCH_QUERIES[0], mode=mode, embedder=embedder, limit=8, now_ms=now_ms)
                samples: list[float] = []
                for q in BENCH_QUERIES:
                    q0 = time.perf_counter()
                    index.search(q, mode=mode, embedder=embedder, limit=8, now_ms=now_ms)
                    samples.append((time.perf_counter() - q0) * 1000.0)
                latency_by_mode[mode] = {
                    "p50_ms": percentile(samples, 50),
                    "p95_ms": percentile(samples, 95),
                    "max_ms": round(max(samples), 2),
                }
        finally:
            store.close()

    return {
        "documents": doc_count,
        "db_size_kb": round(db_bytes / 1024.0, 1),
        "db_size_mb": round(db_bytes / (1024.0 * 1024.0), 3),
        "index_seconds": round(index_seconds, 3),
        "index_docs_per_sec": round(doc_count / index_seconds, 1),
        "query_latency_ms": latency_by_mode,
        "projected_costs": project_costs(doc_count),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark hybrid search latency, SQLite size, and cost projections.")
    parser.add_argument("--quick", action="store_true", help="Run smaller 100 / 500 scales for fast verification")
    parser.add_argument("--output", metavar="FILE", help="Write JSON results to FILE")
    args = parser.parse_args(argv)

    scales = [100, 500] if args.quick else [100, 1000, 5000]
    now_ms = int(datetime(2026, 11, 20, 12, 0, tzinfo=UTC).timestamp() * 1000)
    results = []
    for count in scales:
        point = run_scale_point(count, now_ms)
        results.append(point)
        lat = point["query_latency_ms"]
        print(
            f"{count:>5} docs | DB {point['db_size_mb']:.2f} MB | "
            f"index {point['index_docs_per_sec']:>6.1f} docs/s | "
            f"FTS5 p50/p95 {lat['lexical']['p50_ms']:.2f}/{lat['lexical']['p95_ms']:.2f} ms | "
            f"Vector p50/p95 {lat['vector']['p50_ms']:.2f}/{lat['vector']['p95_ms']:.2f} ms | "
            f"Hybrid p50/p95 {lat['hybrid']['p50_ms']:.2f}/{lat['hybrid']['p95_ms']:.2f} ms",
            flush=True,
        )

    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "embedder": "offline-ngram-v1 (384-d float32)",
        "queries_per_mode": len(BENCH_QUERIES),
        "scales": results,
    }
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved: {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
