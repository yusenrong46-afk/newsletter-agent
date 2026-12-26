# Operations, Deployment & Scaling Runbook

This document covers Day-2 operations for `newsletter-agent`: local vs. containerized public-demo deployment, health and telemetry endpoints, failure-mode recovery, and the measured scaling path.

---

## 1. Deployment Modes

### Local personal workstation (default — Gmail + OpenAI)

Static HTML reports (`newsletter-agent report` and `brief`) open zero ports. When you opt into the interactive workbench:

```bash
newsletter-agent ui --port 8765
```

- Binds strictly to `127.0.0.1` (`DEFAULT_HOST`).
- `LocalSecurityMiddleware` enforces:
  - Loopback-only `Host` header allow-list (`421` against DNS rebinding).
  - Loopback-only `Origin` check on mutating `/api/*` requests (`403`).
  - Strict `Content-Type: application/json` (`415`) and 64 KB body cap (`413`).
  - `Content-Security-Policy` (`script-src 'self'`, `frame-ancestors 'none'`, `object-src 'none'`).
- Live mode **physically refuses** `--public-demo` (`ValueError("--public-demo can only be used together with --demo.")`).

### Containerized public sandbox demo (`Dockerfile` + `render.yaml`)

For a zero-credential interactive showcase (synthetic mailbox, offline router, real local tools and in-memory FastMCP server):

```bash
docker build -t newsletter-agent-demo .
docker run --rm -p 8765:8765 newsletter-agent-demo
```

Or deploy directly to Render using the checked-in [`render.yaml`](../render.yaml) Blueprint (free-tier Docker web service with `/healthz` health check).

In `--demo --public-demo` mode:
- Reads `$PORT` (default `8765`) and binds `0.0.0.0`.
- Enforces same-origin CSRF checks (`Origin` hostname must match request `Host`), `415` JSON, `413` 64 KB cap, CSP, and static path-traversal/symlink guards.
- Enables a pure-Python per-IP `SlidingWindowRateLimiter` (**30 req/min** on `/api/chat/stream`, **120 req/min** on `/api/*`, returning HTTP `429` + `Retry-After`).
- Adds caps across all visitors, so many addresses together cannot overload the container, and allows **3** open chat streams per address and **24** in total.
- Takes the client address from the last `X-Forwarded-For` entry, because a client can write the earlier ones itself. If your host puts the real address in its own header, name it in `NEWSLETTER_AGENT_CLIENT_IP_HEADER`. `render.yaml` sets `cf-connecting-ip`; **confirm on your own service that Render sets this header and overwrites a client-sent copy**, because Render does not document it.
- Keeps each visitor's overrides and feedback in memory under a random cookie, so visitors never see each other's.
- Emits single-line structured JSON request and workflow trace logs to `stderr` (never logging query text, email subjects, or credentials).

---

## 2. Health, Telemetry & Cost Inspection

Every workflow (`inventory`, `briefing`, `search`, `chat`) writes a privacy-safe row into SQLite `traces` (schema v4 — zero raw email bodies).

| Endpoint | Purpose |
|---|---|
| `GET /healthz` | Liveness/readiness probe: `{status, mode, ready, indexed_documents, uptime_seconds}` |
| `GET /api/traces?limit=50&workflow=chat` | Recent workflow spans plus aggregated `p50_ms`, `p95_ms`, `p50_ttft_ms`, `total_tokens`, `estimated_cost_usd`, `cache_hit_rate`, `error_rate`, `grounded_rate` |
| `GET /api/evals` | The best saved eval: a real-model result before an offline one, then the newest day, then the most runs. Sections missing from it are filled by offline checks and labelled offline |
| `GET /api/overrides` / `POST /api/overrides` | Persist deterministic publication category overrides and briefing mutes without mutating cached LLM classifications |
| `GET /api/feedback` / `POST /api/feedback` | Record thumbs-up/down and failure-mode tags across chat turns, search hits, and briefing bullets |
| `GET /api/feedback/export?anonymize=1` | Export anonymized eval-ready JSON cases (`newsletter-agent feedback --export out.json`) |

Enable structured JSON logging on `stderr` in local CLI or UI runs via:

```bash
NEWSLETTER_AGENT_JSON_LOGS=1 newsletter-agent ui --demo
```

---

## 3. Agent Turn Budgets & Guardrails

Every live chat turn in `chat.py` enforces an explicit `AgentTurnBudget`:
- **Max model rounds:** 5
- **Max tool executions:** 4
- **Max cumulative tokens:** 25,000
- **Max active wall-clock time:** 45.0s (**excluding human approval wait time**, so reading an inline approval card never times out a turn)

After generation, `verify_agent_answer()` deterministically strips links and flags every figure, publication and citation that tool output does not contain. The user's own words do not count as evidence.

Tokens are set aside before each model call, and a call still running at the time limit is stopped. A summary the user approved runs under its own cap (8 calls, 150,000 tokens, 5 minutes) and is always handed over, even if the turn then reaches a limit.

---

## 4. Failure-Mode Runbook

| Failure Mode | System Behavior | Operator Recovery |
|---|---|---|
| **Gmail 429 / quota rate limit** | `gmail_client.py` drops from 8-way parallel reads to `slow_mode` (1-at-a-time with 2s/4s/8s backoff) and annotates the report notes. | Let the run finish or interrupt safely (`Ctrl-C`) and resume later with `newsletter-agent inventory --resume`. |
| **OAuth token expired / revoked** | `gmail_server.py` surfaces structured `auth_error` without hanging or crashing silently. | Re-authorize read-only scope via `newsletter-agent login` and verify with `newsletter-agent check --gmail`. |
| **Interrupted scan (`Ctrl-C` / crash)** | SQLite WAL commits after every listing page and classification batch; `inventory.py` un-cancels long enough to save checkpoint + partial report. | Resume without re-billing completed batches via `newsletter-agent inventory --resume`. |
| **Corrupted SQLite database** | Only on `SQLITE_CORRUPT` / `SQLITE_NOTADB`, `store.py` quarantines `newsletter.db{,-wal,-shm}` to `newsletter.db.corrupt-<timestamp>` and rebuilds cleanly. `SQLITE_BUSY` is never quarantined. | Inspect or delete the quarantined `.corrupt-*` file and re-run `inventory`. |
| **Client disconnects mid-SSE or mid-approval** | `server.py` cancels pending `asyncio.Future` approvals, releases `active_sessions`, records a `cancelled` trace, and rolls back incomplete session history so no orphaned `function_call` breaks subsequent OpenAI Responses API calls. | Simply send the next chat turn; no session reset required. |
| **Real-model eval / workflow budget cap hit** | Stops cleanly before the next call, marks status `budget_stopped` / `incomplete`, and preserves completed items. | Raise `--max-tokens` / `--max-model-calls` explicitly if needed, or inspect cache hit rates in **Ops & Evals**. |

---

## 5. Measured Scale, Latency & Cost Benchmarks

Measured with `uv run python bench/bench_scale_and_search.py --output bench/results/scale_search.json` (384-d float32 vectors in SQLite WAL mode, 15 queries per mode):

| Scale (Docs) | SQLite DB Size | Index Throughput | FTS5 BM25 p50 / p95 | Vector Cosine p50 / p95 | Hybrid RRF p50 / p95 | Est. First Scan USD (`gpt-6-luna`) | Est. Cached Rerun USD |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **100** | 0.40 MB | 1,202 docs/s | 0.40 / 1.07 ms | 4.84 / 5.20 ms | **5.15 / 6.07 ms** | \$0.005 | \$0.0002 |
| **1,000** | 2.95 MB | 1,089 docs/s | 1.13 / 3.77 ms | 58.94 / 63.93 ms | **62.02 / 66.26 ms** | \$0.052 | \$0.003 |
| **5,000** | 14.18 MB | 613 docs/s | 5.42 / 15.58 ms | 359.02 / 390.53 ms | **395.67 / 465.23 ms** | \$0.260 | \$0.013 |

Dollar figures use \$0.10 per million input tokens and \$0.50 per million output tokens for `gpt-6-luna`, taken from third-party price lists. Check them against OpenAI's own page before budgeting; the token caps do not depend on them.

### Scaling & Migration Path

- **0 – 5,000 indexed docs (personal mailbox):** Zero-extension SQLite FTS5 + bounded Python cosine scan (`MAX_VECTOR_SCAN_DOCS = 20_000`) stays under ~400 ms p50 and ~14 MB on disk with zero native extension build pain across macOS, Linux, and Windows.
- **5,000 – 100,000 docs (power user / multi-year archive):** Swap the vector scan inside `HybridSearchIndex._vector_candidates()` to [`sqlite-vec`](https://github.com/asg017/sqlite-vec) (preserving the exact same `search_docs` / `search_fts` RRF fusion contract).
- **100,000+ docs / multi-tenant team deployment:** Replace `InventoryStore` with Postgres (`tsvector` + `pgvector` HNSW index) behind the same read-only MCP boundary and per-tenant auth/row-level security.

---

## 6. Continuous Security & Supply-Chain Hygiene

`.github/workflows/security.yml` runs weekly (Monday 06:00 UTC) and on dependency lockfile PRs:
1. `uv run ruff check --select S src/` — Bandit-equivalent Python static security analysis.
2. `uv run --with pip-audit pip-audit` — Python CVE audit against locked dependencies.
3. `npm --prefix web audit --audit-level=high` — Frontend npm supply-chain audit.
