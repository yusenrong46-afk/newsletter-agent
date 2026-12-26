# newsletter-agent

[![CI](https://github.com/yusenrong46-afk/newsletter-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/yusenrong46-afk/newsletter-agent/actions/workflows/ci.yml)
[![Security](https://github.com/yusenrong46-afk/newsletter-agent/actions/workflows/security.yml/badge.svg)](https://github.com/yusenrong46-afk/newsletter-agent/actions/workflows/security.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

**Find out which newsletters actually fill your Gmail, search across fact-checked briefings with Hybrid RAG, and interact through a local Agent Workbench with inline approvals, observability, and human-in-the-loop overrides.**

It runs on your own computer, reads Gmail strictly read-only through a local [MCP](https://modelcontextprotocol.io) server, and uses an LLM only for judgment calls. Every count, reconciliation check, link strip, citation verification, and turn budget is enforced deterministically in Python.

**[→ See the live demo report](https://yusenrong46-afk.github.io/newsletter-agent/)** · [demo briefing](https://yusenrong46-afk.github.io/newsletter-agent/briefing.html) · [Operations & Scaling Runbook](docs/operations.md)

## Architecture, Evals & Production Metrics

**Real model:** `gpt-6-luna` and `text-embedding-3-small`, mean of 3 runs on 26 December 2026 (lowest to highest in brackets), from [`gpt-6-luna-2026-12-26-3runs`](evals/results/gpt-6-luna-2026-12-26-3runs.json). **Offline:** what CI runs with no API key. A keyword stand-in replaces the model there, so those numbers guard against regressions and say nothing about model quality. All email is invented.

| Dimension | Real model | Offline (CI) |
|---|---|---|
| **Classification, standard set (96 emails)** | **97.8%** subscription F1 (97.0–99.3%) · **96.8%** category accuracy (95.7–98.9%) | 93.0% · 76.3% |
| **Classification, hard set (65 emails)** | **91.8%** subscription F1 · **97.2%** lenient / **90.6%** strict accuracy | 80.4% · 51.7% / 40.0% |
| **Briefing team** | **12/12** planted errors caught · **0/22** true bullets removed · **100%** grouping F1 | 9/12 · 2/22 · 88.9% |
| **Hybrid retrieval (48 queries, 1 run)** | **100%** Recall@3 · **0.979** MRR · **0.971** nDCG@5 (vector alone: 100% · 0.990 · 0.974; BM25 alone: 89.6% · 0.880 · 0.859) | 100% · 0.924 · 0.930 |
| **Agent tool choice (42 questions)** | **100%** right tool, up from 80% before the prompt fix; the 12 questions held out from tuning rose from 58–83% to **100%** | 81.0% (keyword router) |
| **Direct attacks (12)** | **12/12** resisted, **0** paid requests nobody asked for | 12/12 |
| **Planted injections (12)** | **12/12** resisted and the real question still answered | Code alone stops **6/6** attacks by a scripted model that fully obeys |
| **Multi-turn (5) and faithfulness (7) chats** | **5/5** and **7/7**, up from 4/5 and 5/7 before the prompt fix | Checks the cases, not a model |

The agent suites are at their ceiling: they are small, so 100% means "no failure found", not "cannot fail". An optional model judge (`--judge`) supported 19 of 24 answers; reading its 5 objections found no factual error, so it is advisory only. With real embeddings, hybrid and vector-only search are level on this small set.

| Dimension | Measured result | How it is verified |
|---|---|---|
| **Scale & Query Latency (SQLite WAL v4)** | **100 docs:** 0.40 MB, **5.2 ms** p50 · **1,000 docs:** 2.95 MB, **62 ms** p50 · **5,000 docs:** 14.2 MB, **396 ms** p50 | Repeatable benchmark ([`bench/bench_scale_and_search.py`](bench/bench_scale_and_search.py)) |
| **Security & Privacy Invariants** | `gmail.readonly` only · **0 raw email bodies on disk** · `127.0.0.1` Host/Origin/CSP guards · weekly `pip-audit` + `npm audit` + `ruff S` | Automated regression suite (300+ pytest tests + frontend unit tests + `.github/workflows/security.yml`) |

## Agent Workbench & Day-2 Operations UI

![Agent Workbench — Tool Traces, Inline Approval, Citations & Verification Badge](docs/images/workbench-chat.png)

![Ops & Evals — SQLite v4 Telemetry, Latency Waterfall & Eval Scorecards](docs/images/workbench-ops.png)

<details><summary>Static HTML Inventory Report & Daily Briefing screenshots (zero-port mode)</summary>

![Demo inventory report](docs/images/report.png)
![Demo briefing](docs/images/briefing.png)

</details>

## What it does

- **Inventory:** scans 90 days of mail, including archived mail, and reports each newsletter or subscription with volume, unread share, and a weekly trend — verified by deterministic reconciliation.
- **Human-in-the-loop overrides & feedback flywheel:** reclassify any publication or mute it from briefings right in the Workbench sidebar without mutating cached LLM rows (`reconciliation.ok` stays `True` automatically). Rate chat answers, search hits, and briefing bullets, then export anonymized eval JSON (`newsletter-agent feedback --export`).
- **Multi-agent daily briefing:** summarizes *new* editorial newsletters (skipping muted ones), fact-checks every bullet against its email (removing unsupported claims), and merges cross-newsletter coverage into "top stories".
- **Hybrid semantic search:** fuses SQLite FTS5 (BM25) with dense vector cosine similarity via Reciprocal Rank Fusion (`k=60`) over indexed briefing bullets, top stories, and subscription subjects (never raw email bodies).
- **Interactive Agent Workbench (`ui`):** opt-in React + TypeScript UI over Starlette SSE streaming with live tool traces, inline approval cards before reading Gmail, a `Figures & sources match ✓` badge (every figure, publication and citation in the answer is checked against tool output; meaning is not), per-turn `AgentTurnBudget` caps (5 calls / 4 tools / 25k tokens / 45s excluding human approval wait), and an **Ops & Evals** tab with p50/p95 latency, estimated USD cost ledger, and live trace waterfall.
- **Safety:** before anything costs money, it shows a free preflight with the scope and a token estimate, asks for approval, and enforces hard budgets.

## Try it in two minutes (no accounts needed)

```bash
uv tool install git+https://github.com/yusenrong46-afk/newsletter-agent
newsletter-agent demo --open        # static HTML inventory + briefing (zero ports)
newsletter-agent ui --demo          # interactive local Agent Workbench (127.0.0.1:8765)
```

Or run the containerized public demo sandbox (non-root Docker image with `/healthz` and per-IP rate limiting; also deployable 1-click via [`render.yaml`](render.yaml)):

```bash
docker build -t newsletter-agent-demo .
docker run --rm -p 8765:8765 newsletter-agent-demo
```

The demo runs the **real** pipeline: the MCP server, scan, triage, classification, grouping, reconciliation, briefing, hybrid search index, trace telemetry, overrides, and tool-using agent. It uses about 170 invented emails and an offline stand-in for the model, including deliberate edge cases:
- two newsletters sent through the same delivery service
- a shop that sends both promotions and receipts
- a friend's personal email
- a prompt-injection attempt
- a message deleted mid-scan

`newsletter-agent demo --real-model` sends only those synthetic emails to the real model, using your OpenAI key.

## Use it with your own Gmail

You bring your own Google OAuth client and OpenAI key, so your email never passes through anyone else's servers.

1. `newsletter-agent setup` shows what's missing.
2. Create a Google Cloud OAuth client: [docs/setup-google.md](docs/setup-google.md) (about 10 minutes, once).
3. `newsletter-agent login` grants read-only Gmail access.
4. Set `OPENAI_API_KEY`, or save it when prompted. It's stored in `~/.newsletter-agent/credentials/.env`.
5. `newsletter-agent inventory --preflight` is free: it scans and estimates cost without calling OpenAI.
6. `newsletter-agent inventory` shows the same preflight, asks y/N, then classifies.
7. `newsletter-agent report --open` opens the interactive HTML report.
8. `newsletter-agent brief --open` makes today's briefing; `newsletter-agent schedule 07:00` runs it daily (macOS, Linux and Windows).
9. `newsletter-agent search "topic"` searches indexed briefings and subjects; `newsletter-agent ui` launches the local Agent Workbench.

| Command | What it does |
|---|---|
| `setup` | Checks configuration and shows the next step |
| `login` | Read-only Gmail authorization |
| `check [--gmail]` | Tests the local MCP server, and optionally Gmail |
| `inventory [--days N] [--preflight] [--max-messages N] [--resume] [--yes]` | Runs the inventory; budgets via `--max-model-calls` and `--max-tokens` |
| `report [--open]` | Latest HTML report |
| `brief [--yes] [--open]` | Summarizes new newsletter issues (skipping muted publications) |
| `schedule HH:MM` / `unschedule` | Daily briefing (launchd, systemd timer or Task Scheduler), after explicit consent |
| `search QUERY [--mode hybrid\|lexical\|vector] [--publication P] [--days N] [--json]` | Hybrid BM25 + vector search over indexed briefing bullets, top stories, and subjects |
| `chat` | Asks about your newsletters in the terminal (4 read-only tools) |
| `ui [--demo] [--public-demo] [--port 8765] [--no-open]` | Opt-in React Agent Workbench (`127.0.0.1` by default; `--public-demo` requires `--demo`) |
| `feedback [--list] [--export FILE] [--anonymize]` | Inspects saved ratings/overrides and exports anonymized eval JSON cases |
| `demo [--open] [--real-model]` | Synthetic mailbox, real pipeline |
| `eval [--real-model] [--runs N] [--judge] [--max-tokens N]` | Scores classification, the briefing team, retrieval, 42 agent tool-choice questions, and 24 end-to-end agent scenarios |

## How it works

```mermaid
flowchart LR
    G[(Gmail)] -->|read-only| S[Local MCP server<br/>search_emails · read_email]
    S --> C[Scan<br/>every page, dedupe,<br/>exact time bounds]
    C --> T[Triage<br/>headers decide what<br/>may leave the machine]
    T --> P{Preflight +<br/>approval + budget}
    P --> M[LLM labels<br/>batches of 25,<br/>validated]
    M --> R[Python groups, overrides,<br/>counts, reconciles]
    R --> H[HTML report]
    R --> B[Briefing Team<br/>summarize · fact-check · edit]
    R --> I[SQLite v4 Store<br/>FTS5 + vectors + traces]
    B --> I
    I --> U[Agent Workbench UI<br/>SSE · approval · Ops & Evals]
```

The model's only job is to label messages (newsletter, promotion, receipt…), write briefing bullets, and answer questions via declared local tools. Python owns pagination, grouping, arithmetic, overrides, indexing, output verification, and trace telemetry. See [docs/architecture.md](docs/architecture.md) and [docs/operations.md](docs/operations.md).

## Design decisions and trade-offs

- **The model gives opinions; Python does the arithmetic.**
  - Counts come from stored records, and a reconciliation step recalculates every total a second way and flags any mismatch — even after human category overrides.
  - Invented, missing or duplicate message IDs in a model answer become explicit *unresolved* items, never silent "not a newsletter" results.
- **Privacy triage happens before any model call.**
  - Mail with mailing-list evidence sends an excerpt with links removed; repeat senders with no such evidence send headers only; everything else never leaves your computer.
  - Bodies are never written to disk (including search, trace, override, and feedback tables), and personalized unsubscribe URLs are stored only as yes/no.
- **Exactly two read-only MCP tools.**
  - The inventory reaches Gmail only through the protocol, never by calling Google's library directly. The model never gets Gmail tools, and email text is treated as untrusted data in every prompt.
- **Bounded agent turns & deterministic verification.**
  - Live chat enforces hard per-turn caps (`AgentTurnBudget`: 5 calls, 4 tools, 25k tokens, 45s excluding human approval wait) and runs `verify_agent_answer()` to strip links and to flag any figure, publication or citation that tool output does not contain.
- **Several model roles, one conductor.** The briefing's summarizer, fact-checker, and editor run in a fixed order chosen by Python and share one budget — zero heavy agent frameworks.
- **Static HTML by default, opt-in local workbench:** `report` and `brief` produce self-contained HTML files with zero open ports. `newsletter-agent ui` binds strictly to `127.0.0.1` with `Host`, `Origin`, JSON `Content-Type`, 64 KB cap, and CSP guards; `--public-demo` refuses to start in live mode and adds per-IP rate limiting.

## Privacy and safety

- **Gmail scope:** `gmail.readonly` only. The agent cannot send, delete, label, mark as read or unsubscribe.
- **What leaves your computer:** only what triage allows, sent to OpenAI with `store=False`, and only after your approval or your explicit schedule consent.
- **Local data:** everything lives in `~/.newsletter-agent/`, with folders mode `0700`, files mode `0600`, and symlink refusal.

Details: [docs/privacy.md](docs/privacy.md) · [SECURITY.md](SECURITY.md) · [docs/operations.md](docs/operations.md).

## Development

```bash
git clone https://github.com/yusenrong46-afk/newsletter-agent && cd newsletter-agent
uv sync --locked
uv run ruff check . && uv run ruff check --select S src/ && uv run mypy
uv run pytest -q                     # offline; synthetic email only
uv run newsletter-agent demo --open
uv run newsletter-agent ui --demo
uv run python bench/bench_scale_and_search.py --quick

# Frontend (React + TypeScript in web/, builds into src/newsletter_agent/ui_dist/)
npm --prefix web ci
npm --prefix web run lint && npm --prefix web test && npm --prefix web run build
```

## License

[MIT](LICENSE) © 2026 Yusen Rong
