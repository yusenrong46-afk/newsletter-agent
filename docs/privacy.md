# Privacy: exactly what goes where

## Access

| | |
|---|---|
| Gmail permission | `gmail.readonly` only. The code cannot send, draft, delete, label, mark as read or unsubscribe |
| Gmail access path | A local MCP server on your computer with two tools, `search_emails` and `read_email` |
| Tracking | No link, image or unsubscribe URL in an email is ever fetched or visited |

## What is sent to OpenAI

Nothing is sent until you approve: interactively, with `--yes`, or once with `newsletter-agent schedule`, which asks for consent. Each run has a hard budget.

| Triage result (from headers only) | Sent for classification |
|---|---|
| Has mailing-list evidence (`List-Id`, `List-Unsubscribe`, `Precedence: bulk`, `Feedback-ID`, campaign headers, or a Promotions/Updates/Forums label) | Sender, subject, those signals, and up to 2,000 body characters with links removed |
| 3+ messages from one address, no such evidence | Sender, subject, and signals; **no body** |
| Neither | **Nothing** |

- **Briefings** send up to 6,000 characters (links removed) of each new message already classified as an editorial newsletter. That text is sent **twice**: once to write the bullets, and once more, beside those bullets, so a fact-checking pass can remove any the text does not support. A third pass that picks the top stories receives the bullets only, never the email text. Set `fact_check = false` or `top_stories = false` under `[briefing]` in `config.toml` to turn either pass off.
- **Chat & Agent Workbench (`chat`, `ui`):** send your questions plus totals, publication lists, and search hits from your saved local data. Summaries of specific issues read Gmail and call OpenAI only after you confirm (in the terminal for `chat`, or inline in the UI for `ui`).
- **Search embeddings:** `inventory`, `brief`, `search`, and `ui` compute search embeddings locally with `OfflineEmbedder` by default — nothing extra is sent to OpenAI for indexing or search. Set `embedder = "openai"` under `[search]` in `config.toml` to opt into `text-embedding-3-small` during approved live runs (only subscription subjects and fact-checked bullets are embedded, never raw email bodies).
- **Retention:** all requests use `store=False`, which asks OpenAI not to store the responses. OpenAI's own data policies still apply.
- **Prompt injection:** every prompt labels email text as untrusted data, and the bullets one pass hands to the next are labelled the same way. The classifier, summarizer, fact-checker and editor have no tools. The fact-checker can only remove a bullet, never rewrite one.

## What is stored on your computer

Everything is in `~/.newsletter-agent/`, or the folder set by `NEWSLETTER_AGENT_HOME`. The folders are mode 0700 and the files are 0600.

| Path | Contents |
|---|---|
| `credentials/` | Your OAuth client, Gmail token, and OpenAI key |
| `inventory/newsletter.db` | A SQLite database (plus its `-wal`/`-shm` files, schema v4) with nine tables: **metadata** (sender, subject, date, labels, and List-ID; `List-Unsubscribe` is stored only as yes/no, because the URL is often personal), **classifications** (labels, publication names, and short rationales), **kv** (checkpoints for `--resume`), the hybrid search index (**search_docs**, **search_fts**, **search_embeddings** — storing only fact-checked briefing bullets, top stories, subscription subjects, and their vectors), and Day-2 operational tables (**traces** — latency, token/cost counts, tool names, and verification status without queries or email text; **user_overrides** — your manual category overrides and mute flags; **user_feedback** — thumbs-up/down ratings, failure tags, and a fixed list of allowed fields, so questions, answers and email text are never kept). Records older than `retention_days` (default 180) are pruned from metadata, classifications, search tables, traces, and feedback after a complete scan, never inside the window of a saved checkpoint |
| `inventory/*.json.migrated` | Backups of the JSON caches used by version 0.1, kept after their one-time import into `newsletter.db`. Safe to delete |
| `inventory/reports/` | JSON, Markdown, and HTML reports |
| `briefings/` | Briefing pages: summaries, plus the subjects of their sources |
| `logs/` | Output from scheduled briefings (counts, no email content) |
| `evals/` | Results of `newsletter-agent eval`: scores on the bundled invented emails only, never your mail |
| `briefing.cmd` (Windows only) | The small script Task Scheduler runs for the daily briefing |

The daily schedule itself is one small file outside this folder: a LaunchAgent in `~/Library/LaunchAgents/` on macOS, or a service and timer in `~/.config/systemd/user/` on Linux. `newsletter-agent unschedule` removes it.

Static HTML reports (`report`, `brief`) open no ports. The interactive React workbench (`newsletter-agent ui`) is opt-in, binds only to `127.0.0.1`, rejects non-loopback `Host` headers (DNS rebinding) and cross-origin or non-JSON `POST`s, and serves its bundle under a strict Content-Security-Policy with no third-party network loads. The `--public-demo` flag used for hosted sandbox containers refuses to boot unless `--demo` (synthetic data only) is also set. Feedback exports (`newsletter-agent feedback --export` and `GET /api/feedback/export`) replace identifying fields with hashes by default (`--anonymize`), using a random key that never leaves your computer.

**Email bodies are never written to disk.** They exist in memory only while a batch is being processed.

To remove everything, delete `~/.newsletter-agent/` and revoke access at <https://myaccount.google.com/permissions>.

## What is printed

The free preflight prints aggregate numbers only. Full reports, which you choose to run, show publication names, senders, and example subjects in your terminal and in the private files.
