# Security

newsletter-agent handles personal email, so security reports are very welcome.

## Reporting a problem

Please use **GitHub's private vulnerability reporting**: on this repository, go to **Security → Report a vulnerability**. Please don't open a public issue for security problems.

Helpful details include what you found, how to reproduce it (with synthetic data, never real email), and what could happen.

## Scope

Things worth reporting:
- Email content reaching OpenAI outside the documented triage rules
- Email bodies, tokens, keys, or unsubscribe URLs written to disk, search tables, or logs
- Prompt-injection paths that let email text cause actions beyond a misleading summary
- HTML report, briefing, or React workbench escaping problems, such as script injection from email text
- Local workbench (`newsletter-agent ui`) security bypasses (Host/DNS rebinding, CSRF/Origin, approval bypass, rate-limit bypass in `--public-demo`, or static path traversal)
- Any path to Gmail write access

## Design safeguards

The Gmail scope is read-only. The model has no Gmail tools, and email text is treated as untrusted. Local files are owner-only, and HTML output uses a strict Content-Security-Policy. The opt-in local workbench (`newsletter-agent ui`) binds strictly to `127.0.0.1`, validates `Host`, `Origin`, and JSON `Content-Type`, serves its UI under a strict CSP, enforces per-turn agent budgets and deterministic output verification, and requires inline approval before any Gmail summarization call. The opt-in `--public-demo` flag physically refuses to start unless `--demo` (synthetic mailbox only) is also set and adds per-address and overall rate limits, and keeps visitors' data apart. Weekly security CI (`.github/workflows/security.yml`) runs `ruff --select S`, `pip-audit`, and `npm audit`. See [docs/privacy.md](docs/privacy.md) and [docs/operations.md](docs/operations.md).
