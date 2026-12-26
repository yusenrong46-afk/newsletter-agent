"""Privacy-safe operational telemetry, cost estimation, and trace aggregation.

Records workflow latency (TTFT, tool duration, approval wait, total ms), token usage,
estimated USD cost, cache hit rates, and verification status. Raw email bodies, email
content, and credentials are never recorded here.
"""

from __future__ import annotations

import json
import math
import os
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

# Indicative list-rate pricing (USD per 1M tokens) used strictly for local cost estimates.
# Actual OpenAI billing depends on the active account pricing for the configured model.
# gpt-6-luna list rates were last checked in December 2026.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-4o-mini": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
    "offline-demo-agent": (0.0, 0.0),
    "offline-ngram-v1": (0.0, 0.0),
    "offline": (0.0, 0.0),
}
DEFAULT_MODEL_PRICING: tuple[float, float] = (0.40, 1.60)  # Unknown models: err on the high side.


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int = 0) -> float:
    """Estimate USD cost from token counts. Always 0.0 for offline/demo models."""
    key = (model or "").strip().lower()
    if key.startswith("offline"):
        return 0.0
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(key, DEFAULT_MODEL_PRICING)
    cost = (max(0, int(input_tokens)) * in_rate + max(0, int(output_tokens)) * out_rate) / 1_000_000.0
    return round(cost, 6)


def percentile(values: Sequence[int | float], pct: float) -> float | None:
    """Nearest-rank percentile over non-empty numeric samples."""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


@dataclass
class TraceRecord:
    """One privacy-safe operational trace for inventory, briefing, search, or chat."""

    workflow: str  # inventory | briefing | search | chat
    mode: str  # demo | live
    status: str  # ok | declined | budget_stopped | error | cancelled
    model: str
    total_ms: int
    trace_id: str = field(default_factory=lambda: f"tr_{uuid.uuid4().hex[:16]}")
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="milliseconds"))
    ttft_ms: int | None = None
    approval_wait_ms: int = 0
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float | None = None
    cache_hits: int = 0
    cache_misses: int = 0
    grounded: bool | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    error_code: str = ""

    def resolved_cost_usd(self) -> float:
        if self.estimated_cost_usd is not None:
            return round(float(self.estimated_cost_usd), 6)
        in_tok = self.input_tokens
        out_tok = self.output_tokens
        if in_tok == 0 and out_tok == 0 and self.total_tokens > 0:
            in_tok = self.total_tokens
        return estimate_cost_usd(self.model, in_tok, out_tok)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "created_at": self.created_at,
            "workflow": self.workflow,
            "mode": self.mode,
            "status": self.status,
            "model": self.model,
            "ttft_ms": self.ttft_ms,
            "total_ms": int(self.total_ms),
            "approval_wait_ms": int(self.approval_wait_ms),
            "model_calls": int(self.model_calls),
            "input_tokens": int(self.input_tokens),
            "output_tokens": int(self.output_tokens),
            "total_tokens": int(self.total_tokens),
            "estimated_cost_usd": self.resolved_cost_usd(),
            "cache_hits": int(self.cache_hits),
            "cache_misses": int(self.cache_misses),
            "grounded": self.grounded,
            "tools": list(self.tools),
            "error_code": self.error_code,
        }


def sanitize_tool_trace_summary(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only operational tool metadata (name, duration_ms, ok); never raw payloads."""
    cleaned: list[dict[str, Any]] = []
    for item in tools:
        cleaned.append({
            "name": str(item.get("name", ""))[:64],
            "duration_ms": int(item.get("duration_ms", 0) or 0),
            "ok": bool(item.get("ok", True)),
        })
    return cleaned


def log_json_event(event: str, *, force: bool = False, **fields: Any) -> None:
    """Emit one structured JSON log line to stderr when JSON logging is enabled."""
    if not force and os.environ.get("NEWSLETTER_AGENT_JSON_LOGS", "").strip() not in ("1", "true", "yes"):
        return
    payload = {
        "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
        "event": event,
        **fields,
    }
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), file=sys.stderr, flush=True)


def summarize_trace_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute operational p50/p95 latencies, cost, cache hit rate, and grounding rate."""
    totals = [int(r["total_ms"]) for r in rows if r.get("total_ms") is not None]
    ttfts = [int(r["ttft_ms"]) for r in rows if r.get("ttft_ms") is not None]
    total_tokens = sum(int(r.get("total_tokens", 0) or 0) for r in rows)
    total_cost = round(sum(float(r.get("estimated_cost_usd", 0.0) or 0.0) for r in rows), 6)
    cache_hits = sum(int(r.get("cache_hits", 0) or 0) for r in rows)
    cache_misses = sum(int(r.get("cache_misses", 0) or 0) for r in rows)
    cache_total = cache_hits + cache_misses
    errors = sum(1 for r in rows if r.get("status") in ("error", "budget_stopped"))
    grounded_rows = [r["grounded"] for r in rows if r.get("grounded") is not None]
    by_workflow: dict[str, int] = {}
    for r in rows:
        wf = str(r.get("workflow", "other"))
        by_workflow[wf] = by_workflow.get(wf, 0) + 1

    return {
        "count": len(rows),
        "p50_ms": percentile(totals, 50),
        "p95_ms": percentile(totals, 95),
        "p50_ttft_ms": percentile(ttfts, 50),
        "p95_ttft_ms": percentile(ttfts, 95),
        "total_tokens": total_tokens,
        "estimated_cost_usd": total_cost,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "cache_hit_rate": round(cache_hits / cache_total, 4) if cache_total else None,
        "error_count": errors,
        "error_rate": round(errors / len(rows), 4) if rows else 0.0,
        "grounded_rate": (
            round(sum(1 for g in grounded_rows if g) / len(grounded_rows), 4) if grounded_rows else None
        ),
        "by_workflow": by_workflow,
    }
