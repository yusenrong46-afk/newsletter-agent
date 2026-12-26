"""The inventory workflow:

    freeze window -> list IDs -> read metadata -> triage -> preflight
      -> approval -> classify in batches -> count in Python -> report
"""

import asyncio
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime

from . import config
from .classify import (
    MODEL,
    ModelClient,
    build_preflight,
    classify_pending,
    confirm_paid_run,
    make_openai_client,
    plan_classification,
)
from .gmail_client import describe_session_failure, open_gmail_client
from .html_report import render_html_report
from .report import build_report, render_preflight, render_report
from .scan import (
    InventoryOptions,
    InventoryRun,
    in_scope_records,
    refresh_unread_flags,
    scan_mailbox,
    start_or_resume_state,
    triage_messages,
)
from .store import InventoryStore
from .telemetry import TraceRecord, log_json_event


def finish_run(run: InventoryRun, demo: bool = False) -> dict:
    """Save the checkpoint and reports. Partial runs produce a report too."""
    run.store.save_metadata()
    run.store.save_classifications()
    run.save_checkpoint()
    report = build_report(run)
    from .search import HybridSearchIndex, resolve_embedder

    allow_remote = not demo and report["run"]["status"] not in ("preflight", "awaiting_approval")
    HybridSearchIndex(run.store).index_inventory(report, embedder=resolve_embedder(allow_remote=allow_remote))
    if run.listing_complete:
        # Only a complete listing shows the full picture; never prune after a partial one.
        run.store.prune(run.state.window_end_ms, config.load_config()["retention_days"])

    total_ms = int((time.perf_counter() - run.started_monotonic) * 1000)
    run_status = str(report["run"]["status"])
    trace_status = (
        "ok" if run_status in ("complete", "preflight")
        else ("declined" if run_status == "awaiting_approval"
              else ("budget_stopped" if run.budget_exhausted
                    else ("cancelled" if run.interrupted else "error")))
    )
    usage = report.get("usage", {})
    trace = TraceRecord(
        workflow="inventory",
        mode="demo" if demo else "live",
        status=trace_status,
        model="offline-demo" if demo else MODEL,
        total_ms=total_ms,
        model_calls=int(run.model_calls_this_run),
        input_tokens=int(usage.get("input_tokens", 0) or 0),
        output_tokens=int(usage.get("output_tokens", 0) or 0),
        total_tokens=int(run.tokens_this_run),
        cache_hits=int(run.metadata_from_cache + run.classified_from_cache),
        cache_misses=int(run.metadata_fetched + run.classified_now),
        grounded=bool(report.get("reconciliation", {}).get("ok", True)),
        tools=[{"name": "gmail_scan_and_classify", "duration_ms": total_ms, "ok": trace_status == "ok"}],
        error_code=str(run.failures[0].get("error", "")) if run.failures else "",
    )
    trace_dict = trace.to_dict()
    run.store.insert_trace(trace_dict)
    log_json_event("workflow_trace", workflow="inventory", status=trace_status, total_ms=total_ms,
                   tokens=trace.total_tokens, cost_usd=trace_dict["estimated_cost_usd"])

    if run.options.quiet:
        return report
    text = render_report(report)
    paths = run.store.save_report(report, text, render_html_report(report, demo=demo))
    run.report_paths = [str(path) for path in paths]
    report["report_paths"] = run.report_paths
    if report["run"]["status"] in ("preflight", "awaiting_approval"):
        print(f"Run status: {report['run']['status']}. No email was sent to OpenAI by this step.")
    else:
        print(text)
    print("Saved privately:")
    for path in run.report_paths:
        print(f"  {path}")
    return report


async def run_inventory(gmail, options: InventoryOptions, store: InventoryStore,
                        openai_factory: Callable[[], ModelClient] = make_openai_client, confirm=confirm_paid_run,
                        now: datetime | None = None, demo: bool = False) -> dict:
    moment = now or datetime.now(UTC)
    state, resumed = start_or_resume_state(options, store, moment)
    run = InventoryRun(options=options, store=store, state=state, resumed=resumed)
    try:
        await scan_mailbox(run, gmail)

        records = in_scope_records(run)
        triage = triage_messages(records)
        pending = plan_classification(run, records, triage)
        run.preflight = build_preflight(run, records, triage, pending)
        if not options.quiet:
            print(render_preflight(run.preflight))

        if options.preflight:
            run.mode = "preflight"
        elif pending and not run.failures:
            if options.approved or confirm(run.preflight):
                try:
                    openai_client = openai_factory()
                except (ValueError, OSError) as error:
                    run.failures.append({"stage": "openai_setup", "error": "openai_setup", "detail": str(error)})
                else:
                    await classify_pending(run, gmail, openai_client, pending)
            else:
                run.mode = "awaiting_approval"

        await refresh_unread_flags(run, gmail)
    except asyncio.CancelledError:
        # Ctrl-C arrives as a cancellation. Clear it so the partial report can be saved.
        run.interrupted = True
        task = asyncio.current_task()
        if task is not None:
            task.uncancel()
    run.slow_mode = bool(getattr(gmail, "slow_mode", False))
    return finish_run(run, demo=demo)


async def inventory_with_real_gmail(options: InventoryOptions) -> dict:
    store = InventoryStore()
    store.lock()
    report = None
    try:
        async with open_gmail_client() as gmail:
            report = await run_inventory(gmail, options, store)
    except BaseExceptionGroup:
        # Ctrl-C also stops the server, so closing the connection can fail. The
        # report is already saved by then, and that failure must not hide it.
        if report is None:
            raise
    finally:
        store.unlock()
        store.close()
    return report


def exit_code_for(status: str) -> int:
    if status == "interrupted":
        return 130
    if status == "awaiting_approval" and not sys.stdin.isatty():
        return 2
    return 0 if status in ("complete", "preflight", "awaiting_approval") else 1


def run_inventory_command(options: InventoryOptions) -> int:
    try:
        report = asyncio.run(inventory_with_real_gmail(options))
    except KeyboardInterrupt:
        print("\nInterrupted. Saved work is kept; continue with --resume.", file=sys.stderr)
        return 130
    except BaseExceptionGroup as group:
        print(f"Inventory stopped: {describe_session_failure(group)}", file=sys.stderr)
        return 1
    return exit_code_for(report["run"]["status"])
