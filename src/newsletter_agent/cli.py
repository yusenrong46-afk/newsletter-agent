"""The `newsletter-agent` command."""

import argparse
import asyncio
import sys
import webbrowser
from pathlib import Path

from . import config


def command_setup(args) -> int:
    """Check each setup step and say what to do next. Never prints secrets."""
    if args.import_legacy:
        copied = config.import_legacy_data(Path(args.import_legacy).expanduser())
        print(f"Imported {len(copied)} files into {config.app_home()} (existing files were not overwritten).")
    credentials = config.credentials_dir()
    from .schedule import is_scheduled
    from .store import latest_report_path

    checks = [
        ("Data folder", True, str(config.app_home())),
        ("Google OAuth client", (credentials / "client_secret.json").exists(),
         f"save your Desktop OAuth client JSON as {credentials / 'client_secret.json'} (docs/setup-google.md)"),
        ("Gmail authorization", (credentials / "token.json").exists(), "run: newsletter-agent login"),
        (
            "OpenAI API key",
            config.has_api_key(),
            f"set OPENAI_API_KEY or put OPENAI_API_KEY=... in {config.env_file()}",
        ),
        ("Inventory report", latest_report_path() is not None, "run: newsletter-agent inventory --preflight"),
        ("Daily briefing schedule", is_scheduled(), "optional: newsletter-agent schedule 07:00"),
    ]
    for name, ok, hint in checks:
        print(f"  {'✓' if ok else '·'} {name}" + ("" if ok and name != "Data folder" else f": {hint}"))
    return 0


def command_inventory(args) -> int:
    from .inventory import run_inventory_command
    from .scan import InventoryOptions

    if args.days < 1:
        raise ValueError("--days must be at least 1")
    if args.max_messages is not None and args.max_messages < 1:
        raise ValueError("--max-messages must be at least 1")
    return run_inventory_command(InventoryOptions(
        days=args.days, preflight=args.preflight, max_messages=args.max_messages, resume=args.resume,
        approved=args.yes, max_model_calls=args.max_model_calls, max_tokens=args.max_tokens,
    ))


def command_report(args) -> int:
    from .store import latest_report_path

    path = latest_report_path("html")
    if not path:
        print("No report yet. Run: newsletter-agent inventory")
        return 1
    print(path)
    if args.open:
        webbrowser.open(path.as_uri())
    return 0


def command_check(args) -> int:
    from .gmail_client import check_connection, describe_session_failure

    try:
        asyncio.run(check_connection(live=args.gmail))
    except BaseExceptionGroup as group:
        print(f"Check failed: {describe_session_failure(group)}", file=sys.stderr)
        return 1
    return 0


def command_schedule(args) -> int:
    from .briefing import ask_yes_no
    from .schedule import install_schedule

    print(install_schedule(args.time, ask_yes_no))
    return 0


def command_unschedule(args) -> int:
    from .schedule import remove_schedule

    print(remove_schedule())
    return 0


def command_login(args) -> int:
    from .gmail_server import gmail_login

    gmail_login()
    return 0


def command_chat(args) -> int:
    from .chat import run_chat

    return run_chat()


def command_search(args) -> int:
    from .search import run_search_command

    if args.days is not None and args.days < 1:
        raise ValueError("--days must be at least 1")
    if args.limit < 1:
        raise ValueError("--limit must be at least 1")
    return run_search_command(
        query=args.query,
        publication=args.publication,
        days=args.days,
        mode=args.mode,
        limit=args.limit,
        as_json=args.json,
    )


def command_ui(args) -> int:
    from .server import run_ui_command

    return run_ui_command(
        demo=args.demo,
        port=args.port,
        open_browser=not args.no_open,
        public_demo=args.public_demo,
    )


def command_brief(args) -> int:
    from .briefing import run_briefing_command

    return run_briefing_command(approved=args.yes, scheduled=args.scheduled, open_after=args.open)


def command_demo(args) -> int:
    from .demo import run_demo

    return run_demo(args.output, args.real_model, args.open)


def command_eval(args) -> int:
    from .evaluate import run_eval_command

    return run_eval_command(real_model=args.real_model, dataset=args.dataset, output=args.output,
                            approved=args.yes, runs=args.runs,
                            judge=args.judge, max_tokens=args.max_tokens)


def command_feedback(args) -> int:
    import json

    from .store import InventoryStore

    store = InventoryStore()
    try:
        if args.export:
            payload = store.export_feedback_eval_cases(anonymize=args.anonymize)
            target = Path(args.export).expanduser()
            target.parent.mkdir(parents=True, exist_ok=True)
            config.write_private_file(target, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            print(
                f"Exported {payload['counts']['feedback_cases']} feedback case(s) and "
                f"{payload['counts']['overrides']} override(s) "
                f"({'anonymized' if payload['anonymized'] else 'raw'}) -> {target}"
            )
            return 0
        items = store.list_feedback(limit=args.limit)
        overrides = store.list_overrides()
        print(f"Feedback entries: {len(items)} · Active overrides: {len(overrides)}")
        for item in items[:20]:
            mark = "+1" if item["rating"] > 0 else "-1"
            tag = f" [{item['tag']}]" if item["tag"] else ""
            print(f"  {item['created_at']}  {mark}  {item['target_type']}:{item['target_id']}{tag}")
        for ov in overrides.values():
            parts = []
            if ov["category"]:
                parts.append(f"category={ov['category']}")
            if ov["muted"]:
                parts.append("muted")
            print(f"  override  {ov['group_key']}  ({', '.join(parts) or 'note'})")
        return 0
    finally:
        store.close()


def command_mcp_server(args) -> int:
    from .gmail_server import run_gmail_server

    run_gmail_server()
    return 0


def build_parser() -> argparse.ArgumentParser:
    from .scan import DEFAULT_MAX_MODEL_CALLS, DEFAULT_MAX_TOKENS

    parser = argparse.ArgumentParser(prog="newsletter-agent", description="Inventory and brief your Gmail newsletters.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="command")

    setup = commands.add_parser("setup", help="Check setup and show the next step")
    setup.add_argument("--import-legacy", metavar="DIR", help="Copy data from the old single-file version in DIR")
    setup.set_defaults(handler=command_setup)

    commands.add_parser("login", help="Authorize read-only Gmail access").set_defaults(handler=command_login)

    check = commands.add_parser("check", help="Test the local MCP server (add --gmail to test Gmail)")
    check.add_argument("--gmail", action="store_true", help="Also search Gmail and read one message's headers")
    check.set_defaults(handler=command_check)

    inventory = commands.add_parser("inventory", help="Find your newsletters and subscriptions")
    inventory.add_argument("--days", type=int, default=90, help="Days to scan, ending now (default 90)")
    inventory.add_argument("--preflight", action="store_true", help="Scan and estimate only; no OpenAI calls")
    inventory.add_argument("--max-messages", type=int, help="Stop after this many in-scope messages (partial)")
    inventory.add_argument("--resume", action="store_true", help="Continue the saved window, reusing finished work")
    inventory.add_argument(
        "--yes", action="store_true", help="Approve sending email content to OpenAI without a prompt"
    )
    inventory.add_argument("--max-model-calls", type=int, default=DEFAULT_MAX_MODEL_CALLS, help="Hard limit per run")
    inventory.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS, help="Hard limit per run")
    inventory.set_defaults(handler=command_inventory)

    report = commands.add_parser("report", help="Show (or --open) the latest HTML report")
    report.add_argument("--open", action="store_true", help="Open it in your browser")
    report.set_defaults(handler=command_report)

    commands.add_parser("chat", help="Ask questions about your newsletters").set_defaults(handler=command_chat)

    search = commands.add_parser("search", help="Hybrid keyword + semantic search over indexed briefings and subjects")
    search.add_argument("query", help="Topic, keyword, or question to search for")
    search.add_argument("--publication", help="Filter to publications whose name contains this text")
    search.add_argument("--days", type=int, help="Only search items from the last N days")
    search.add_argument("--mode", choices=("hybrid", "lexical", "vector"), default="hybrid",
                        help="Ranking mode (default: hybrid RRF)")
    search.add_argument("--limit", type=int, default=8, help="Maximum results to show (default: 8)")
    search.add_argument("--json", action="store_true", help="Print results as JSON")
    search.set_defaults(handler=command_search)

    ui = commands.add_parser("ui", help="Launch the local React Agent Workbench (127.0.0.1 only)")
    ui.add_argument("--demo", action="store_true",
                    help="Run with the synthetic mailbox and offline tool-calling agent (no accounts needed)")
    ui.add_argument("--public-demo", action="store_true",
                    help="Bind 0.0.0.0/$PORT with per-IP rate limiting for hosted demos (requires --demo)")
    ui.add_argument("--port", type=int, default=8765, help="Localhost port (default: 8765)")
    ui.add_argument("--no-open", action="store_true", help="Do not open the browser automatically")
    ui.set_defaults(handler=command_ui)

    brief = commands.add_parser("brief", help="Summarize new newsletter issues")
    brief.add_argument("--yes", action="store_true", help="Approve OpenAI use without a prompt")
    brief.add_argument("--open", action="store_true", help="Open the briefing in your browser")
    brief.add_argument("--scheduled", action="store_true", help=argparse.SUPPRESS)
    brief.set_defaults(handler=command_brief)

    schedule = commands.add_parser("schedule", help="Run the briefing daily, e.g. schedule 07:00")
    schedule.add_argument("time", help="24-hour time, HH:MM")
    schedule.set_defaults(handler=command_schedule)
    commands.add_parser("unschedule", help="Remove the daily briefing").set_defaults(handler=command_unschedule)

    demo = commands.add_parser("demo", help="Try everything on a synthetic mailbox (no accounts needed)")
    demo.add_argument("--output", metavar="DIR", help="Where to write index.html and briefing.html")
    demo.add_argument("--real-model", action="store_true", help="Send the synthetic emails to GPT-6 Luna (your key)")
    demo.add_argument("--open", action="store_true", help="Open the demo report in your browser")
    demo.set_defaults(handler=command_demo)

    evaluate = commands.add_parser("eval", help="Measure classification quality on labelled synthetic emails")
    evaluate.add_argument("--real-model", action="store_true",
                          help="Use the real model (your OpenAI key); only the bundled synthetic emails are sent")
    evaluate.add_argument("--dataset", metavar="FILE",
                          help="A JSONL dataset to score offline instead of the bundled one")
    evaluate.add_argument("--output", metavar="DIR",
                          help="Where to save the results (default ~/.newsletter-agent/evals)")
    evaluate.add_argument("--yes", action="store_true", help="With --real-model: approve without a prompt")
    evaluate.add_argument("--runs", type=int, default=1, metavar="N",
                          help="Repeat the eval N times (1-10) and report the mean and range")
    evaluate.add_argument("--judge", action="store_true",
                          help="With --real-model: also have the model grade whether agent answers are supported")
    evaluate.add_argument("--max-tokens", type=int, default=1_000_000, metavar="N",
                          help="With --real-model: hard token cap for the whole command (default 1,000,000)")
    evaluate.set_defaults(handler=command_eval)

    feedback = commands.add_parser("feedback", help="List user feedback/overrides or export anonymized eval cases")
    feedback.add_argument("--list", action="store_true", help="Print saved feedback and overrides")
    feedback.add_argument("--export", metavar="FILE", help="Write eval-ready JSON cases to FILE")
    feedback.add_argument("--anonymize", action=argparse.BooleanOptionalAction, default=True,
                          help="Hash identifying fields when exporting (default: enabled)")
    feedback.add_argument("--limit", type=int, default=50, help="Maximum feedback items to display (default: 50)")
    feedback.set_defaults(handler=command_feedback)

    commands.add_parser("mcp-server", help="Run the Gmail MCP server (used internally)").set_defaults(
        handler=command_mcp_server)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # A Windows console may not encode every character in email subjects; never crash on one.
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower().replace("-", "") != "utf8":
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1
