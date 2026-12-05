"""The demo runs the real pipeline offline, on invented mail only."""

import asyncio
import json
from datetime import UTC, datetime

from newsletter_agent import classify, demo
from newsletter_agent.classify import ClassificationBatch
from newsletter_agent.cli import main

NOW = datetime(2026, 11, 6, 12, 0, tzinfo=UTC)


class RecordingModel(demo.OfflineModel):
    def __init__(self):
        super().__init__()
        self.inputs = []

    async def parse(self, text_format, input, **kwargs):
        self.inputs.append((text_format, json.loads(input)))
        return await super().parse(text_format, input, **kwargs)


def run(tmp_path):
    model = RecordingModel()
    report, briefing = asyncio.run(demo.run_demo_async(tmp_path / "site", lambda: model, True, NOW))
    return report, briefing, model


def test_demo_reconciles_and_shows_the_interesting_cases(tmp_path):
    (tmp_path / "site").mkdir()
    report, briefing, model = run(tmp_path)
    counts = report["counts"]
    assert report["reconciliation"]["ok"] and report["run"]["status"] == "complete"
    assert counts["excluded_by_reason"] == {"outside_window": 4, "label_sent": 2}
    assert counts["unavailable"] == 1  # The message deleted mid-scan.

    groups = {g["group_key"]: g for g in report["publications_observed"] + report["publications_provisional"]}
    # Same delivery service (mailhost.example), still two publications.
    assert "list:bytegarden.mailhost.example" in groups and "list:fieldnotes.mailhost.example" in groups
    assert groups["sender:news@trailhead.example"]["other_messages_same_identity"] == {"transactional": 6}

    sent_ids = {item["id"] for fmt, data in model.inputs if fmt is ClassificationBatch for item in data["messages"]}
    assert not any(message_id.startswith("sam") for message_id in sent_ids)  # Personal mail never leaves.
    assert "orbit-injection" in sent_ids
    assert briefing["counts"]["summarized"] >= 4


def test_demo_writes_a_labelled_site(tmp_path):
    (tmp_path / "site").mkdir()
    run(tmp_path)
    for name in ("index.html", "briefing.html"):
        html = (tmp_path / "site" / name).read_text(encoding="utf-8")
        assert "DEMO DATA" in html and "Content-Security-Policy" in html


def test_offline_summary_skips_an_html_heading_that_repeats_the_subject():
    # An HTML-only issue's first paragraph is often the subject with no full stop.
    issue = {"subject": "Field Notes Daily: River otters return",
             "text": "Field Notes Daily: River otters return\nVolunteers counted otters on three rivers."}
    assert demo.summarize_offline(issue) == ["Volunteers counted otters on three rivers."]


def test_offline_summary_ends_a_sentence_at_a_line_break():
    issue = {"subject": "Weekly notes", "text": "A heading with no stop\nThe body sentence. A second one."}
    assert demo.summarize_offline(issue) == ["A heading with no stop"]
    assert demo.summarize_offline({"subject": "Only", "text": "Only"}) == []


def test_demo_briefing_has_no_run_together_html_issue(tmp_path):
    (tmp_path / "site").mkdir()
    _, briefing, _ = run(tmp_path)
    texts = [bullet["text"] if isinstance(bullet, dict) else bullet
             for section in briefing["sections"] for issue in section["issues"] for bullet in issue["bullets"]]
    assert "Volunteers counted otters on three rivers." in texts
    assert not any("River otters return Volunteers" in text for text in texts)


def test_demo_command_needs_no_accounts(tmp_path, monkeypatch):
    def no_real_model():
        raise AssertionError("The offline demo must not create an OpenAI client.")

    monkeypatch.setattr(classify, "make_openai_client", no_real_model)
    assert main(["demo", "--output", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "index.html").exists()
