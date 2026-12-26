"""Check an answer's figures and publication names against tool output, in plain Python.

This catches invented numbers and misattributed publications. It cannot judge meaning: a sentence
that uses real names and real figures but draws the wrong conclusion still passes, and so does a
number written as a word. The eval measures those with labelled cases and an optional model judge.
"""

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from .gmail_client import remove_links

_FIGURE = re.compile(r"(?<![\w.])#?\d[\d,]*(?:\.\d+)?")
_LIST_MARKER = re.compile(r"^\s*(?:[-*]\s+)?\d{1,2}[.)]\s+", re.MULTILINE)
_PERIOD = re.compile(r"\b(\d{1,3})[\s-]*(?:days?|weeks?|months?|hours?)\b", re.IGNORECASE)
_BARE_DOMAIN = re.compile(
    r"(?<![\w@.-])(?:[a-z0-9-]+\.)+(?:com|net|org|io|co|dev|app|info|biz|xyz|top|site|online|shop|link|"
    r"ru|cn|example|test)\b(?![\w-])", re.IGNORECASE)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")


def strip_links(text: str, keep: Iterable[str] = ()) -> str:
    """Remove links, email addresses, and bare domains that are not part of a real publication name."""
    names = [name.casefold() for name in keep if name]

    def replace(match: re.Match[str]) -> str:
        domain = match.group().casefold()
        return match.group() if any(domain in name for name in names) else "[link]"

    return _BARE_DOMAIN.sub(replace, _EMAIL.sub("[address]", remove_links(text)))


def _normalize(figure: str) -> str:
    """'1,204', '06' and '6.0' compare equal to '1204', '6' and '6'."""
    value = float(figure.replace(",", "").lstrip("#"))
    return str(int(value)) if value == int(value) else str(value)


def figures_in(text: str) -> list[str]:
    return [_normalize(match) for match in _FIGURE.findall(text)]


@dataclass
class Evidence:
    """Everything the tools returned in this conversation: the text, and the figures it supports."""

    text: str = ""
    figures: set[str] = field(default_factory=set)
    sources: int = 0

    def add_text(self, raw: str) -> None:
        """Add a stored tool result. One cut off at the size limit is no longer JSON, but still text."""
        try:
            output = json.loads(raw)
        except json.JSONDecodeError:
            self._add_raw(raw)
            return
        if isinstance(output, dict):
            self.add_output(output)

    def add_output(self, output: dict[str, Any]) -> None:
        if "error" in output:
            return  # A failed tool supports nothing.
        self._add_raw(json.dumps(output, ensure_ascii=False))
        self._add_derived(output)

    def _add_raw(self, raw: str) -> None:
        self.sources += 1
        self.text += " " + raw.casefold()
        # JSON puts numbers next to quotes, T and Z, so read every run of digits here.
        self.figures.update(_normalize(match) for match in re.findall(r"\d[\d,]*(?:\.\d+)?", raw)
                            if match.strip(","))

    def _add_derived(self, value: Any) -> None:
        """Counts, column totals, and unread shares: arithmetic a reader can redo from the output."""
        if isinstance(value, list):
            self.figures.add(str(len(value)))
            rows = [row for row in value if isinstance(row, dict)]
            for key in ("received", "unread"):
                if rows and all(isinstance(row.get(key), int) for row in rows):
                    self.figures.add(str(sum(row[key] for row in rows)))
            for item in value:
                self._add_derived(item)
        elif isinstance(value, dict):
            for part, whole in (("unread", "received"), ("subscription_unread", "subscription_messages")):
                top, bottom = value.get(part), value.get(whole)
                if isinstance(top, int) and isinstance(bottom, int) and bottom > 0:
                    share = 100 * top / bottom
                    self.figures.update({_normalize(f"{share:.0f}"), _normalize(f"{share:.1f}"),
                                         str(bottom - top)})
            for item in value.values():
                self._add_derived(item)


@dataclass
class GroundingResult:
    grounded: bool | None
    unsupported_figures: list[str]
    unsupported_publications: list[str]


def check_grounding(answer: str, evidence: Evidence, *, question: str = "",
                    known_publications: Iterable[str] = ()) -> GroundingResult:
    prose = _LIST_MARKER.sub("", answer)
    # The user's own time span ("the last 7 days") may be repeated back. Their other figures may not:
    # agreeing with "I get 500 newsletters, right?" is exactly the mistake to catch.
    asked_periods = {_normalize(value) for value in _PERIOD.findall(question)}
    prose = _PERIOD.sub(lambda m: "" if _normalize(m.group(1)) in asked_periods else m.group(), prose)
    figures = sorted({f for f in figures_in(prose) if f not in evidence.figures}, key=float)

    lower_answer, lower_question = answer.casefold(), question.casefold()
    publications = sorted({
        name for name in known_publications
        if name and re.search(rf"(?<!\w){re.escape(name.casefold())}(?!\w)", lower_answer)
        and name.casefold() not in evidence.text and name.casefold() not in lower_question})

    if figures or publications:
        grounded: bool | None = False
    else:
        grounded = True if evidence.sources else None
    return GroundingResult(grounded, figures[:8], publications[:8])
