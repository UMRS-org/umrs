#!/usr/bin/env python3
"""Fail when pytest JUnit evidence contains an unapproved or missing skip.

Each non-comment baseline row is ``<exact count> | <full normalized reason>``.
Reason matching is exact after whitespace normalization and removal of
pytest's optional ``Skipped: `` prefix; prefixes, globs and wildcards have no
special meaning. A row whose observed count differs in either direction fails,
so the explicit baseline can only shrink. Missing, malformed and test-case-free
JUnit files fail instead of looking like a run with no skips.

Usage: python scripts/skip_gate.py JUNIT.xml [BASELINE]
"""

from __future__ import annotations

import ast
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

DEFAULT_ALLOWLIST = Path(__file__).resolve().parents[1] / "tests" / "allowed_skips.txt"
_COLLECTION = "collection skipped"
_FORBIDDEN_REASON_PARTS = (
    "could not import",
    "no module named",
    "dependencies unavailable",
    "package unavailable",
    "package not installed",
    "kubernetes package not installed",
    "not installed",
    "standalone checkout",
    "parent checkout",
    "not in this checkout",
    "site.yaml not found",
    "fixtures missing",
    "moved test",
    "placeholder",
    "todo",
    "not implemented",
    "not there yet",
    "postgres",
    "database_url",
    "db-url",
    "db_url",
    "no database",
    "needs the umrs-r4 extension",
)


def forbidden_baseline_reason(reason: str) -> str | None:
    """Name the forbidden skip class in a proposed baseline row, if any."""
    lowered = reason.lower()
    if "*" in reason:
        return "wildcard"
    if "s3" in lowered or "minio adapter needs" in lowered:
        return "missing S3 service/tool"
    for part in _FORBIDDEN_REASON_PARTS:
        if part in lowered:
            return f"forbidden skip class ({part})"
    return None


class SkipGateError(ValueError):
    """Invalid gate input or evidence."""


def normalize_reason(message: str, text: str = "") -> str:
    """Return one exact, comparable reason from a JUnit skipped element."""
    reason = message.strip()
    if reason == _COLLECTION and text:
        try:
            value = ast.literal_eval(text.strip())
            reason = str(value[-1]) if isinstance(value, (tuple, list)) and value else text.strip()
        except (ValueError, SyntaxError, IndexError, TypeError):
            reason = text.strip()
    return " ".join(reason.removeprefix("Skipped: ").split())


def skip_reason(message: str, text: str) -> str:
    """Backward-compatible name for the normalization helper."""
    return normalize_reason(message, text)


def junit_skips(path: Path) -> list[str]:
    """Read normalized reasons and require actual test-case evidence."""
    cases = list(ET.parse(path).getroot().iter("testcase"))
    if not cases:
        raise SkipGateError(f"JUnit evidence contains no test cases: {path}")
    reasons = []
    for case in cases:
        for child in case:
            if child.tag == "skipped":
                reasons.append(normalize_reason(child.get("message") or "", child.text or ""))
    return reasons


def _allowlist_row(raw: str, path: Path, line_number: int) -> tuple[int, str] | None:
    line = raw.strip()
    if not line or line.startswith("#"):
        return None
    count_text, separator, reason_text = line.partition("|")
    reason = normalize_reason(reason_text)
    count = int(count_text) if count_text.strip().isdigit() else 0
    if not separator or count < 1 or not reason:
        raise SkipGateError(f"{path}:{line_number}: expected '<positive count> | <full reason>'")
    forbidden = forbidden_baseline_reason(reason)
    if forbidden is not None:
        raise SkipGateError(f"{path}:{line_number}: {forbidden} is not an allowed baseline row")
    return count, reason


def read_allowlist(path: Path) -> list[tuple[int, str]]:
    """Parse exact-count, exact-reason rows and reject ambiguous baselines."""
    rows: list[tuple[int, str]] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        row = _allowlist_row(raw, path, line_number)
        if row is None:
            continue
        count, reason = row
        if reason in seen:
            raise SkipGateError(f"{path}:{line_number}: duplicate reason {reason!r}")
        seen.add(reason)
        rows.append((count, reason))
    return rows


def evaluate(reasons: list[str], rows: list[tuple[int, str]]) -> list[str]:
    """Return every unlisted, missing, excess and stale skip discrepancy."""
    allowed = {reason: limit for limit, reason in rows}
    seen: Counter[str] = Counter()
    problems = []
    for reason in reasons:
        if not reason:
            problems.append("skip without a normalized reason")
        elif reason not in allowed:
            problems.append(f"unlisted skip reason: {reason!r}")
        else:
            seen[reason] += 1
    for limit, reason in rows:
        got = seen[reason]
        if got > limit:
            problems.append(f"{got} skips > {limit} allowed: {reason!r}")
        elif got < limit:
            problems.append(f"allowlist only shrinks: lower {limit} -> {got} for {reason!r}")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    allowlist = Path(argv[2]) if len(argv) == 3 else DEFAULT_ALLOWLIST
    try:
        reasons = junit_skips(Path(argv[1]))
        problems = evaluate(reasons, read_allowlist(allowlist))
    except (OSError, UnicodeError, ET.ParseError, SkipGateError) as exc:
        print(f"::error::skip gate evidence: {exc}", file=sys.stderr)
        return 1
    for problem in problems:
        print(f"::error::skip gate: {problem}")
    print(f"skip gate: {len(reasons)} skips, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
