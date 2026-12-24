"""Measured shadow precision per Security Watch action type (ADR-088 W3 precondition).

ADR-088 lets an action be switched on only after at least 14 days of shadow
mode, at least 10 would-be actions of that type, and at least 0.9 precision
against human labels. This module reads the shadow actions and their newest
human labels and says, per action type, whether those three numbers hold.

It measures and prints. It switches nothing on: enabling an action stays a
site-config change the maintainer makes. Nothing here is imported by the
watch's runner, read tools or model contract, so a verdict never reaches the
watch's own model.

How the three numbers are read:

- shadow days: from the first would-be action of that type until now;
- would-be actions: the shadow rows of that type, and at least 10 of them must
  carry a ``correct`` or ``wrong`` label, so one kind label on one row out of
  ten can not make a type eligible;
- precision: ``correct / (correct + wrong)`` over each action's newest label;
  ``unclear`` and unlabelled actions are left out of both sides.

``eligible`` is always false while the watch is off (kill switch or site
configuration): a stopped watch is not in shadow mode.

``python -m umrs.security_watch.precision [--venue NAME] [--json]`` prints the
same read from the server's database.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from umrs.security_watch.incidents import ACTIONS, IncidentStore, LabelCounts

MIN_SHADOW_DAYS = 14
MIN_WOULD_BE_ACTIONS = 10
MIN_PRECISION = Fraction(9, 10)
_DAY_SECONDS = 86400.0

WATCH_OFF = "watch_off"
TOO_FEW_SHADOW_DAYS = "shadow_days_below_14"
TOO_FEW_ACTIONS = "would_be_actions_below_10"
TOO_FEW_JUDGED = "judged_labels_below_10"
PRECISION_TOO_LOW = "precision_below_0.9"


@dataclass(frozen=True)
class ActionPrecision:
    """The measurement of one action type and what still blocks it."""

    action: str
    would_be_actions: int
    first_shadow_ts: float | None
    last_shadow_ts: float | None
    shadow_days: float
    correct: int
    wrong: int
    unclear: int
    precision: float | None
    eligible: bool
    blockers: tuple[str, ...]

    @property
    def labelled(self) -> int:
        return self.correct + self.wrong + self.unclear

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "would_be_actions": self.would_be_actions,
            "first_shadow_ts": self.first_shadow_ts,
            "last_shadow_ts": self.last_shadow_ts,
            "shadow_days": self.shadow_days,
            "labelled": self.labelled,
            "correct": self.correct,
            "wrong": self.wrong,
            "unclear": self.unclear,
            "precision": self.precision,
            "eligible": self.eligible,
            "blockers": list(self.blockers),
        }


def watch_is_on(env: Mapping[str, str] | None = None) -> bool:
    """Whether the watch runs here: kill switch and site configuration.

    Anything unreadable (no site file, a misspelt switch) counts as off, so an
    unknown state can never make an action look eligible.
    """
    try:
        from umrs.orchestrator.site_config import load_site_config
        from umrs.security_watch.runner import watch_settings

        environ = os.environ if env is None else env
        return bool(watch_settings(load_site_config().extra, environ).enabled)
    except Exception:  # noqa: BLE001 — unknown is off: eligibility fails closed
        return False


def _shadow_days(counts: LabelCounts, now: float) -> float:
    if counts.first_shadow_ts is None:
        return 0.0
    return round(max(0.0, now - counts.first_shadow_ts) / _DAY_SECONDS, 2)


def _blockers(counts: LabelCounts, *, days: float, watch_on: bool) -> tuple[str, ...]:
    judged = counts.correct + counts.wrong
    checks = (
        (not watch_on, WATCH_OFF),
        (days < MIN_SHADOW_DAYS, TOO_FEW_SHADOW_DAYS),
        (counts.would_be_actions < MIN_WOULD_BE_ACTIONS, TOO_FEW_ACTIONS),
        (judged < MIN_WOULD_BE_ACTIONS, TOO_FEW_JUDGED),
        (judged == 0 or Fraction(counts.correct, judged) < MIN_PRECISION, PRECISION_TOO_LOW),
    )
    return tuple(name for failed, name in checks if failed)


def measure(counts: LabelCounts, *, now: float, watch_on: bool) -> ActionPrecision:
    """One action type's numbers; ``eligible`` only when nothing blocks it."""
    judged = counts.correct + counts.wrong
    days = _shadow_days(counts, now)
    blockers = _blockers(counts, days=days, watch_on=watch_on)
    return ActionPrecision(
        action=counts.action,
        would_be_actions=counts.would_be_actions,
        first_shadow_ts=counts.first_shadow_ts,
        last_shadow_ts=counts.last_shadow_ts,
        shadow_days=days,
        correct=counts.correct,
        wrong=counts.wrong,
        unclear=counts.unclear,
        precision=round(counts.correct / judged, 4) if judged else None,
        eligible=not blockers,
        blockers=blockers,
    )


def measure_all(
    rows: Iterable[LabelCounts], *, now: float, watch_on: bool
) -> list[ActionPrecision]:
    """Every known action type, in name order; a type with no row has zeros."""
    known = {row.action: row for row in rows if row.action in ACTIONS}
    return [
        measure(known.get(action, LabelCounts(action=action)), now=now, watch_on=watch_on)
        for action in sorted(ACTIONS)
    ]


def precision_report(
    store: IncidentStore,
    *,
    venue: str = "",
    now: float | None = None,
    watch_on: bool | None = None,
) -> dict[str, Any]:
    """The read behind the admin route and the printer."""
    current = time.time() if now is None else now
    running = watch_is_on() if watch_on is None else watch_on
    measured = measure_all(store.label_counts(venue=venue), now=current, watch_on=running)
    return {
        "venue": venue,
        "watch_on": running,
        "generated_ts": current,
        "thresholds": {
            "shadow_days": MIN_SHADOW_DAYS,
            "would_be_actions": MIN_WOULD_BE_ACTIONS,
            "precision": float(MIN_PRECISION),
        },
        "actions": [row.as_dict() for row in measured],
    }


def _table_row(row: Mapping[str, Any]) -> tuple[str, ...]:
    precision = row["precision"]
    return (
        str(row["action"]),
        f"{row['shadow_days']:.1f}",
        str(row["would_be_actions"]),
        str(row["labelled"]),
        f"{row['correct']}/{row['wrong']}/{row['unclear']}",
        "-" if precision is None else f"{precision:.2f}",
        "yes" if row["eligible"] else "no",
        ",".join(row["blockers"]) or "-",
    )


_HEADER = (
    "ACTION",
    "SHADOW_DAYS",
    "WOULD_BE",
    "LABELLED",
    "CORRECT/WRONG/UNCLEAR",
    "PRECISION",
    "ELIGIBLE",
    "BLOCKERS",
)


def format_report(report: Mapping[str, Any]) -> str:
    """The report as a plain table. ``eligible`` is a measurement, not a switch."""
    rows = [_HEADER, *(_table_row(row) for row in report["actions"])]
    widths = [max(len(row[col]) for row in rows) for col in range(len(_HEADER))]
    lines = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows]
    watch = "on" if report["watch_on"] else "off"
    lines.append(f"watch: {watch}; venue: {report['venue'] or '(all)'}")
    lines.append("eligible is a measurement; switching an action on is a site-config change.")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the precision read from the server's database."""
    parser = argparse.ArgumentParser(
        prog="python -m umrs.security_watch.precision",
        description="Measured shadow precision per Security Watch action type.",
    )
    parser.add_argument("--venue", default="", help="Only incidents of this site")
    parser.add_argument("--json", action="store_true", help="Print JSON, not a table")
    args = parser.parse_args(argv)
    from umrs.shared.pg import get_default_sync_pool

    pool = get_default_sync_pool()
    if pool is None:
        print("security watch precision: no database configured", file=sys.stderr)
        return 2
    report = precision_report(IncidentStore(pool=pool), venue=args.venue.strip())
    print(json.dumps(report, indent=2) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
