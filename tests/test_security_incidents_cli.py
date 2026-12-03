"""``umrs-server admin security`` HTTP read commands (ADR-088 S-D61b)."""

from __future__ import annotations

import argparse
import json

from umrs.cli.admin import http_admin
from umrs.cli.admin.main import build_parser


def test_security_group_is_registered_and_read_only() -> None:
    args = build_parser().parse_args(
        ["security", "list", "--venue", "rccs", "--severity", "high", "--limit", "20", "--json"]
    )
    assert args.group == "security"
    assert args.action == "list"
    assert args.func is http_admin._cmd_security_list
    shown = build_parser().parse_args(["security", "show", "incident:one"])
    assert shown.func is http_admin._cmd_security_show


def test_security_list_calls_admin_route_without_a_lever(monkeypatch, capsys) -> None:
    calls: list[tuple[str, str]] = []
    rows = [{"incident_id": "incident:one", "rule_id": "r", "event_count": 20}]
    monkeypatch.setattr(
        http_admin,
        "umrs_api",
        lambda method, url, _args, _data=None: (
            calls.append((method, url)) or {"incidents": rows, "count": 1}
        ),
    )
    args = argparse.Namespace(
        venue="rccs",
        rule_id="",
        severity="high",
        limit=20,
        json=True,
        umrs_url="http://localhost:8000",
        admin_jwt=None,
    )
    assert http_admin._cmd_security_list(args, None) == 0
    assert calls[0][0] == "GET"
    assert calls[0][1].startswith("http://localhost:8000/umrs/admin/security/incidents?")
    assert json.loads(capsys.readouterr().out) == rows
