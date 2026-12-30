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


def test_security_labels_calls_admin_route_without_a_lever(monkeypatch, capsys) -> None:
    calls: list[tuple[str, str, object]] = []
    rows = [
        {
            "label_id": "label:one",
            "action_id": "action:one",
            "incident_id": "incident:one/two",
            "verdict": "correct",
            "labelled_by": "operator",
            "labelled_ts": 1.0,
            "note": "matches",
        }
    ]

    def fake_umrs_api(method, url, _args, data=None):
        calls.append((method, url, data))
        return {"labels": rows, "count": 1}

    monkeypatch.setattr(http_admin, "umrs_api", fake_umrs_api)
    args = build_parser().parse_args(["security", "labels", "incident:one/two", "--json"])
    args.umrs_url = "http://localhost:8000"
    args.admin_jwt = None

    assert args.func is http_admin._cmd_security_labels
    assert args.func(args, None) == 0
    assert calls == [
        (
            "GET",
            "http://localhost:8000/umrs/admin/security/incidents/incident%3Aone%2Ftwo/labels",
            None,
        )
    ]
    assert json.loads(capsys.readouterr().out) == rows


def test_security_labels_table_is_bounded_and_empty_history_succeeds(monkeypatch, capsys) -> None:
    response = {
        "labels": [
            {
                "label_id": "l" * 80,
                "action_id": "a" * 80,
                "verdict": "unclear",
                "labelled_by": "o" * 80,
                "labelled_ts": 1.0,
                "note": "n" * 80,
            }
        ],
        "count": 1,
    }
    monkeypatch.setattr(http_admin, "umrs_api", lambda *_args, **_kwargs: response)
    args = argparse.Namespace(
        incident_id="incident:one",
        json=False,
        umrs_url="http://localhost:8000",
        admin_jwt=None,
    )

    assert http_admin._cmd_security_labels(args, None) == 0
    output = capsys.readouterr().out
    assert "LABEL" in output
    assert "n" * 41 not in output
    assert "Total: 1 label(s)" in output

    response["labels"] = []
    assert http_admin._cmd_security_labels(args, None) == 0
    assert capsys.readouterr().out == "(no labels)\n"
