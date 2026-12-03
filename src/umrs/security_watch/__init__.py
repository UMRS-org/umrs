"""UMRS Security Watch: rules, detectors and T0/shadow runner (ADR-088 W1).

A foundation module (ADR-088 D-1): it never imports ``umrs.api`` or
``umrs.server``, so the watch's rules and detectors carry no route,
lifespan or request state. This slice holds:

- :mod:`.rules`: the versioned rules pack, the packaged default
  (``rules/default.yaml``) plus a site overlay by rule id.
- :mod:`.detectors`: one parameterised ``SELECT`` per rule, run through a
  read-only role inside a read-only transaction; hits carry ids and counts.

S-D61b adds durable incidents, site-config notification sinks, the shadow T1
log and the kill-switch-driven runner. The admin route lives in the API layer.
Nothing here executes a containment lever: the watch is monotone (D-2) and W3
execution needs later per-site evidence and owner approval (D-5).
"""

from __future__ import annotations

from umrs.security_watch.detectors import (
    DetectionResult,
    Hit,
    WriterRoleRefused,
    assert_read_only,
    build_query,
    run_pack,
    run_rule,
)
from umrs.security_watch.incidents import Incident, IncidentStore, ShadowAction
from umrs.security_watch.rules import (
    SITE_RULES_ENV,
    Rule,
    RulePack,
    RulePackError,
    load_rule_pack,
    site_rules_path,
)

__all__ = [
    "SITE_RULES_ENV",
    "DetectionResult",
    "Hit",
    "Incident",
    "IncidentStore",
    "Rule",
    "RulePack",
    "RulePackError",
    "ShadowAction",
    "WriterRoleRefused",
    "assert_read_only",
    "build_query",
    "load_rule_pack",
    "run_pack",
    "run_rule",
    "site_rules_path",
]
