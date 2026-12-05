"""Shared synthetic RS-0 admin JWTs for core and extension route tests."""

from __future__ import annotations

import time

from jose import jwt as jose_jwt

SECRET = "test-jwt-secret-not-real"


def _jwt(sub: str, roles: list[str], project: str = "ops") -> str:
    claims = {"sub": sub, "roles": roles, "project_id": project, "exp": int(time.time()) + 600}
    return jose_jwt.encode(claims, SECRET, algorithm="HS256")


def _bearer(sub: str = "root", roles: list[str] | None = None) -> dict[str, str]:
    return {"Authorization": f"Bearer {_jwt(sub, roles or ['admin'])}"}
