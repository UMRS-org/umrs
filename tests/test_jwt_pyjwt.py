"""PyJWT compatibility and failure paths for shared UMRS authentication."""

import ast
import json
import time
from pathlib import Path

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm
from umrs.shared import auth

SECRET = "test-umrs-hmac-key-not-for-production"
ROOT = Path(__file__).resolve().parents[1]


def _imports_python_jose(path: Path) -> bool:
    for node in ast.walk(ast.parse(path.read_bytes())):
        if isinstance(node, ast.Import) and any(
            alias.name.split(".")[0] == "jose" for alias in node.names
        ):
            return True
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "jose":
            return True
    return False


def test_no_first_party_module_imports_python_jose() -> None:
    offenders = [
        str(path.relative_to(ROOT))
        for directory in ("src", "tests", "packages")
        for path in (ROOT / directory).rglob("*.py")
        if _imports_python_jose(path)
    ]
    assert not offenders, f"python-jose was removed; use PyJWT instead: {offenders}"


def _configure(monkeypatch, jwks):
    monkeypatch.setenv("JWT_JWKS_URL", "https://idp.example/jwks")
    monkeypatch.setenv("JWT_ISSUER", "https://idp.example/")
    monkeypatch.setenv("JWT_AUDIENCE", "r4-api")
    monkeypatch.setattr(auth, "_jwks_cache", jwks)
    monkeypatch.setattr(auth, "_jwks_fetched_at", float("-inf"))
    monkeypatch.setattr(auth, "_jwks_fetch_failed", False)


def _rsa_material(kid):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = {
        "kid": kid,
        "alg": "RS256",
        "use": "sig",
        **json.loads(RSAAlgorithm.to_jwk(private_key.public_key())),
    }
    return private_key, jwk


def _rs256_token(private_key, kid="current", **overrides):
    now = int(time.time())
    payload = {
        "sub": "scientist-1",
        "project_id": "project-1",
        "iss": "https://idp.example/",
        "aud": "r4-api",
        "iat": now,
        "exp": now + 300,
        **overrides,
    }
    return jwt.encode(payload, private_key, algorithm="RS256", headers={"kid": kid})


def test_rs256_round_trip_rotation_and_wrong_signature(monkeypatch):
    private_key, rotated = _rsa_material("rotated")
    _configure(monkeypatch, {"keys": []})
    monkeypatch.setattr(auth, "_fetch_jwks", lambda _url: {"keys": [rotated]})

    claims = auth.validate_jwt(_rs256_token(private_key, kid="rotated"), SECRET)
    assert claims["sub"] == "scientist-1"

    other_key, _ = _rsa_material("rotated")
    with pytest.raises(auth.JWTError, match="JWT validation failed"):
        auth.validate_jwt(_rs256_token(other_key, kid="rotated"), SECRET)


def test_hs256_api_token_and_required_subject(monkeypatch):
    _, jwk = _rsa_material("current")
    _configure(monkeypatch, {"keys": [jwk]})
    now = int(time.time())
    token = jwt.encode({"sub": "api-user", "exp": now + 300}, SECRET, algorithm="HS256")
    assert auth.validate_jwt(token, SECRET)["sub"] == "api-user"

    missing_sub = jwt.encode({"exp": now + 300}, SECRET, algorithm="HS256")
    with pytest.raises(auth.JWTError, match="sub"):
        auth.validate_jwt(missing_sub, SECRET)


def test_malformed_selected_jwk_uses_umrs_jwt_error(monkeypatch):
    private_key, _ = _rsa_material("broken")
    _configure(monkeypatch, {"keys": [{"kid": "broken", "kty": "RSA"}]})
    with pytest.raises(auth.JWTError, match="Invalid RS256 JWKS key"):
        auth.validate_jwt(_rs256_token(private_key, kid="broken"), SECRET)


@pytest.mark.parametrize(
    "claims",
    [{"iss": "https://wrong.example/"}, {"aud": "wrong-api"}, {"exp": 0}],
)
def test_rs256_rejects_wrong_context_or_expiry(monkeypatch, claims):
    private_key, jwk = _rsa_material("current")
    _configure(monkeypatch, {"keys": [jwk]})
    with pytest.raises(auth.JWTError, match="JWT validation failed"):
        auth.validate_jwt(_rs256_token(private_key, **claims), SECRET)


@pytest.mark.parametrize(
    "failure",
    [TimeoutError("timeout"), json.JSONDecodeError("bad json", "doc", 0)],
)
def test_jwks_fetch_failures_stay_typed(monkeypatch, failure):
    private_key, _ = _rsa_material("current")
    _configure(monkeypatch, None)

    def fail_fetch(_url):
        raise failure

    monkeypatch.setattr(auth, "_fetch_jwks", fail_fetch)
    with pytest.raises(auth.JWTError, match="Could not load JWKS signing keys"):
        auth.validate_jwt(_rs256_token(private_key), SECRET)


def test_hs_token_cannot_use_a_jwks_kid_to_change_algorithms(monkeypatch):
    _, jwk = _rsa_material("current")
    _configure(monkeypatch, {"keys": [jwk]})
    now = int(time.time())
    token = jwt.encode(
        {"sub": "api-user", "exp": now + 300},
        SECRET,
        algorithm="HS256",
        headers={"kid": "current"},
    )
    with pytest.raises(auth.JWTError, match="alg value is not allowed"):
        auth.validate_jwt(token, SECRET)
