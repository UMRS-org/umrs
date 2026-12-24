"""The institution's identity provider (ADR-137 D-8 to D-10).

Authorization code with PKCE, as a public client. The issuer makes the state,
the nonce and the PKCE verifier and exchanges the code itself, so the ID token
never passes through the person's machine or a site. An ID token counts only
when every claim below agrees; nothing else of the provider's is used.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode

import httpx
import jwt
from jwt.utils import base64url_encode

from umrs.shared.auth import JWTError, provider_key
from umrs.shared.site_tokens import CLOCK_TOLERANCE_SEC

from .config import ProviderSettings
from .refusal import Refusal

ALGORITHMS = ("RS256", "ES256")
_TIMEOUT_SEC = 10.0
_MAX_ANSWER = 64 * 1024


@dataclass(frozen=True)
class LoginSecrets:
    """What one login needs, all derived from the ``login`` value its client
    holds. The database therefore keeps nothing that could finish a login."""

    login: str

    def _derived(self, purpose: str) -> str:
        digest = hmac.new(
            self.login.encode(), purpose.encode(), hashlib.sha256
        ).digest()
        return base64url_encode(digest).decode()

    @property
    def state(self) -> str:
        return self._derived("state")

    @property
    def nonce(self) -> str:
        return self._derived("nonce")

    @property
    def begun(self) -> str:
        """What the database remembers, as a hash, until the login is completed."""
        return self.nonce

    @property
    def verifier(self) -> str:
        return self._derived("pkce verifier")

    @property
    def challenge(self) -> str:
        return base64url_encode(
            hashlib.sha256(self.verifier.encode()).digest()
        ).decode()


@dataclass(frozen=True)
class ProvenLogin:
    subject: str
    #: When the person logged in at the provider.
    proven_at: float
    second_factor: bool


def _bad_token(why: str) -> Refusal:
    return Refusal(
        "id_token_refused", f"The provider's ID token was refused: {why}", detail=why
    )


class Provider:
    def __init__(
        self, settings: ProviderSettings, client: httpx.Client | None = None
    ) -> None:
        self._settings = settings
        self._client = client or httpx.Client(
            timeout=_TIMEOUT_SEC, follow_redirects=False
        )

    def authorize_url(self, secrets: LoginSecrets) -> str:
        wanted = {
            "response_type": "code",
            "client_id": self._settings.client_id,
            "redirect_uri": self._settings.redirect_uri,
            "scope": "openid profile",
            "state": secrets.state,
            "nonce": secrets.nonce,
            "code_challenge": secrets.challenge,
            "code_challenge_method": "S256",
            "max_age": str(self._settings.max_login_age_sec),
        }
        if self._settings.requested_acr:
            wanted["acr_values"] = self._settings.requested_acr
        return f"{self._settings.authorize_url}?{urlencode(wanted)}"

    # ── code for ID token ───────────────────────────────────────────────────

    def id_token(self, code: str, secrets: LoginSecrets) -> str:
        form = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self._settings.redirect_uri,
            "client_id": self._settings.client_id,
            "code_verifier": secrets.verifier,
        }
        try:
            answer = self._post(form)
        except (httpx.HTTPError, ValueError) as exc:
            raise Refusal(
                "provider_unavailable",
                "The identity provider did not answer; start the login again",
                detail=type(exc).__name__,
            ) from None  # the cause could quote the request
        token = answer.get("id_token") if isinstance(answer, dict) else None
        if not isinstance(token, str):
            raise _bad_token("missing")
        return token

    def _post(self, form: dict[str, str]) -> Any:
        """The JSON answer. A 4xx means the code was not good."""
        with self._client.stream(
            "POST", self._settings.token_url, data=form
        ) as response:
            if 400 <= response.status_code < 500:
                raise Refusal(
                    "provider_refused", "The identity provider refused the login code"
                )
            if response.status_code != 200:
                raise ValueError("unexpected status")
            body = b""
            for chunk in response.iter_bytes():
                body += chunk
                if len(body) > _MAX_ANSWER:
                    raise ValueError("answer too long")
        return httpx.Response(200, content=body).json()

    # ── the ID token ────────────────────────────────────────────────────────

    def proven_login(
        self, id_token: str, secrets: LoginSecrets, now: float
    ) -> ProvenLogin:
        claims = self._signed_claims(id_token)
        self._check_parties(claims, secrets.nonce)
        proven_at = self._checked_times(claims, now)
        subject = claims.get(self._settings.subject_claim)
        if not isinstance(subject, str) or not 0 < len(subject) <= 255:
            raise _bad_token("no_subject")
        return ProvenLogin(subject, proven_at, self._has_second_factor(claims))

    def _signed_claims(self, token: str) -> dict[str, Any]:
        """The claims once the signature is right; no claim is judged here."""
        try:
            algorithm, key = self._key_of(token)
            return jwt.decode(
                token, key, algorithms=[algorithm], options=_SIGNATURE_ONLY
            )
        except JWTError as exc:
            if exc.reason == "idp_keys_unavailable":
                raise Refusal(
                    "provider_unavailable",
                    "The identity provider's keys could not be read; start the login again",
                    detail=exc.reason,
                ) from exc
            raise _bad_token("unknown_key") from exc
        except (jwt.PyJWTError, TypeError, ValueError) as exc:
            raise _bad_token("bad_signature") from exc

    def _key_of(self, token: str) -> tuple[str, Any]:
        """The key the header names, of the provider's published ones only."""
        header = jwt.get_unverified_header(token)
        algorithm, kid = header.get("alg"), header.get("kid")
        if (
            algorithm not in ALGORITHMS
            or "crit" in header
            or not (kid and isinstance(kid, str))
        ):
            raise ValueError("header")
        entry = provider_key(kid, self._settings.keys_url)
        if entry.get("alg", algorithm) != algorithm or entry.get("use", "sig") != "sig":
            raise ValueError("the key is for something else")
        return algorithm, jwt.PyJWK(entry, algorithm=algorithm).key

    def _check_parties(self, claims: dict[str, Any], nonce: str) -> None:
        client = self._settings.client_id
        if claims.get("iss") != self._settings.issuer:
            raise _bad_token("wrong_issuer")
        # Ours alone: a token also meant for another application is not.
        if (
            claims.get("aud") not in (client, [client])
            or claims.get("azp", client) != client
        ):
            raise _bad_token("wrong_client")
        if claims.get("nonce") != nonce:
            raise _bad_token("wrong_nonce")

    def _checked_times(self, claims: dict[str, Any], now: float) -> float:
        """When the person logged in. The tolerance is the site tokens' own."""
        times: list[Any] = [claims.get(name) for name in ("exp", "iat", "auth_time")]
        if any(type(value) is not int for value in times):
            raise _bad_token(
                "no_login_time" if type(times[2]) is not int else "bad_times"
            )
        expires, issued, login = times
        if expires + CLOCK_TOLERANCE_SEC <= now:
            raise _bad_token("expired")
        if max(issued, login) - CLOCK_TOLERANCE_SEC > now:
            raise _bad_token("not_yet_valid")
        if login + self._settings.max_login_age_sec + CLOCK_TOLERANCE_SEC <= now:
            raise _bad_token("login_too_old")
        return min(float(login), now)

    def _has_second_factor(self, claims: dict[str, Any]) -> bool:
        """``acr`` decides; ``amr`` only where the token has no ``acr``."""
        acr = claims.get("acr")
        if acr is not None:
            return isinstance(acr, str) and acr in self._settings.accepted_acr
        methods = claims.get("amr")
        return isinstance(methods, list) and any(
            method in self._settings.accepted_amr for method in methods
        )


_SIGNATURE_ONLY: Any = {
    "verify_signature": True,
    "verify_exp": False,
    "verify_iat": False,
    "verify_nbf": False,
    "verify_iss": False,
    "verify_aud": False,
    "verify_sub": False,
    "verify_jti": False,
}
