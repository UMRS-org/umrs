"""The login of a browser at one site's console (ADR-137 D-3 to D-5).

The browser starts at the site and comes back to it with a code for one use.
The site's gateway redeems the code, server to server, for a token of that site
alone. ``challenge`` is the PKCE challenge (S256) of a verifier that only the
starting browser has, and ``site_state`` is that browser's own state.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import sha256

from jwt.utils import base64url_encode

from .provider import LoginSecrets
from .refusal import Refusal

#: How long the way from the issuer back to the site may take.
CODE_SEC = 60
#: The provider answers one address for all logins; the state says which kind.
STATE_PREFIX = "console-"

_STATE = re.compile(r"[A-Za-z0-9_-]{32,128}")
_CHALLENGE = re.compile(r"[A-Za-z0-9_-]{43}")
_SEPARATOR = "~"  # in none of the parts


@dataclass(frozen=True)
class ConsoleLogin(LoginSecrets):
    """What the browser keeps while it is at the provider, in one cookie."""

    site: str
    site_state: str
    challenge_of_site: str

    def __post_init__(self) -> None:
        if not (
            _STATE.fullmatch(self.site_state)
            and _CHALLENGE.fullmatch(self.challenge_of_site)
        ):
            raise Refusal("bad_request", "This is not a login request of a site")

    @property
    def state(self) -> str:
        return STATE_PREFIX + super().state

    @property
    def begun(self) -> str:
        """All parts, so that a cookie with another site, state or challenge
        than the login began with names no login."""
        return f"{self.nonce}{_SEPARATOR}{self.cookie}"

    @property
    def cookie(self) -> str:
        return _SEPARATOR.join(
            (self.login, self.site, self.site_state, self.challenge_of_site)
        )

    @classmethod
    def from_cookie(cls, cookie: str) -> ConsoleLogin:
        parts = cookie.split(_SEPARATOR)
        if len(parts) != 4:
            raise Refusal(
                "not_started",
                "This browser has no such login; start again at the site",
                detail="no_cookie",
            )
        return cls(*parts)


@dataclass(frozen=True)
class ConsoleCode:
    """What a code is good for: one grant, at one site, for one address."""

    grant_hash: str
    site: str
    callback: str
    challenge: str
    expires_at: float

    def misused(self, site: str, callback: str, verifier: str, now: float) -> str:
        """Why these are not the ones the code was made for, or ``""``."""
        made = base64url_encode(sha256(verifier.encode()).digest()).decode()
        wrong = {
            "expired": self.expires_at <= now,
            "wrong_site": self.site != site,
            "wrong_callback": self.callback != callback,
            "wrong_verifier": self.challenge != made,
        }
        return next((why for why, found in wrong.items() if found), "")
