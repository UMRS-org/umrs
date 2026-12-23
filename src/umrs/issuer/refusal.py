"""One refusal of the issuer: a code for the client, words for the audit row."""

from __future__ import annotations

from umrs_protocol.errors import PlatformError


class Refusal(Exception):
    """``name`` is a ``login.*`` code (:data:`umrs_protocol.errors.LOGIN_ERRORS`).

    ``detail`` is one word for the audit row; ``user``, ``subject`` and
    ``site`` are what was known by then. The message is what the client sees.
    None of them may hold a token, a grant, a nonce or a code.
    """

    def __init__(
        self,
        name: str,
        message: str,
        *,
        detail: str = "",
        user: str = "",
        subject: str = "",
        site: str = "",
        retry_after: int = 0,
    ) -> None:
        super().__init__(message)
        self.name = name
        self.error = PlatformError.login(name, message)
        self.detail = detail
        self.user = user
        self.subject = subject
        self.site = site
        self.retry_after = retry_after
