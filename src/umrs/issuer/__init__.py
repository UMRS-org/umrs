"""The login issuer (ADR-137): one login, then a short token for each site.

A process of its own beside the site servers. It proves who a person is, keeps
the hash of one login grant, and exchanges the grant for a token that is good
at one site for an hour. Each site has its own signing key, which only this
process holds; the sites verify with the public halves
(:mod:`umrs.shared.site_tokens`).

- ``config``    the settings; any wrong value stops the start
- ``keys``      the signing keys and the public key files
- ``provider``  the institution's identity provider
- ``security_key``  the signature of a FIDO2 key
- ``store``     the database
- ``service``   the decisions
- ``app``       the HTTP routes
- ``cli``       ``umrs-issuer``

Operator guide: ``doc/login_issuer.md``.
"""
