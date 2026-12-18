import contextlib
import os
import re
from urllib.parse import unquote, unquote_plus, urlsplit

from umrs.shared.config import get_resolved_umrs_subdir
from umrs.shared.config_identity import UNREADABLE_ROLE

ENABLE_PRETTY_PRINT = False  # disabled by default; enable with CLI flag
VISION_STACK = os.environ.get("VISION_STACK", "umrs")
RIVAULT_REMOTE_PORT = int(os.environ.get("RIVAULT_REMOTE_PORT", "-1"))
_UMRS_SERVER_DB_USER = "umrs_server_db_user"
_UMRS_SERVER_DB_NAME = "umrs"
_DB_HOST = "localhost"
_DB_PORT = "5432"
_DB_SUPERUSER = "postgres"
_DB_CREDENTIALS_FILENAME = os.path.join("credentials", "db_credentials.ini")


def get_default_db_subdir():
    return get_resolved_umrs_subdir("tasks_database")


def _default_rivault_script_path(filename):
    return get_resolved_umrs_subdir("rivault_data", filename)


def get_rivault_slurm_script(fully_qualified_domain_name):
    env_script = os.environ.get("RIVAULT_SLURM_SCRIPT")
    if env_script:
        return env_script
    if "plafrim" in fully_qualified_domain_name:
        return _default_rivault_script_path("serve-model-plafrim.slurm")
    return _default_rivault_script_path("serve-model.slurm")


def get_jens_rivault_slurm_script():
    return os.environ.get(
        "JENS_RIVAULT_SLURM_SCRIPT",
        _default_rivault_script_path("serve-model-jens.slurm"),
    )


def get_rivault_remote_port():
    port = RIVAULT_REMOTE_PORT
    if port > 0:
        return port
    # Fall back to SiteConfig (loaded from site.yaml or env-only defaults)
    try:
        from umrs.orchestrator.site_config import get_site_config

        return get_site_config().network.litellm_port
    except Exception:
        # Silent -1 → downstream tunnel arms fall back to port 4000 with no
        # evidence of why the configured port was lost. Keep the fallback but
        # make the degradation observable (audit: observability gap).
        import logging

        logging.getLogger(__name__).warning(
            "Site config unreadable while resolving rivault remote port; "
            "returning RIVAULT_REMOTE_PORT=%d (downstream fallback applies)",
            port,
            exc_info=True,
        )
        return port


def get_umrs_server_db_user() -> str:
    return _UMRS_SERVER_DB_USER


#: Connection strings of the platform's own services, URL or ``key=value`` form.
_SERVICE_DSN_VARIABLES = (
    "DATABASE_URL",
    "UMRS_DB_URL",
    "UMRS_DATA_CATALOG_DB",
    "UMRS_REGISTRY_POSTGRES_DSN",
    "UMRS_RAG_DATABASE_URL",
    "UMRS_SECURITY_WATCH_READER_DSN",
    "UMRS_SECURITY_WATCH_EDGE_READER_DSN",
)
_URL_SCHEME = re.compile(r"\s*([A-Za-z][A-Za-z0-9+.-]*)://")
#: ``key = value``: a value in quotes, or one that ends at white space. In both,
#: a backslash makes the next character plain, as libpq reads them.
_KEYWORD = re.compile(
    r"([A-Za-z_]\w*)[ \t\n\r\f\v]*=[ \t\n\r\f\v]*"
    r"(?:'((?:[^'\\]|\\.)*)'?|((?:[^ \t\n\r\f\v\\]|\\.?)*))",
    re.ASCII | re.DOTALL,
)
_ESCAPED = re.compile(r"\\(.?)", re.DOTALL)
_USER_KEYS = frozenset({"user", "username", "pguser"})
_DBNAME_KEYS = frozenset({"dbname", "database", "pgdatabase"})


def _keyword_pairs(dsn: str) -> list[tuple[str, str]]:
    """The ``key=value`` pairs of *dsn*, values without their quotes and escapes."""
    return [
        (key.casefold(), _ESCAPED.sub(r"\1", quoted or plain))
        for key, quoted, plain in _KEYWORD.findall(dsn)
    ]


def _authorities(rest: str) -> set[str]:
    """What comes before the host of a URL, as libpq and as ``urllib`` read it."""
    found = {rest.partition("/")[0]}
    with contextlib.suppress(ValueError):
        found.add(urlsplit("x://" + rest).netloc)
    return {authority for authority in found if "@" in authority}


def _url_pairs(rest: str) -> list[tuple[str, str]]:
    """The keywords of a URL without its scheme: the user before ``@`` (split at
    the first and at the last one), the database and every query parameter, each
    key and value percent-decoded with and without ``+`` as a space."""
    pairs = [
        ("user", userinfo.partition(":")[0])
        for authority in _authorities(rest)
        for userinfo in (authority.partition("@")[0], authority.rpartition("@")[0])
    ]
    pairs.append(("dbname", rest.partition("/")[2].partition("?")[0]))
    query = rest.partition("?")[2].partition("#")[0]
    parameters = (parameter.partition("=") for parameter in query.split("&"))
    pairs += [(key.casefold(), value) for key, _, value in parameters]
    return [
        (decode(key).casefold(), decode(value))
        for key, value in pairs
        for decode in (unquote, unquote_plus)
    ]


def dsn_keywords(dsn: str) -> list[tuple[str, str]] | None:
    """Every ``(keyword, value)`` a PostgreSQL client may read from *dsn*, in URL
    (``postgres``, ``postgresql``, ``postgresql+driver``) or ``key=value`` form.
    It reads more than one client would rather than less. None for the URL of
    another kind of database."""
    scheme = _URL_SCHEME.match(dsn)
    if scheme is None:
        return _keyword_pairs(dsn)
    if not scheme[1].lower().startswith(("postgres", "pg")):
        return None
    return _url_pairs(dsn[scheme.end() :])


def _values(pairs: list[tuple[str, str]], keys: frozenset[str]) -> set[str]:
    return {value for key, value in pairs if key in keys and value}


def _service_dsn_keywords() -> list[tuple[str, list[tuple[str, str]]]]:
    """``(variable, keywords)`` of each PostgreSQL connection string of a service."""
    found = []
    for variable in _SERVICE_DSN_VARIABLES:
        value = os.environ.get(variable, "").strip()
        pairs = dsn_keywords(value) if value else None
        if pairs is not None:
            found.append((variable, pairs))
    return found


def database_service_roles() -> frozenset[str]:
    """The roles this deployment is configured to connect as: no experience of a
    user config file may use one (``umrs.shared.config_identity``). A service
    connection string that names no user the server can read adds
    ``UNREADABLE_ROLE`` and its variable: then no experience is used."""
    roles = {
        get_umrs_server_db_user(),
        os.environ.get("DB_SUPERUSER"),
        os.environ.get("DB_USER"),
        os.environ.get("POSTGRES_USER"),
        os.environ.get("LITELLM_POSTGRES_USER"),
    }
    for variable, pairs in _service_dsn_keywords():
        roles |= _values(pairs, _USER_KEYS) or {UNREADABLE_ROLE + variable}
    with contextlib.suppress(ValueError):  # no password is configured
        roles.add(get_db_config()["superuser"])
    return frozenset(role for role in roles if role)


def database_service_names() -> frozenset[str]:
    """The databases this deployment is configured to use itself. A connection
    string without a database uses the one named like its user."""
    names = {get_umrs_server_db_name(), os.environ.get("POSTGRES_DB")}
    for _variable, pairs in _service_dsn_keywords():
        names |= _values(pairs, _DBNAME_KEYS) or _values(pairs, _USER_KEYS)
    return frozenset(name for name in names if name)


def get_umrs_server_db_name() -> str:
    return os.environ.get("DB_UMRS_NAME", _UMRS_SERVER_DB_NAME)


from umrs.shared.pg_config import (
    get_db_config,
)

__all__ = [
    "ENABLE_PRETTY_PRINT",
    "RIVAULT_REMOTE_PORT",
    "VISION_STACK",
    "database_service_names",
    "database_service_roles",
    "get_db_config",
    "get_default_db_subdir",
    "get_jens_rivault_slurm_script",
    "get_rivault_remote_port",
    "get_rivault_slurm_script",
    "get_umrs_server_db_name",
    "get_umrs_server_db_user",
]
