"""One gated registry resolver for server consumers (DEC-063, gap D-63).

Before this module each server consumer picked endpoint-registry rows on its
own (chat and llm discovery, knowledge extraction, the agentic executor,
perception), and only umrs-infer's site source applied the ADR-062 class
gate: a sensitive project could reach a public-passthrough row through every
other consumer. Those five consumers now pass their rows through here:

* :func:`gate_rows` drops the public rows a sensitive project may not use
  (the class is read only when a public row is present, so the usual path
  costs no lookup);
* :func:`resolve_registry_endpoint` / :func:`resolve_candidates` pick the
  rows serving ``model`` (a model name, a served name or an ADR-106 role
  alias) in a role (``chat`` or ``any``), and refuse BY NAME
  (``source_class_refused``) when rows matched but the gate admitted none;
* :func:`gated_setting_url` passes a backend URL that comes from a site
  setting, not a registry row, through the same gate (the URL is classified
  by its host, ``umrs.shared.endpoint_locality.url_locality``);
  :func:`agent_url_exception` is the one hook point for the deprecated
  ``UMRS_AGENT_LITELLM_URL`` override and gates it that way (slice S-D63-3,
  2026-12-24), and OCR's legacy ``KNOWLEDGE_OCR_BASE_URL`` uses it too
  (slice S-D63-2);
* :func:`gated_pinned_url` does the same for a URL a workflow step pins in
  its own config, where the project's provider list counts too.

The module lives in ``umrs.orchestrator`` (beside the registry and ADR-078
access) rather than ``umrs.inference`` as the 2026-11-24 record named it:
importing ``umrs.inference`` loads torch through its package ``__init__``,
which the llm proxy and umrs-infer must not pay.

Hosted and self-hosted UMRS behave alike: the gate reads only the row and
the project's ``data_class``; a stand-alone project that the site creates
``non_sensitive`` keeps every row it registers.

Gated since 2026-12-24 (the follow-up slice the 2026-11-24 review named): the
batch-inference and model-eval ``_resolve_ready_endpoint`` pickers, the
vision pick, ``GET /endpoints/active`` and OCR (role ``ocr``); then the
workflow step router and the RAG service's answer model.
``tests/test_d63_model_call_census.py`` lists every module that picks a
model backend and fails when a new one appears unclassified.

A class that cannot be read (a failed lookup, no project row) drops the
public rows as a sensitive class does; the site's own rows stay. The rows
:func:`gate_rows` returns carry that cause, and the refusal built from it says
``data_class_unreadable``; the class is never read again to find the cause. Only a front with no
Postgres configured (no ``DB_HOST``/``DATABASE_URL``) admits every row: it has
no projects. The stand-alone compose sets ``DB_HOST``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable
from typing import Any

from umrs.shared import endpoint_locality
from umrs.shared.endpoint_locality import (
    SOURCE_CLASS_REFUSED,
    is_public_row,
    row_admitted,
)
from umrs.shared.project_data_class import DataClassUnreadable

logger = logging.getLogger(__name__)


class RegistryRouteRefused(Exception):
    """Rows matched the request, but the project's class admits none of them.

    Build it with :func:`refusal`, which also tells a class that cannot be
    read (``reason`` ``data_class_unreadable``) from a sensitive one."""

    def __init__(self, project_id: str, model: str | None, detail: str = "") -> None:
        self.reason = SOURCE_CLASS_REFUSED
        self.project_id = project_id
        self.model = model or ""
        target = f"model {model!r}" if model else "any model"
        detail = detail or (
            f"every registry row serving {target} is a public passthrough (ADR-062)"
        )
        super().__init__(
            f"{SOURCE_CLASS_REFUSED}: project {project_id!r} is sensitive and {detail}"
        )


class RegistryClassUnreadable(RegistryRouteRefused):
    """Refused because the project's class could not be read: try again."""

    def __init__(self, project_id: str, model: str | None, cause: str) -> None:
        super().__init__(project_id, model)
        self.reason = DataClassUnreadable.reason
        self.args = (cause,)


class AdmittedRows(list[Any]):
    """What :func:`gate_rows` admits. ``unreadable`` is why the public rows
    were dropped when the class could not be read, else None."""

    unreadable: DataClassUnreadable | None = None


def refusal(
    project_id: str,
    model: str | None,
    detail: str = "",
    *,
    unreadable: DataClassUnreadable | None,
) -> RegistryRouteRefused:
    """The refusal to raise after :func:`gate_rows` admitted nothing;
    ``unreadable`` is the cause its result carries."""
    if unreadable is not None:
        return RegistryClassUnreadable(project_id, model, str(unreadable))
    return RegistryRouteRefused(project_id, model, detail)


def served_name(endpoint: Any) -> str:
    metadata = getattr(endpoint, "metadata", None) or {}
    return str(metadata.get("served_model_name") or endpoint.model)


def uses_site_key(endpoint: Any) -> bool:
    """True when the row's LiteLLM takes the site's service key: a site model,
    not a public passthrough and not the vision service (it checks no key)."""
    meta = getattr(endpoint, "metadata", None) or {}
    vision = (
        meta.get("serving_backend") == "bentoml"
        or meta.get("service_kind") == "bentoml_vision"
        or meta.get("model_type") == "vision"
    )
    return not vision and not is_public_row(endpoint)


def is_chat_row(endpoint: Any) -> bool:
    """A row that serves general chat: ``llm``/``vlm``, no service kind naming a
    vision or embedding service (rerankers, OCR and embedders are not chat
    models, 2026-11-02)."""
    from umrs.model_registry.models import CHAT_MODEL_TYPES, normalized_model_type

    meta = getattr(endpoint, "metadata", None) or {}
    if normalized_model_type(meta.get("model_type")) not in CHAT_MODEL_TYPES:
        return False
    kind = str(meta.get("service_kind") or "").lower()
    return not any(word in kind for word in ("vision", "embed"))


def is_ocr_row(endpoint: Any) -> bool:
    """A row that can transcribe a page image: ``ocr`` or ``vlm`` (S-D63-2)."""
    from umrs.model_registry.models import normalized_model_type

    meta = getattr(endpoint, "metadata", None) or {}
    return normalized_model_type(meta.get("model_type")) in ("ocr", "vlm")


def is_embedding_row(endpoint: Any) -> bool:
    """A row that serves vectors (``embedding``)."""
    from umrs.model_registry.models import normalized_model_type

    meta = getattr(endpoint, "metadata", None) or {}
    return normalized_model_type(meta.get("model_type")) == "embedding"


_ROLES: dict[str, Callable[[Any], bool]] = {
    "chat": is_chat_row,
    "ocr": is_ocr_row,
    "embedding": is_embedding_row,
    "any": lambda _endpoint: True,
}


def gate_rows(rows: Iterable[Any], project_id: str, *, pool: Any = None) -> AdmittedRows:
    """``rows`` without the public rows the project's class refuses. A class
    that cannot be read refuses every public row (``.unreadable`` says why)."""
    rows = AdmittedRows(rows)
    if not any(is_public_row(row) for row in rows):
        return rows
    try:
        data_class = endpoint_locality.project_data_class(project_id, pool)
    except DataClassUnreadable as exc:
        logger.warning("public rows refused: %s", exc)
        admitted = AdmittedRows(row for row in rows if not is_public_row(row))
        admitted.unreadable = exc
        return admitted
    return AdmittedRows(
        row for row in rows if row_admitted(row, data_class, project_id=project_id, pool=pool)
    )


def endpoint_admitted(endpoint: Any, project_id: str, *, pool: Any = None) -> bool:
    return bool(gate_rows([endpoint], project_id, pool=pool))


def wanted_names(model: str) -> set[str]:
    """``model`` plus, for an ADR-106 role alias (``svc-fast``), the models
    whose roster entries serve it."""
    names = {model}
    try:
        from umrs.orchestrator.provision_roster import is_role_alias, role_alias_models

        if is_role_alias(model):
            names.update(role_alias_models(model))
    except Exception as exc:  # noqa: BLE001 — an unreadable roster matches by name only
        logger.warning("role alias %s unresolved: %s", model, exc)
    return names


def _is_system_shared(endpoint: Any) -> bool:
    """Shared with everyone (ADR-078 system scope)."""
    from umrs.orchestrator.endpoint_access import endpoint_scopes

    return any(scope.kind == "system" for scope in endpoint_scopes(endpoint))


def _system_shared_beyond(project_id: str, every: list[Any]) -> list[Any]:
    """System-shared rows the project's own listing does not hold: other
    projects' rows, and an owner-base row of the project itself (a project
    filter leaves those out, ADR-122 D-5; one shared with everyone is still
    everyone's)."""
    from umrs.orchestrator.endpoint_access import is_owner_base

    return [
        ep
        for ep in every
        if (ep.project_id != project_id or is_owner_base(ep)) and _is_system_shared(ep)
    ]


def registry_rows(project_id: str, role: str = "chat", registry: Any = None) -> list[Any]:
    """READY/DEGRADED rows in ``role`` the project may use: its own, then
    system-shared (UNGATED; :func:`resolve_candidates` gates them).

    A strict subset of ADR-078 routing (user/group/circle grants need a full
    caller identity a background job does not have). An empty project has
    no rows: the registry filter would otherwise count every project's
    private row as its own.
    """
    if not project_id:
        return []
    try:
        from umrs.orchestrator.endpoint_registry import EndpointStatus, get_registry

        ready = [EndpointStatus.READY, EndpointStatus.DEGRADED]
        registry = registry if registry is not None else get_registry()
        own = registry.list_all(project_id=project_id, status_filter=ready)
        every = registry.list_all(status_filter=ready)
    except Exception as exc:  # noqa: BLE001 — consumers degrade to "no endpoint"
        logger.warning("registry lookup failed: %s", exc)
        return []
    shared = _system_shared_beyond(project_id, every)
    return [ep for ep in (*own, *shared) if _ROLES[role](ep)]


def _serving(rows: list[Any], model: str | None, role: str) -> list[Any]:
    rows = [row for row in rows if _ROLES[role](row)]
    if not model:
        return rows
    names = wanted_names(model)
    return [row for row in rows if names & {row.model, served_name(row)}]


def resolve_candidates(
    project_id: str,
    model: str | None = None,
    *,
    role: str = "chat",
    rows: Iterable[Any] | None = None,
    pool: Any = None,
) -> list[Any]:
    """The admitted rows serving ``model`` in ``role``, in registry order.

    ``rows`` are the consumer's own candidates (default:
    :func:`registry_rows`). ``[]`` when nothing serves the request;
    :class:`RegistryRouteRefused` when something does but the class gate
    admits none of it.
    """
    pool_rows = registry_rows(project_id, role) if rows is None else list(rows)
    matched = _serving(pool_rows, model, role)
    admitted = gate_rows(matched, project_id, pool=pool)
    if matched and not admitted:
        raise refusal(project_id, model, unreadable=admitted.unreadable)
    return admitted


def resolve_registry_endpoint(
    project_id: str,
    model: str | None = None,
    *,
    role: str = "chat",
    rows: Iterable[Any] | None = None,
    pool: Any = None,
) -> Any | None:
    """The first admitted row serving ``model`` in ``role`` (None: nothing
    serves it; :class:`RegistryRouteRefused`: only refused rows serve it)."""
    admitted = resolve_candidates(project_id, model, role=role, rows=rows, pool=pool)
    return admitted[0] if admitted else None


class _SettingRow:
    """A backend URL from a site setting, shaped as the registry row the gate
    reads (``metadata.locality`` from the URL's host).

    It has no ``host`` on purpose: ``row_destination`` is empty, so a
    project's provider list (ADR-135 D-6, the project's own sources) never
    admits a public host that a site setting names for every project."""

    def __init__(self, setting: str, url: str) -> None:
        self.model = setting
        self.litellm_url = url
        self.metadata = {"locality": endpoint_locality.url_locality(url)}


class _PinnedRow(_SettingRow):
    """A backend URL a project's own workflow names. Unlike a site setting it
    has a host, so the project's provider list can admit it (ADR-135 D-6)."""

    def __init__(self, key: str, url: str) -> None:
        super().__init__(key, url)
        self.host = endpoint_locality.url_host(url)
        self.port = 443  # part of the row shape; the provider list reads the host


_warned_settings: set[str] = set()


def _warn_deprecated_once(setting: str) -> None:
    if setting in _warned_settings:
        return
    _warned_settings.add(setting)
    logger.warning(
        "%s is deprecated (gap D-63): register the model as an endpoint-registry "
        "row and unset it. Until then its URL passes the ADR-062 class gate.",
        setting,
    )


def gated_setting_url(
    project_id: str,
    setting: str,
    url: str,
    *,
    pool: Any = None,
    deprecated: bool = True,
) -> str:
    """``url`` (the value of the site setting ``setting``) when the project's
    class admits its host; :class:`RegistryRouteRefused` otherwise.

    The URL goes through :func:`gate_rows` as a row whose locality is its
    host's: loopback, private addresses, single-label service names and the
    site's ``UMRS_INSTITUTIONAL_PROVIDER_HOSTS`` are local, every other host
    is public. Nothing is resolved in DNS. ``""`` stays ``""``.
    ``deprecated=False``: a setting that stays supported, so no warning.
    """
    if not url:
        return ""
    if deprecated:
        _warn_deprecated_once(setting)
    admitted = gate_rows([_SettingRow(setting, url)], project_id, pool=pool)
    if admitted:
        return url
    raise refusal(
        project_id,
        None,
        f"{setting} names a host outside the site (ADR-062). Register the model "
        "as an endpoint-registry row and unset the setting, or, when the host is "
        "the institution's own service, add it to UMRS_INSTITUTIONAL_PROVIDER_HOSTS",
        unreadable=admitted.unreadable,
    )


def gated_pinned_url(project_id: str, key: str, url: str, *, pool: Any = None) -> str:
    """``url`` (a workflow step's own ``key``) when the project's class admits
    its host; :class:`RegistryRouteRefused` otherwise."""
    admitted = gate_rows([_PinnedRow(key, url)], project_id, pool=pool)
    if admitted:
        return url
    raise refusal(
        project_id,
        None,
        f"step config {key} names a host outside the site (ADR-062). Drop {key} to "
        "use the platform's routing, or have a project admin add the host to the "
        "project's provider list",
        unreadable=admitted.unreadable,
    )


def agent_url_exception(project_id: str, *, pool: Any = None) -> str:
    """The deprecated ``UMRS_AGENT_LITELLM_URL`` override, or ``""``.

    DEC-063 keeps it as a single declared exception until an inventory check
    allows its removal. This is its one hook point: the URL's host is
    classified and the class gate applied for ``project_id`` (S-D63-3,
    2026-12-24): a sensitive project is refused a public host by name
    (:class:`RegistryRouteRefused`); every other case returns the URL as
    before.
    """
    url = os.environ.get("UMRS_AGENT_LITELLM_URL", "").strip()
    return gated_setting_url(project_id, "UMRS_AGENT_LITELLM_URL", url, pool=pool)


__all__ = [
    "AdmittedRows",
    "RegistryRouteRefused",
    "agent_url_exception",
    "endpoint_admitted",
    "gate_rows",
    "gated_pinned_url",
    "gated_setting_url",
    "is_chat_row",
    "is_ocr_row",
    "refusal",
    "registry_rows",
    "resolve_candidates",
    "resolve_registry_endpoint",
    "served_name",
    "uses_site_key",
    "wanted_names",
]
