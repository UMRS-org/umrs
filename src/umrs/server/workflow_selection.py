"""A workflow's ``selection`` block and the run's frozen input manifest
(ADR-115 D-7, slice S4).

``workflow.json`` may declare which trigger parameter carries a selection of
objects::

    "selection": {"param": "videos", "form": "refs" | "stems",
                  "accept": [".mp4"], "max_items": 200,
                  "max_total_bytes": 1000000000, "mode": "one_run"}

A caller then names objects in ``parameters[<param>]`` as a list of
``s3://bucket/key`` refs, or as ``{"refs": [...], "selection_digest":
"sha256:<hex>"}`` when it also states which manifest it expects.

The server, never the caller, decides what those refs are:

* every ref is in a bucket the run owner may read (the staging rule,
  :func:`umrs.server.step_staging.bucket_owned_by`);
* the object exists and its provenance row **at the ETag the store holds
  now** is ``verified`` with the size the store reports; a ``pending``,
  ``mismatch`` or never-hashed object, and an object replaced since it was
  verified, are refused by name;
* the extension, the count and the total size are within the declaration
  and the stage cap.

A selection whose only defect is never-hashed or ``pending`` objects is
refused with those objects (``SelectionRefused.unverified``), and
:mod:`umrs.server.selection_verify` queues their ``OBJECT_VERIFY`` jobs for a
trigger or a commit. A plan writes nothing (ADR-105 D-4), so it only refuses.

The result is the **input manifest**: ``[{bucket, key, etag, sha256,
bytes}]`` sorted by object, and its digest (``sha256:`` over the canonical
JSON of ``{"version": 1, "items": [...]}``). Both ride in the run's
parameters under the reserved key :data:`RESERVED_PARAM`, so the execution
record, the durable job spec and a signed intent all carry them; a plan
signs the digest. A caller that sends the reserved key is refused, and a
caller's ``selection_digest`` is only ever compared with the server's.

Staging re-checks each staged object against the manifest
(:func:`check_staged`), and downloads with ``If-Match`` on that ETag, so
the bytes a ``form: "refs"`` step is given are the bytes selected. A
``form: "stems"`` step is handed stems and reads objects itself: its
manifest records what was selected, the read is not pinned by this module.

``{"input_batch": "<id>"}`` in place of ``refs`` selects the objects the
run owner uploaded under that batch id and whose record is ``verified``
(D-6), and only while each key still holds the bytes of that record; the
plan signs the manifest they expand to, so a file that arrives after the
plan makes the commit stale instead of joining the run.

``mode: "chunked"`` (S8) splits the sorted manifest into chunks, each within
``chunk_items``, ``max_items``, ``max_total_bytes`` and the stage cap. The
manifest then lists the chunk sizes (``chunks``) and its digest covers them,
so a plan signs the split too. :mod:`umrs.server.workflow_batch` runs one
child per chunk, each on its own manifest (:func:`chunk_params`).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Callable, Generator, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass, replace
from pathlib import PurePosixPath
from typing import Any, NoReturn

#: The server-owned run parameter that carries the frozen manifest.
RESERVED_PARAM = "_input_manifest"
MANIFEST_VERSION = 1

_FORMS = ("refs", "stems")
_MODES = ("one_run", "chunked")
_ACCEPT_RE = re.compile(r"\.[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*\Z")
_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")
_PARAM_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
#: Run parameters the platform itself reads: never a selection parameter.
_PLATFORM_PARAMS = frozenset({"project_id", "input_files", "bucket", "mcp_tools"})
_DECLARATION_KEYS = frozenset(
    {
        "param",
        "form",
        "accept",
        "max_items",
        "max_total_bytes",
        "max_bytes",
        "mode",
        "chunk_items",
        "max_concurrent_children",
        "selection_digest",
    }
)
_LIMIT_KEYS = ("max_items", "max_total_bytes", "chunk_items", "max_concurrent_children")
_REQUEST_KEYS = frozenset({"refs", "input_batch", "selection_digest"})
#: The most objects of one selection, listed or named by an input batch:
#: the server reads each of them.
MAX_BATCH_ITEMS = 10_000
#: Objects read from the store at one time.
_READERS = 8
#: The most chunks of one selection: every chunk is a job row.
MAX_CHUNKS = 500
_VERIFIED = "verified"
#: What ``OBJECT_VERIFY`` can settle; a ``mismatch`` stays a refusal.
_VERIFIABLE = ("legacy", "pending")

#: ``selection.<name>`` -> HTTP status (``umrs_protocol.errors.SELECTION_ERRORS``).
_HTTP_STATUS = {
    "invalid_declaration": 400,
    "invalid": 400,
    "manifest_reserved": 400,
    "refs_required": 400,
    "duplicate_ref": 400,
    "extension_refused": 400,
    "bucket_denied": 403,
    "object_missing": 404,
    "input_unverified": 409,
    "input_verifying": 409,
    "input_changed": 409,
    "digest_mismatch": 409,
    "stem_collision": 409,
    "chunked_unavailable": 409,
    "input_batch_unavailable": 409,
    "too_many_items": 413,
    "too_large": 413,
}


class SelectionRefused(ValueError):
    """A selection refused by name: ``code`` is ``selection.<name>``.

    ``unverified``: the ``(bucket, key, etag, size)`` an ``OBJECT_VERIFY``
    can settle, when they are the only defect; ``verification``: what was
    queued for them (:mod:`umrs.server.selection_verify`)."""

    def __init__(
        self,
        name: str,
        message: str,
        *,
        unverified: Iterable[tuple[str, str, str, int]] = (),
        verification: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.unverified = tuple(unverified)
        self.verification = dict(verification or {})
        self.name = name
        self.code = f"selection.{name}"
        self.http_status = _HTTP_STATUS[name]


# ── the declaration ────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Declaration:
    """A validated ``selection`` block."""

    param: str
    form: str
    accept: tuple[str, ...] = ()
    max_items: int | None = None
    max_total_bytes: int | None = None
    mode: str = "one_run"
    selection_digest: str | None = None
    #: Mode ``chunked`` only: the workflow's own limits, within the site's.
    chunk_items: int | None = None
    max_concurrent_children: int | None = None


def _bad(message: str) -> SelectionRefused:
    return SelectionRefused("invalid_declaration", f"selection: {message}")


def _declared_param(raw: Mapping[str, Any]) -> str:
    param = raw.get("param")
    if not isinstance(param, str) or _PARAM_RE.fullmatch(param) is None:
        raise _bad("param must be a parameter name (a letter, then letters, digits, _)")
    if param in _PLATFORM_PARAMS:
        raise _bad(f"param {param!r} is a platform parameter")
    return param


def _declared_accept(raw: Mapping[str, Any]) -> tuple[str, ...]:
    accept = raw.get("accept", [])
    if not isinstance(accept, list) or any(
        not isinstance(ext, str) or _ACCEPT_RE.fullmatch(ext) is None for ext in accept
    ):
        raise _bad("accept must be a list of extensions such as '.mp4'")
    return tuple(ext.casefold() for ext in accept)


def _declared_limit(raw: Mapping[str, Any], key: str) -> int | None:
    value = raw.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise _bad(f"{key} must be a positive integer")
    return value


def _declared_bytes(raw: Mapping[str, Any]) -> int | None:
    """``max_total_bytes`` (ADR-115); ``max_bytes`` is read as the same
    limit, and naming both is refused."""
    if "max_bytes" in raw and "max_total_bytes" in raw:
        raise _bad("declare only one of max_total_bytes and max_bytes")
    key = "max_bytes" if "max_bytes" in raw else "max_total_bytes"
    return _declared_limit(raw, key)


def _declared_mode(raw: Mapping[str, Any]) -> str:
    mode = raw.get("mode", "one_run")
    if mode not in _MODES:
        raise _bad("mode must be 'one_run' or 'chunked'")
    if mode != "chunked" and "chunk_items" in raw:
        raise _bad("chunk_items needs mode 'chunked'")
    return str(mode)


def _declared_digest(raw: Mapping[str, Any]) -> str | None:
    digest = raw.get("selection_digest")
    if digest is None:
        return None
    if not isinstance(digest, str) or _DIGEST_RE.fullmatch(digest) is None:
        raise _bad("selection_digest must be sha256:<64 lowercase hex>")
    return digest


def parse_declaration(raw: Any) -> Declaration:
    """The validated block; every defect is ``selection.invalid_declaration``.
    Unknown keys are refused: a misspelt limit must not read as no limit."""
    if not isinstance(raw, Mapping):
        raise _bad("must be an object")
    unknown = sorted(str(key) for key in set(raw) - _DECLARATION_KEYS)
    if unknown:
        raise _bad(f"unknown field(s): {', '.join(unknown)}")
    form = raw.get("form")
    if form not in _FORMS:
        raise _bad("form must be 'refs' or 'stems'")
    for key in _LIMIT_KEYS:
        _declared_limit(raw, key)
    return Declaration(
        param=_declared_param(raw),
        form=str(form),
        accept=_declared_accept(raw),
        max_items=_declared_limit(raw, "max_items"),
        max_total_bytes=_declared_bytes(raw),
        mode=_declared_mode(raw),
        selection_digest=_declared_digest(raw),
        chunk_items=_declared_limit(raw, "chunk_items"),
        max_concurrent_children=_declared_limit(raw, "max_concurrent_children"),
    )


def declaration_of(workflow_json: Any) -> Declaration | None:
    """The workflow's declaration; None when it declares no selection."""
    if not isinstance(workflow_json, Mapping) or "selection" not in workflow_json:
        return None
    return parse_declaration(workflow_json["selection"])


def _root_stage_params(workflow_json: Mapping[str, Any]) -> list[set[str]]:
    """``stage_inputs.params`` of each step that depends on no other."""
    roots = []
    for step in workflow_json.get("steps") or []:
        if not isinstance(step, Mapping) or step.get("depends_on"):
            continue
        stage = step.get("stage_inputs")
        names = stage.get("params") if isinstance(stage, Mapping) else None
        roots.append({str(n) for n in names} if isinstance(names, list) else set())
    return roots


def check_registration(workflow_json: Any) -> None:
    """What an upload must satisfy: a valid block, and for ``form: "refs"``
    a root step that stages the parameter (else the selected objects would
    reach no step, and nothing would pin them)."""
    declared = declaration_of(workflow_json)
    if declared is None or declared.form != "refs":
        return
    if not any(declared.param in names for names in _root_stage_params(workflow_json)):
        raise _bad(
            f"param {declared.param!r} is not in a root step's stage_inputs.params"
        )


# ── the request ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Request:
    """What a caller selected: object refs (or the input batch that names
    them), and the digest it expects."""

    refs: tuple[tuple[str, str], ...]
    expected: str | None = None
    input_batch: str | None = None
    #: An expanded input batch: ``(bucket, key, sha256)`` of its records.
    uploaded: frozenset[tuple[str, str, str]] | None = None


def _invalid(message: str) -> SelectionRefused:
    return SelectionRefused("invalid", message)


def _split_ref(ref: Any) -> tuple[str, str]:
    """``(bucket, key)`` of a full ``s3://bucket/key``. A bare key is
    refused: which bucket it means is the caller's guess, not a selection."""
    if not isinstance(ref, str) or not ref.startswith("s3://"):
        raise _invalid("every selected value must be an s3://bucket/key object ref")
    bucket, _, key = ref[len("s3://") :].partition("/")
    plain = ref.isprintable() and not any(ch.isspace() for ch in ref)
    if not bucket or not key or key.endswith("/") or not plain:
        raise _invalid("every selected value must be an s3://bucket/key object ref")
    return bucket, key


def _request_refs(values: Any) -> tuple[tuple[str, str], ...]:
    if not isinstance(values, list) or not values:
        raise _invalid("a selection is a non-empty list of s3://bucket/key refs")
    refs = tuple(_split_ref(value) for value in values)
    seen: set[tuple[str, str]] = set()
    for ref in refs:
        if ref in seen:
            raise SelectionRefused(
                "duplicate_ref", f"s3://{ref[0]}/{ref[1]} is selected twice"
            )
        seen.add(ref)
    return refs


def _expected_digest(value: Mapping[str, Any]) -> str | None:
    digest = value.get("selection_digest")
    if digest is None:
        return None
    if not isinstance(digest, str) or _DIGEST_RE.fullmatch(digest) is None:
        raise _invalid("selection_digest must be sha256:<64 lowercase hex>")
    return digest


def _refuse_other_shapes(value: Mapping[str, Any]) -> None:
    if "stems" in value:
        raise SelectionRefused(
            "refs_required",
            "send the selected objects as s3://bucket/key refs; the server "
            "derives the stems of a form 'stems' selection itself",
        )
    unknown = sorted(str(key) for key in set(value) - _REQUEST_KEYS)
    if unknown:
        raise _invalid(f"unknown selection field(s): {', '.join(unknown)}")


def _batch_request(value: Mapping[str, Any]) -> Request:
    batch_id = value["input_batch"]
    if not isinstance(batch_id, str) or not 0 < len(batch_id) <= 128:
        raise _invalid("input_batch must be the id of an input batch")
    if "refs" in value:
        raise _invalid("name either refs or input_batch, not both")
    return Request((), _expected_digest(value), batch_id)


def parse_request(value: Any) -> Request:
    """``[refs]``, ``{"refs": [...], "selection_digest": ...}`` or
    ``{"input_batch": "<id>", "selection_digest": ...}``."""
    if isinstance(value, list):
        return Request(_request_refs(value))
    if not isinstance(value, Mapping):
        raise _invalid(
            "a selection is a list of s3://bucket/key refs, or "
            '{"refs": [...], "selection_digest": "sha256:..."}, or '
            '{"input_batch": "<id>"}'
        )
    _refuse_other_shapes(value)
    if "input_batch" in value:
        return _batch_request(value)
    return Request(_request_refs(value.get("refs")), _expected_digest(value))


# ── stems ──────────────────────────────────────────────────────────────────


def stem_of(key: str) -> str:
    """The key's basename without its last suffix (``pathlib`` rules)."""
    return PurePosixPath(key).stem


def _stem_identity(stem: str) -> str:
    """What two stems are compared by: Unicode-normalised and case-folded,
    so names a file system or a person would not tell apart collide."""
    return unicodedata.normalize("NFKC", stem).casefold().strip()


def stems_of(refs: Iterable[tuple[str, str]]) -> list[str]:
    """One stem per ref, in order; two refs with one stem are refused."""
    seen: dict[str, tuple[str, str]] = {}
    stems = []
    for bucket, key in refs:
        stem = stem_of(key)
        first = seen.setdefault(_stem_identity(stem), (bucket, key))
        if first != (bucket, key):
            raise SelectionRefused(
                "stem_collision",
                f"s3://{first[0]}/{first[1]} and s3://{bucket}/{key} both map "
                f"to stem {stem!r}; a form 'stems' workflow cannot tell them apart",
            )
        stems.append(stem)
    return stems


# ── the manifest ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Reader:
    """How the server reads the truth about selected objects.

    ``readable(bucket)``: may the run owner read the bucket; ``live(bucket,
    key)``: ``(etag, size)`` the store holds now, or None; ``rows(refs)``:
    provenance by ``(bucket, key)`` for ``(bucket, key, etag)`` refs, an
    object without a row at that ETag reading ``legacy``; ``batch(id)``: the
    ``(bucket, key, sha256)`` of the run owner's verified upload records of
    an input batch (None: no batch record can be read here). ``live`` is
    called from several threads."""

    readable: Callable[[str], bool]
    live: Callable[[str, str], tuple[str, int] | None]
    rows: Callable[[list[tuple[str, str, str]]], Mapping[tuple[str, str], Any]]
    batch: Callable[[str], list[tuple[str, str, str]]] | None = None


def _ref_text(bucket: str, key: str) -> str:
    return f"s3://{bucket}/{key}"


def _check_accepted(declared: Declaration, refs: Iterable[tuple[str, str]]) -> None:
    if not declared.accept:
        return
    for bucket, key in refs:
        if PurePosixPath(key).suffix.casefold() not in declared.accept:
            raise SelectionRefused(
                "extension_refused",
                f"{_ref_text(bucket, key)} is not one of {', '.join(declared.accept)}",
            )


def _check_count(declared: Declaration, count: int) -> None:
    if count > MAX_BATCH_ITEMS:
        raise SelectionRefused(
            "too_many_items",
            f"{count} objects selected; one selection takes at most {MAX_BATCH_ITEMS}",
        )
    if declared.mode == "chunked":
        return  # ``max_items`` bounds a run, and here a run is one chunk
    if declared.max_items is not None and count > declared.max_items:
        raise SelectionRefused(
            "too_many_items",
            f"{count} objects selected; this workflow takes at most "
            f"{declared.max_items} (mode 'chunked' splits a larger selection)",
        )


def _check_readable(reader: Reader, refs: Iterable[tuple[str, str]]) -> None:
    for bucket in dict.fromkeys(bucket for bucket, _key in refs):
        if not reader.readable(bucket):
            raise SelectionRefused(
                "bucket_denied",
                f"bucket {bucket!r} is not one the run owner may read",
            )


def _read_live(
    reader: Reader, refs: list[tuple[str, str]]
) -> Generator[tuple[str, int] | None, None, None]:
    """``reader.live`` of each ref, in order, a few at a time; closing it
    drops what was not read yet."""
    pool = ThreadPoolExecutor(_READERS, thread_name_prefix="selection-read")
    try:
        yield from pool.map(lambda ref: reader.live(*ref), refs)
    finally:
        pool.shutdown(cancel_futures=True)


def _live_refs(
    reader: Reader, refs: Iterable[tuple[str, str]]
) -> list[tuple[str, str, str, int]]:
    refs, found = list(refs), []
    with closing(_read_live(reader, refs)) as read:
        for (bucket, key), live in zip(refs, read, strict=True):
            if live is None:
                raise SelectionRefused(
                    "object_missing",
                    f"{_ref_text(bucket, key)} is not a readable object",
                )
            found.append((bucket, key, live[0], live[1]))
    return found


def _state(row: Any) -> str:
    """``legacy``: the server never hashed this object. ``row.legacy`` alone
    says that its origin is unknown, which stays so once it is verified."""
    if row is None or (row.legacy and row.sha256 is None):
        return "legacy"
    return str(row.sha256_state)


def _attested(row: Any, newest: Any, ref: str, size: int) -> bool:
    """*row* is the object's provenance at the live ETag, *newest* its
    newest row of any version. False: never hashed or ``pending``, which a
    verification can settle. Any other defect is refused here."""
    state = _state(row)
    if state == _VERIFIED and row.sha256 and row.size == size:
        return True
    if state == "legacy" and _state(newest) == _VERIFIED:
        raise SelectionRefused(
            "input_changed",
            f"{ref} was replaced after the server verified it; verify the "
            "object the store holds now (OBJECT_VERIFY) and select again",
        )
    if state in _VERIFIABLE:
        return False
    raise SelectionRefused(
        "input_unverified",
        f"{ref} is not server-verified (sha256 state: {state}); upload the file "
        "again, or submit an OBJECT_VERIFY job for it, and select again",
    )


def _refuse_unverified(
    unverified: list[tuple[str, str, str, int]], state: str
) -> NoReturn:
    bucket, key, _etag, _size = unverified[0]
    raise SelectionRefused(
        "input_unverified",
        f"{len(unverified)} selected object(s) are not server-verified (first: "
        f"{_ref_text(bucket, key)}, sha256 state: {state}). A plan queues nothing: "
        "submit an OBJECT_VERIFY job for each, or trigger the run, which queues "
        "them and answers their job ids (it starts once every object is verified)",
        unverified=unverified,
    )


def _manifest_items(
    reader: Reader, live: list[tuple[str, str, str, int]]
) -> list[dict[str, Any]]:
    at_etag = reader.rows([(b, k, etag) for b, k, etag, _size in live])
    newest = reader.rows([(b, k, "") for b, k, _etag, _size in live])
    items: list[dict[str, Any]] = []
    unverified: list[tuple[str, str, str, int]] = []
    for bucket, key, etag, size in live:
        row = at_etag.get((bucket, key))
        if not _attested(row, newest.get((bucket, key)), _ref_text(bucket, key), size):
            unverified.append((bucket, key, etag, size))
            continue
        items.append(
            {
                "bucket": bucket,
                "key": key,
                "etag": etag,
                "sha256": row.sha256,
                "bytes": size,
            }
        )
    if unverified:
        _refuse_unverified(unverified, _state(at_etag.get(unverified[0][:2])))
    return items


def _run_byte_limit(declared: Declaration) -> int:
    """The most bytes one run (or one chunk) takes."""
    from umrs.server.step_staging import DEFAULT_CAPS

    if declared.max_total_bytes is None:
        return DEFAULT_CAPS.max_in_bytes
    return min(DEFAULT_CAPS.max_in_bytes, declared.max_total_bytes)


def _check_bytes(declared: Declaration, items: list[dict[str, Any]]) -> None:
    total, limit = sum(int(item["bytes"]) for item in items), _run_byte_limit(declared)
    if total > limit:
        raise SelectionRefused(
            "too_large",
            f"the selection holds {total} bytes; one run takes at most "
            f"{limit} (mode 'chunked' splits a larger selection)",
        )


def _chunk_item_limit(declared: Declaration) -> int:
    """The most objects of one chunk: the site's ``batch_runs.chunk_items``,
    or less when the workflow declares less."""
    from umrs.orchestrator.site_config import get_site_config

    limits = (
        get_site_config().batch_runs.chunk_items,
        declared.chunk_items,
        declared.max_items,
    )
    return min(limit for limit in limits if limit is not None)


def _chunk_sizes(declared: Declaration, items: list[dict[str, Any]]) -> list[int]:
    """How many consecutive items each chunk takes, filled in item order."""
    most_items, most_bytes = _chunk_item_limit(declared), _run_byte_limit(declared)
    sizes: list[int] = []
    held = 0
    for item in items:
        size = int(item["bytes"])
        if size > most_bytes:
            raise SelectionRefused(
                "too_large",
                f"{_ref_text(item['bucket'], item['key'])} holds {size} bytes; "
                f"one chunk takes at most {most_bytes}",
            )
        if not sizes or sizes[-1] >= most_items or held + size > most_bytes:
            sizes.append(0)
            held = 0
        sizes[-1] += 1
        held += size
    if len(sizes) > MAX_CHUNKS:
        raise SelectionRefused(
            "too_many_items",
            f"the selection makes {len(sizes)} chunks; one run takes at most "
            f"{MAX_CHUNKS}: select fewer objects",
        )
    return sizes


def manifest_digest(
    items: list[dict[str, Any]], chunks: list[int] | None = None
) -> str:
    """``sha256:`` over the canonical JSON of the versioned item list, with
    the chunk sizes of a chunked selection."""
    content: dict[str, Any] = {"version": MANIFEST_VERSION, "items": items}
    if chunks is not None:
        content["chunks"] = chunks
    body = json.dumps(content, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(body.encode("utf-8")).hexdigest()


def _check_expected(expected: Iterable[str | None], digest: str) -> None:
    for wanted in expected:
        if wanted is not None and wanted != digest:
            raise SelectionRefused(
                "digest_mismatch",
                f"the selection's manifest is {digest}, not the expected "
                f"{wanted}: an object changed, or other objects were selected",
            )


def resolve_batch(request: Request, reader: Reader) -> Request:
    """*request* with an input batch expanded to its objects, once: the
    result names no batch, so what a run is given and what its manifest lists
    come from one read."""
    if request.input_batch is None:
        return request
    if reader.batch is None:
        raise SelectionRefused(
            "input_batch_unavailable", "this server cannot read input batches"
        )
    records = reader.batch(request.input_batch)
    uploaded = frozenset(records)
    refs = tuple(sorted({(bucket, key) for bucket, key, _sha256 in uploaded}))
    if not refs:
        raise SelectionRefused(
            "object_missing",
            f"input batch {request.input_batch!r} has no verified object of yours",
        )
    if len(records) > MAX_BATCH_ITEMS:  # more were not read: never select a part
        raise SelectionRefused(
            "too_many_items",
            f"an input batch holds at most {MAX_BATCH_ITEMS} upload records",
        )
    seen: set[tuple[str, str]] = set()
    for bucket, key, _sha256 in records:
        if (bucket, key) in seen:
            raise SelectionRefused(
                "duplicate_ref", f"{_ref_text(bucket, key)} is selected twice"
            )
        seen.add((bucket, key))
    return replace(request, refs=refs, input_batch=None, uploaded=uploaded)


def _check_uploaded(request: Request, items: list[dict[str, Any]]) -> None:
    """An input batch means the bytes of its upload records: refuse a key
    that holds other bytes now, however well they are verified."""
    if request.uploaded is None:
        return
    for item in items:
        if (item["bucket"], item["key"], item["sha256"]) not in request.uploaded:
            raise SelectionRefused(
                "input_changed",
                f"{_ref_text(item['bucket'], item['key'])} no longer holds the "
                "bytes uploaded in this input batch: name the objects as refs "
                "to select what the store holds now",
            )


def freeze(declared: Declaration, request: Request, reader: Reader) -> dict[str, Any]:
    """The frozen manifest of *request*, every item read by the server. The
    stems of a chunked selection are compared over all its chunks: their
    runs may write to one place."""
    request = resolve_batch(request, reader)
    refs = request.refs
    _check_count(declared, len(refs))
    _check_accepted(declared, refs)
    if declared.form == "stems":
        stems_of(refs)
    _check_readable(reader, refs)
    live = sorted(_live_refs(reader, refs))
    # Sizes first: a selection no run takes is not worth verifying.
    sizes = [{"bucket": b, "key": k, "bytes": size} for b, k, _etag, size in live]
    split = _split(declared, sizes)
    items = _manifest_items(reader, live)
    _check_uploaded(request, items)
    digest = manifest_digest(items, split.get("chunks"))
    _check_expected((request.expected, declared.selection_digest), digest)
    return {
        "version": MANIFEST_VERSION,
        "param": declared.param,
        "form": declared.form,
        "digest": digest,
        "items": items,
        **split,
    }


def _split(declared: Declaration, items: list[dict[str, Any]]) -> dict[str, Any]:
    """The manifest fields of a chunked selection; {} for one run."""
    if declared.mode != "chunked":
        _check_bytes(declared, items)
        return {}
    split: dict[str, Any] = {"chunks": _chunk_sizes(declared, items)}
    if declared.max_concurrent_children is not None:
        split["max_concurrent"] = declared.max_concurrent_children
    return split


# ── a run's parameters ─────────────────────────────────────────────────────


def _refuse_reserved(params: Mapping[str, Any]) -> None:
    if RESERVED_PARAM in params:
        raise SelectionRefused(
            "manifest_reserved",
            f"{RESERVED_PARAM} is written by the server; remove it from the parameters",
        )


def frozen_for(
    workflow_json: Any, params: Mapping[str, Any], reader: Callable[[], Reader]
) -> tuple[Declaration, Request, dict[str, Any]] | None:
    """``(declaration, request, manifest)`` of the selection *params*
    carry; None when the workflow declares none or the run names none.
    *reader* is called only when there is a selection to read."""
    _refuse_reserved(params)
    declared = declaration_of(workflow_json)
    if declared is None or params.get(declared.param) is None:
        return None
    truth = reader()
    request = resolve_batch(parse_request(params[declared.param]), truth)
    return declared, request, freeze(declared, request, truth)


def run_value(declared: Declaration, request: Request) -> list[str]:
    """What the run's steps read in the selection parameter: the refs, or
    their stems for a ``form: "stems"`` workflow."""
    return _steps_value(declared.form, request.refs)


def _steps_value(form: str, refs: Iterable[tuple[str, str]]) -> list[str]:
    if form == "stems":
        return stems_of(refs)
    return [_ref_text(bucket, key) for bucket, key in refs]


def admit(
    workflow_json: Any, params: Mapping[str, Any], reader: Callable[[], Reader]
) -> dict[str, Any]:
    """The parameters the run executes with: the selection parameter in the
    form its steps read, and the frozen manifest under
    :data:`RESERVED_PARAM`. Unchanged when no selection is involved."""
    frozen = frozen_for(workflow_json, params, reader)
    if frozen is None:
        return dict(params)
    declared, request, manifest = frozen
    return {
        **params,
        declared.param: run_value(declared, request),
        RESERVED_PARAM: manifest,
    }


def pinned(
    workflow_json: Any, params: Mapping[str, Any], digest: str | None
) -> dict[str, Any]:
    """*params* with the selection bound to *digest* (the one a plan
    signed): whatever freezes these refs later must produce that manifest."""
    declared = declaration_of(workflow_json)
    if not digest or declared is None or params.get(declared.param) is None:
        return dict(params)
    request = parse_request(params[declared.param])
    named: dict[str, Any] = {"input_batch": request.input_batch}
    if request.input_batch is None:
        named = {"refs": [_ref_text(bucket, key) for bucket, key in request.refs]}
    return {**params, declared.param: {**named, "selection_digest": digest}}


def without_manifest(params: Mapping[str, Any]) -> dict[str, Any]:
    """*params* without the reserved key: for a server-internal run that
    freezes nothing, so no caller-written manifest is ever recorded."""
    return {key: value for key, value in params.items() if key != RESERVED_PARAM}


def manifest_of(params: Any) -> dict[str, Any] | None:
    """The frozen manifest a run's parameters carry, if any."""
    manifest = params.get(RESERVED_PARAM) if isinstance(params, Mapping) else None
    return manifest if isinstance(manifest, dict) else None


def digest_of(params: Any) -> str | None:
    """The digest of the run's frozen manifest; None for an unpinned run."""
    manifest = manifest_of(params)
    digest = manifest.get("digest") if manifest else None
    return digest if isinstance(digest, str) else None


def chunk_count(params: Any) -> int:
    """How many runs a chunked selection starts; 0 when it is not chunked."""
    manifest = manifest_of(params)
    return len((manifest or {}).get("chunks") or [])


def chunk_params(params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The parameters of each chunk's run, from those of the whole chunked
    selection: its own objects in the selection parameter, and its own
    manifest and digest, which names the selection it is a part of."""
    whole = manifest_of(params) or {}
    sizes, items, runs, start = whole["chunks"], whole["items"], [], 0
    for index, size in enumerate(sizes):
        part = items[start : start + size]
        start += size
        refs = [(item["bucket"], item["key"]) for item in part]
        manifest = {
            "version": whole["version"],
            "param": whole["param"],
            "form": whole["form"],
            "digest": manifest_digest(part),
            "items": part,
            "chunk": {
                "index": index,
                "count": len(sizes),
                "selection_digest": whole["digest"],
            },
        }
        value = _steps_value(whole["form"], refs)
        runs.append({**params, whole["param"]: value, RESERVED_PARAM: manifest})
    return runs


# ── staging ────────────────────────────────────────────────────────────────


def check_staged(manifest: Any, objects: Iterable[Any]) -> None:
    """Refuse a staged object that is in the manifest but is no longer the
    version the manifest froze (its ETag or size differs). *objects* carry
    ``bucket``, ``key``, ``etag`` and ``size`` as the stager just read them;
    the download then asks for that ETag (``If-Match``)."""
    items = manifest.get("items") if isinstance(manifest, Mapping) else None
    if not isinstance(items, list):
        return
    frozen = {(item["bucket"], item["key"]): item for item in items}
    for obj in objects:
        item = frozen.get((obj.bucket, obj.key))
        if item is None:
            continue
        same = str(obj.etag).strip('"') == item["etag"] and obj.size == item["bytes"]
        if not same:
            raise SelectionRefused(
                "input_changed",
                f"{_ref_text(obj.bucket, obj.key)} changed after it was "
                "selected: the run is pinned to the selected bytes",
            )


# ── the server's own reader ────────────────────────────────────────────────


def _head(client: Any, bucket: str, key: str) -> tuple[str, int] | None:
    """``(etag, size)`` from the store; None when the object is missing, the
    store unreachable, or the answer has no strong ETag and size."""
    try:
        head = client.head_object(Bucket=bucket, Key=key)
    except Exception:  # noqa: BLE001 - unreadable is "missing": never a guess
        return None
    if not isinstance(head, Mapping):
        return None
    etag, size = str(head.get("ETag") or ""), head.get("ContentLength")
    if etag.startswith("W/") or not etag.strip('"') or not isinstance(size, int):
        return None
    return etag.strip('"'), size


def _batch_objects(owner: str, batch_id: str) -> list[tuple[str, str, str]]:
    """``(bucket, key, sha256)`` of what *owner* uploaded under *batch_id*
    and the server verified. Another person's batch reads as empty; an
    unreadable record store is a refusal."""
    from umrs.api.intake_uploads import _get_store
    from umrs.data_catalog.intake_uploads import STATUS_VERIFIED

    try:
        records = _get_store().list(
            owner=owner,
            batch_id=batch_id,
            status=STATUS_VERIFIED,
            limit=MAX_BATCH_ITEMS + 1,
        )
    except Exception as exc:
        raise SelectionRefused(
            "input_batch_unavailable", "the input batch records cannot be read now"
        ) from exc
    return [(r.target_bucket, r.target_key, r.sha256_declared) for r in records]


def store_reader(owner: str, project: str | None, params: Mapping[str, Any]) -> Reader:
    """The reader a run uses: the run owner's bucket rule, the store the
    runner would pick for these parameters, and the provenance table (an
    unreachable table reads every object as unverified)."""
    from umrs.data_catalog.provenance import lookup_many_best_effort, provenance_pool
    from umrs.server.intent_proposal import proposal_s3
    from umrs.server.step_staging import bucket_owned_by

    client = proposal_s3(dict(params), project or "")
    return Reader(
        readable=lambda bucket: bucket_owned_by(bucket, owner),
        live=lambda bucket, key: _head(client, bucket, key),
        rows=lambda refs: lookup_many_best_effort(provenance_pool(), refs),
        batch=lambda batch_id: _batch_objects(owner, batch_id),
    )


def admit_run(
    workflow_json: Any,
    params: Mapping[str, Any],
    *,
    owner: str,
    project: str | None,
    internal: bool = False,
) -> dict[str, Any]:
    """:func:`admit` with the server's reader. An *internal* run (an ingest
    trigger, whose parameters the server composed) freezes nothing and never
    keeps a reserved key."""
    if internal:
        return without_manifest(params)
    return admit(workflow_json, params, lambda: store_reader(owner, project, params))


__all__ = [
    "MANIFEST_VERSION",
    "RESERVED_PARAM",
    "Declaration",
    "Reader",
    "Request",
    "SelectionRefused",
    "admit",
    "admit_run",
    "check_registration",
    "check_staged",
    "chunk_count",
    "chunk_params",
    "declaration_of",
    "digest_of",
    "freeze",
    "frozen_for",
    "manifest_digest",
    "manifest_of",
    "parse_declaration",
    "parse_request",
    "pinned",
    "resolve_batch",
    "run_value",
    "stem_of",
    "stems_of",
    "store_reader",
    "without_manifest",
]
