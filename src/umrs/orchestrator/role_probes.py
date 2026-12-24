"""Role probes: a model server must answer its role correctly before READY.

ADR-106, gap row D-67. ``GET /v1/models`` and a one-token chat only show that
a server is up. Each kind here sends one real request of the role and checks
the answer:

- ``chat_tool_call``: one forced tool call whose arguments must parse;
- ``embedding``: the dimension, and the cosine to pinned vectors;
- ``rerank``: the pinned order of a few documents;
- ``ocr``: the character error rate on a fixture page.

All are opt-in (``readiness_probe`` of a request, a serving profile or a
roster ``service:`` block). All but ``chat_tool_call`` read a fixture file; the
format is in ``doc/admin_guide.md``, "Role probes before READY". A fixture that
is missing or malformed is a failure with a name, never a pass.

``UMRS_ROLE_PROBE_FIXTURES`` names the fixture directory. Owner: the
service-model tier (gap row D-67). End date 2027-06-30: by then the directory
is a ``site.yaml`` key or the switch is removed.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import unicodedata
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

FIXTURE_DIR_ENV = "UMRS_ROLE_PROBE_FIXTURES"

MIN_COSINE = 0.999
MAX_ANSWER_BYTES = 4 * 1024 * 1024
MAX_FIXTURE_BYTES = 4 * 1024 * 1024
MAX_PAGE_CHARS = 2000
_IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}

_TOOL_NAME = "report_status"
_OCR_PROMPT = (
    "Transcribe all text visible in this document page exactly. "
    "Preserve reading order. Output only the transcribed text."
)


class RoleProbeError(Exception):
    """A role probe that did not pass; ``reason`` is its short, fixed name."""

    def __init__(self, reason: str, detail: str) -> None:
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


# ── fixtures ────────────────────────────────────────────────────────────


class _Fixture(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    models: list[str] = Field(min_length=1)


class _PinnedVector(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    text: str = Field(min_length=1)
    vector: list[float]


class EmbeddingFixture(_Fixture):
    """Sentences and the vectors the pinned model gave for them."""

    dimension: int = Field(ge=1)
    items: list[_PinnedVector] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def _vectors_fit(self) -> EmbeddingFixture:
        for item in self.items:
            if len(item.vector) != self.dimension or not any(item.vector):
                raise ValueError("a vector is all zero or not of the given dimension")
        return self


class RerankFixture(_Fixture):
    """A query, its documents, and their indexes from best to worst."""

    query: str = Field(min_length=1)
    documents: list[str] = Field(min_length=2, max_length=16)
    order: list[int]

    @model_validator(mode="after")
    def _order_tests_something(self) -> RerankFixture:
        given = list(range(len(self.documents)))
        if sorted(self.order) != given:
            raise ValueError("order must name every document once")
        if self.order == given:
            raise ValueError(
                "order must differ from the order the documents are given in"
            )
        return self


class OcrFixture(_Fixture):
    """A page image beside the fixture file, its text, and the error bound."""

    image: str
    text: str = Field(min_length=1, max_length=MAX_PAGE_CHARS)
    max_cer: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def _image_and_text_usable(self) -> OcrFixture:
        path = Path(self.image)
        if path.name != self.image or path.suffix.lower() not in _IMAGE_TYPES:
            raise ValueError("image must be the bare name of a .png or .jpg file")
        if not _normalized(self.text):
            raise ValueError("text must not be blank")
        return self


_F = TypeVar("_F", bound=_Fixture)


def _validation_detail(exc: ValidationError) -> str:
    first = exc.errors(include_url=False, include_input=False)[0]
    where = ".".join(str(part) for part in first["loc"])
    return f"{where + ': ' if where else ''}{first['msg']}"


def _read_fixture_file(directory: str | None, name: str) -> bytes:
    if not directory:
        raise RoleProbeError("fixture_missing", f"{FIXTURE_DIR_ENV} is not set")
    try:
        with (Path(directory) / name).open("rb") as handle:
            data = handle.read(MAX_FIXTURE_BYTES + 1)
    except OSError as exc:
        raise RoleProbeError(
            "fixture_missing", f"{name}: {type(exc).__name__}"
        ) from exc
    if not data or len(data) > MAX_FIXTURE_BYTES:
        raise RoleProbeError(
            "fixture_malformed", f"{name}: empty or over {MAX_FIXTURE_BYTES} bytes"
        )
    return data


def _fixture_entry(name: str, data: bytes, model: str) -> dict[str, Any]:
    """The one entry of a fixture file that lists ``model``."""
    try:
        entries = json.loads(data)["fixtures"]
        found = [entry for entry in entries if model in entry["models"]]
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise RoleProbeError(
            "fixture_malformed", f"{name}: no list 'fixtures' of entries with 'models'"
        ) from exc
    if not found:
        raise RoleProbeError("fixture_missing", f"{name} has no entry for {model}")
    if len(found) > 1:
        raise RoleProbeError("fixture_malformed", f"{name} lists {model} twice")
    return found[0]


async def _load_fixture(kind: type[_F], name: str, ctx: _Context) -> _F:
    data = await asyncio.to_thread(_read_fixture_file, ctx.fixture_dir, name)
    entry = _fixture_entry(name, data, ctx.model)
    try:
        return kind.model_validate(entry)
    except ValidationError as exc:
        raise RoleProbeError(
            "fixture_malformed", f"{name}: {_validation_detail(exc)}"
        ) from exc


# ── answers ─────────────────────────────────────────────────────────────


class _Answer(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)


class _Function(_Answer):
    name: str
    arguments: str


class _ToolCall(_Answer):
    function: _Function


class _Message(_Answer):
    content: str | None = None
    tool_calls: list[_ToolCall] | None = None


class _Choice(_Answer):
    message: _Message


class _ChatAnswer(_Answer):
    choices: list[_Choice] = Field(min_length=1)


class _Vector(_Answer):
    index: int
    embedding: list[float]


class _EmbeddingAnswer(_Answer):
    data: list[_Vector]


class _Score(_Answer):
    index: int
    relevance_score: float


class _RerankAnswer(_Answer):
    results: list[_Score]


class _ToolArguments(_Answer):
    status: Literal["ready"]


_A = TypeVar("_A", bound=_Answer)


@dataclass(frozen=True)
class _Context:
    client: httpx.AsyncClient
    base_url: str
    headers: dict[str, str] | None
    model: str
    fixture_dir: str | None
    limit_sec: float


async def _post(
    ctx: _Context, path: str, payload: dict[str, Any], kind: type[_A]
) -> _A:
    """POST one request; read at most ``MAX_ANSWER_BYTES`` of the answer."""
    body = bytearray()
    async with ctx.client.stream(
        "POST",
        f"{ctx.base_url}{path}",
        headers={**(ctx.headers or {}), "Accept-Encoding": "identity"},
        json={"model": ctx.model, **payload},
        timeout=ctx.limit_sec,
    ) as response:
        if response.status_code != 200:
            raise RoleProbeError(
                "bad_status", f"{path} answered {response.status_code}"
            )
        async for chunk in response.aiter_bytes():
            body += chunk
            if len(body) > MAX_ANSWER_BYTES:
                raise RoleProbeError(
                    "answer_too_large", f"over {MAX_ANSWER_BYTES} bytes"
                )
    try:
        return kind.model_validate_json(bytes(body))
    except ValidationError as exc:
        raise RoleProbeError("malformed_answer", _validation_detail(exc)) from exc


# ── probes ──────────────────────────────────────────────────────────────


async def _probe_tool_call(ctx: _Context) -> None:
    tool = {
        "type": "function",
        "function": {
            "name": _TOOL_NAME,
            "description": "Report the status of this service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["ready", "not_ready"]}
                },
                "required": ["status"],
            },
        },
    }
    prompt = f"Call the tool {_TOOL_NAME} with status set to ready."
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "tools": [tool],
        "tool_choice": "required",
        "max_tokens": 1024,  # room for a reasoning model to think first
        "temperature": 0.0,
    }
    answer = await _post(ctx, "/v1/chat/completions", payload, _ChatAnswer)
    calls = answer.choices[0].message.tool_calls
    if not calls:
        raise RoleProbeError("no_tool_call", "the forced tool call is absent")
    for call in calls:
        _check_call(call.function)


def _check_call(function: _Function) -> None:
    if function.name != _TOOL_NAME:
        raise RoleProbeError("wrong_tool", f"called {function.name!r:.60}")
    try:
        _ToolArguments.model_validate_json(function.arguments)
    except ValidationError as exc:
        raise RoleProbeError("bad_tool_arguments", _validation_detail(exc)) from exc


def _cosine(left: list[float], right: list[float]) -> float:
    norms = math.hypot(*left) * math.hypot(*right)
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    return dot / norms if norms else 0.0


def _check_vector(number: int, got: list[float], item: _PinnedVector) -> None:
    if len(got) != len(item.vector):
        raise RoleProbeError(
            "wrong_dimension", f"got {len(got)}, pinned {len(item.vector)}"
        )
    cosine = _cosine(got, item.vector)
    if not cosine > MIN_COSINE:  # also catches a not-a-number
        raise RoleProbeError(
            "wrong_vector", f"item {number}: cosine {cosine:.5f}, needs > {MIN_COSINE}"
        )


async def _probe_embedding(ctx: _Context) -> None:
    fixture = await _load_fixture(EmbeddingFixture, "embedding.json", ctx)
    payload = {
        "input": [item.text for item in fixture.items],
        "encoding_format": "float",
    }
    answer = await _post(ctx, "/v1/embeddings", payload, _EmbeddingAnswer)
    rows = sorted(answer.data, key=lambda row: row.index)
    if [row.index for row in rows] != list(range(len(fixture.items))):
        raise RoleProbeError("malformed_answer", "not one vector for each input")
    for row, item in zip(rows, fixture.items, strict=True):
        _check_vector(row.index, row.embedding, item)


async def _probe_rerank(ctx: _Context) -> None:
    fixture = await _load_fixture(RerankFixture, "rerank.json", ctx)
    payload = {
        "query": fixture.query,
        "documents": fixture.documents,
        "top_n": len(fixture.documents),
    }
    answer = await _post(ctx, "/v1/rerank", payload, _RerankAnswer)
    if len({row.relevance_score for row in answer.results}) != len(answer.results):
        raise RoleProbeError("tied_scores", "two documents have the same score")
    ranked = sorted(answer.results, key=lambda row: -row.relevance_score)
    order = [row.index for row in ranked]
    if order != fixture.order:
        raise RoleProbeError(
            "wrong_order", f"got {order!s:.60}, pinned {fixture.order}"
        )


def _normalized(text: str) -> str:
    """NFKC with every run of white space as one space."""
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _edit_distance(left: str, right: str) -> int:
    previous = list(range(len(right) + 1))
    for row, a in enumerate(left, start=1):
        current = [row]
        for column, b in enumerate(right, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[-1] + 1,
                    previous[column - 1] + (a != b),
                )
            )
        previous = current
    return previous[-1]


def character_error_rate(expected: str, got: str) -> float:
    """Edit distance over the expected length, after :func:`_normalized`.

    An answer more than twice the expected length is cut there: its rate is
    over 1 either way, and the comparison stays small.
    """
    want = _normalized(expected)
    return _edit_distance(want, _normalized(got)[: 2 * len(want) + 1]) / len(want)


async def _probe_ocr(ctx: _Context) -> None:
    fixture = await _load_fixture(OcrFixture, "ocr.json", ctx)
    image = await asyncio.to_thread(_read_fixture_file, ctx.fixture_dir, fixture.image)
    mime = _IMAGE_TYPES[Path(fixture.image).suffix.lower()]
    url = f"data:{mime};base64,{base64.b64encode(image).decode('ascii')}"
    content = [
        {"type": "text", "text": _OCR_PROMPT},
        {"type": "image_url", "image_url": {"url": url}},
    ]
    payload = {
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 2 * len(fixture.text) + 256,
        "temperature": 0.0,
    }
    answer = await _post(ctx, "/v1/chat/completions", payload, _ChatAnswer)
    got = answer.choices[0].message.content or ""
    rate = await asyncio.to_thread(character_error_rate, fixture.text, got)
    if rate > fixture.max_cer:
        raise RoleProbeError(
            "too_many_errors",
            f"character error rate {rate:.3f}, bound {fixture.max_cer}",
        )


ROLE_PROBES: dict[str, Callable[[_Context], Awaitable[None]]] = {
    "chat_tool_call": _probe_tool_call,
    "embedding": _probe_embedding,
    "rerank": _probe_rerank,
    "ocr": _probe_ocr,
}


def is_configuration_error(error: str | None) -> bool:
    """Whether a :func:`run_role_probe` error is about this server's fixtures.

    It says nothing about the model server: a new replica must not turn READY
    on it, and a READY one must not be marked down for it.
    """
    kind, _, reason = (error or "").partition(" probe: ")
    return kind in ROLE_PROBES and reason.startswith(
        ("fixture_missing: ", "fixture_malformed: ")
    )


async def run_role_probe(
    kind: str,
    client: httpx.AsyncClient,
    base_url: str,
    *,
    model: str | None,
    headers: dict[str, str] | None,
    fixture_dir: str | None,
    limit_sec: float,
) -> str | None:
    """Why the server does not fill its role, or ``None`` when it does.

    ``limit_sec`` bounds the whole probe, however slowly the answer drips.
    """
    try:
        if not model:
            raise RoleProbeError("no_model", "the probe needs a model name")
        ctx = _Context(client, base_url, headers, model, fixture_dir, limit_sec)
        await asyncio.wait_for(ROLE_PROBES[kind](ctx), timeout=limit_sec)
    except RoleProbeError as exc:
        return f"{kind} probe: {exc}"
    except (asyncio.TimeoutError, httpx.TimeoutException):
        return f"{kind} probe: timed_out: no full answer in {limit_sec:g} s"
    except httpx.HTTPError as exc:
        return f"{kind} probe: request_failed: {type(exc).__name__}"
    return None
