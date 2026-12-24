"""Text, byte-cap and cursor rules shared by the agent graph reads (ADR-085 D-1).

Pure: no I/O. The find, node and path reads (``agent_find``, ``agent_node``,
``agent_path``) all answer through these helpers, so the shared contract has
one implementation:

- **KG text is data.** :func:`clean_text` removes terminal escape sequences,
  control and format characters (bidirectional overrides, zero-width marks),
  folds whitespace and cuts to :data:`TEXT_MAX` characters. The answers are
  JSON, so every string is quoted by the encoder.
- **Caps are the server's.** :func:`fit_items` keeps the items that fit a
  byte budget, in order, and reports how many it could not show even in
  their short form.
- **A cursor belongs to one query on one graph.** :func:`encode_cursor`
  binds an offset to a digest of the graph and the query; a cursor for
  another graph or another query does not decode. The digest is not a
  secret and guards nothing: access is checked on every request, and an
  offset only pages what the caller may already read.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

__all__ = [
    "CURSOR_MAX",
    "OFFSET_MAX",
    "TEXT_MAX",
    "CursorError",
    "clean_text",
    "clean_value",
    "decode_cursor",
    "encode_cursor",
    "fit_items",
    "json_size",
    "query_digest",
]

#: ADR-085 D-1: KG text is capped at 140 characters.
TEXT_MAX = 140
#: The longest cursor a client may send back.
CURSOR_MAX = 200
#: The deepest page an offset cursor may name.
OFFSET_MAX = 10_000

# CSI, OSC (BEL- or ST-terminated) and two-byte escapes, before the single
# control characters go: removing ESC alone would leave "[31m" in the text.
_ESCAPES = re.compile(
    r"\x1b\[[0-?]*[ -/]*[@-~]"
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?"
    r"|\x1b[@-Z\\-_]"
    r"|\x9b[0-?]*[ -/]*[@-~]"
)
_DROPPED_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn"})
_SPACES = re.compile(r"\s+")


class CursorError(ValueError):
    """The cursor is malformed, too deep, or belongs to another query."""


def _visible(char: str) -> str:
    """One character of cleaned text ('' when it is dropped)."""
    if char in "\t\n\r":
        return " "
    if unicodedata.category(char) in _DROPPED_CATEGORIES:
        return ""
    return char


def clean_text(value: Any, limit: int = TEXT_MAX) -> str:
    """``value`` as display text: no control sequences, at most ``limit``
    characters (the last one an ellipsis when something was cut)."""
    text = value if isinstance(value, str) else str(value)
    # Bound the work before the regex: nothing past this can be shown.
    text = _ESCAPES.sub("", text[: limit * 8 + 64])
    text = _SPACES.sub(" ", "".join(_visible(char) for char in text)).strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "\u2026"


def clean_value(value: Any, limit: int = TEXT_MAX) -> Any:
    """A JSON scalar for one attribute value: numbers, booleans and null are
    kept, text is cleaned, and a container is shown as its cleaned JSON."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return clean_text(value, limit)
    try:
        dumped = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        dumped = str(value)
    return clean_text(dumped, limit)


def json_size(payload: Any) -> int:
    """The UTF-8 size of ``payload`` as the compact JSON the route returns."""
    return len(
        json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), default=str
        ).encode("utf-8")
    )


def fit_items(
    items: Iterable[Any],
    budget: int,
    short: Callable[[Any], Any] | None = None,
) -> tuple[list[Any], int]:
    """``(kept, consumed)``: the leading items whose JSON fits ``budget`` bytes.

    Each item costs its own size plus one separator. An item that does not
    fit is tried in its ``short`` form; when that does not fit either, the
    page ends there if it already has an item, and otherwise the item is
    passed over (so a page is never stuck on one oversized row). ``consumed``
    counts kept and passed-over items: the next page starts after them.
    """
    kept: list[Any] = []
    used = 0
    consumed = 0
    for item in items:
        chosen = _first_fitting(item, short, budget - used)
        if chosen is None:
            if kept:
                break
            consumed += 1
            continue
        kept.append(chosen[0])
        used += chosen[1]
        consumed += 1
    return kept, consumed


def _first_fitting(
    item: Any, short: Callable[[Any], Any] | None, room: int
) -> tuple[Any, int] | None:
    """The item, or its short form, with its cost, when one fits ``room``."""
    forms = [item] if short is None else [item, short(item)]
    for form in forms:
        cost = json_size(form) + 1
        if cost <= room:
            return form, cost
    return None


def query_digest(graph_id: str, project_id: str, query: Mapping[str, Any]) -> str:
    """A short digest naming one query on one graph (cursor binding)."""
    canonical = json.dumps(
        [graph_id, project_id, query], sort_keys=True, ensure_ascii=True, default=str
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:20]


def encode_cursor(offset: int, digest: str) -> str:
    """The opaque cursor for ``offset`` of the query named by ``digest``."""
    raw = json.dumps({"o": int(offset), "q": digest}, separators=(",", ":"))
    return base64.urlsafe_b64encode(raw.encode("ascii")).decode("ascii").rstrip("=")


def _cursor_fields(cursor: str) -> Sequence[Any]:
    """``(offset, digest)`` as sent, or CursorError."""
    if not isinstance(cursor, str) or not 0 < len(cursor) <= CURSOR_MAX:
        raise CursorError("cursor is not one this server issued")
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        data = json.loads(base64.b64decode(padded, altchars=b"-_", validate=True))
    except (ValueError, binascii.Error, UnicodeDecodeError) as exc:
        raise CursorError("cursor is not one this server issued") from exc
    if not isinstance(data, dict) or set(data) != {"o", "q"}:
        raise CursorError("cursor is not one this server issued")
    return data["o"], data["q"]


def decode_cursor(cursor: str | None, digest: str) -> int:
    """The offset ``cursor`` names for the query ``digest`` (0 without one).

    Raises :class:`CursorError` for a malformed cursor, an offset outside
    ``0..OFFSET_MAX`` and a cursor issued for another graph or query.
    """
    if cursor is None or cursor == "":
        return 0
    offset, bound = _cursor_fields(cursor)
    if isinstance(offset, bool) or not isinstance(offset, int):
        raise CursorError("cursor is not one this server issued")
    if not 0 <= offset <= OFFSET_MAX:
        raise CursorError("cursor is past the last page this read serves")
    if bound != digest:
        raise CursorError("cursor belongs to another graph or query")
    return offset
