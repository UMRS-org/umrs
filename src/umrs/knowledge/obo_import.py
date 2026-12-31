"""Bounded, offline import of the class-only OBO subset (ADR-081 D-8).

The caller supplies the complete source text.  This module never resolves an
IRI, reads a file, or imports another ontology: every ``is_a`` parent must be
one of the supplied ``[Term]`` stanzas.  Header ``idspace`` declarations are
used for CURIE expansion; OBO constructs outside this small class subset are
ignored, except for imports and unknown stanza types, which are refused.

``parse_obo`` returns the shared :class:`OntologyDoc` representation.
``ontology_from_obo`` converts that document without parsing the source again;
``Ontology.subtype_of`` is a tuple of pairs, so multiple parents are retained.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from .ontologies import OntologyDocError, expand_curie, parse_doc
from .ontology import Ontology, ontology_from_dict
from .term_closure import ClosureError, build_closure
from .term_types import OntologyDoc, TermSpec

MAX_SOURCE_BYTES = 256 * 1024
MAX_TERMS = 2000
MAX_ANNOTATIONS = 20_000
MAX_ANNOTATIONS_PER_TERM = 100
MAX_SYNONYMS_PER_TERM = 50

_QUOTED = re.compile(r'^"((?:\\.|[^"\\])*)"')
_SYNONYM_SCOPES = frozenset({"EXACT", "BROAD", "NARROW", "RELATED"})
_STANZAS = frozenset({"Term", "Typedef", "Instance"})


class OboParseError(ValueError):
    """The supplied OBO text is malformed or outside the bounded subset."""


# Keep the source-error spelling used by the LinkML importer available to
# callers which share registration error handling between the two formats.
OboSourceError = OboParseError
OBOImportError = OboParseError


@dataclass(frozen=True)
class _Limits:
    source_bytes: int
    terms: int
    annotations: int
    annotations_per_term: int
    synonyms_per_term: int


@dataclass
class _RawTerm:
    line: int
    fields: list[tuple[str, str, int]] = field(default_factory=list)


@dataclass
class _TermBuilder:
    prefixes: Mapping[str, str]
    max_synonyms: int
    line: int
    term_id: str | None = None
    label: str = ""
    definition: str = ""
    parents: list[str] = field(default_factory=list)
    synonyms: list[str] = field(default_factory=list)
    obsolete: bool = False
    replaced_by: str | None = None
    disjoint: list[str] = field(default_factory=list)
    xrefs: list[str] = field(default_factory=list)
    seen: set[str] = field(default_factory=set)


def _fail(message: str, line: int | None = None) -> None:
    location = f"line {line}: " if line is not None else ""
    raise OboParseError(f"{location}{message}")


def _limit(value: int | None, default: int, name: str) -> int:
    result = default if value is None else value
    if isinstance(result, bool) or not isinstance(result, int) or result < 0:
        _fail(f"{name} must be a non-negative integer")
    return result


def _limits(
    max_source_bytes: int | None,
    max_terms: int | None,
    max_annotations: int | None,
    max_annotations_per_term: int | None,
    max_synonyms_per_term: int | None,
) -> _Limits:
    return _Limits(
        _limit(max_source_bytes, MAX_SOURCE_BYTES, "max_source_bytes"),
        _limit(max_terms, MAX_TERMS, "max_terms"),
        _limit(max_annotations, MAX_ANNOTATIONS, "max_annotations"),
        _limit(
            max_annotations_per_term,
            MAX_ANNOTATIONS_PER_TERM,
            "max_annotations_per_term",
        ),
        _limit(max_synonyms_per_term, MAX_SYNONYMS_PER_TERM, "max_synonyms_per_term"),
    )


def _strip_comment(line: str) -> str:
    """Remove an OBO ``!`` comment, except inside a quoted value."""
    quoted = False
    escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
        elif char == "\\" and quoted:
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == "!" and not quoted:
            return line[:index]
    return line


def _read_source(text: str, limits: _Limits) -> tuple[dict[str, list[str]], list[_RawTerm]]:
    header: dict[str, list[str]] = {}
    terms: list[_RawTerm] = []
    section = ""
    current: _RawTerm | None = None
    annotation_count = 0
    for line_number, original in enumerate(text.splitlines(), 1):
        line = _strip_comment(original).strip()
        if not line:
            continue
        if line.startswith("["):
            section, current = _start_stanza(line, line_number, terms, limits)
            continue
        annotation_count = _read_field(
            line, line_number, section, current, header, annotation_count, limits
        )
    return header, terms


def _start_stanza(
    line: str, line_number: int, terms: list[_RawTerm], limits: _Limits
) -> tuple[str, _RawTerm | None]:
    if not line.endswith("]"):
        _fail("malformed stanza header", line_number)
    section = line[1:-1].strip()
    if section not in _STANZAS:
        _fail(f"unsupported stanza [{section}]", line_number)
    current = _RawTerm(line_number) if section == "Term" else None
    if current is not None:
        terms.append(current)
        if len(terms) > limits.terms:
            _fail(f"OBO declares more than {limits.terms} terms", line_number)
    return section, current


def _read_field(
    line: str,
    line_number: int,
    section: str,
    current: _RawTerm | None,
    header: dict[str, list[str]],
    annotation_count: int,
    limits: _Limits,
) -> int:
    tag, separator, value = line.partition(":")
    if not separator or not tag.strip():
        _fail("malformed tag-value line", line_number)
    tag = tag.strip()
    value = value.strip()
    if section == "Term" and current is not None:
        current.fields.append((tag, value, line_number))
        annotation_count += 1
        if len(current.fields) > limits.annotations_per_term:
            _fail(f"term has more than {limits.annotations_per_term} annotations", line_number)
        if annotation_count > limits.annotations:
            _fail(f"OBO has more than {limits.annotations} annotations", line_number)
    elif not section:
        header.setdefault(tag, []).append(value)
    return annotation_count


def _header_one(header: Mapping[str, list[str]], tag: str) -> str | None:
    values = header.get(tag, [])
    if len(values) > 1:
        _fail(f"duplicate header tag {tag!r}")
    return values[0] if values else None


def _add_prefix(prefixes: dict[str, str], prefix: str, target: str, line: int | None = None) -> None:
    prefix = prefix.rstrip(":")
    if not prefix or ":" in prefix or any(char.isspace() for char in prefix):
        _fail(f"invalid idspace prefix {prefix!r}", line)
    if not target:
        _fail(f"empty target for idspace {prefix!r}", line)
    previous = prefixes.get(prefix)
    if previous is not None and previous != target:
        _fail(f"conflicting declarations for idspace {prefix!r}", line)
    prefixes[prefix] = target


def _prefixes(header: Mapping[str, list[str]]) -> dict[str, str]:
    prefixes: dict[str, str] = {}
    for tag in ("idspace", "prefix"):
        for value in header.get(tag, []):
            try:
                parts = shlex.split(value, posix=True)
            except ValueError as exc:
                raise OboParseError(f"malformed {tag} declaration: {exc}") from exc
            if len(parts) < 2:
                _fail(f"malformed {tag} declaration {value!r}")
            _add_prefix(prefixes, parts[0], parts[1])
    return prefixes


def _source_name(source_iri: str) -> str:
    tail = re.split(r"[?#]", source_iri.rstrip("/"), maxsplit=1)[0].rsplit("/", 1)[-1]
    tail = re.sub(r"\.(?:obo|owl)$", "", tail, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]+", "-", tail.lower()).strip("-") or "obo"


def _provenance_text(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        _fail(f"{name} must be text")
    return value


def _source_iri(supplied_iri: str, header_id: str) -> str:
    return supplied_iri or (header_id if "://" in header_id else "")


def _ontology_name(requested_id: str | None, header_id: str, source_iri: str) -> str:
    name = requested_id or header_id or _source_name(source_iri)
    if "://" in name:
        return _source_name(name)
    return name


def _identity(
    header: Mapping[str, list[str]],
    source_iri: str | None,
    source_version: str | None,
    ontology_id: str | None,
) -> tuple[str, str, str, str]:
    supplied_iri = _provenance_text(source_iri, "source_iri") or ""
    supplied_version = _provenance_text(source_version, "source_version")
    requested_id = _provenance_text(ontology_id, "ontology_id")
    header_id = _header_one(header, "ontology") or ""
    header_version = _header_one(header, "data-version")
    iri = _source_iri(supplied_iri, header_id)
    name = _ontology_name(requested_id, header_id, iri)
    version = supplied_version or header_version or "1"
    if not version:
        _fail("source version must not be empty")
    return name, version, iri, supplied_version or header_version or version


def _expand(value: str, prefixes: Mapping[str, str], tag: str, line: int) -> str:
    try:
        return expand_curie(value, prefixes)
    except OntologyDocError as exc:
        raise OboParseError(f"line {line}: {tag} {value!r}: {exc}") from exc


def _reference(value: str, builder: _TermBuilder, tag: str, line: int) -> str:
    parts = value.split()
    if len(parts) != 1:
        _fail(f"{tag} must contain exactly one CURIE", line)
    _expand(parts[0], builder.prefixes, tag, line)
    return parts[0]


def _single(builder: _TermBuilder, tag: str, attribute: str, value: Any, line: int) -> None:
    if tag in builder.seen:
        _fail(f"duplicate {tag} in term", line)
    builder.seen.add(tag)
    setattr(builder, attribute, value)


def _id_field(builder: _TermBuilder, value: str, line: int) -> None:
    _single(builder, "id", "term_id", _reference(value, builder, "id", line), line)


def _name_field(builder: _TermBuilder, value: str, line: int) -> None:
    _single(builder, "name", "label", value, line)


def _quoted(value: str, tag: str, line: int) -> str:
    match = _QUOTED.match(value)
    if match is None:
        _fail(f"{tag} must start with a quoted string", line)
    try:
        result = json.loads('"' + match.group(1) + '"')
    except (TypeError, json.JSONDecodeError) as exc:
        raise OboParseError(f"line {line}: malformed {tag} escape: {exc}") from exc
    trailer = value[match.end() :].strip()
    if tag == "def":
        _definition_trailer(trailer, line)
    else:
        _synonym_trailer(trailer, line)
    return result


def _definition_trailer(trailer: str, line: int) -> None:
    if trailer and not (trailer.startswith("[") and trailer.endswith("]")):
        _fail("def must end with an optional xref list", line)


def _synonym_trailer(trailer: str, line: int) -> None:
    if not trailer:
        return
    scope, separator, rest = trailer.partition(" ")
    if scope in _SYNONYM_SCOPES:
        trailer = rest.strip() if separator else ""
    if trailer and not (trailer.startswith("[") and trailer.endswith("]")):
        _fail("synonym has an invalid scope or xref list", line)


def _def_field(builder: _TermBuilder, value: str, line: int) -> None:
    _single(builder, "def", "definition", _quoted(value, "def", line), line)


def _synonym_field(builder: _TermBuilder, value: str, line: int) -> None:
    if len(builder.synonyms) >= builder.max_synonyms:
        _fail(f"term has more than {builder.max_synonyms} synonyms", line)
    builder.synonyms.append(_quoted(value, "synonym", line))


def _parent_field(builder: _TermBuilder, value: str, line: int) -> None:
    builder.parents.append(_reference(value, builder, "is_a", line))


def _obsolete_field(builder: _TermBuilder, value: str, line: int) -> None:
    if value not in {"true", "false"}:
        _fail("is_obsolete must be true or false", line)
    _single(builder, "is_obsolete", "obsolete", value == "true", line)


def _replaced_field(builder: _TermBuilder, value: str, line: int) -> None:
    replacement = _reference(value, builder, "replaced_by", line)
    _single(builder, "replaced_by", "replaced_by", replacement, line)


def _disjoint_field(builder: _TermBuilder, value: str, line: int) -> None:
    builder.disjoint.append(_reference(value, builder, "disjoint_from", line))


def _xref_field(builder: _TermBuilder, value: str, line: int) -> None:
    token = value.split(None, 1)[0] if value.split(None, 1) else ""
    if not token:
        _fail("xref must not be empty", line)
    builder.xrefs.append(token)


_FIELD_HANDLERS = {
    "id": _id_field,
    "name": _name_field,
    "def": _def_field,
    "synonym": _synonym_field,
    "is_a": _parent_field,
    "is_obsolete": _obsolete_field,
    "replaced_by": _replaced_field,
    "disjoint_from": _disjoint_field,
    "xref": _xref_field,
}


def _dedupe(values: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        key = value.casefold()
        if key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _class_mapping(raw: _RawTerm, prefixes: Mapping[str, str], source: str, limits: _Limits) -> dict[str, Any]:
    builder = _TermBuilder(prefixes, limits.synonyms_per_term, raw.line)
    for tag, value, line in raw.fields:
        handler = _FIELD_HANDLERS.get(tag)
        if handler is not None:
            handler(builder, value, line)
    if builder.term_id is None:
        _fail("term is missing required id", raw.line)
    label = builder.label or builder.term_id.partition(":")[2]
    mappings: dict[str, Any] = {}
    if builder.disjoint:
        mappings["disjoint"] = tuple(builder.disjoint)
    if builder.xrefs:
        mappings["xref"] = tuple(builder.xrefs)
    return {
        "id": builder.term_id,
        "label": label,
        "parents": list(builder.parents),
        "bucket": "entity",
        "aliases": _dedupe(([label] if label else []) + builder.synonyms),
        "synonyms": list(builder.synonyms),
        "definition": builder.definition,
        "origin": "imported",
        "verified": False,
        "source": source,
        "status": "deprecated" if builder.obsolete else "active",
        "replaced_by": builder.replaced_by,
        "mappings": mappings,
    }


def _source_bytes(text: str, limit: int) -> bytes:
    if not isinstance(text, str):
        _fail("OBO source must be text")
    try:
        encoded = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise OboParseError(f"OBO source is not valid UTF-8 text: {exc}") from exc
    if len(encoded) > limit:
        _fail(f"OBO source exceeds {limit} bytes")
    return encoded


def _obo_subset(
    doc: OntologyDoc,
    root: str | None,
    closure: dict[tuple[str, str], int],
) -> OntologyDoc:
    """Keep ``root`` and its descendants, with no links outside the subset."""
    if root is None:
        return doc
    if root not in {term.term_id for term in doc.terms}:
        _fail(f"unknown subset root {root!r}")
    selected = {
        descendant for (ancestor, descendant) in closure if ancestor == root
    }
    return replace(doc, terms=_obo_subset_terms(doc.terms, selected))


def _obo_subset_terms(
    terms: tuple[TermSpec, ...], selected: set[str]
) -> tuple[TermSpec, ...]:
    return tuple(
        replace(
            term,
            parents=tuple(parent for parent in term.parents if parent in selected),
        )
        for term in terms
        if term.term_id in selected
    )


def parse_obo(
    text: str,
    *,
    source_iri: str | None = None,
    source_version: str | None = None,
    ontology_id: str | None = None,
    max_source_bytes: int | None = None,
    max_terms: int | None = None,
    max_annotations: int | None = None,
    max_annotations_per_term: int | None = None,
    max_synonyms_per_term: int | None = None,
    subset_root: str | None = None,
) -> OntologyDoc:
    """Parse bounded OBO text into an :class:`OntologyDoc`.

    ``source_iri`` and ``source_version`` are provenance supplied by the
    caller; the OBO header supplies fallbacks for the document identity.  The
    SHA-256 in ``doc.profile['source_sha256']`` covers ``text`` exactly as
    supplied, including its line endings.  When ``subset_root`` is a term id,
    only that term and its transitive ``is_a`` descendants are returned, and
    parent links to terms outside that subset are removed.
    """
    limits = _limits(
        max_source_bytes,
        max_terms,
        max_annotations,
        max_annotations_per_term,
        max_synonyms_per_term,
    )
    encoded = _source_bytes(text, limits.source_bytes)
    header, raw_terms = _read_source(text, limits)
    if _header_one(header, "import") or _header_one(header, "imports"):
        _fail("OBO imports are not supported; supply a self-contained subset")
    prefixes = _prefixes(header)
    name, version, iri, provenance_version = _identity(
        header, source_iri, source_version, ontology_id
    )
    source = iri or f"{name}@{version}"
    classes = [_class_mapping(raw, prefixes, source, limits) for raw in raw_terms]
    raw_doc = {
        "ontology": name,
        "version": version,
        "iri_base": iri,
        "prefixes": prefixes,
        "description": _header_one(header, "remark") or "",
        "origin": "imported",
        "profile": {
            "source_iri": iri,
            "source_version": provenance_version,
            "source_sha256": hashlib.sha256(encoded).hexdigest(),
        },
        "classes": classes,
    }
    try:
        doc = parse_doc(raw_doc, source=iri or "OBO")
    except OntologyDocError as exc:
        raise OboParseError(str(exc)) from exc
    try:
        closure = build_closure(doc.terms)
    except ClosureError as exc:
        raise OboParseError(f"invalid OBO hierarchy: {exc}") from exc
    return _obo_subset(doc, subset_root, closure)


def _obo_classes(doc: OntologyDoc) -> list[TermSpec]:
    return [term for term in doc.terms if term.kind == "class"]


def _obo_hierarchy(classes: list[TermSpec]) -> tuple[list[tuple[str, str]], dict[str, str]]:
    subtype_of: list[tuple[str, str]] = []
    first_parents: dict[str, str] = {}
    for term in classes:
        if term.parents:
            first_parents[term.term_id] = term.parents[0]
        subtype_of.extend((term.term_id, parent) for parent in term.parents)
    return subtype_of, first_parents


def _obo_aliases(classes: list[TermSpec]) -> dict[str, list[str]]:
    return {
        term.term_id: _dedupe(list(term.aliases) + list(term.synonyms))
        for term in classes
        if term.aliases or term.synonyms
    }


def _obo_descriptions(classes: list[TermSpec]) -> dict[str, str]:
    return {term.term_id: term.definition for term in classes if term.definition}


def _obo_ontology_spec(
    doc: OntologyDoc, classes: list[TermSpec], first_parents: Mapping[str, str]
) -> dict[str, Any]:
    return {
        "ontology_id": doc.ontology_id,
        "version": doc.version,
        "description": doc.description,
        "entity_types": sorted(term.term_id for term in classes),
        "relation_types": [],
        # The serialized reader accepts one parent per class. Validate the
        # rest of the document through it, then restore the complete DAG;
        # build_closure already checked every parent and cycle.
        "subtype_of": first_parents,
        "class_buckets": {term.term_id: term.bucket or "entity" for term in classes},
        "aliases": _obo_aliases(classes),
        "descriptions": _obo_descriptions(classes),
        "prefixes": dict(doc.prefixes),
        "source_format": "obo",
    }


def ontology_from_obo(doc: OntologyDoc) -> Ontology:
    """Convert a parsed OBO document to the strict legacy ``Ontology`` model."""
    if not isinstance(doc, OntologyDoc):
        _fail("ontology_from_obo expects an OntologyDoc")
    classes = _obo_classes(doc)
    subtype_of, first_parents = _obo_hierarchy(classes)
    spec = _obo_ontology_spec(doc, classes, first_parents)
    try:
        ontology = ontology_from_dict(spec)
    except (KeyError, TypeError, ValueError) as exc:
        raise OboParseError(f"invalid OBO ontology conversion: {exc}") from exc
    return replace(ontology, subtype_of=tuple(subtype_of))


# A descriptive alias for callers that use the LinkML importer's naming style.
obo_to_ontology = ontology_from_obo


__all__ = [
    "MAX_ANNOTATIONS",
    "MAX_ANNOTATIONS_PER_TERM",
    "MAX_SOURCE_BYTES",
    "MAX_SYNONYMS_PER_TERM",
    "MAX_TERMS",
    "OBOImportError",
    "OboParseError",
    "OboSourceError",
    "obo_to_ontology",
    "ontology_from_obo",
    "parse_obo",
]
