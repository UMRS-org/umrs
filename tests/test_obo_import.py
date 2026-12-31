"""Bounded offline OBO class-subset import (ADR-081 D-8)."""

from __future__ import annotations

import hashlib

import pytest
from umrs.knowledge.obo_import import OboParseError, ontology_from_obo, parse_obo

OBO = """\
format-version: 1.4
ontology: mini
idspace: EX http://example.org/EX_
remark: A tiny offline vocabulary.

[Term]
id: EX:0001
name: Thing
def: "The root class." [EX:def]

[Term]
id: EX:0002
name: Material
is_a: EX:0001 ! retained parent
def: "A physical material." [EX:def]
synonym: "compound" EXACT []
synonym: "substance" RELATED []
xref: EX:material
disjoint_from: EX:0003

[Term]
id: EX:0003
name: Process
is_a: EX:0001

[Term]
id: EX:0004
name: Old material
is_a: EX:0002
is_obsolete: true
replaced_by: EX:0002
"""


def _assert_document_provenance(doc, source_iri):
    assert doc.ontology_id == "mini"
    assert doc.version == "2026-01"
    assert doc.iri_base == source_iri
    assert doc.profile == {
        "source_iri": source_iri,
        "source_version": "2026-01",
        "source_sha256": hashlib.sha256(OBO.encode("utf-8")).hexdigest(),
    }


def _assert_term_details(doc, source_iri):
    terms = {term.term_id: term for term in doc.terms}
    material = terms["EX:0002"]
    _assert_material_identity(material)
    _assert_material_metadata(material, source_iri)
    assert terms["EX:0004"].status == "deprecated"
    assert terms["EX:0004"].replaced_by == "EX:0002"
    return terms


def _assert_material_identity(material):
    assert material.iri == "http://example.org/EX_0002"
    assert material.parents == ("EX:0001",)
    assert material.label == "Material"
    assert material.aliases == ("Material", "compound", "substance")
    assert material.synonyms == ("compound", "substance")


def _assert_material_metadata(material, source_iri):
    assert material.definition == "A physical material."
    assert material.mappings == {"disjoint": ("EX:0003",), "xref": ("EX:material",)}
    assert material.verified is False
    assert material.origin == "imported"
    assert material.source == source_iri


def _assert_ontology_conversion(doc, terms):
    ontology = ontology_from_obo(doc)
    _assert_ontology_identity(ontology, terms)
    _assert_ontology_vocabulary(ontology)


def _assert_ontology_identity(ontology, terms):
    assert ontology.ontology_id == "mini"
    assert ontology.version == "2026-01"
    assert ontology.entity_types == frozenset(terms)
    assert ontology.subtype_of == (
        ("EX:0002", "EX:0001"),
        ("EX:0003", "EX:0001"),
        ("EX:0004", "EX:0002"),
    )
    assert ontology.class_buckets == tuple((term_id, "entity") for term_id in sorted(terms))


def _assert_ontology_vocabulary(ontology):
    assert dict(ontology.aliases)["EX:0002"] == ("Material", "compound", "substance")
    assert dict(ontology.descriptions)["EX:0002"] == "A physical material."
    assert dict(ontology.prefixes) == {"EX": "http://example.org/EX_"}
    assert ontology.source_format == "obo"


def test_obo_terms_keep_hierarchy_synonyms_and_provenance():
    source_iri = "https://example.org/mini.obo"
    doc = parse_obo(OBO, source_iri=source_iri, source_version="2026-01")
    _assert_document_provenance(doc, source_iri)
    terms = _assert_term_details(doc, source_iri)
    _assert_ontology_conversion(doc, terms)


def test_obo_is_deterministic_and_ignores_unsupported_tags():
    text = OBO.replace("name: Material", "name: Material\nproperty_value: ignored value")
    first = parse_obo(text, source_iri="https://example.org/mini.obo")
    second = parse_obo(text, source_iri="https://example.org/mini.obo")
    assert first == second
    assert first.terms[1].aliases == ("Material", "compound", "substance")


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("[Term]\nname: no id\n", "missing required id"),
        ("[Term]\nid: EX:1\nid: EX:2\n", "duplicate id"),
        ("[Term]\nid: EX:1\nis_a: EX:missing\n", "unknown parent"),
        ("[Term]\nid: EX:1\nis_a: EX:2\n\n[Term]\nid: EX:2\nis_a: EX:1\n", "cycle"),
        ("[Term]\nid: EX:1\ndef: not quoted\n", "quoted"),
        ("[Term]\nid: EX:1\nis_obsolete: yes\n", "true or false"),
        ("[Term]\nthis is not a tag\n", "malformed"),
    ],
)
def test_obo_rejects_bad_stanzas_and_hierarchies(text: str, reason: str):
    with pytest.raises(OboParseError, match=reason):
        parse_obo("idspace: EX http://example.org/EX_\n" + text, ontology_id="mini")


def test_obo_rejects_duplicate_ids_across_stanzas():
    text = "idspace: EX http://example.org/EX_\n[Term]\nid: EX:1\n\n[Term]\nid: EX:1\n"
    with pytest.raises(OboParseError, match="duplicate term id"):
        parse_obo(text, ontology_id="mini")


def test_obo_limits_are_explicit_and_fail_closed():
    with pytest.raises(OboParseError, match="exceeds 10 bytes"):
        parse_obo(OBO, max_source_bytes=10)
    with pytest.raises(OboParseError, match="more than 1 terms"):
        parse_obo(OBO, max_terms=1)
    with pytest.raises(OboParseError, match="more than 1 annotations"):
        parse_obo(OBO, max_annotations=1)
    with pytest.raises(OboParseError, match="more than 1 annotations"):
        parse_obo(OBO, max_annotations_per_term=1)
    with pytest.raises(OboParseError, match="more than 1 synonyms"):
        parse_obo(OBO, max_synonyms_per_term=1)


def test_obo_rejects_imports_and_retains_multiple_parent_conversion():
    with pytest.raises(OboParseError, match="imports are not supported"):
        parse_obo("import: https://example.org/other.obo\n" + OBO)
    text = """\
idspace: EX http://example.org/EX_
[Term]
id: EX:1
[Term]
id: EX:2
[Term]
id: EX:3
is_a: EX:1
is_a: EX:2
"""
    doc = parse_obo(text, ontology_id="mini")
    assert doc.terms[-1].parents == ("EX:1", "EX:2")
    assert ontology_from_obo(doc).subtype_of == (("EX:3", "EX:1"), ("EX:3", "EX:2"))


def test_obo_subset_selects_requested_descendants():
    text = """\
idspace: EX http://example.org/EX_
[Term]
id: EX:0
name: Ancestor
[Term]
id: EX:1
name: Curated root
is_a: EX:0
[Term]
id: EX:2
name: First child
is_a: EX:1
[Term]
id: EX:3
name: Second child
is_a: EX:1
[Term]
id: EX:4
name: Shared descendant
is_a: EX:2
is_a: EX:3
is_a: EX:6
[Term]
id: EX:5
name: Unrelated
[Term]
id: EX:6
name: External parent
"""
    doc = parse_obo(text, subset_root="EX:1")

    terms = {term.term_id: term for term in doc.terms}
    assert tuple(terms) == ("EX:1", "EX:2", "EX:3", "EX:4")
    assert terms["EX:1"].parents == ()
    assert terms["EX:4"].parents == ("EX:2", "EX:3")
    assert all(
        parent in terms
        for term in doc.terms
        for parent in term.parents
    )
    assert ontology_from_obo(doc).subtype_of == (
        ("EX:2", "EX:1"),
        ("EX:3", "EX:1"),
        ("EX:4", "EX:2"),
        ("EX:4", "EX:3"),
    )


def test_obo_subset_rejects_unknown_root_and_cycles():
    with pytest.raises(OboParseError, match="unknown subset root 'EX:missing'"):
        parse_obo(OBO, subset_root="EX:missing")

    text = """\
idspace: EX http://example.org/EX_
[Term]
id: EX:1
is_a: EX:2
[Term]
id: EX:2
is_a: EX:1
"""
    with pytest.raises(OboParseError, match="invalid OBO hierarchy:.*cycle"):
        parse_obo(text, subset_root="EX:1")
