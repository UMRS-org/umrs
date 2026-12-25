"""Core server-image smoke test (ADR-100), run INSIDE the built image.

    podman run --rm <core-image> python /opt/umrs/server-image-smoke.py --core-only

The R4 variant runs this file without ``--core-only`` for the shared library
and spaCy checks, then runs ``python -m umrs_r4.image_smoke`` for its own gate
alias and registration checks. Keeping that code outside the core image's
Python prevents the R4 compatibility checks from making core R4-dependent.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import sys
import time
from pathlib import Path

# Import names of the libraries the server process and its modality loaders
# import. A missing or ABI-broken wheel fails here, not at the first request.
LIBRARIES = (
    "zmq",
    "boto3",
    "PIL",
    "psycopg2",
    "asyncpg",
    "pandas",
    "tabulate",
    "umrs.core.ephemeral_store",
    "jsonschema",
    "httpx",
    "requests",
    "yaml",
    "fastapi",
    "uvicorn",
    "multipart",
    "jwt",
    "torch",
    "torchvision",
    "transformers",
    "sentence_transformers",
    "sklearn",
    "spacy",
    "langchain",
    "langchain_community",
    "langchain_openai",
    "bentoml",
    "cv2",
    "sysv_ipc",
    "pypdf",
    "pypdfium2",
    "pptx",
    "rich",
)
# ADR-116 D-9 (umrs[kg-ingest]): Docling's converter and PDF pipeline options,
# and GLiNER. Only the full image includes these optional modules.
INGEST_LIBRARIES = (
    "docling",
    "docling.document_converter",
    "docling.datamodel.pipeline_options",
    "gliner",
    "google.protobuf",
)
if os.environ.get("UMRS_LEAN") != "1":
    LIBRARIES += INGEST_LIBRARIES

# umrs modules on the server's boot path and the embedding modality loader.
UMRS_MODULES = (
    "umrs.inference.loading",
    "umrs.server.main",
    "umrs.knowledge.text_embedder",
    "umrs.knowledge.ingest_models",
)

SPACY_MODEL = "en_core_web_sm"

# Dockerfile's ingest-models stage writes the notice only when it bundled the
# models (UMRS_BUNDLE_INGEST_MODELS=1).
BUNDLED_MODELS = "/opt/umrs/models"
INGEST_NOTICE = "NOTICE-ingest-models.txt"

# Distribution -> top-level import root. The core gate checks both views so an
# accidentally copied source tree cannot hide behind missing dist metadata.
R4_ROOTS = {
    "r4": "r4",
    "r4-contracts": "r4_contracts",
    "r4-mcp": "r4_mcp",
    "umrs-r4": "umrs_r4",
}
R4_APP_ROOTS = ("r4", "r4-contracts", "r4-mcp", "umrs-r4")


def _timed(label: str, func) -> None:
    start = time.monotonic()
    func()
    print(f"ok  {label} ({time.monotonic() - start:.1f}s)", flush=True)


def check_imports(names: tuple[str, ...]) -> None:
    for name in names:
        _timed(f"import {name}", lambda name=name: importlib.import_module(name))


def check_spacy_model() -> None:
    import spacy

    nlp = spacy.load(SPACY_MODEL)
    doc = nlp("UMRS embeds text. It splits sentences first.")
    assert len(doc) > 0, "the model produced no tokens"
    # The EmbeddingModel path: a reduced pipeline plus the sentencizer.
    lean = spacy.load(SPACY_MODEL, disable=["ner", "tagger", "parser"])
    lean.add_pipe("sentencizer")
    sentences = list(lean("UMRS embeds text. It splits sentences first.").sents)
    assert len(sentences) == 2, f"expected 2 sentences, got {len(sentences)}"


def check_bundled_ingest_models(root: str = BUNDLED_MODELS) -> str:
    """With the ingest bundle built in, both directories pass the staged check
    the understand stage uses (``ingest_models.bundle_status``); a bundle that
    would always fall back fails the build instead."""
    from umrs.knowledge import ingest_models

    return ingest_models.bundle_status(root)


def check_gate_digest() -> str:
    """Hash the protocol's own gate directly; core needs no R4 alias."""
    import umrs_protocol.hpc_gate as gate

    digest = hashlib.sha256(Path(gate.__file__).read_bytes()).hexdigest()
    assert gate.gate_sha256() == digest, "gate_sha256() does not hash umrs_protocol/hpc_gate.py"
    return digest


def _installed_r4_distributions() -> list[str]:
    from importlib import metadata

    found = []
    for name in R4_ROOTS:
        try:
            metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        found.append(name)
    return found


def _importable_r4_roots() -> list[str]:
    from importlib import util

    return [name for name in R4_ROOTS.values() if util.find_spec(name) is not None]


def _copied_r4_roots(app_root: str) -> list[str]:
    return [name for name in R4_APP_ROOTS if (Path(app_root) / name).exists()]


def check_core_only(app_root: str = "/app") -> None:
    """No R4 dist metadata, source/import roots or active extension in core."""
    installed = _installed_r4_distributions()
    assert not installed, f"R4 distributions in the core image: {installed}"
    importable = _importable_r4_roots()
    assert not importable, f"R4 import roots in the core image: {importable}"
    copied = _copied_r4_roots(app_root)
    assert not copied, f"R4 source roots in the core image: {copied}"

    from umrs.extensions.loader import load_extensions

    context = load_extensions()
    assert not context.active, f"extensions enabled in the core image: {context.active}"
    assert not context.routers, "core image registered extension routers"


def check_multilingual_model() -> None:
    """The bundled Japanese model produces usefully ordered 768-d vectors."""
    if (
        os.environ.get("UMRS_BUNDLE_TEXT_EMBEDDER") == "0"
        or not Path("/opt/umrs/models/me5b/model.safetensors").is_file()
    ):
        print("skip  multilingual-e5 (not bundled)", flush=True)
        return
    from sentence_transformers import SentenceTransformer

    texts = [
        "query: 紀伊水道の下のモホ面の深さは?",
        "passage: 私たちの参照モデルでは、モホ面の深さは 28 km です。",
        "passage: 地殻が終わりマントルが始まるのは、地下約 28 km です。",
        "passage: 震央距離 140 km より近い Pn の読み取りは棄却します。",
        "passage: 昼休みは 12:30 から 101 号室で始まります。",
    ]
    model = SentenceTransformer("/opt/umrs/models/me5b")
    vectors = model.encode(texts, normalize_embeddings=True)
    assert vectors.shape == (5, 768), vectors.shape
    scores = vectors[1:] @ vectors[0]
    assert scores[0] > scores[-1] and scores[1] > scores[-1], scores
    print("multilingual-e5 scores:", [round(float(x), 4) for x in scores], flush=True)


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-only", action="store_true", help="assert that R4 is absent")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    check_imports(LIBRARIES)
    check_imports(UMRS_MODULES)
    print(f"ok  protocol gate digest (sha256 {check_gate_digest()})", flush=True)
    if args.core_only:
        check_core_only()
        print("ok  core only: no R4 distributions, import roots or enablement", flush=True)
    _timed(f"spacy.load({SPACY_MODEL!r}) + sentencizer", check_spacy_model)
    print(f"ok  ingest models: {check_bundled_ingest_models()}", flush=True)
    _timed("multilingual-e5 Japanese retrieval", check_multilingual_model)
    print("server image smoke: PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
