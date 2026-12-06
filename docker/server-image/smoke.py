"""Server image smoke test (ADR-100): run INSIDE the built umrs-server image.

    podman run --rm localhost/umrs-server:latest python /opt/umrs/server-image-smoke.py

Dockerfile.server runs it as the last build step, so an image that cannot
import its key libraries or load the spaCy model is never tagged. It would
have failed the 2026-10-25 build: preshed 3.0.14 made
``spacy.load("en_core_web_sm")`` raise OverflowError, and the rccs Text
Embedding experience lost its text modalities at boot.

It loads the model the way umrs.inference.loading.EmbeddingModel does.
Exit 0 and one line per check on success; the first failure raises.
"""

from __future__ import annotations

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

# Dockerfile.server's ingest-models stage writes the notice only when it
# bundled the models (UMRS_BUNDLE_INGEST_MODELS=1).
BUNDLED_MODELS = "/opt/umrs/models"
INGEST_NOTICE = "NOTICE-ingest-models.txt"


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


def check_protocol_alias() -> str:
    """One gate ships (ADR-117 D-2, U2.0b): ``r4_contracts.hpc_gate`` IS the
    ``umrs_protocol`` module, and ``gate_sha256()`` hashes that module's file,
    so the sha UMRS stores per HPC account is the bytes this image runs."""
    import r4_contracts.hpc_gate as alias
    import umrs_protocol.hpc_gate as gate

    assert alias is gate, f"r4_contracts.hpc_gate is {alias.__name__}, not umrs_protocol's"
    digest = hashlib.sha256(Path(gate.__file__).read_bytes()).hexdigest()
    assert gate.gate_sha256() == digest, "gate_sha256() does not hash umrs_protocol/hpc_gate.py"
    return digest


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


def main() -> int:
    check_imports(LIBRARIES)
    check_imports(UMRS_MODULES)
    print(f"ok  umrs_protocol gate alias (sha256 {check_protocol_alias()})", flush=True)
    _timed(f"spacy.load({SPACY_MODEL!r}) + sentencizer", check_spacy_model)
    print(f"ok  ingest models: {check_bundled_ingest_models()}", flush=True)
    _timed("multilingual-e5 Japanese retrieval", check_multilingual_model)
    print("server image smoke: PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
