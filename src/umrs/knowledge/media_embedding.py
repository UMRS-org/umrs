"""The media encoder: one vector space for text, images, audio and video
(ADR-083 amendment 2027-01-02).

Off unless the site names the encoder's role::

    extra:
      service_roles:
        knowledge_media_embedding: [svc-embed-omni]
    knowledge:
      embedding_spaces:
        - {space_id: omni, model_name: embeddinggemma-2, dimension: 768,
           modalities: [image, audio, video], query_prefix: "task: search result | query: "}

Media are encoded by a site endpoint (ADR-083 D-4), reached through the gated
registry seam (``registry_route``), never by this process: nothing here
decodes an image. The request is ``POST /v1/embeddings`` with the chat message
in ``input``: the site's LiteLLM refuses a body that has only ``messages``,
and vLLM (0.36) reads both.
"""

from __future__ import annotations

import base64
import json
import math
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

STAGE = "knowledge_media_embedding"
ROLE = "embedding"
#: The modalities the ingest lane encodes.
SERVED_MODALITIES = frozenset({"image", "audio", "video"})
#: The largest object sent: base64 grows it by a third, and the serving
#: node's nginx takes a body of 64 MiB.
MAX_MEDIA_BYTES = 32 * 1024 * 1024
MEDIA_TIMEOUT_S = 120.0
QUERY_TIMEOUT_S = 5.0

_IMAGE_MAGIC = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF87a", "image/gif"),
    (b"GIF89a", "image/gif"),
    (b"BM", "image/bmp"),
    (b"II*\x00", "image/tiff"),
    (b"MM\x00*", "image/tiff"),
)


class MediaEncoderError(RuntimeError):
    """The encoder gave no usable vector. ``permanent``: this content never
    gets one from this model (a 4xx answer), so a retry does not help."""

    def __init__(self, message: str, *, permanent: bool = False) -> None:
        super().__init__(message)
        self.permanent = permanent


def media_enabled() -> bool:
    """Whether the site names a media encoder (no endpoint is looked up)."""
    from umrs.knowledge.service_roles import configured_roles

    return bool(configured_roles(STAGE))


def image_mime(content: bytes) -> str | None:
    """The image type its first bytes name, or None."""
    if content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return "image/webp"
    return next(
        (mime for magic, mime in _IMAGE_MAGIC if content.startswith(magic)), None
    )


def _message(modality: str, content: bytes, mime: str) -> list[dict[str, Any]]:
    uri = f"data:{mime};base64,{base64.b64encode(content).decode('ascii')}"
    part = {"type": f"{modality}_url", f"{modality}_url": {"url": uri}}
    return [{"role": "user", "content": [part]}]


def _vector(raw: Any) -> list[float]:
    vector = [float(v) for v in raw]
    if not vector or not all(math.isfinite(v) for v in vector) or not any(vector):
        raise ValueError("not a usable vector")
    return vector


def _reason(exc: urllib.error.HTTPError) -> str:
    """What the endpoint said, for the job's record: one short line. Long runs
    without a space (an echoed data URI) and addresses are left out."""
    try:
        raw = exc.read(65536).decode("utf-8", "replace")
    except (OSError, ValueError):
        return ""
    try:
        error = json.loads(raw)["error"]
        raw = str(error["message"] if isinstance(error, dict) else error)
    except (KeyError, TypeError, ValueError):
        pass
    from umrs.mcp.instances import scrub

    words = scrub(" ".join(word for word in raw.split() if len(word) <= 80))
    return f": {words[:300]}" if words else ""


@dataclass(frozen=True)
class MediaEncoder:
    """One admitted endpoint; ``model`` is the name its vectors carry."""

    base_url: str
    model: str
    api_key: str | None = None

    def encode_image(self, content: bytes) -> list[float]:
        mime = image_mime(content)
        if mime is None:
            raise MediaEncoderError(
                "image format not supported (PNG, JPEG, WebP, GIF, BMP or TIFF)",
                permanent=True,
            )
        return self._embed(_message("image", content, mime), 1, MEDIA_TIMEOUT_S)[0]

    def encode_clip(self, modality: str, content: bytes, mime: str) -> list[float]:
        """One ``audio`` or ``video`` clip (``media_clips``)."""
        return self._embed(_message(modality, content, mime), 1, MEDIA_TIMEOUT_S)[0]

    def encode_queries(
        self, texts: Sequence[str], prefix: str = ""
    ) -> list[list[float]]:
        return self._embed(
            [prefix + text for text in texts], len(texts), QUERY_TIMEOUT_S
        )

    def _embed(self, payload: Any, count: int, timeout: float) -> list[list[float]]:
        body = self._post(
            {"model": self.model, "input": payload, "encoding_format": "float"}, timeout
        )
        try:
            rows = sorted(body["data"], key=lambda row: row["index"])
            vectors = [_vector(row["embedding"]) for row in rows]
        except (KeyError, TypeError, ValueError) as exc:
            raise MediaEncoderError(
                f"media encoder {self.model}: malformed answer"
            ) from exc
        if len(vectors) != count:
            raise MediaEncoderError(
                f"media encoder {self.model}: {len(vectors)} vectors for {count} inputs"
            )
        return vectors

    def _post(self, payload: dict[str, Any], timeout: float) -> Any:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            raise MediaEncoderError(
                f"media encoder {self.model} answered HTTP {exc.code}{_reason(exc)}",
                permanent=exc.code in (400, 413, 415, 422),
            ) from exc
        except (OSError, ValueError) as exc:
            raise MediaEncoderError(
                f"media encoder {self.model} unavailable ({type(exc).__name__})"
            ) from exc


def media_encoder(project_id: str) -> MediaEncoder:
    """The project's admitted encoder; :class:`MediaEncoderError` when no
    endpoint serves the role here, or the project's data class admits none."""
    from umrs.knowledge import llm_chat
    from umrs.knowledge.service_roles import resolve_service_role_candidates
    from umrs.orchestrator import registry_route

    try:
        rows = resolve_service_role_candidates(project_id, STAGE, role=ROLE)
    except registry_route.RegistryRouteRefused as exc:
        raise MediaEncoderError(f"media encoder refused: {exc}") from exc
    if not rows:
        raise MediaEncoderError(
            f"no READY endpoint serves {STAGE} for project {project_id!r}"
        )
    row = rows[0]
    key = llm_chat.resolve_service_key() if registry_route.uses_site_key(row) else None
    return MediaEncoder(
        f"{str(row.litellm_url).rstrip('/')}/v1", registry_route.served_name(row), key
    )
