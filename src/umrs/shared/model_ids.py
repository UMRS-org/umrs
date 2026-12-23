"""The form of a model id, for the server that makes ids and the client.

``umrs model delete`` takes a word of this form as an id, so no model may have
such a name.
"""

from __future__ import annotations

import re

#: ``umrs.model_registry.models.generate_model_id`` makes ids of this form.
MODEL_ID_RE = re.compile(r"mdl-[0-9a-f]{12}")


def is_model_id(word: str) -> bool:
    return MODEL_ID_RE.fullmatch(word) is not None


def id_form_refusal(name: str) -> str | None:
    """Why *name* cannot be a model name, or None. A name is stripped."""
    if not is_model_id(name.strip()):
        return None
    return f"The model name {name!r} cannot be used: it has the form of a model id"
