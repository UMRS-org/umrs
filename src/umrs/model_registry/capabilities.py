"""
Model Capabilities — declarative flags replacing serve.slurm bash pattern matching.

Each model declares what it can do and what it needs from the runtime.
The capability flags are stored in ``model_catalog_entries.capabilities`` (JSONB)
and drive DeploymentSpec generation and preflight validation.

Capabilities replace these serve.slurm bash case statements:

    *deepseek*v4*) echo "deepseek_v4" ;;         → family="deepseek_v4"
    *glm*) echo "glm47" ;;                       → family="glm"
    *kimi*) echo "kimi_k2" ;;                    → family="kimi_k2"

    *glm*) VLLM_USE_FLASHINFER_MOE_FP16=0 ;;     → requires_triton_moe_fallback=true
    *deepseek*v4*) --enforce-eager ;;            → requires_eager_mode=true
    *glm*) --chat-template-content-format string → requires_chat_template_string=true

New models declare capabilities.  No bash edits needed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

# ── Family → parser mapping (serves as default when registry empty) ──────────

FAMILY_TOOL_PARSER: dict[str, str] = {
    "deepseek_v4": "deepseek_v4",
    "deepseek_v3": "deepseek_v3",
    "deepseek": "deepseek_v3",
    "glm": "glm47",
    "kimi_k2": "kimi_k2",
    "kimi": "kimi_k2",
    "llm_jp": "hermes",
    "gpt_oss": "",  # No tool-call training
    "gemma4": "gemma4",
    "diffusion_gemma": "",  # No tool-call training
    "qwen": "hermes",
    "ornith": "qwen3_xml",
    "llama": "hermes",
    "mistral": "hermes",
}

FAMILY_REASONING_PARSER: dict[str, str] = {
    "glm": "glm45",
    "kimi_k2": "kimi_k2",
    "kimi": "kimi_k2",
    "gpt_oss": "gpt_oss",
    "gemma4": "gemma4",
    "llm_jp": "",  # llmjp4 plugin not in SIF
    "deepseek_v4": "",  # No response-gated reasoning
    "deepseek_v3": "",
    "deepseek": "",
    "diffusion_gemma": "gemma4",
    "qwen": "",
    "ornith": "qwen3",
    "llama": "",
    "mistral": "",
}

FAMILY_KV_CACHE_DTYPE: dict[str, str | None] = {
    "deepseek_v4": "fp8",  # FlashMLA fp8 attention
    "deepseek_v3": None,
    "deepseek": None,
    "glm": None,  # bf16 default (NOT fp8 — GLM has its own DSA code path)
    "kimi_k2": "fp8",  # CANARY: INT4 weights + fp8 KV free headroom on GB200
    "kimi": "fp8",  # CANARY: keep in sync with kimi_k2
    "llm_jp": None,
    "gpt_oss": None,
    "gemma4": None,
    "diffusion_gemma": None,
    "ornith": None,
}

# Families that require eager mode (no CUDA graph capture)
FAMILY_REQUIRES_EAGER: set[str] = {
    "deepseek_v4",  # CUDA graph garbage on current build
    "glm",  # NaN on tools path with CUDA graphs
}

# Families that must use Triton MoE fallback (FlashInfer-TRTLLM NaN)
FAMILY_REQUIRES_TRITON_MOE: set[str] = {
    "glm",  # NaN on GLM expert routing
    "llm_jp",  # expert intermediate_size=64 not %128, FlashInfer rejects
}

# Families that require --chat-template-content-format string
FAMILY_REQUIRES_CHAT_TEMPLATE_STRING: set[str] = {
    "glm",  # Upstream vLLM GLM recipe
}

# Families that require --mm-encoder-tp-mode data
FAMILY_REQUIRES_MM_ENCODER_TP_DATA: set[str] = {
    "kimi_k2",  # MoonViT data-parallel for multi-node (currently single-node K2.7)
}

# Per-model reasoning effort (catalog name patterns, most specific first).
# Used at registration to populate reasoning_effort_* on each catalog entry.
#
# Kimi K2.6: binary thinking (Kimi API thinking.type enabled|disabled; vLLM
# reasoning_effort none|high). K2.7 Code: thinking always on — no entry here.
MODEL_REASONING_EFFORT: list[tuple[str, list[str], str]] = [
    ("kimi-k2.6", ["none", "high"], "high"),
    ("kimi_k2.6", ["none", "high"], "high"),
    ("kimi", ["none", "high"], "high"),
    ("glm-5.2", ["none", "high", "max"], "max"),
    ("glm-5.1", ["none", "low", "medium", "high"], "medium"),
    ("glm", ["none", "low", "medium", "high"], "medium"),
    ("gpt-oss-swallow", ["medium"], "medium"),
    ("llm-jp-4", ["low", "medium", "high"], "medium"),
    ("deepseek-v4", ["none", "high", "max"], "high"),
    ("gemma-4", ["none", "low", "medium", "high"], "medium"),
    ("gemma_4", ["none", "low", "medium", "high"], "medium"),
    ("gemma 4", ["none", "low", "medium", "high"], "medium"),
    ("gemma4", ["none", "low", "medium", "high"], "medium"),
]


# Patterns that name a family, not a version: such a model takes an effort, but
# nobody checked which levels, so none are derived for it.
_FAMILY_ONLY_PATTERNS = frozenset({"kimi", "glm"})

# What follows a pattern when the name is another version or a size:
# ``deepseek-v4.1``, ``medgemma-4b``.
_OTHER_VERSION = r"(?:\.?\d|b(?![a-z]))"


def _effort_row(model_name: str) -> tuple[str, list[str], str] | None:
    """The first MODEL_REASONING_EFFORT row whose pattern is in the name."""
    name_lc = (model_name or "").lower()
    # K2.7 Code: thinking always on; no user-facing effort control.
    if "kimi-k2.7" in name_lc or "kimi_k2.7" in name_lc:
        return None
    return next((row for row in MODEL_REASONING_EFFORT if row[0] in name_lc), None)


def derive_reasoning_effort(model_name: str) -> tuple[list[str], str] | None:
    """The levels and default of a model version the table names, else None."""
    row = _effort_row(model_name)
    if row is None or row[0] in _FAMILY_ONLY_PATTERNS:
        return None
    pattern, levels, default = row
    if not re.search(f"{re.escape(pattern)}(?!{_OTHER_VERSION})", model_name.lower()):
        return None
    return (list(levels), default)


def resolve_capabilities(
    model_name: str,
    caps: ModelCapabilities | None = None,
) -> ModelCapabilities:
    """Merge explicit capabilities with derived reasoning-effort defaults."""
    caps = caps or ModelCapabilities()
    if caps.reasoning_effort_levels is None or caps.reasoning_effort_default is None:
        if _effort_row(model_name) is not None:
            caps.supports_reasoning = True
        derived = derive_reasoning_effort(model_name)
        if derived is not None:
            levels, default = derived
            if caps.reasoning_effort_levels is None:
                caps.reasoning_effort_levels = levels
            if caps.reasoning_effort_default is None:
                caps.reasoning_effort_default = default
    return caps


@dataclass
class ModelCapabilities:
    """
    Declarative model capabilities.

    Replace serve.slurm bash pattern matching with explicit flags.
    Stored in model_catalog_entries.capabilities (JSONB).
    """

    # ── What the model CAN do ────────────────────────────────────────────────

    supports_tool_calling: bool = False
    supports_vision: bool = False
    supports_reasoning: bool = False  # Has  think blocks
    supports_structured_output: bool = False

    # ── What the model NEEDS from the runtime ────────────────────────────────

    requires_eager_mode: bool = False  # --enforce-eager
    requires_triton_moe_fallback: bool = False  # VLLM_USE_FLASHINFER_MOE_FP16=0
    requires_fp8_kv_cache: bool = False  # --kv-cache-dtype fp8
    requires_chat_template_string: bool = False  # --chat-template-content-format string
    requires_mm_encoder_tp_data: bool = False  # --mm-encoder-tp-mode data

    # ── Identity ─────────────────────────────────────────────────────────────

    model_family: str | None = None  # "glm", "deepseek_v4", "kimi_k2", etc.
    max_output_tokens: int | None = None
    max_position_embeddings: int | None = None

    # Per-model thinking effort (picker + API wire tokens)
    reasoning_effort_levels: list[str] | None = None
    reasoning_effort_default: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "supports_tool_calling": self.supports_tool_calling,
            "supports_vision": self.supports_vision,
            "supports_reasoning": self.supports_reasoning,
            "supports_structured_output": self.supports_structured_output,
            "requires_eager_mode": self.requires_eager_mode,
            "requires_triton_moe_fallback": self.requires_triton_moe_fallback,
            "requires_fp8_kv_cache": self.requires_fp8_kv_cache,
            "requires_chat_template_string": self.requires_chat_template_string,
            "requires_mm_encoder_tp_data": self.requires_mm_encoder_tp_data,
        }
        if self.model_family is not None:
            d["model_family"] = self.model_family
        if self.max_output_tokens is not None:
            d["max_output_tokens"] = self.max_output_tokens
        if self.max_position_embeddings is not None:
            d["max_position_embeddings"] = self.max_position_embeddings
        if self.reasoning_effort_levels is not None:
            d["reasoning_effort_levels"] = self.reasoning_effort_levels
        if self.reasoning_effort_default is not None:
            d["reasoning_effort_default"] = self.reasoning_effort_default
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ModelCapabilities:
        if not data:
            return cls()
        return cls(
            supports_tool_calling=data.get("supports_tool_calling", False),
            supports_vision=data.get("supports_vision", False),
            supports_reasoning=data.get("supports_reasoning", False),
            supports_structured_output=data.get("supports_structured_output", False),
            requires_eager_mode=data.get("requires_eager_mode", False),
            requires_triton_moe_fallback=data.get(
                "requires_triton_moe_fallback", False
            ),
            requires_fp8_kv_cache=data.get("requires_fp8_kv_cache", False),
            requires_chat_template_string=data.get(
                "requires_chat_template_string", False
            ),
            requires_mm_encoder_tp_data=data.get("requires_mm_encoder_tp_data", False),
            model_family=data.get("model_family"),
            max_output_tokens=data.get("max_output_tokens"),
            max_position_embeddings=data.get("max_position_embeddings"),
            reasoning_effort_levels=data.get("reasoning_effort_levels"),
            reasoning_effort_default=data.get("reasoning_effort_default"),
        )

    @classmethod
    def from_family(cls, family: str) -> ModelCapabilities:
        """Derive capabilities from model family tag.

        This is the transition path: use family-based defaults until
        every model has explicit capabilities in the registry.
        """
        return cls(
            supports_tool_calling=family in FAMILY_TOOL_PARSER
            and FAMILY_TOOL_PARSER[family] != "",
            supports_reasoning=family in FAMILY_REASONING_PARSER
            and FAMILY_REASONING_PARSER[family] != "",
            requires_eager_mode=family in FAMILY_REQUIRES_EAGER,
            requires_triton_moe_fallback=family in FAMILY_REQUIRES_TRITON_MOE,
            requires_fp8_kv_cache=FAMILY_KV_CACHE_DTYPE.get(family) == "fp8",
            requires_chat_template_string=family
            in FAMILY_REQUIRES_CHAT_TEMPLATE_STRING,
            requires_mm_encoder_tp_data=family in FAMILY_REQUIRES_MM_ENCODER_TP_DATA,
            model_family=family,
        )


# ── Client-facing model limits (W5 / U3+U4, 2026-10-05; gap row D-11) ───────


def _positive_int(value: Any) -> int | None:
    """``value`` as a positive int, else None (bools and junk are unknown)."""
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


def _mapping(value: Any) -> dict[str, Any]:
    """``value`` as a plain dict when it is a mapping, else an empty dict."""
    return dict(value) if isinstance(value, Mapping) else {}


# No model has more levels or longer names; anything beyond is junk.
_MAX_EFFORT_LEVELS = 16
_MAX_EFFORT_LEVEL_CHARS = 32


def _effort_levels(value: Any) -> list[str]:
    """The distinct level names in ``value``, in its order; empty when it is no
    list or too long to be a list of levels."""
    if not isinstance(value, (list, tuple)) or len(value) > _MAX_EFFORT_LEVELS:
        return []
    names = [level.strip() for level in value if isinstance(level, str)]
    return list(
        dict.fromkeys(n for n in names if 0 < len(n) <= _MAX_EFFORT_LEVEL_CHARS)
    )


def published_effort(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The reasoning-effort fields a model listing shows for an endpoint.

    Read from the metadata :func:`endpoint_limit_metadata` recorded:
    ``supports_reasoning_effort`` when known, and ``reasoning_effort_levels``
    (the values a request may send, ``none`` included when the model takes it)
    when it is true and the levels are known. An unknown field is left out.
    """
    supported = metadata.get("supports_reasoning_effort")
    if not isinstance(supported, bool):
        return {}
    levels = _effort_levels(metadata.get("reasoning_effort_levels"))
    if not (supported and levels):
        return {"supports_reasoning_effort": supported}
    return {"supports_reasoning_effort": True, "reasoning_effort_levels": levels}


def _shared_levels(fields: list[dict[str, Any]]) -> list[str]:
    """The levels every row that knows its levels lists, in the first one's order."""
    known = [
        f["reasoning_effort_levels"] for f in fields if "reasoning_effort_levels" in f
    ]
    if not known:
        return []
    return [level for level in known[0] if all(level in levels for levels in known)]


def combined_effort(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The :func:`published_effort` fields for several rows listed as one model.

    A request may reach any of the rows, so only the levels they share are
    given. A row that does not know a field is ignored; when the others
    contradict each other the field is left out.
    """
    fields = [published_effort(row) for row in rows]
    supported = {field["supports_reasoning_effort"] for field in fields if field}
    if len(supported) != 1:
        return {}
    shared = _shared_levels(fields)
    out: dict[str, Any] = {"supports_reasoning_effort": supported.pop()}
    if shared:
        out["reasoning_effort_levels"] = shared
    return out


def _stored_capabilities(name: str, raw: dict[str, Any]) -> ModelCapabilities:
    """The capabilities of a catalog entry, without effort levels nobody declared.

    Junk levels count as not declared. So do the levels and default that
    registration before 2026-12-25 copied from the name table for a model the
    table does not name by version; declared levels with another default, or
    with none, are kept.
    """
    caps = ModelCapabilities.from_dict(raw)
    if caps.reasoning_effort_levels != []:
        caps.reasoning_effort_levels = (
            _effort_levels(caps.reasoning_effort_levels) or None
        )
    row = _effort_row(name)
    stored = (caps.reasoning_effort_levels, caps.reasoning_effort_default)
    if row and stored == row[1:] and derive_reasoning_effort(name) is None:
        caps.reasoning_effort_levels = caps.reasoning_effort_default = None
    return caps


def _reasoning_flags(
    caps: ModelCapabilities, declared: bool, family_effort: bool
) -> dict[str, Any]:
    """``reasoning`` / ``supports_reasoning_effort`` where the registry knows,
    and ``reasoning_effort_levels`` beside a true ``supports_reasoning_effort``.

    A positive signal (capability flag, a model family with a reasoning
    parser, effort levels, or ``family_effort``: a name whose family takes an
    effort) is always published. A negative one is published only when the
    entry declares capabilities at all — an entry left at the defaults says
    nothing, so the value stays unknown.
    """
    reasoning = caps.supports_reasoning or bool(
        FAMILY_REASONING_PARSER.get(caps.model_family or "")
    )
    levels = caps.reasoning_effort_levels
    effort = family_effort if levels is None else bool(levels)
    flags: dict[str, Any] = {}
    if reasoning or declared:
        flags["reasoning"] = reasoning
    if effort or declared:
        flags["supports_reasoning_effort"] = effort
    if levels:
        flags["reasoning_effort_levels"] = levels
    return flags


def endpoint_limit_metadata(entry: Mapping[str, Any] | None) -> dict[str, Any]:
    """Model limits to record on an endpoint's registry metadata.

    The LLM proxy's ``/v1/models`` listing publishes them per model
    (``umrs.api.llm``), so clients size their output budget from the
    platform instead of a name table and send ``reasoning_effort`` only
    where it is honoured.

    Args:
        entry: the catalog entry as a dict (``ModelEntry.to_dict()`` shape or
            a JSON-catalog row); None when the model is not registered.

    Returns:
        Only the keys whose value is known: ``max_output_tokens`` (int — the
        serving profile's ``max_output_tokens``, else the capabilities'
        generation-config ``max_output_tokens``), ``reasoning`` (bool),
        ``supports_reasoning_effort`` (bool) and ``reasoning_effort_levels``
        (declared, or those of a model version the name table documents).
        Unknown values are left out, never guessed. A non-mapping *entry* (or
        sub-block) counts as unknown.
    """
    if not isinstance(entry, Mapping):
        return {}
    name = str(entry.get("name") or "")
    caps = _stored_capabilities(name, _mapping(entry.get("capabilities")))
    declared = caps != ModelCapabilities()
    caps = resolve_capabilities(name, caps)
    out: dict[str, Any] = {}
    profile = _mapping(entry.get("serving_profile"))
    max_output = _positive_int(profile.get("max_output_tokens")) or _positive_int(
        caps.max_output_tokens
    )
    if max_output is not None:
        out["max_output_tokens"] = max_output
    out.update(_reasoning_flags(caps, declared, _effort_row(name) is not None))
    return out
