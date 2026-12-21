"""Path validation for model storage (U-804)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from ..models import ModelScope
from .errors import PathNotAllowedError

# Default allowed path patterns for model storage
# These can be overridden via environment variable MODEL_ALLOWED_PATHS.
# Scope-aware placeholders let administrators opt in extra experimental roots
# without giving every user access to every matching directory.
DEFAULT_ALLOWED_PATHS = [
    "/shared/models/system/*",  # System models
    "/shared/projects/{project_id}/models/*",  # Project models
    "/shared/users/{owner_id}/models/*",  # User models
    "/models/*",  # Development/Docker paths
    "/home/{owner_id}/models/*",  # Home directory models (dev)
]

_MODEL_FOLDER_WALK_LIMIT = 10_000


def _approved_model_roots(templates: list[str], user_id: str) -> list[Path]:
    """Expand only this caller's placeholder; other users' roots never match."""
    from umrs.orchestrator.caller_roots import _expand_mount_root, _safe_path_segment

    if not _safe_path_segment(user_id):
        return []
    roots = [_expand_mount_root(root, {"user_id": user_id}) for root in templates]
    return [root for root in roots if root is not None and root.is_absolute()]


def _below_approved_root(path: str, roots: list[Path]) -> str:
    """Return the normalized *path* when it is strictly below one of *roots*.

    Callers use the returned value for every filesystem access, so nothing
    outside an approved root is ever looked at.
    """
    if not os.path.isabs(path) or ".." in Path(path).parts:
        raise ValueError("the path must be absolute and contain no '..'")
    normalized = os.path.normpath(path)
    for root in roots:
        prefix = os.path.join(os.path.normpath(root), "")
        if normalized.startswith(prefix) and normalized != prefix:
            return normalized
    raise ValueError("the path is not strictly below an approved root")


def _path_has_symlink_component(path: Path) -> bool:
    """Check every existing component without following a symlink."""
    current = Path(path.anchor)
    for part in path.parts[1:]:
        current /= part
        try:
            if current.is_symlink():
                return True
        except OSError:
            return True
    return False


def _model_folder_has_symlink(path: Path) -> bool:
    """Find a symlink in a bounded, non-following walk of a model folder."""
    visited = 0
    for directory, subdirectories, files in os.walk(path, followlinks=False):
        visited += 1 + len(subdirectories) + len(files)
        if visited > _MODEL_FOLDER_WALK_LIMIT:
            return True
        if any(
            (Path(directory) / name).is_symlink() for name in subdirectories + files
        ):
            return True
    return False


def _visible_model_folder(path: Path) -> str:
    """Resolve a visible folder only after all of its symlink checks pass."""
    if _path_has_symlink_component(path):
        raise ValueError("a path component is a symlink")
    real = os.path.realpath(path, strict=True)
    if real != os.path.normpath(path):
        raise ValueError("realpath differs from the normalized path")
    if not path.is_dir():
        raise ValueError("the path is not a directory")
    if _model_folder_has_symlink(path):
        raise ValueError("the model folder contains a symlink")
    return real


def validate_model_folder(path: str, approved_roots: list[str], user_id: str) -> str:
    """Return the path to store when *path* is below this caller's roots.

    A path not mounted on the API host is checked lexically; the compute-node
    launcher remains responsible for its realpath check. Visible folders get
    an lstat-style component check and a bounded, non-following content walk.
    """
    try:
        roots = _approved_model_roots(approved_roots, user_id)
        normalized = _below_approved_root(path, roots)
        candidate = Path(normalized)
        # lstat also sees a dangling link, which exists() and strict realpath
        # alone would mistake for an API-invisible path.
        if _path_has_symlink_component(candidate):
            raise ValueError("a path component is a symlink")
        if not candidate.exists():
            return normalized
        return _visible_model_folder(candidate)
    except (OSError, ValueError) as exc:
        raise PathNotAllowedError(path, approved_roots) from exc


def _append_unique(patterns: list[str], candidate: str | None) -> None:
    if not candidate:
        return
    normalized = os.path.normpath(candidate)
    if normalized not in patterns:
        patterns.append(normalized)


def _site_scope_patterns(scope: ModelScope | None = None) -> list[str]:
    try:
        from umrs.orchestrator.site_config import get_site_config

        storage = get_site_config().storage
    except Exception:
        return []

    patterns: list[str] = []

    if scope in (None, ModelScope.SYSTEM):
        model_cache_dir = getattr(storage, "model_cache_dir", "")
        if model_cache_dir:
            system_root = os.path.dirname(os.path.normpath(model_cache_dir))
            _append_unique(patterns, os.path.join(system_root, "*"))

        for attr_name in ("sam3_model_path", "hmae_model_path"):
            _append_unique(patterns, getattr(storage, attr_name, ""))

    if scope in (None, ModelScope.USER):
        user_model_root = getattr(storage, "user_model_path", "")
        if user_model_root:
            _append_unique(patterns, os.path.join(user_model_root, "*"))

    return patterns


@dataclass
class PathValidator:
    """
    Validates that storage paths are within allowed directories.

    This prevents users from serving arbitrary filesystem paths.
    """

    allowed_patterns: list[str]

    def __init__(self, allowed_patterns: list[str] | None = None):
        self._operator_patterns: list[str] = []
        if allowed_patterns is not None:
            self.allowed_patterns = allowed_patterns
            self._operator_patterns = allowed_patterns.copy()
        else:
            env_paths = os.environ.get("MODEL_ALLOWED_PATHS")
            if env_paths:
                self.allowed_patterns = [p.strip() for p in env_paths.split(":")]
                self._operator_patterns = self.allowed_patterns.copy()
            else:
                self.allowed_patterns = DEFAULT_ALLOWED_PATHS.copy()

        for pattern in _site_scope_patterns():
            _append_unique(self.allowed_patterns, pattern)

    def is_allowed(self, path: str) -> bool:
        """Check if a path matches any allowed pattern."""
        path = os.path.normpath(path)
        return any(
            self._match_pattern(path, pattern) for pattern in self.allowed_patterns
        )

    def validate(self, path: str) -> None:
        """Validate a path, raising PathNotAllowedError if not allowed."""
        if not self.is_allowed(path):
            raise PathNotAllowedError(path, self.allowed_patterns)

    def _compile_pattern(
        self,
        pattern: str,
        *,
        owner_id: str | None = None,
        project_id: str | None = None,
    ) -> str:
        regex_pattern = re.escape(pattern)
        regex_pattern = regex_pattern.replace(
            re.escape("{owner_id}"),
            re.escape(owner_id) if owner_id else r"[^/]+",
        )
        regex_pattern = regex_pattern.replace(
            re.escape("{project_id}"),
            re.escape(project_id) if project_id else r"[^/]+",
        )
        regex_pattern = regex_pattern.replace(r"\*", r"[^/]+")
        return f"^{regex_pattern}$"

    def _match_pattern(
        self,
        path: str,
        pattern: str,
        *,
        owner_id: str | None = None,
        project_id: str | None = None,
    ) -> bool:
        """Match path against a glob-like pattern."""
        regex_pattern = self._compile_pattern(
            pattern,
            owner_id=owner_id,
            project_id=project_id,
        )
        return bool(re.match(regex_pattern, path))

    def _scope_patterns(self, scope: ModelScope) -> list[str]:
        if scope == ModelScope.SYSTEM:
            patterns = self._system_patterns()
            for pattern in _site_scope_patterns(ModelScope.SYSTEM):
                _append_unique(patterns, pattern)
            return patterns

        token = None
        if scope == ModelScope.PROJECT:
            token = "{project_id}"
        elif scope == ModelScope.USER:
            token = "{owner_id}"

        if token is None:
            return []
        patterns = [pattern for pattern in self.allowed_patterns if token in pattern]
        for pattern in self._operator_patterns:
            if "{owner_id}" not in pattern and "{project_id}" not in pattern:
                _append_unique(patterns, pattern)
        for pattern in _site_scope_patterns(scope):
            _append_unique(patterns, pattern)
        return patterns

    def _system_patterns(self) -> list[str]:
        return [
            pattern
            for pattern in self.allowed_patterns
            if "{owner_id}" not in pattern and "{project_id}" not in pattern
        ]

    def validate_scope_path(
        self,
        path: str,
        scope: ModelScope,
        owner_id: str | None = None,
        project_id: str | None = None,
    ) -> None:
        """
        Validate that path matches the claimed scope.

        For example, a user model should be in /shared/users/<owner_id>/models/,
        not in /shared/models/system/.
        """
        self.validate(path)
        normalized = os.path.normpath(path)

        if scope == ModelScope.PROJECT and not project_id:
            raise ValueError("project_id required for project scope")
        if scope == ModelScope.USER and not owner_id:
            raise ValueError("owner_id required for user scope")

        scope_patterns = self._scope_patterns(scope)
        if any(
            self._match_pattern(
                normalized,
                pattern,
                owner_id=owner_id,
                project_id=project_id,
            )
            for pattern in scope_patterns
        ):
            return

        raise PathNotAllowedError(path, scope_patterns or self.allowed_patterns)
