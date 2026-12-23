"""
UMRS Authentication and Authorization Module.

Implements:
- U-501: Admin role enforcement for privileged commands
- U-502: Per-user resource isolation
- U-503: UUID-based user identification
- U-504: Config identity validation
- U-505: XDG config directory standard
- U-510: Transport-agnostic JWT authentication
"""

from __future__ import annotations

import base64
import http.client
import json
import logging
import os
import re
import secrets
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .site_tokens import (
    JWTSettingsError,
    SiteTokenError,
    SiteTokenSettings,
    is_site_token,
    load_site_keys,
    verify_site_token,
)
from .token_policy import TokenPolicy, report_use

logger = logging.getLogger(__name__)


# =============================================================================
# U-501: Admin Role Enforcement
# =============================================================================


class UserRole(str, Enum):
    """User roles for authorization."""

    ADMIN = "admin"
    USER = "user"
    SERVICE = "service"  # For internal service-to-service calls


# Commands that require admin role
ADMIN_ONLY_COMMANDS: set[str] = frozenset(
    {
        "RELOAD",  # Reload server configuration (global, reprovisioning all users)
        "ENROLL_USER",  # Admin-only: register a new user on the server
    }
)

# Commands that users can run on their own data
USER_ALLOWED_COMMANDS: set[str] = frozenset(
    {
        "PROCESS_OBJECTS",
        "WAIT_OUTPUT",
        "FILE",
        "STATUS",
        "CREATE_DATA_QUEUE",
        # HANDSHAKE (in-repo client) and HAND_CHECK (r4 SDK transport) are
        # equivalent readiness pings; both must be authorized for users since
        # unknown commands are denied by default. Keep both wire spellings.
        "HANDSHAKE",
        "HAND_CHECK",
        "EXPORT_EMBEDDINGS",
        "KNN",  # nearest neighbours in a bucket the caller owns or whose ADR-080 access list admits them
        "MODEL_REGISTER",
        "MODEL_LIST",
        "MODEL_DOWNLOAD",
        "JOB_SUBMIT",
        "JOB_CANCEL",
        "JOB_LIST",
        "UPLOAD_WORKFLOW",
        "LIST_WORKFLOWS",
        "RUN_WORKFLOW",
        "WORKFLOW_STATUS",
        "WORKFLOW_RESULTS",
        "WORKFLOW_CANCEL",
        "WORKFLOW_ERRORS",
        "WORKFLOW_LOGS",
        "WORKFLOW_EXECUTIONS",
        "UPDATE",  # Update embeddings across configured buckets (only client files)
        "CHECK",  # Global consistency check across all users' buckets (only client files)
        "RECOMPUTE",  # Recompute embeddings across user's own buckets
        "PURGE_BUCKETS",
    }
)


@dataclass
class AuthContext:
    """
    Authentication context for a request.

    Contains user identity and authorization information.
    """

    user_id: str  # UUID-based stable identifier
    username: str  # Human-readable username (e.g., s3_username)
    role: UserRole = UserRole.USER
    project_id: str | None = None
    email: str | None = None
    session_id: str | None = None
    allowed_buckets: set[str] = field(default_factory=set)

    @property
    def is_admin(self) -> bool:
        """Check if user has admin role."""
        return self.role == UserRole.ADMIN

    @property
    def is_service(self) -> bool:
        """Check if this is a service account."""
        return self.role == UserRole.SERVICE

    def can_execute_command(
        self,
        command: str,
        target_user: str | None = None,
        *,
        log_denial: bool = True,
    ) -> bool:
        """
        Check if user can execute a command.

        Args:
            command: The command to execute (e.g., RELOAD, RECOMPUTE)
            target_user: The user being targeted (for scoped commands)

        Returns:
            True if authorized, False otherwise
        """
        cmd_upper = command.upper()

        # Admins and services can do everything
        if self.is_admin or self.is_service:
            return True

        # Check if command requires admin
        if cmd_upper in ADMIN_ONLY_COMMANDS:
            if log_denial:
                logger.warning(
                    f"User {self.username} attempted admin command {cmd_upper}"
                )
            return False

        # For user-allowed commands, check scope
        if cmd_upper in USER_ALLOWED_COMMANDS:
            # Users can only operate on their own data
            if target_user and target_user != self.username:
                if log_denial:
                    logger.warning(
                        f"User {self.username} attempted to access {target_user}'s data"
                    )
                return False
            return True

        # Unknown command - deny by default
        if log_denial:
            logger.warning(f"Unknown command {cmd_upper} - denying access")
        return False

    def filter_by_ownership(self, data: dict) -> dict:
        """
        Filter data dictionary to only include user's own entries.

        U-502: Per-user resource isolation.
        """
        if self.is_admin or self.is_service:
            return data  # Admins see everything

        return {
            k: v
            for k, v in data.items()
            if isinstance(v, dict) and v.get("s3_username") == self.username
        }


class AuthorizationError(Exception):
    """Raised when authorization fails."""

    def __init__(self, message: str, command: str = "", user: str = ""):
        self.message = message
        self.command = command
        self.user = user
        super().__init__(message)


def require_admin(auth: AuthContext, command: str) -> None:
    """
    Require admin role for a command.

    Raises:
        AuthorizationError: If user is not an admin.
    """
    if not auth.is_admin and not auth.is_service:
        raise AuthorizationError(
            f"Command '{command}' requires admin role",
            command=command,
            user=auth.username,
        )


def require_ownership(auth: AuthContext, target_user: str) -> None:
    """
    Require user owns the target resource.

    Raises:
        AuthorizationError: If user doesn't own the resource.
    """
    if auth.is_admin or auth.is_service:
        return

    if auth.username != target_user:
        raise AuthorizationError(
            f"User '{auth.username}' cannot access '{target_user}'s resources",
            user=auth.username,
        )


# =============================================================================
# U-503: UUID-based User Identification
# =============================================================================


def generate_user_uuid(username: str, namespace: str = "umrs") -> str:
    """
    Generate a deterministic UUID for a username.

    Uses UUID5 (SHA-1 based) for reproducibility.
    The same username always gets the same UUID.

    Args:
        username: The username to generate UUID for
        namespace: Namespace for UUID generation (default: "umrs")

    Returns:
        UUID string (e.g., "550e8400-e29b-41d4-a716-446655440000")
    """
    # Create namespace UUID from the namespace string
    namespace_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, f"{namespace}.local")
    # Generate deterministic UUID for username
    return str(uuid.uuid5(namespace_uuid, username))


def generate_random_user_id() -> str:
    """
    Generate a random user ID.

    For cases where deterministic UUID is not desired.
    """
    return str(uuid.uuid4())


# =============================================================================
# U-504: Config Identity Validation
# =============================================================================


@dataclass
class IdentityValidationResult:
    """Result of identity validation."""

    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def validate_config_identity(
    config: dict,
    expected_username: str,
    expected_user_id: str | None = None,
) -> IdentityValidationResult:
    """
    Validate that config identity matches expected values.

    U-504: Reject mismatched username/user_id uploads.

    Args:
        config: Configuration dictionary to validate
        expected_username: Expected username
        expected_user_id: Expected user ID (optional)

    Returns:
        IdentityValidationResult with validation status
    """
    result = IdentityValidationResult(valid=True)

    # Check username
    config_username = config.get("username") or config.get("s3_username")
    if config_username and config_username != expected_username:
        result.valid = False
        result.errors.append(
            f"Username mismatch: config has '{config_username}', "
            f"expected '{expected_username}'"
        )

    # Check user_id if provided
    config_user_id = config.get("user_id")
    if expected_user_id and config_user_id and config_user_id != expected_user_id:
        result.valid = False
        result.errors.append(
            f"User ID mismatch: config has '{config_user_id}', "
            f"expected '{expected_user_id}'"
        )

    # Check for suspicious fields
    if config.get("is_admin") or config.get("role") == "admin":
        result.warnings.append(
            "Config contains admin privilege claims - these will be ignored"
        )

    return result


def sanitize_username(username: str) -> str:
    """
    Sanitize username for safe use in paths and identifiers.

    Args:
        username: Raw username

    Returns:
        Sanitized username (alphanumeric + underscore/hyphen only)
    """
    # Allow only alphanumeric, underscore, and hyphen
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", username)
    # Ensure it doesn't start with a number or special char
    if sanitized and not sanitized[0].isalpha():
        sanitized = "u_" + sanitized
    return sanitized[:64]  # Limit length


# =============================================================================
# U-505: XDG Config Directory Standard
# =============================================================================


class ConfigDirectory:
    """
    XDG-compliant configuration directory management.

    Priority order:
    1. UMRS_CONFIG environment variable
    2. $XDG_CONFIG_HOME/umrs
    3. ~/.config/umrs (fallback)
    """

    DEFAULT_DIR_NAME = "umrs"

    def __init__(self, app_name: str = DEFAULT_DIR_NAME):
        self.app_name = app_name
        self._config_dir: Path | None = None
        self._data_dir: Path | None = None
        self._cache_dir: Path | None = None

    @property
    def config_dir(self) -> Path:
        """Get the configuration directory."""
        if self._config_dir is None:
            self._config_dir = self._resolve_config_dir()
        return self._config_dir

    @property
    def data_dir(self) -> Path:
        """Get the data directory (XDG_DATA_HOME)."""
        if self._data_dir is None:
            self._data_dir = self._resolve_data_dir()
        return self._data_dir

    @property
    def cache_dir(self) -> Path:
        """Get the cache directory (XDG_CACHE_HOME)."""
        if self._cache_dir is None:
            self._cache_dir = self._resolve_cache_dir()
        return self._cache_dir

    def _resolve_config_dir(self) -> Path:
        """Resolve config directory following XDG standard."""
        # 1. Check UMRS_CONFIG env var
        umrs_config = os.environ.get("UMRS_CONFIG")
        if umrs_config:
            return Path(umrs_config)

        # 2. Check XDG_CONFIG_HOME
        xdg_config = os.environ.get("XDG_CONFIG_HOME")
        if xdg_config:
            return Path(xdg_config) / self.app_name

        # 3. Fallback to ~/.config/umrs
        return Path.home() / ".config" / self.app_name

    def _resolve_data_dir(self) -> Path:
        """Resolve data directory following XDG standard."""
        xdg_data = os.environ.get("XDG_DATA_HOME")
        if xdg_data:
            return Path(xdg_data) / self.app_name
        return Path.home() / ".local" / "share" / self.app_name

    def _resolve_cache_dir(self) -> Path:
        """Resolve cache directory following XDG standard."""
        xdg_cache = os.environ.get("XDG_CACHE_HOME")
        if xdg_cache:
            return Path(xdg_cache) / self.app_name
        return Path.home() / ".cache" / self.app_name

    def ensure_dirs(self) -> None:
        """Create all directories if they don't exist."""
        for dir_path in [self.config_dir, self.data_dir, self.cache_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

    def get_config_file(self, filename: str) -> Path:
        """Get path to a config file."""
        return self.config_dir / filename

    def get_data_file(self, filename: str) -> Path:
        """Get path to a data file."""
        return self.data_dir / filename

    def get_cache_file(self, filename: str) -> Path:
        """Get path to a cache file."""
        return self.cache_dir / filename


# Global config directory instance
_config_directory: ConfigDirectory | None = None


def get_config_directory() -> ConfigDirectory:
    """Get the global config directory instance."""
    global _config_directory
    if _config_directory is None:
        _config_directory = ConfigDirectory()
    return _config_directory


# =============================================================================
# User Identity Store
# =============================================================================


class UserIdentityStore:
    """
    Persistent storage for user identity mappings.

    Maps usernames to stable UUIDs and stores user metadata.
    """

    def __init__(self, config_dir: ConfigDirectory | None = None):
        self._config = config_dir or get_config_directory()
        self._identity_file = self._config.get_data_file("user_identities.json")
        self._cache: dict | None = None

    def get_or_create_user_id(self, username: str) -> str:
        """
        Get existing user ID or create a new one.

        Args:
            username: The username

        Returns:
            UUID string for the user
        """
        identities = self._load()

        if username in identities:
            return identities[username]["user_id"]

        # Create new identity
        user_id = generate_user_uuid(username)
        identities[username] = {
            "user_id": user_id,
            "username": username,
            "created_at": self._now_iso(),
        }
        self._save(identities)

        logger.info(f"Created new user identity: {username} -> {user_id}")
        return user_id

    def get_user_id(self, username: str) -> str | None:
        """Get user ID for username, or None if not found."""
        identities = self._load()
        entry = identities.get(username)
        return entry["user_id"] if entry else None

    def get_username(self, user_id: str) -> str | None:
        """Get username for user ID, or None if not found."""
        identities = self._load()
        for username, entry in identities.items():
            if entry.get("user_id") == user_id:
                return username
        return None

    def list_users(self) -> list[dict]:
        """List all registered users."""
        identities = self._load()
        return [{"username": k, **v} for k, v in identities.items()]

    def _load(self) -> dict:
        """Load identities from file."""
        if self._cache is not None:
            return self._cache

        if not self._identity_file.exists():
            return {}

        try:
            self._cache = json.loads(self._identity_file.read_text())
            return self._cache
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"Failed to load user identities: {e}")
            return {}

    def _save(self, identities: dict) -> None:
        """Save identities to file."""
        self._config.data_dir.mkdir(parents=True, exist_ok=True)
        self._identity_file.write_text(json.dumps(identities, indent=2))
        self._identity_file.chmod(0o600)  # Restrict permissions
        self._cache = identities

    def _now_iso(self) -> str:
        """Get current time in ISO format."""
        from datetime import datetime, timezone

        return datetime.now(timezone.utc).isoformat()


# Global identity store instance
_identity_store: UserIdentityStore | None = None


def get_identity_store() -> UserIdentityStore:
    """Get the global identity store instance."""
    global _identity_store
    if _identity_store is None:
        _identity_store = UserIdentityStore()
    return _identity_store


# =============================================================================
# Admin Token Management
# =============================================================================

WEAK_ADMIN_TOKEN_LITERALS = {
    "",
    "admin",
    "password",
    "changeme",
    "change-me",
    "change_me",
    "umrs-admin",
    "umrs-admin-token",
    "umrs-admin-change-me",
}


def is_weak_admin_token(token: str) -> bool:
    """Return True when an admin token is a documented weak/default literal."""
    return token.strip() in WEAK_ADMIN_TOKEN_LITERALS


class AdminTokenManager:
    """
    Manage admin API tokens.

    Tokens are stored securely in the config directory with:
    - PBKDF2 salted hashes
    - Expiry timestamps (optional, enforced at validation)
    - Last-used tracking for audit visibility
    - Rotation lineage (predecessor token name)
    """

    # Default token lifetime: 90 days
    DEFAULT_TTL_DAYS = 90

    def __init__(self, config_dir: ConfigDirectory | None = None):
        self._config = config_dir or get_config_directory()
        self._tokens_file = self._config.get_config_file("admin_tokens.json")
        self._audit_logger = logging.getLogger("umrs.audit.admin_token")

    def generate_token(
        self,
        name: str,
        description: str = "",
        ttl_days: int | None = None,
        replaces: str | None = None,
    ) -> str:
        """
        Generate a new admin token.

        Args:
            name: Token name (for identification)
            description: Optional description
            ttl_days: Days until expiry (None = use DEFAULT_TTL_DAYS, 0 = no expiry)
            replaces: Name of previous token being rotated out

        Returns:
            The generated token string
        """
        from datetime import datetime, timedelta, timezone

        token = f"umrs-admin-{secrets.token_urlsafe(32)}"

        tokens = self._load_tokens()
        token_hash, token_salt = self._hash_token(token)

        now = datetime.now(timezone.utc)
        effective_ttl = ttl_days if ttl_days is not None else self.DEFAULT_TTL_DAYS
        expires_at = (
            (now + timedelta(days=effective_ttl)).isoformat()
            if effective_ttl > 0
            else None
        )

        entry: dict[str, Any] = {
            "token_hash": token_hash,
            "token_salt": token_salt,
            "description": description,
            "created_at": now.isoformat(),
            "expires_at": expires_at,
            "last_used_at": None,
            "use_count": 0,
        }

        if replaces:
            entry["replaces"] = replaces
            # Mark predecessor as rotated
            if replaces in tokens:
                tokens[replaces]["rotated_to"] = name
                tokens[replaces]["rotated_at"] = now.isoformat()

        tokens[name] = entry
        self._save_tokens(tokens)

        logger.info(f"Generated admin token: {name} (expires: {expires_at or 'never'})")
        self._emit_audit_event(
            "token_generate",
            token_name=name,
            detail={
                "expires_at": expires_at,
                "replaces": replaces,
                "description": description,
            },
        )
        return token

    def validate_token(self, token: str) -> str | None:
        """
        Validate an admin token.

        Args:
            token: The token to validate

        Returns:
            Token name if valid, None otherwise
        """
        from datetime import datetime, timezone

        if is_weak_admin_token(token):
            logger.warning("Rejected weak admin token literal")
            return None

        tokens = self._load_tokens()

        for name, entry in tokens.items():
            # Check expiry first
            expires_at = entry.get("expires_at")
            if expires_at:
                try:
                    exp_dt = datetime.fromisoformat(expires_at)
                    if datetime.now(timezone.utc) > exp_dt:
                        logger.warning(f"Token {name!r} has expired (at {expires_at})")
                        continue
                except (ValueError, TypeError):
                    pass

            # Check if rotated (predecessor tokens are invalid)
            if entry.get("rotated_to"):
                continue

            stored_salt = entry.get("token_salt")
            if stored_salt:
                # New salted format
                computed_hash, _ = self._hash_token(token, salt=stored_salt)
                if computed_hash == entry.get("token_hash"):
                    # Update last-used metadata
                    entry["last_used_at"] = datetime.now(timezone.utc).isoformat()
                    entry["use_count"] = entry.get("use_count", 0) + 1
                    self._save_tokens(tokens)
                    return name
            else:
                # Legacy unsalted SHA-256 — validate and upgrade in-place
                import hashlib

                legacy_hash = hashlib.sha256(token.encode()).hexdigest()
                if legacy_hash == entry.get("token_hash"):
                    # Upgrade to salted hash
                    new_hash, new_salt = self._hash_token(token)
                    entry["token_hash"] = new_hash
                    entry["token_salt"] = new_salt
                    entry["last_used_at"] = datetime.now(timezone.utc).isoformat()
                    entry["use_count"] = entry.get("use_count", 0) + 1
                    self._save_tokens(tokens)
                    logger.info("Upgraded legacy token %r to salted hash", name)
                    return name

        return None

    def rotate_token(
        self, old_name: str, new_name: str, description: str = ""
    ) -> str | None:
        """
        Rotate a token: create a new one and invalidate the old.

        Args:
            old_name: Name of the token to rotate out
            new_name: Name for the new replacement token
            description: Optional description for new token

        Returns:
            The new token string, or None if old_name not found
        """
        tokens = self._load_tokens()
        if old_name not in tokens:
            return None
        new_token = self.generate_token(
            new_name, description=description, replaces=old_name
        )
        self._emit_audit_event(
            "token_rotate",
            token_name=old_name,
            detail={"new_name": new_name},
        )
        return new_token

    def revoke_token(self, name: str) -> bool:
        """Revoke a token by name."""
        tokens = self._load_tokens()
        if name in tokens:
            del tokens[name]
            self._save_tokens(tokens)
            logger.info(f"Revoked admin token: {name}")
            self._emit_audit_event(
                "token_revoke",
                token_name=name,
                detail={"action": "revoke"},
            )
            return True
        return False

    def list_tokens(self) -> list[dict]:
        """List all tokens (without hashes)."""
        tokens = self._load_tokens()
        return [
            {
                "name": name,
                "description": entry.get("description", ""),
                "created_at": entry.get("created_at", ""),
                "expires_at": self._format_token_expiration(entry),
                "last_used_at": entry.get("last_used_at"),
                "use_count": entry.get("use_count", 0),
                "rotated_to": entry.get("rotated_to"),
                "replaces": entry.get("replaces"),
            }
            for name, entry in tokens.items()
        ]

    def _format_token_expiration(self, entry: dict) -> str:
        """Return a display-friendly expiration timestamp for token metadata."""
        expires_at = entry.get("expires_at")
        if isinstance(expires_at, str) and expires_at.strip():
            return expires_at

        exp = entry.get("exp")
        if isinstance(exp, str):
            try:
                exp = int(exp)
            except ValueError:
                exp = None

        if isinstance(exp, (int, float)):
            from datetime import datetime, timezone

            return datetime.fromtimestamp(exp, tz=timezone.utc).isoformat()

        return "never"

    def _hash_token(self, token: str, salt: str | None = None) -> tuple:
        """Hash a token for storage using PBKDF2 with a per-token salt.

        Returns:
            (hex_hash, hex_salt) tuple.
        """
        import hashlib

        if salt is None:
            salt = os.urandom(16).hex()
        h = hashlib.pbkdf2_hmac("sha256", token.encode(), bytes.fromhex(salt), 100_000)
        return h.hex(), salt

    def _load_tokens(self) -> dict:
        """Load tokens from file."""
        if not self._tokens_file.exists():
            return {}
        try:
            return json.loads(self._tokens_file.read_text())
        except (json.JSONDecodeError, OSError):
            return {}

    def _save_tokens(self, tokens: dict) -> None:
        """Save tokens to file."""
        self._config.config_dir.mkdir(parents=True, exist_ok=True)
        self._tokens_file.write_text(json.dumps(tokens, indent=2))
        self._tokens_file.chmod(0o600)

    def _now_iso(self) -> str:
        """Get current time in ISO format."""
        from datetime import datetime, timezone

        return datetime.now(timezone.utc).isoformat()

    def _emit_audit_event(
        self,
        event_type: str,
        token_name: str,
        detail: dict | None = None,
    ) -> None:
        """Emit a structured audit event for admin token lifecycle operations.

        These events are logged structurally so they can be ingested into
        ``platform_audit_log`` by any audit collector.  The format matches
        the event taxonomy in ``docs/AUDIT_AND_INCIDENT_RECONSTRUCTION.md``.
        """
        from datetime import datetime, timezone

        event = {
            "event_time": datetime.now(timezone.utc).isoformat(),
            "event_class": "security",
            "event_type": event_type,
            "severity": "critical",
            "actor_type": "operator",
            "resource_type": "admin_token",
            "resource_id": token_name,
            "action": event_type,
            "outcome": "success",
            "detail": detail or {},
        }
        self._audit_logger.info(
            "admin_token_lifecycle",
            extra={"audit_event": event},
        )


# =============================================================================
# Factory Functions
# =============================================================================


def create_auth_context_from_request(
    username: str,
    token: str | None = None,
    project_id: str | None = None,
) -> AuthContext:
    """
    Create an AuthContext from a request.

    Args:
        username: The requesting username
        token: Optional admin token
        project_id: Optional project ID

    Returns:
        AuthContext with appropriate role
    """
    identity_store = get_identity_store()
    user_id = identity_store.get_or_create_user_id(username)

    # Check for admin token
    role = UserRole.USER
    if token:
        token_manager = AdminTokenManager()
        if token_manager.validate_token(token):
            role = UserRole.ADMIN
            logger.info(f"Admin access granted for {username}")

    # Fall back to the user record's stored role when no admin token was
    # provided (or the token was invalid).  This lets operators who have
    # been granted ``role: admin`` via ``umrs-server admin user set-role``
    # exercise admin privileges without passing a token on every request.
    if role != UserRole.ADMIN:
        try:
            from umrs.admin.user_store import UserStore  # lazy to avoid circular import

            record = UserStore().get(username)
            if record.role == "admin" and not record.disabled:
                role = UserRole.ADMIN
                logger.info(f"Admin access granted for {username} (user record role)")
        except Exception:
            pass  # user file missing or unreadable — stay with USER role

    return AuthContext(
        user_id=user_id,
        username=username,
        role=role,
        project_id=project_id,
    )


def create_service_auth_context(service_name: str) -> AuthContext:
    """
    Create an AuthContext for a service account.

    Args:
        service_name: Name of the service

    Returns:
        AuthContext with service role
    """
    return AuthContext(
        user_id=f"service:{service_name}",
        username=service_name,
        role=UserRole.SERVICE,
    )


# =============================================================================
# U-510: Transport-Agnostic JWT Authentication
# =============================================================================


class JWTError(Exception):
    """Raised when JWT validation fails; ``reason`` names a refusal by rule.

    A message can quote the token's header, so a lone surrogate in it is
    escaped: an answer that cannot be encoded would be a server error."""

    def __init__(self, message: str, reason: str | None = None) -> None:
        super().__init__(message.encode("utf-8", "backslashreplace").decode("utf-8"))
        self.reason = reason


def resolve_jwt_secret() -> str:
    """Resolve the JWT signing secret from environment or filesystem.

    Resolution order:
    1. ``$JWT_SECRET`` environment variable
    2. ``$XDG_CONFIG_HOME/umrs/gateway/jwt.secret`` file
    3. ``~/.config/umrs/gateway/jwt.secret`` file
    4. Insecure default (logs warning)
    """
    env_secret = os.environ.get("JWT_SECRET")
    if env_secret:
        return env_secret

    candidates: list[Path] = []
    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    if xdg_config:
        candidates.append(Path(xdg_config) / "umrs" / "gateway" / "jwt.secret")
    candidates.append(Path.home() / ".config" / "umrs" / "gateway" / "jwt.secret")
    for path in candidates:
        try:
            gateway_secret = path.read_text().strip()
        except OSError:
            continue
        if gateway_secret:
            return gateway_secret

    logger.warning(
        "JWT_SECRET is not set — using insecure default. "
        "Set JWT_SECRET or deploy the Gateway secret for production use."
    )
    return "dev-secret-change-in-production"


# ---------------------------------------------------------------------------
# JWKS / RS256 support (Okta / OIDC)
# ---------------------------------------------------------------------------

# Lazy-cached JWKS key set — populated on first RS256 request.
_jwks_cache: dict | None = None

# An unknown ``kid`` is unauthenticated input: it may cause one download in
# this window, whoever sends it. The window is short after a failed download,
# so that a brief provider error does not refuse valid users for long.
_JWKS_REFETCH_SEC = 30.0
_JWKS_RETRY_SEC = 1.0
_jwks_fetched_at = float("-inf")
_jwks_fetch_failed = False
_jwks_lock = threading.Lock()


def _resolve_jwks_url() -> str | None:
    """Return ``$JWT_JWKS_URL`` if configured, else ``None``."""
    return os.environ.get("JWT_JWKS_URL") or None


def _fetch_jwks(url: str) -> dict:
    """Fetch the JWKS document from *url* (network call)."""
    import urllib.request

    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read())


def _find_jwks_key(jwks_data: dict | None, kid: str) -> dict | None:
    """Return the JWK dict whose ``kid`` matches, or ``None``."""
    for key_data in (jwks_data or {}).get("keys", []):
        if key_data.get("kid") == kid:
            return key_data
    return None


def _keys_unavailable(detail: str = "") -> JWTError:
    """Undecided, not a bad token: the provider's key set could not be read."""
    return JWTError(f"Could not load JWKS signing keys{detail}", "idp_keys_unavailable")


def _load_jwks_document(jwks_url: str) -> dict:
    """Load a usable key set, preserving the caller's ``JWTError`` contract."""
    try:
        document = _fetch_jwks(jwks_url)
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise _keys_unavailable() from exc
    keys = document.get("keys") if isinstance(document, dict) else None
    if not isinstance(keys, list) or not keys or not all(isinstance(key, dict) for key in keys):
        raise _keys_unavailable(": the endpoint returned no key set")
    return document


def provider_key(kid: str, jwks_url: str) -> dict:
    """The provider's published key named *kid*, as its JWK.

    The document is cached and downloaded again when *kid* is missing, at most
    once every ``_JWKS_REFETCH_SEC``. ``reason`` is ``idp_keys_unavailable``
    when it could not be read.
    """
    key_data = _find_jwks_key(_jwks_cache, kid) or _refetch_jwks_key(kid, jwks_url)
    if key_data is None:
        raise JWTError(f"No JWKS key found for kid={kid}")
    return key_data


def _rs256_key(key_data: dict) -> Any:
    """Convert a JWK selected by ``kid`` to an explicit RS256 key object."""
    import jwt

    try:
        return jwt.PyJWK(key_data, algorithm="RS256").key
    except (jwt.PyJWTError, TypeError, ValueError) as exc:
        raise JWTError("Invalid RS256 JWKS key") from exc


def _download_jwks(jwks_url: str) -> None:
    """Replace the cached key set; a failure keeps it. Call with the lock held."""
    global _jwks_cache, _jwks_fetched_at, _jwks_fetch_failed
    _jwks_fetch_failed = True
    try:
        _jwks_cache = _load_jwks_document(jwks_url)
        _jwks_fetch_failed = False
    finally:
        _jwks_fetched_at = time.monotonic()


def _refetch_jwks_key(kid: str, jwks_url: str) -> dict | None:
    """The key of a *kid* that is not cached, after at most one download.

    Callers that arrive during a download wait for it and use its result.
    """
    with _jwks_lock:
        key_data = _find_jwks_key(_jwks_cache, kid)
        if key_data is not None:
            return key_data
        window = _JWKS_RETRY_SEC if _jwks_fetch_failed else _JWKS_REFETCH_SEC
        if time.monotonic() - _jwks_fetched_at >= window:
            _download_jwks(jwks_url)
        elif _jwks_fetch_failed:
            raise _keys_unavailable()
        return _find_jwks_key(_jwks_cache, kid)


def _get_jwks_signing_key(token: str, jwks_url: str) -> Any:
    """Return the RS256 key object that signed *token*."""
    import jwt

    header = jwt.get_unverified_header(token)
    kid = header.get("kid")
    if not kid:
        raise JWTError("Token header missing 'kid' — cannot match JWKS key")
    return _rs256_key(provider_key(kid, jwks_url))


def _provider_jwks_url(token: str) -> str | None:
    """The key-set URL when *token* is the identity provider's, else ``None``.

    When ``$JWT_JWKS_URL`` is set, tokens that carry a ``kid`` header
    are validated against the JWKS endpoint (RS256).  Tokens without
    ``kid`` fall back to the HS256 shared secret so that API-key JWTs
    continue to work alongside OIDC tokens.
    """
    import jwt

    jwks_url = _resolve_jwks_url()
    if not jwks_url:
        return None
    try:
        return jwks_url if jwt.get_unverified_header(token).get("kid") else None
    except (jwt.PyJWTError, UnicodeError):  # UnicodeError: a lone surrogate
        return None


def _decode(
    token: str,
    key: Any,
    algorithm: str,
    *,
    issuer: str | None = None,
    audience: str | None = None,
) -> dict[str, Any]:
    """Check signature, expiry and, where given, issuer and audience."""
    import jwt

    options = {
        "require": ["exp", "sub"],
        "verify_iss": bool(issuer),
        "verify_aud": bool(audience),
    }
    try:
        return jwt.decode(
            token,
            key,
            algorithms=[algorithm],
            options=options,
            issuer=issuer,
            audience=audience,
        )
    except (jwt.PyJWTError, UnicodeError) as exc:  # UnicodeError: a lone surrogate
        raise JWTError(f"JWT validation failed: {exc}") from exc


def _legacy_claims(token: str, secret: str, policy: TokenPolicy) -> dict[str, Any]:
    """HS256 API-key tokens: issuer and audience are OIDC-specific, not checked."""
    if policy.legacy_hs256 == "refuse":
        raise JWTError("Shared-secret tokens are not accepted here", "legacy_hs256_refused")
    claims = _decode(token, secret, "HS256")
    if policy.legacy_hs256 == "report":
        report_use("legacy_hs256", claims["sub"])
    return claims


def _check_provider_client(claims: dict[str, Any], policy: TokenPolicy) -> None:
    if policy.idp_client_check == "off" or policy.client_allowed(claims):
        return
    if policy.idp_client_check == "enforce":
        raise JWTError("The token was issued to another application", "idp_client_refused")
    report_use("idp_client", claims["sub"])


def _provider_claims(token: str, jwks_url: str, policy: TokenPolicy) -> dict[str, Any]:
    """RS256 tokens of the identity provider, against its published keys."""
    if policy.idp_direct == "refuse":
        raise JWTError("Identity-provider tokens are not accepted here", "idp_direct_refused")
    claims = _decode(
        token,
        _get_jwks_signing_key(token, jwks_url),
        "RS256",
        issuer=os.environ.get("JWT_ISSUER") or None,
        audience=os.environ.get("JWT_AUDIENCE") or None,
    )
    _check_provider_client(claims, policy)
    if policy.idp_direct == "report":
        report_use("idp_direct", claims["sub"])
    return claims


def _site_claims(token: str) -> dict[str, Any]:
    try:
        return verify_site_token(token, SiteTokenSettings.from_env())
    except SiteTokenError as exc:
        logger.warning("site token refused: %s", exc.reason)
        raise JWTError(str(exc), exc.reason) from exc


def check_jwt_settings() -> str:
    """Read every token setting and the key file at server start.

    Returns one line for the log; :class:`JWTSettingsError` stops the start.
    """
    site, policy = SiteTokenSettings.from_env(), TokenPolicy.from_env()
    load_site_keys(site)
    return (
        f"site={','.join(sorted(site.sites)) or 'off'} legacy_hs256={policy.legacy_hs256} "
        f"idp_direct={policy.idp_direct} idp_client_check={policy.idp_client_check}"
    )


def validate_jwt(token: str, secret: str) -> dict[str, Any]:
    """Validate a JWT and return its claims.

    The token's class is chosen first, and only that class's rules apply:

    * **Site token** (``typ: umrs-site+jwt``): see :mod:`umrs.shared.site_tokens`.
    * **RS256 / JWKS**: When ``$JWT_JWKS_URL`` is set, validates
      against the public keys published at that URL (e.g. Okta).
    * **HS256** (every other token): Uses *secret* as HMAC-SHA256 key.

    Args:
        token: The raw JWT string.
        secret: HMAC-SHA256 signing secret (used only in HS256 mode).

    Returns:
        Decoded claims dictionary.

    Raises:
        JWTError: On invalid signature, expiry, or malformed token.
    """
    try:
        import jwt  # noqa: F401
    except ImportError as exc:
        raise JWTError(
            "PyJWT is required for JWT validation. "
            "Install with: pip install 'PyJWT[crypto]>=2.15.0'"
        ) from exc

    try:
        if is_site_token(token):
            return _site_claims(token)
        policy = TokenPolicy.from_env()
    except JWTSettingsError as exc:
        logger.error("token settings are invalid: %s", exc)
        raise JWTError("Token settings are invalid on this server") from exc
    jwks_url = _provider_jwks_url(token)
    if jwks_url:
        return _provider_claims(token, jwks_url, policy)
    return _legacy_claims(token, secret, policy)


def decode_jwt_claims_unsafe(token: str) -> dict[str, Any] | None:
    """Decode JWT claims *without* signature verification.

    This is for **UX display only** (showing username, expiry, etc.).
    Never use the result to make authorization decisions.

    Returns:
        Claims dict, or ``None`` if the token is not a valid JWT.
    """
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        # JWT payload is the second segment, base64url-encoded.
        payload = parts[1]
        # Pad to multiple of 4.
        payload += "=" * (-len(payload) % 4)
        decoded = base64.urlsafe_b64decode(payload)
        claims = json.loads(decoded)
        return claims if isinstance(claims, dict) else None
    except Exception:  # noqa: BLE001 — malformed/untrusted JWT is only a UX hint
        return None


def authenticate_request(
    token: str,
    *,
    jwt_secret: str | None = None,
) -> AuthContext:
    """Transport-agnostic request authentication.

    Validates the JWT and returns an :class:`AuthContext`.
    This is the **single security boundary** — all transports (HTTP,
    ZMQ, WebSocket, gRPC) should adapt into this function.

    Args:
        token: The JWT string.
        jwt_secret: HMAC-SHA256 secret.  Resolved automatically when
            ``None``.

    Returns:
        Fully populated :class:`AuthContext`.

    Raises:
        JWTError: On any validation failure.
    """
    if jwt_secret is None:
        jwt_secret = resolve_jwt_secret()

    claims = validate_jwt(token, jwt_secret)

    username = claims["sub"]
    identity_store = get_identity_store()
    user_id = identity_store.get_or_create_user_id(username)

    # Map JWT role claim to UserRole.
    role_str = claims.get("role") or (
        claims["roles"][0] if claims.get("roles") else "user"
    )
    try:
        role = UserRole(role_str)
    except ValueError:
        role = UserRole.USER

    return AuthContext(
        user_id=user_id,
        username=username,
        role=role,
        project_id=claims.get("project_id"),
        email=claims.get("email"),
        session_id=claims.get("session_id"),
    )
