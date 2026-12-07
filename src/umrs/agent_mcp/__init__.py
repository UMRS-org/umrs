"""Native MCP access to UMRS for arbitrary AI agents, without R4."""

from .config import MCPConfig, resolve_config
from .server import UMRSAgentMCPServer

__all__ = ["MCPConfig", "UMRSAgentMCPServer", "resolve_config"]
