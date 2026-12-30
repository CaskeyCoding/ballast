"""Pure-stdlib JSON-RPC 2.0 stdio Model Context Protocol (MCP) server for Ballast."""

from __future__ import annotations

from typing import Any

__all__ = [
    "BallastMCPServer",
    "PROTOCOL_VERSION",
    "main",
    "serve_stdio",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from ballast.mcp import server

        return getattr(server, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
