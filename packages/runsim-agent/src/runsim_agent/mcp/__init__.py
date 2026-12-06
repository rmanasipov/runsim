"""The MCP server. ``from runsim_agent.mcp.server import build_server``."""

from __future__ import annotations

__all__ = ["build_server", "main"]


def __getattr__(name: str):  # pragma: no cover -- lazy so fastmcp stays optional
    if name in __all__:
        from runsim_agent.mcp import server

        return getattr(server, name)
    raise AttributeError(name)
