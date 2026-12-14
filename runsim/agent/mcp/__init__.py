"""The MCP server. ``from runsim.agent.mcp.server import build_server``.

Importing this package imports neither pydantic nor fastmcp: ``runsim-mcp`` is installed with
runsim, with or without the ``mcp`` extra, and :func:`main` has to be able to say so.
"""

from __future__ import annotations

import importlib.util
import sys

__all__ = ["build_server", "main"]

#: What the server imports beyond a bare install of runsim; the ``mcp`` extra installs both.
NEEDS = ("pydantic", "fastmcp")


def main(argv: list[str] | None = None) -> int:
    """Entry point of ``runsim-mcp``: serve, or say which extra is missing and return 2.

    The check is ``find_spec``, not a caught ``ImportError``: an import that fails inside the
    server for any other reason is a bug and has to show as one.
    """
    missing = [name for name in NEEDS if importlib.util.find_spec(name) is None]
    if missing:
        verb = "is" if len(missing) == 1 else "are"
        print(
            f"runsim-mcp needs {' and '.join(missing)}, which {verb} not installed: "
            "pip install 'runsim[mcp]'",
            file=sys.stderr,
        )
        return 2
    from runsim.agent.mcp import server

    return server.main(argv)


def __getattr__(name: str):  # pragma: no cover -- lazy so fastmcp stays optional
    if name == "build_server":
        from runsim.agent.mcp import server

        return server.build_server
    raise AttributeError(name)
