"""The tool layer over runsim, for AI agents.

Three layers, each usable without the one above it:

* :mod:`runsim_agent.tools` -- plain functions over :mod:`runsim`, typed by the
  pydantic models in :mod:`runsim_agent.schemas`. No agent framework involved.
* :mod:`runsim_agent.mcp` -- those tools as an MCP server (``runsim-mcp``),
  which is what an application or any MCP client talks to.
* :mod:`runsim_agent.agent` -- those tools as a pydantic-ai toolset, for an
  agent running in this process.

Simulation is slow, so the two tools that simulate return a job and the caller
polls; see :mod:`runsim_agent.jobs`.
"""

from __future__ import annotations

__version__ = "0.2.0.dev0"

__all__ = ["__version__"]
