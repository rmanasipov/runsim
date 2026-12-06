"""The tools, as plain Python.

Nothing here imports MCP or pydantic-ai. Each tool is an ordinary function
taking and returning the pydantic models in :mod:`runsim_agent.schemas`, which
is what lets the MCP server and the pydantic-ai toolset be thin wrappers over
the same code -- and lets the layer be tested without either framework.

:data:`TOOLS` is the single list both frontends register, so a tool added here
appears in both without being named twice.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from runsim_agent.tools.inventory import catalog, list_cases, list_optimizers, list_simulators
from runsim_agent.tools.optimize import (
    list_runs,
    read_run,
    start_optimization,
    start_setup_optimization,
    validate_setup,
)
from runsim_agent.tools.results import read_summary
from runsim_agent.tools.simulate import prepare_case_deck, start_simulation

__all__ = [
    "Tool",
    "TOOLS",
    "catalog",
    "list_simulators",
    "list_optimizers",
    "list_cases",
    "prepare_case_deck",
    "start_simulation",
    "validate_setup",
    "start_optimization",
    "start_setup_optimization",
    "list_runs",
    "read_run",
    "read_summary",
]


@dataclass(frozen=True)
class Tool:
    """One tool, and whether it needs the job store.

    Attributes:
        name: The name an agent calls.
        fn: The function.
        needs_jobs: True when ``fn`` takes a ``jobs=`` keyword. The frontends
            supply it; it is not part of the tool's public arguments.
        starts_work: True when calling it begins a simulation. A host that
            wants approval before spending compute gates on this flag.
    """

    name: str
    fn: Callable[..., Any]
    needs_jobs: bool = False
    starts_work: bool = False


#: Every tool, in the order an agent would meet them: look, then prepare, then run, then read.
TOOLS: tuple[Tool, ...] = (
    Tool("catalog", catalog),
    Tool("list_simulators", list_simulators),
    Tool("list_optimizers", list_optimizers),
    Tool("list_cases", list_cases),
    Tool("validate_setup", validate_setup),
    Tool("prepare_case_deck", prepare_case_deck),
    Tool("start_simulation", start_simulation, needs_jobs=True, starts_work=True),
    Tool("start_optimization", start_optimization, needs_jobs=True, starts_work=True),
    Tool(
        "start_setup_optimization",
        start_setup_optimization,
        needs_jobs=True,
        starts_work=True,
    ),
    Tool("read_summary", read_summary),
    Tool("list_runs", list_runs),
    Tool("read_run", read_run),
)
