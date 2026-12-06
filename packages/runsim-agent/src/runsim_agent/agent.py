"""The same tools as a pydantic-ai toolset.

For an agent running in this process, rather than over MCP. An application talks to
the MCP server; a notebook or a script is better served by this.

``pydantic-ai`` is an optional dependency: importing this module without it
raises with the install line, and nothing else in the package imports it.
"""

from __future__ import annotations

from typing import Any

from runsim_agent import tools as toolmod
from runsim_agent.jobs import JobStore
from runsim_agent.schemas import (
    Job,
    JobList,
    OptimizationRequest,
    SetupRequest,
    SimulationRequest,
)
from runsim_agent.tools import TOOLS

__all__ = ["build_toolset", "build_agent", "SYSTEM_PROMPT"]

SYSTEM_PROMPT = """\
You drive reservoir simulators and optimisers through runsim.

Work in this order:

1. Call `catalog` first. It says which simulators and optimisers are installed
   on this machine. Never propose one that is not listed as available.
2. For an optimisation written as a declarative setup, call `validate_setup`
   before anything else. It costs nothing and names what is missing. A setup
   that does not validate must be fixed, not run. Once it validates, run it with
   `start_setup_optimization`; `start_optimization` is for the built-in cases.
3. `start_simulation` and `start_optimization` return a job, not a result. A
   reservoir simulation takes minutes to hours. Poll `job_status` with the job
   id; do not assume a job succeeded because the call returned.
4. Read results with `read_summary`, and stored optimisations with `read_run`.

Report what the numbers say, including when a run failed: a `RunResult` carries
its failure in `ok` and `message` rather than raising. Do not describe a result
you have not read.
"""


def build_toolset(*, jobs: JobStore | None = None) -> list[Any]:
    """The runsim tools as pydantic-ai ``Tool`` objects.

    Args:
        jobs: Where jobs are recorded. Defaults to :func:`default_jobs_dir`.
    """
    try:
        from pydantic_ai.tools import Tool
    except ImportError:  # pragma: no cover -- optional dependency
        raise ImportError(
            "pydantic-ai is not installed: pip install 'runsim-agent[agent]'"
        ) from None

    store = jobs if jobs is not None else JobStore()
    tools: list[Any] = [Tool(spec.fn, name=spec.name) for spec in TOOLS if not spec.needs_jobs]

    # Explicit wrappers for the two that start work, so the job store is bound
    # here and is not an argument a model could fill in.
    def start_simulation(request: SimulationRequest) -> Job:
        """Start one simulation and return the job, which is NOT the result.

        A reservoir simulation is minutes to hours. Poll `job_status`.
        """
        return toolmod.start_simulation(request, jobs=store)

    def start_optimization(request: OptimizationRequest) -> Job:
        """Start one optimisation over a built-in case and return the job.

        Many simulations, so hours rather than minutes. Poll `job_status`.
        """
        return toolmod.start_optimization(request, jobs=store)

    def start_setup_optimization(request: SetupRequest) -> Job:
        """Run the optimisation a declarative setup describes; returns the job."""
        return toolmod.start_setup_optimization(request, jobs=store)

    tools += [Tool(start_simulation), Tool(start_optimization), Tool(start_setup_optimization)]

    unhandled = {t.name for t in TOOLS if t.needs_jobs} - {
        "start_simulation",
        "start_optimization",
        "start_setup_optimization",
    }
    if unhandled:
        raise RuntimeError(
            f"these tools need the job store but have no wrapper here: {sorted(unhandled)}"
        )

    def job_status(job_id: str) -> Job:
        """One job. Poll this after start_simulation or start_optimization."""
        return store.get(job_id)

    def list_jobs(limit: int = 50) -> JobList:
        """Recent jobs, newest first."""
        return store.list(limit=limit)

    def cancel_job(job_id: str) -> Job:
        """Stop a job. The job's whole process group is signalled, so a simulator it started stops too."""
        return store.cancel(job_id)

    tools += [Tool(job_status), Tool(list_jobs), Tool(cancel_job)]
    return tools


def build_agent(model: str, *, jobs: JobStore | None = None, **kwargs: Any) -> Any:
    """A pydantic-ai ``Agent`` with the runsim tools and the system prompt.

    Args:
        model: Any model string pydantic-ai takes, e.g.
            ``"anthropic:claude-opus-5-5"``.
        jobs: Where jobs are recorded.
        **kwargs: Passed through to ``Agent``.
    """
    try:
        from pydantic_ai import Agent
    except ImportError:  # pragma: no cover -- optional dependency
        raise ImportError(
            "pydantic-ai is not installed: pip install 'runsim-agent[agent]'"
        ) from None

    kwargs.setdefault("system_prompt", SYSTEM_PROMPT)
    return Agent(model, tools=build_toolset(jobs=jobs), **kwargs)
