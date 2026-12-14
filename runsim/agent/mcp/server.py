"""runsim as an MCP server.

Every tool in :data:`runsim.agent.tools.TOOLS` is registered here, so the server
and the pydantic-ai toolset never drift apart. The job store is injected, which
is why the tool functions themselves know nothing about MCP.

Run it::

    runsim-mcp                      # stdio, for an MCP client that spawns it
    runsim-mcp --http --port 8765   # streamable HTTP, for a client over a socket

A simulation is minutes to hours, so ``start_simulation`` and
``start_optimization`` return a job id at once and ``job_status`` is polled.

**Which paths the tools may read: there is no rule here, and that is worth
knowing before this is exposed to anything but a trusted caller.** A request
names a deck and an output directory, and the tool reads and writes exactly
that -- any absolute path the caller can reach, expanded but not confined to a
root. What *is* confined is the code: a job may only run an entrypoint from
:data:`runsim.agent.work.ENTRYPOINTS`, re-checked in the child, so a request
cannot choose what runs. That is a different protection from a path jail, and it
does not stand in for one. A host serving untrusted callers should confine the
paths before they arrive; the tool layer is not the place to decide a host's
root.
"""

from __future__ import annotations

import argparse
from typing import Any

from runsim.agent import tools as toolmod
from runsim.agent.jobs import JobStore
from runsim.agent.schemas import (
    Job,
    JobList,
    OptimizationRequest,
    SetupRequest,
    SimulationRequest,
)
from runsim.agent.tools import TOOLS

__all__ = ["build_server", "main", "tool_input_schema"]


def tool_input_schema(tool: Any) -> dict[str, Any]:
    """One tool's JSON schema, whichever fastmcp and MCP SDK are installed.

    The attribute moved, and not in the same place on both sides of the wire:

    * the **server** side (``FunctionTool``, from ``server.list_tools()``) calls
      it ``parameters`` on fastmcp 3.4 and 4.1 alike;
    * the **client** side (the protocol ``Tool``, from ``Client.list_tools()``)
      calls it ``inputSchema`` on fastmcp 3.4 with MCP SDK 1.x, and
      ``input_schema`` on fastmcp 4.1 with SDK 2.x -- where reading
      ``inputSchema`` still works but warns.

    Measured on both, rather than taken from a changelog. Reading through this
    keeps a caller off the deprecated name on new versions and off the missing
    one on old versions, which is what lets the same code serve a host pinned to
    either.
    """
    for attribute in ("input_schema", "parameters", "inputSchema"):
        schema = getattr(tool, attribute, None)
        if isinstance(schema, dict):
            return schema
    raise AttributeError(
        f"{type(tool).__name__} carries no input schema under input_schema, "
        "parameters or inputSchema; fastmcp has moved it again"
    )


def build_server(*, jobs: JobStore | None = None, name: str = "runsim") -> Any:
    """A FastMCP server exposing the runsim tools.

    Args:
        jobs: Where jobs are recorded. Defaults to :func:`default_jobs_dir`.
        name: The server name MCP clients display.

    **Public on purpose**, so a host can mount these tools inside its own
    server, for instance under the namespace ``runsim``. Mount with
    ``await host.mount(build_server(), namespace="runsim")`` -- ``namespace=``
    is the keyword both fastmcp 3.x and 4.x accept, where the older ``prefix=``
    is not, so the portable call is the one to use.

    **Paths are not confined.** A tool reads whatever path its request names and
    writes wherever ``output_dir`` points; see the module docstring. A host that
    needs a root should check requests before they reach these tools.
    """
    from fastmcp import FastMCP

    store = jobs if jobs is not None else JobStore()
    server = FastMCP(name)

    # Tools that need nothing from the server register straight from the registry.
    for tool in TOOLS:
        if not tool.needs_jobs:
            server.tool(name=tool.name)(tool.fn)

    # The two that start work get an explicit wrapper, so the job store is bound
    # here and never appears in the schema a model can fill in. They are written
    # out rather than generated because MCP passes arguments by name and will not
    # accept a partial or a variadic signature.
    @server.tool
    def start_simulation(request: SimulationRequest) -> Job:
        """Start one simulation and return the job, which is NOT the result.

        A reservoir simulation is minutes to hours. Poll `job_status` with the
        returned id. An unreadable deck or an uninstalled simulator is refused
        now rather than failing the job later.
        """
        return toolmod.start_simulation(request, jobs=store)

    @server.tool
    def start_optimization(request: OptimizationRequest) -> Job:
        """Start one optimisation over a built-in case and return the job.

        Many simulations, so hours rather than minutes. Poll `job_status`.
        Validate a declarative setup with `validate_setup` first.
        """
        return toolmod.start_optimization(request, jobs=store)

    @server.tool
    def start_setup_optimization(request: SetupRequest) -> Job:
        """Run the optimisation a declarative setup describes; returns the job.

        Use `validate_setup` first. Poll `job_status`.
        """
        return toolmod.start_setup_optimization(request, jobs=store)

    # If a new job-using tool is added to the registry, say so here rather than
    # letting it go quietly unregistered.
    wrapped = {"start_simulation", "start_optimization", "start_setup_optimization"}
    unhandled = {t.name for t in TOOLS if t.needs_jobs} - wrapped
    if unhandled:
        raise RuntimeError(
            f"these tools need the job store but have no wrapper here: {sorted(unhandled)}"
        )

    # The job tools belong to the server, not to runsim: they exist because a
    # tool call cannot wait for a simulator.
    @server.tool
    def job_status(job_id: str) -> Job:
        """One job. Poll this after start_simulation or start_optimization.

        A job whose process is gone is reported failed rather than running.
        """
        return store.get(job_id)

    @server.tool
    def list_jobs(limit: int = 50) -> JobList:
        """Recent jobs, newest first."""
        return store.list(limit=limit)

    @server.tool
    def cancel_job(job_id: str) -> Job:
        """Stop a job.

        The job's whole process group is signalled (SIGTERM, then SIGKILL), so a
        simulator it started stops with it; the job's `detail` says what was done.
        """
        return store.cancel(job_id)

    return server


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments of ``runsim-mcp`` and serve. :func:`runsim.agent.mcp.main` calls this."""
    parser = argparse.ArgumentParser(
        prog="runsim-mcp", description="Serve the runsim tools over MCP."
    )
    parser.add_argument(
        "--http", action="store_true", help="Serve streamable HTTP instead of stdio."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address for --http.")
    parser.add_argument("--port", type=int, default=8765, help="Port for --http.")
    parser.add_argument("--jobs-dir", default=None, help="Where to record jobs.")
    args = parser.parse_args(argv)

    server = build_server(jobs=JobStore(args.jobs_dir) if args.jobs_dir else None)
    if args.http:
        server.run(transport="http", host=args.host, port=args.port)
    else:
        server.run()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
