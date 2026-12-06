# runsim-agent

The tool layer over [runsim](../..) for AI agents: typed tools, an MCP server and a
pydantic-ai toolset. A workspace member, not part of the `runsim` package, so the core
library never depends on an agent framework.

## Three layers

| Layer | Module | Depends on |
|---|---|---|
| The tools, as plain functions | `runsim_agent.tools` | `runsim`, `pydantic` |
| Those tools as an MCP server | `runsim_agent.mcp` | `+ fastmcp` |
| Those tools as a pydantic-ai toolset | `runsim_agent.agent` | `+ pydantic-ai` |

Every tool is an ordinary function taking and returning a pydantic model from
`runsim_agent.schemas`. Both frontends register the same `TOOLS` tuple, so a tool added
once appears in both, and the layer can be tested without either framework.

## Run the MCP server

```bash
uv run runsim-mcp                      # stdio, for a client that spawns it
uv run runsim-mcp --http --port 8765   # streamable HTTP, for a client over a socket
```

## The tools

| Tool | Cost | What |
|---|---|---|
| `catalog` | free | which simulators, optimisers and cases exist **on this machine** |
| `list_simulators` / `list_optimizers` / `list_cases` | free | the parts of it |
| `validate_setup` | free | what is wrong with a declarative `OptimizationSetup`, as sentences |
| `prepare_case_deck` | seconds | write a runnable deck for a built-in case |
| `start_simulation` | **starts a job** | one deck through one simulator |
| `start_optimization` | **starts a job** | one optimisation over a built-in case |
| `read_summary` | free | summary vectors from a finished run |
| `list_runs` / `read_run` | free | optimisations already saved in a `RunStore` |
| `job_status` / `list_jobs` / `cancel_job` | free | poll, list, cancel |

`catalog` first, always: it is the difference between an agent that proposes JutulDarcy
and one that proposes JutulDarcy *when Julia is installed*.

## Jobs, because simulation is slow

An OPM Flow run on Norne is about a minute; one optimisation stage is an hour. No tool
call survives that, so `start_simulation` and `start_optimization` return a `Job` at once
and the caller polls `job_status`.

Jobs are one JSON file each under `$RUNSIM_JOBS_DIR` (default `<output>/jobs` in a checkout or when `RUNSIM_OUTPUT_DIR` is set, otherwise `jobs` in the per-user data directory), so they
survive the server being restarted — which an MCP server on stdio is, routinely. The pid
is recorded, so a job orphaned by a dead process reports `failed`, not `running` forever.

A host with its own job system subclasses `JobStore` and overrides `submit`; the tools and
their schemas do not change. That is the seam for a host's HTTP jobs.

## What it deliberately does not do

`validate_setup` takes runsim's declarative `OptimizationSetup`, but **no tool runs one**:
turning a `ParameterSet` plus deck edits into a `CaseLike` does not exist in runsim yet, so
nothing here pretends otherwise. `start_optimization` runs a built-in case, the path that
does exist.

`allow_python` is always false when a setup is rebuilt: a `PythonTerm` carries a code
string, and a setup arriving from an agent or over HTTP is not a reason to execute it.
