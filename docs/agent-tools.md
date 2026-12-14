# runsim.agent: the tools for AI agents

The tool layer over [runsim](../README.md) for AI agents: typed tools, an MCP server and a
pydantic-ai toolset. It is part of the `runsim` package, and what it needs beyond a bare install
is an extra, so `import runsim` never imports an agent framework. [The agent layer](agent-layer.md)
gives the reasons behind its shape and what to know when embedding it.

```bash
pip install "runsim[mcp]"      # the MCP server: pydantic and fastmcp
pip install "runsim[agent]"    # the pydantic-ai toolset: pydantic and pydantic-ai-slim
```

## Three layers

| Layer | Module | Depends on |
|---|---|---|
| The tools, as plain functions | `runsim.agent.tools` | `pydantic` (either extra installs it) |
| Those tools as an MCP server | `runsim.agent.mcp` | `+ fastmcp`: the `mcp` extra |
| Those tools as a pydantic-ai toolset | `runsim.agent.agent` | `+ pydantic-ai`: the `agent` extra |

Every tool is an ordinary function taking and returning a pydantic model from
`runsim.agent.schemas`. Both frontends register the same `TOOLS` tuple, so a tool added
once appears in both, and the layer can be tested without either framework.

## Run the MCP server

```bash
runsim-mcp                      # stdio, for a client that spawns it
runsim-mcp --http --port 8765   # streamable HTTP, for a client over a socket
```

The command is installed with runsim. Without the `mcp` extra it prints which extra to install and
exits with status 2. In a checkout, `uv run runsim-mcp` runs it with the development environment.

## The tools

| Tool | Cost | What |
|---|---|---|
| `catalog` | free | which simulators, optimisers and cases exist **on this machine** |
| `list_simulators` / `list_optimizers` / `list_cases` | free | the parts of it |
| `validate_setup` | free | what is wrong with a declarative `OptimizationSetup`, as sentences |
| `prepare_case_deck` | seconds | write a runnable deck for a built-in case |
| `start_simulation` | **starts a job** | one deck through one simulator |
| `start_optimization` | **starts a job** | one optimisation over a built-in case |
| `start_setup_optimization` | **starts a job** | the optimisation or history match a declarative `OptimizationSetup` describes, against the deck it names |
| `read_summary` | free | summary vectors from a finished run |
| `list_runs` / `read_run` | free | optimisations already saved in a `RunStore` |
| `job_status` / `list_jobs` / `cancel_job` | free | poll, list, cancel |

`catalog` first, always: it is the difference between an agent that proposes JutulDarcy
and one that proposes JutulDarcy *when Julia is installed*.

## Jobs, because simulation is slow

An OPM Flow run on Norne is about a minute; one optimisation stage is an hour. No tool
call survives that, so `start_simulation`, `start_optimization` and `start_setup_optimization`
return a `Job` at once and the caller polls `job_status`.

Jobs are one JSON file each under `$RUNSIM_JOBS_DIR` (default `<output>/jobs` in a checkout or when `RUNSIM_OUTPUT_DIR` is set, otherwise `jobs` in the per-user data directory), so they
survive the server being restarted — which an MCP server on stdio is, routinely. The pid
is recorded, so a job orphaned by a dead process reports `failed`, not `running` forever.

A host with its own job system subclasses `JobStore` and overrides `submit`; the tools and
their schemas do not change. That is the seam for a host's HTTP jobs.

## Running a declarative setup

`validate_setup` takes runsim's declarative `OptimizationSetup` as JSON and says what is wrong
with it, without simulating anything. `start_setup_optimization` runs one: it refuses a setup
that does not validate and a simulator that cannot run here, then starts a job that writes each
candidate's deck by editing the deck the setup names (`runsim.adapters` does that, and needs no extra). The job
keeps a checkpoint (`checkpoint.jsonl`) in its output directory, so the same setup submitted
into the same directory resumes, and a directory holding another setup's checkpoint is refused.
`start_optimization` is the other path: a built-in case that supplies its own controls.

## What it deliberately does not do

`allow_python` is always false when a setup is rebuilt: a `PythonTerm` carries a code
string, and a setup arriving from an agent or over HTTP is not a reason to execute it.
