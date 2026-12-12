# The agent layer

How runsim is offered to an AI agent or to a server that embeds it. The tools themselves are listed in the
[runsim-agent README](../packages/runsim-agent/README.md); this page says why the layer is shaped as it is and what to
know before putting it inside another program.

## Three distributions

| Distribution | Depends on | Who installs it |
|---|---|---|
| `runsim` | numpy; everything else is an extra | everybody |
| `runsim-adapters` | numpy, scipy, resfo | whoever runs DuMux or open-DARTS, or writes Eclipse result files: `runsim[adapters]` |
| `runsim-agent` | runsim, pydantic; `fastmcp` and `pydantic-ai-slim` as the extras `mcp` and `agent` | an agent host or an API server |

A plain `import runsim` therefore brings in neither a simulator nor an agent framework. `runsim-agent` depends on
`runsim`, so it cannot be an extra of it; `runsim-adapters` does not, so `runsim[adapters]` exists.

## How the layer is shaped

- **The tools are plain functions.** `runsim_agent.tools` imports neither MCP nor pydantic-ai. Each tool takes and
  returns a pydantic model from `runsim_agent.schemas`. The MCP server and the pydantic-ai toolset both register the same
  `TOOLS` tuple and add three job tools (`job_status`, `list_jobs`, `cancel_job`), and a test checks that the two
  expose the same names.
- **A tool that simulates starts a job.** A simulation takes minutes and an optimisation can take hours, which no tool
  call survives. `start_simulation`, `start_optimization` and `start_setup_optimization` return a `Job` at once; the
  caller polls `job_status`. A `Job` is not a result.
- **A job is a child process, in its own process group.** Julia starts only on a main thread, so a JutulDarcy run
  needs a process of its own. `cancel_job` signals the group (`SIGTERM`, then `SIGKILL`), which stops the simulator
  the job started and not only the job. A simulator that crashes takes down its own process, not the server.
- **A job names its work; it does not carry code.** The child is given one of the entry points in
  `runsim_agent.work.ENTRYPOINTS` and a JSON payload. A request cannot choose what code runs.
- **Jobs outlive the server.** Each job is a folder holding `job.json`, `work.json` and then `result.json` or
  `error.json`, under `RUNSIM_JOBS_DIR` (by default `jobs` in the output directory of a checkout, or in the per-user
  data directory of an installed copy). A job whose process is gone is reported as failed, not as running.
- **A time budget has a backstop.** An optimisation stops starting evaluations when its `max_minutes` is spent. If it
  does not stop, the job's process group is killed at 1.2 times the budget.
- **`available` means "can run now".** `Simulator.readiness()` returns `(ready, reason)`. For OPM Flow in a container
  it asks the container engine, and the reason says what to do. The tools pass the reason on unchanged, and a start
  tool refuses a simulator that is not ready before it makes a job.
- **A setup from an agent is data.** A setup is always rebuilt with `allow_python=False`, so one that contains a Python
  term is refused instead of executed.
- **Results are bounded.** `read_summary` returns at most 2000 points per series, evenly thinned.

## Embedding it

- **Never import JutulDarcy off the main thread.** `import jutuldarcy` starts Julia, and off the main thread that
  blocks for ever with no exception. runsim's readiness checks do not import a backend, and the tools read backend
  versions in a child process with a deadline. A server that calls a simulator from a worker thread has to run it in a
  process, as the jobs do.
- **Use your own job system by subclassing `JobStore`** and overriding `submit`. The tools and their schemas stay as
  they are.
- **Paths in a request are made absolute before the job starts**, because a job runs in its own folder.
- **Pass the store to both frontends** (`build_server(jobs=...)`, `build_toolset(jobs=...)`) if they should see the
  same jobs.
