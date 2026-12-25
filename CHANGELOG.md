# Changelog

Changes a user of runsim can see.

## 0.2.0 (2026-12-25)

Changes since 0.1.0.

### Changed, and may break existing code

- The modules `runsim.base`, `runsim.opm` and `runsim.dumux` are now `runsim.simulators.base`, `runsim.simulators.opm`
  and `runsim.simulators.dumux`. `from runsim import Simulator, OPMFlow, DuMux` still works.
- `OPMFlow.run` starts Flow in the deck's own directory, so relative `INCLUDE` paths resolve against the deck.
- DuMux needs the `adapters` extra and a compiled application, found through `RUNSIM_DUMUX_BIN` or `PATH`.
  `DuMux.run` raises `FileNotFoundError` with the reason when there is none. An application that is named but cannot
  be started is reported as not ready, and one behind a launcher (`podman run ...`) as available.
- Development versions on `main` had two more distributions, `runsim-adapters` and `runsim-agent`, imported as
  `runsim_adapters` and `runsim_agent`. Neither was released. They are the subpackages `runsim.adapters` and
  `runsim.agent` now, and those four names are gone: install `runsim[adapters]`, `runsim[mcp]` or `runsim[agent]` and
  import from `runsim`. `python -m runsim_adapters.opendarts` is `python -m runsim.adapters.opendarts`.

### Added

- Default folders that suit an installed copy: with no environment variable set, a checkout keeps `output/` and
  `../datasets` as before, and a pip-installed runsim writes to `runsim-output/` in the current directory and keeps
  datasets and agent jobs in the per-user data directory, never in `site-packages`.
- `runsim.adapters` (deck reading and editing, the Eclipse result writer, DuMux and open-DARTS adapters) and
  `runsim.agent` (the same operations as tools for AI agents, over MCP or as a pydantic-ai toolset, with the command
  `runsim-mcp`). A bare install still needs numpy only; the extras `adapters`, `opendarts`, `mcp` and `agent` install
  what these use. A simulator or a command whose extra is missing says which one to install.
- JutulDarcy and open-DARTS alongside OPM Flow and DuMux. `make_simulator` builds one by name, and each reports whether
  it can run now and, if not, why.
- `simulate()`, which returns a timed `RunResult` with the summary attached and reports a failed run instead of raising.
- OPM Flow in a container: the Docker command's current context first, Podman as the fallback,
  `RUNSIM_CONTAINER_ENGINE` to force one.
- Cases: Egg, Brugge, Norne, Norne CO2, Sleipner, Johansen and SPE11-A.
- Optimisation and history matching: a setup as plain data with validation, objective terms, several search backends,
  evaluation and wall-clock budgets, and checkpoints with resume.
- `RunStore` keeps a finished search or a single run on disk, with every summary vector: field, well, group, region, block
  and the rest. Development versions on `main` stored field and well vectors only; what such a file lacks cannot be
  recovered, and it still loads.
- Readers for summary, restart and GRDECL files, comparison and optimisation plots, 3-D grid rendering and optional
  experiment tracking with MLflow.
- `runsim.sh` commands `egg`, `johansen`, `case`, `bench` and `optimize`.
- Convergence reporting for OPM Flow: time steps accepted without converging are counted, and a run in which none
  converged is not `ok`.
- Five pages in `docs/`: the agent layer and its tools, the adapters, optimisation and history-matching setups, and the
  CO2 injection strategies of the `norne-co2` case. The source archive carries them.
- The reason given when Podman is installed but not running says what to check if `podman machine start` does not
  help, and how to use Docker instead. The reason given when the DuMux application is missing says that installing does
  not build it and where its source is.
- A case can refuse a simulator it cannot run on (`Case.unsupported_reason`). SPE11-A runs on OPM Flow only: `run_case`
  returns a failed result for another simulator without starting it, an optimisation raises `ValueError` when it is
  built, and the agent's `start_optimization` refuses before a job is made. `list_cases` shows the restriction in a new
  optional field, `simulators`.
- The package metadata names the licence (MIT).
- A run that OPM Flow aborts on a failed assertion (a diverging Newton iteration, in a build with assertions on) says so
  in its message, with what to try, and carries `extra["failure"] == "newton-divergence"`. An optimisation scores it as
  a failed candidate and does not retry it.

### Known limitations

- **SPE11-A agrees with OPM's own benchmark entry, not with all 21 late on.** At 3 to 10 cm, total CO2 and dissolved CO2
  in box A are inside the range of the 21 published submissions. At the benchmark's 280 x 120 grid, mass columns of at
  least 1e-5 kg are within 3.3 % of the entry `opm1` at 5, 20, 60 and 120 hours, and at 120 hours the mobile and
  dissolved CO2 in box A are marginally outside the range of all 21. That 120-hour run was made before a correction to
  the deck's diffusion units; the corrected deck differed from it by less than 0.5 % up to 34 hours and has not been run
  further.
- **Molecular diffusion is weak in OPM Flow 2026.04.** In a two-cell test it applied `DIFFAWAT` several hundred times
  weaker than written: about D (1 + Rs) / 534, where Rs is the dissolved gas ratio, so 357 times weaker at Rs = 0.5.
  This has not been confirmed with the OPM developers, and the SPE11-A deck does not compensate for it.
- The OPM Flow container build aborts on a diverging Newton iteration instead of cutting the time step. runsim reports
  the run as failed and names the cause; it cannot prevent the abort.
- The SPE11-A deck is written for OPM Flow and has not been run on another simulator; asking for one is refused.
