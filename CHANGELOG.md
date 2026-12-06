# Changelog

Changes a user of runsim can see. `runsim`, `runsim-adapters` and `runsim-agent` share one version number.

## 0.2.0 (unreleased)

Changes since 0.1.0.

### Changed, and may break existing code

- The modules `runsim.base`, `runsim.opm` and `runsim.dumux` are now `runsim.simulators.base`, `runsim.simulators.opm`
  and `runsim.simulators.dumux`. `from runsim import Simulator, OPMFlow, DuMux` still works.
- `OPMFlow.run` starts Flow in the deck's own directory, so relative `INCLUDE` paths resolve against the deck.
- DuMux needs `runsim-adapters` and a compiled application, found through `RUNSIM_DUMUX_BIN` or `PATH`.
  `DuMux.run` raises `FileNotFoundError` with the reason when there is none.

### Added

- Default folders that suit an installed copy: with no environment variable set, a checkout keeps `output/` and
  `../datasets` as before, and a pip-installed runsim writes to `runsim-output/` in the current directory and keeps
  datasets and agent jobs in the per-user data directory, never in `site-packages`.
- Two more distributions: `runsim-adapters` (Eclipse result writer, DuMux and open-DARTS adapters) and
  `runsim-agent` (the same operations as tools for AI agents, over MCP).
- JutulDarcy and open-DARTS alongside OPM Flow and DuMux. `make_simulator` builds one by name, and each reports whether
  it can run now and, if not, why.
- `simulate()`, which returns a timed `RunResult` with the summary attached and reports a failed run instead of raising.
- OPM Flow in a container: the Docker command's current context first, Podman as the fallback,
  `RUNSIM_CONTAINER_ENGINE` to force one.
- Cases: Egg, Brugge, Norne, Norne CO2, Sleipner, Johansen and SPE11-A.
- Optimisation and history matching: a setup as plain data with validation, objective terms, several search backends,
  evaluation and wall-clock budgets, and checkpoints with resume.
- Readers for summary, restart and GRDECL files, comparison and optimisation plots, 3-D grid rendering and optional
  experiment tracking with MLflow.
- `runsim.sh` commands `egg`, `johansen`, `case`, `bench` and `optimize`.
- Convergence reporting for OPM Flow: time steps accepted without converging are counted, and a run in which none
  converged is not `ok`.

### Known limitations

- **SPE11-A agrees with OPM's own benchmark entry, not with all 21 late on.** At 3 to 10 cm, total CO2 and dissolved CO2
  in box A are inside the range of the 21 published submissions. At the benchmark's 280 x 120 grid, mass columns of at
  least 1e-5 kg are within 3.3 % of the entry `opm1` at 5, 20, 60 and 120 hours, and at 120 hours the mobile and
  dissolved CO2 in box A are marginally outside the range of all 21. That 120-hour run was made before a correction to
  the deck's diffusion units; the corrected deck differed from it by less than 0.5 % up to 34 hours and has not been run
  further.
- **Molecular diffusion is weak in OPM Flow 2026.04.** In a two-cell test it applied `DIFFAWAT` about 357 times weaker
  than written. This has not been confirmed with the OPM developers, and the SPE11-A deck does not compensate for it.
- The OPM Flow container build aborts on a diverging Newton iteration instead of cutting the time step.
- The SPE11-A deck is written for OPM Flow and has not been run on JutulDarcy.
