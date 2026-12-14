# RunSim
[![PyPI Latest Release](https://img.shields.io/pypi/v/runsim.svg)](https://pypi.org/project/runsim/)


> **Note:** This package is under active development. APIs and CLI interfaces may change.

Unified runner for reservoir simulators, data assimilation, and optimization on macOS.

Run the same reservoir model through **OPM Flow** and **JutulDarcy**, compare the
answers, and time both. Containerised simulators run under **Podman** or Docker,
whichever is installed.

## Quick start

```bash
./runsim.sh setup            # venv, PET, JutulDarcy, OPM image, Jupyter kernel
./runsim.sh egg              # Egg model, both simulators, plots + timings
./runsim.sh johansen         # Johansen CO2 models, both simulators
./runsim.sh case brugge      # any registered case: brugge, norne, sleipner, ...
./runsim.sh bench            # every case x every simulator, timing table
./runsim.sh optimize egg     # optimize injection rates for NPV
```

Setup is idempotent. On a clean machine budget 20-40 minutes, most of it Julia
precompiling JutulDarcy.

## Structure

```
runsim/
├── runsim.sh                 # Unified CLI entry point
├── runsim/                   # Python package, organised by concern
│   ├── config.py             #   where data is read from, where results go
│   ├── simulators/           #   HOW to run a deck
│   │   ├── base.py           #     Simulator ABC
│   │   ├── opm.py            #     OPM Flow (native or containerised)
│   │   ├── jutuldarcy.py     #     JutulDarcy (in process, via juliacall)
│   │   ├── opendarts.py      #     open-darts, via runsim.adapters
│   │   ├── dumux.py          #     DuMux, via runsim.adapters
│   │   └── __init__.py       #     registry: SIMULATORS, make_simulator(), simulator_info()
│   ├── cases/                #   WHAT to run
│   │   ├── base.py           #     Case ABC: prepare / control_spec / apply_controls
│   │   ├── egg.py            #     Egg model
│   │   ├── brugge.py         #     Brugge benchmark
│   │   ├── norne.py          #     Norne field, history + forecast builder
│   │   ├── johansen.py       #     Johansen deck builder + the five models
│   │   ├── sleipner.py       #     Sleipner CO2 store (downloads from opm-data)
│   │   └── __init__.py       #     registry: CASES, prepare_case(), run_case()
│   ├── optimize/             #   HOW to search a control space
│   │   ├── base.py           #     ControlSpec, OptimizationProblem, Optimizer ABC
│   │   ├── objectives.py     #     NPVOilWater, CO2StorageNPV, NetStoredCO2
│   │   ├── ensemble.py       #     runsim's own ensemble-gradient backend
│   │   ├── pet.py            #     PET popt EnOpt backend
│   │   ├── pymoo_opt.py      #     pymoo evolutionary + multi-objective backend
│   │   ├── scipy_opt.py      #     scipy derivative-free backend
│   │   ├── adjoint.py        #     JutulDarcy adjoint backend
│   │   ├── cma_opt.py        #     CMA-ES; nevergrad_opt.py, optuna_opt.py alongside
│   │   ├── setup.py          #     OptimizationSetup: one job written down as JSON
│   │   ├── deckcase.py       #     DeckCase + run_setup: run a setup against its deck
│   │   ├── parameters.py     #     ParameterSpec/ParameterSet -> ControlSpec
│   │   ├── terms.py          #     weighted objective terms: misfit, penalty, NPV, formula
│   │   ├── observed.py       #     ObservedData, for history matching
│   │   ├── checkpoint.py     #     EvaluationCache, resume a search
│   │   ├── asktell.py        #     ask/tell interface for batched backends
│   │   └── __init__.py       #     registry: make_optimizer(), optimize()
│   ├── io/                   #   file formats and the shared result type
│   │   ├── grdecl.py         #     GRDECL / deck text utilities
│   │   ├── summary.py        #     SummaryData -- one shape for both simulators
│   │   ├── store.py          #     RunStore: persist a run, with provenance
│   │   └── results.py        #     RunResult, compare_series, results_table
│   ├── viz/                  #   figures
│   │   ├── comparison.py     #     field/well responses, layer maps, timings
│   │   ├── grid3d.py         #     3-D grid and plume rendering (pyvista)
│   │   ├── plume.py          #     CO2 plume maps, footprint, producer exposure
│   │   ├── progress.py       #     stage performance, waterfalls, mass balance
│   │   ├── controls.py       #     well BHP and rate schedules
│   │   └── optimization.py   #     convergence, control allocation, breakdowns
│   ├── adapters/             #   DuMux + open-darts adapters, deck reading and editing,
│   │                         #   the Eclipse result writer (extra: adapters)
│   └── agent/                #   the tool layer for AI agents: typed tools, an MCP server
│                             #   (extra: mcp), a pydantic-ai toolset (extra: agent)
├── examples/
│   ├── run_egg.py            #   Egg through both simulators
│   ├── run_johansen.py       #   Johansen models through both simulators
│   ├── run_case.py           #   any registered case through both simulators
│   ├── benchmark.py          #   every case, timed, to CSV/JSON/PNG
│   └── optimize.py           #   any case, any backend, either simulator
├── notebooks/
│   ├── egg_model.ipynb       #   Egg: dataset, results, comparison
│   ├── brugge_model.ipynb    #   Brugge: dataset, results, comparison
│   ├── norne_model.ipynb     #   Norne: dataset, history match, comparison
│   ├── johansen_co2.ipynb    #   Johansen: dataset, results, comparison
│   ├── egg_optimization.ipynb        #   NPV rate allocation, four backends
│   ├── brugge_optimization.ipynb     #   NPV waterflood allocation, five backends
│   ├── norne_optimization.ipynb      #   forecast injection split beyond 2006
│   └── johansen_optimization.ipynb   #   CO2 storage NPV, schedule optimization
├── simulators/               # install and run scripts (shell)
│   ├── common.sh             #   shared helpers, container-engine resolution
│   ├── setup_env.sh          #   venv, packages, images, Jupyter kernel
│   ├── opm/  pet/  jutuldarcy/  dumux/       # dumux/native: the C++ DuMux application
└── output/                   # generated decks, results, figures (gitignored)
```

The split is deliberate: a **simulator** knows how to run a deck, a **case**
knows how to build one, an **objective** knows how to score the result, and an
**optimizer** knows how to search. None of them knows about the others, which is
why any combination works -- Egg or Johansen, OPM Flow or JutulDarcy, four
different search backends, all through one interface.

## The four simulators

Four backends behind one interface. `simulator_info()` reports what each is and whether it can run
**here** — `available` means "can run now", so a container wrapper whose engine is stopped says so
with the fix in `reason`.

| Name | Via | Reads | Licence |
|---|---|---|---|
| `opm-flow` | native binary or container | full Eclipse deck | GPL-3.0-or-later |
| `jutuldarcy` | in process, through Julia | full Eclipse deck | MIT |
| `open-darts` | `runsim.adapters` (extras `adapters`, `opendarts`) | water-oil / black-oil subset | GPL-3.0-or-later (upstream is inconsistent) |
| `dumux` | `runsim.adapters` (extra `adapters`) + a compiled application | water-oil subset | GPL-3.0-or-later |

`SIMULATORS` is the registry, all four. `DEFAULT_COMPARISON` is what `run_case` runs unless told
otherwise — the two that read a full deck, since putting a water-oil-subset backend in a Norne
comparison would report failures rather than a comparison.

`jutuldarcy` declares `needs_main_thread`: `import jutuldarcy` boots Julia, which only initialises
on the main thread. Jobs run in a child process for that reason.

## One package, with extras

`pip install runsim` installs numpy and nothing else. The core library stays light: what is heavy or
optional is an extra, and a plain `import runsim` never imports a simulator or an agent framework.

| Extra | What it makes usable | Installs |
|---|---|---|
| `results`, `plots`, `grid3d` | reading Eclipse output, figures, 3-D rendering | resdata; matplotlib; pyvista |
| `optimize`, `pymoo`, `cma`, `nevergrad`, `optuna` | the search backends | scipy and pymoo; cma; nevergrad; optuna |
| `adapters` | [`runsim.adapters`](https://github.com/rmanasipov/runsim/blob/main/docs/adapters.md): the Eclipse result **writer** that DuMux and open-darts report through | resfo |
| `opendarts` | open-darts itself | open-darts |
| `mcp` | [`runsim.agent`](https://github.com/rmanasipov/runsim/blob/main/docs/agent-tools.md) as an MCP server, `runsim-mcp` | pydantic, fastmcp |
| `agent` | `runsim.agent` as a pydantic-ai toolset | pydantic, pydantic-ai-slim |

```bash
pip install "runsim[results,plots,grid3d,optimize]"   # the usual set
pip install "runsim[adapters]"                        # + DuMux, open-darts, the Eclipse writer
pip install "runsim[mcp]" && runsim-mcp               # the MCP server, on stdio
```

In a checkout the same extras are `uv sync --inexact --extra results --extra plots ...`, and
`uv run runsim-mcp` starts the server.

A feature whose extra is missing says which one to install: `simulator_info()` gives it as the
reason DuMux or open-darts cannot run, and `runsim-mcp` prints it and exits.

Until 0.2.0 was released the adapters and the agent layer were two more distributions,
`runsim-adapters` and `runsim-agent`. They are `runsim.adapters` and `runsim.agent` now.

### Driving runsim from an agent

`runsim.agent` exposes runsim as 15 MCP tools ([the full table](https://github.com/rmanasipov/runsim/blob/main/docs/agent-tools.md)): `catalog`, `validate_setup`,
`prepare_case_deck`, `start_simulation`, `start_optimization`, `start_setup_optimization`,
`read_summary`, `list_runs`, `read_run`, and `job_status` / `list_jobs` / `cancel_job`.

Two things are worth knowing before using it:

- **`start_simulation` and `start_optimization` return a job, not a result.** A Norne run is about
  a minute and an optimisation stage is an hour; no tool call survives that. Poll `job_status`.
- **`catalog` first.** It reports what is installed *on this machine*, so an agent cannot propose
  JutulDarcy on a box with no Julia, or OPM Flow with podman stopped.

A job can also be written down as plain data and run, which is what a web form or an agent
produces:

```python
from runsim.optimize import OptimizationSetup, run_setup

setup = OptimizationSetup.from_dict(json.loads(text))   # parameters, objective, optimiser, budget
print(setup.validate())                                 # [] when it is ready to run
result = run_setup(setup, output_dir="output/job")      # or simulator=<your own>
```

`run_setup` takes a `simulator=` override — anything with `simulate(deck, out) -> RunResult` — so a
host that runs simulations elsewhere (over HTTP, in a container, as a job) can solve a setup with a
simulator runsim knows nothing about.

[The agent layer](https://github.com/rmanasipov/runsim/blob/main/docs/agent-layer.md) says why the tools are shaped this way and what to know when embedding them.

> **If you embed runsim in a threaded server, read this.** `import jutuldarcy` boots Julia, and
> Julia only initialises on the **main thread** -- off it the import blocks for ever, with no
> exception to catch. Since `available_simulators()` imports every simulator to read its version,
> calling it from a worker thread hangs that thread silently. `runsim.agent` probes in a child
> process for exactly this reason.

## Models

| case | grid | active cells | physics |
|---|---|---|---|
| `egg` | 60x60x7 | 18,553 | oil/water waterflood, 8 injectors + 4 producers, 3600 days |
| `brugge` | 139x48x9 | 43,474 | oil/water waterflood, 10 injectors + 20 producers, 2000-2010 |
| `norne` | 46x112x22 | 44,431 | three-phase black oil, real field history-matched to 2006 |
| `johansen-npd5` | 100x100x11 | 88,775 | CO2 storage, heterogeneous 64-1660 mD Johansen sand |
| `johansen-sector5` | 100x100x11 | 88,775 | CO2 storage, homogeneous 1000 mD, 5 Johansen layers |
| `johansen-sector10` | 100x100x16 | 129,135 | as above, 10 Johansen layers |
| `johansen-sector15` | 100x100x21 | 169,495 | as above, 15 Johansen layers |
| `johansen-fullfield` | 149x189x16 | 244,521 | CO2 storage, whole field, Johansen = layers 9/11/13 |
| `sleipner` | 64x118x263 | 1,986,176 | CO2 storage, the Utsira reference model -- hours per run |

Egg, Brugge and Johansen come from `datasets/` next to the repo. Point elsewhere
with `RUNSIM_DATASETS_DIR`; generated decks and results go to `output/`,
overridable with `RUNSIM_OUTPUT_DIR`. (A pip-installed copy has no repo: it writes to
`runsim-output/` in the current directory and keeps datasets and agent jobs in the
per-user data directory, for example `~/Library/Application Support/runsim` on macOS
and `~/.local/share/runsim` on Linux.) Norne and Sleipner download themselves --
Norne from the GeoEnergyIO artifact store, Sleipner from opm-data.

`./runsim.sh bench` covers everything except Sleipner, which is opt-in
(`--case sleipner`) because two million cells is hours rather than minutes.

### Egg model

[Jansen et al. (2014)](https://doi.org/10.1002/gdj3.21). The dataset ships a
ready-to-run Eclipse deck, so both simulators read exactly the same input --
any difference in the answer is discretisation and non-linear solver, not setup.

The deck is looked up at `Egg/Egg_Model_Data_Files_v2/Eclipse/Egg_Model_ECL.DATA`
under the datasets root, falling back to `Egg_Model_Data_Files_v2/...` for the
older flat layout.

```bash
./runsim.sh egg                          # both simulators, figures, timings
./runsim.sh egg --simulator jutuldarcy   # one only
./runsim.sh egg --no-plots
```

### Brugge

[Peters et al. (2010)](https://doi.org/10.2118/119094-PA). TNO built Brugge for
the 2008 SPE Applied Technology Workshop on closed-loop reservoir management,
and it is still the reference case for waterflood optimization: nine teams were
given a ten-year history and asked to maximize NPV over the following twenty.

Ten injectors all run at the same 635.95 sm3/day behind a 180 bar limit, which
is a default rather than a design -- so the published schedule leaves value on
the table by construction. Producers are on liquid-rate control with a `WECON`
90% water-cut limit, so a well that waters out is shut in permanently, which is
what gives the allocation problem its teeth.

The deck is looked up under `Brugge/` in the datasets root. It ships one
realisation, `FY-SF-KM-1-1`; the full 104-member ensemble is available from TNO
on request.

**One change to the published deck.** Its `SUMMARY` section requests rates but
no cumulative totals, so `FOPT`/`FWPT`/`FWIT` are simply absent and an NPV has
nothing to integrate. `BruggeCase.prepare()` writes a copy that asks for them.
Nothing else is touched -- and because the base case and `apply_controls` go
through the same writer, an optimizer's starting point is the published schedule
by construction.

```bash
./runsim.sh case brugge                  # both simulators, figures, timings
./runsim.sh case brugge --layer 4
./runsim.sh optimize brugge --backend pymoo --backend ensemble
```

`restart_output=False` drops the deck's `RPTRST`, which is worth 65 MB per
candidate during a search. `optimize.py` does that by default; pass
`--restart-output` to keep them.

### Norne

The [Norne benchmark](http://www.ipt.ntnu.no/~norne/wiki/doku.php?id=start) --
a real field in the Norwegian Sea, on stream since 1997, released for research
in 2012. Two variants:

| variant | source | notes |
|---|---|---|
| `nohyst` (default) | GeoEnergyIO artifact, downloads on first use | hysteresis, tracers, `VAPPARS` and `THPRES` removed so JutulDarcy can run it; ships a `REFERENCE.CSV` to check against |
| `atw2013` | `opm-data/norne` under the datasets root | closer to the original, but OPM Flow only |

**Running Norne means reproducing history.** The published schedule is a match:
`WCONHIST` and `WCONINJE` records transcribed from what the wells actually did
between November 1997 and December 2006. A forward run reproduces the past;
there is nothing inside it to optimize.

**Optimizing Norne means forecasting.** `apply_controls` appends a schedule
after December 2006, and the choices it makes are stated rather than buried:

* history is copied through untouched;
* the four F-segment water injectors carry the controls, gas injectors keep
  their last historical targets;
* the base case continues the rates the wells were actually on -- F-1H 9662,
  F-2H 4575, F-3H 7828, F-4H shut -- so "do nothing" means carrying on, and the
  lower bound is zero so that stays feasible;
* producers move from `WCONHIST` to `WCONPROD` liquid rate with a 150 bar floor.
  History wells carry no BHP limit, and holding them to 2006 rates for five more
  years would produce the field down to nothing;
* the objective's `start_day` sits at the end of history, so the NPV values the
  forecast only. Counting history would add the same constant to every candidate
  and shrink every reported improvement.

End-of-history liquid production (22,073 sm3/day) and water injection (22,065
sm3/day) balance to within 0.04%, so the base case starts at voidage balance and
the optimizer redistributes a fixed volume of water.

```bash
./runsim.sh case norne                             # the history match
./runsim.sh case norne --option variant=atw2013    # OPM Flow only
./runsim.sh optimize norne --forecast-years 5 --backend ensemble
```

Each evaluation re-simulates the nine years of history before reaching the
forecast, so a Norne run is about two minutes rather than Brugge's ten seconds.
`OPMFlow(run_options={"threads_per_process": 4})` cuts that to 134 s from 184 s;
eight threads is no faster on an 8-vCPU machine.

### Sleipner

The Utsira reference model from
[opm-data](https://github.com/OPM/opm-data/tree/master/sleipner), downloaded on
first use -- a 26 MB gzipped grid that expands to 198 MB and 1,986,176 active
cells. `prepare_sleipner` strips the deck's per-step restart output by default
and exposes `bhp_limit`, because the published `WCONINJE` defaults its limit and
lets Newton drive the injector to OPM's 100,000 psi ceiling.

At this size OPM Flow runs out of memory inside the container VM; JutulDarcy
runs it in process against the host's memory. A twelve-month forward run takes
about 20 minutes and peaks at 10.4 GB.

```bash
./runsim.sh case sleipner --simulator jutuldarcy --no-plots
```

### Johansen CO2 storage

[Eigestad et al. (2009)](https://doi.org/10.1007/s10596-009-9153-y). The
published dataset has **no deck** -- it is raw corner-point geometry,
petrophysics as loose text files, and NIST PVT tables. `runsim.cases.johansen`
assembles one, following the paper:

* immiscible water/CO2 at isothermal 94 degC, CO2 carried as the `GAS` phase
  (`PVDG` built from the dataset's CO2 density/viscosity table),
* residual brine `Srb = 0.1`, residual CO2 `Src = 0.2`, no capillary pressure,
* one injector through the full Johansen interval at 3.5 Mt CO2/year,
* no-flow lateral boundaries with the outer ring of pore volumes multiplied by
  1000, as in the paper's boundary treatment,
* hydrostatic initial pressure, gas-water contact placed above the model so the
  pore space starts fully brine-filled.

Two things the published data does not fix are explicit arguments, defaulted and
recorded in the generated deck's header:

| assumption | default | flag |
|---|---|---|
| vertical/horizontal permeability ratio | `kvkh = 0.1` | `--kvkh` |
| schedule | 25 yr injection + 25 yr migration | `--injection-years`, `--migration-years` |

The paper's own study runs 110 years of injection followed by 400 years of
migration; the defaults here are sized for a comparison run.

```bash
./runsim.sh johansen                                    # all five models
./runsim.sh johansen --model npd5 --model sector10
./runsim.sh johansen --injection-years 110 --migration-years 400
./runsim.sh johansen --kvkh 0.01
```

Deck generation is cached under `output/johansen/<model>/`. Build one without
running it:

```python
from runsim.cases.johansen import prepare_johansen
deck = prepare_johansen("npd5", dataset_dir=..., work_dir=...)
print(deck.read_text())
```

## Python API

```python
from runsim import JutulDarcy, OPMFlow, results_table
from runsim.cases import run_case

# Run one case through both simulators.
results = run_case("johansen-npd5", warmup=True)
print(results_table(results))

for run in results:
    summary = run.summary()                    # same shape for both simulators
    print(run.simulator, run.wall_time, summary.get("FPR")[-1])

# Or drive a simulator directly.
sim = JutulDarcy()
result = sim.simulate("SPE1CASE1.DATA", output_dir="./out")
print(result.wall_time, result.summary().well_names)
```

`warmup=True` compiles JutulDarcy's solver path before the timed run. Julia
JIT-compiles on first use, and without it that one-off cost (10-20 s) lands on
whichever case runs first.

### Reading results

`SummaryData` normalises OPM Flow's Eclipse summary files and JutulDarcy's
in-memory dict into one shape -- a days vector, a field dict and a per-well
dict, all in METRIC units (days, bar, sm3, sm3/day):

```python
summary.get("FPR")                       # field series, None if not reported
summary.get("WBHP", well="INJ")          # well series
summary.at_days("FOPR", [0, 365, 730])   # resampled onto your own time axis
summary.well_names
```

OPM Flow reports every adaptive sub-step while JutulDarcy reports only at the
schedule's report steps, so cross-simulator comparisons go through
`compare_series`, which puts both on a common axis.

One correction is applied on the way in: JutulDarcy 0.3.x builds its cumulative
`*T` entries as `cumsum(rate * dt)` after the rates have been converted to
per-day but while `dt` is still in seconds, inflating every total by 86400.
`SummaryData.from_jutuldarcy` rebuilds those totals from the matching rate
series instead of trusting either convention.

### Plotting

```python
from runsim.cases import case_grid
from runsim.viz import plot_field_comparison, plot_layer_map, plot_timings, plot_well_comparison

plot_field_comparison(results, ["FPR", "FGIP"])
plot_well_comparison(results, "WBHP", ["INJ"])
plot_timings(results)

actnum, dims = case_grid(results[0].deck)
plot_layer_map(results, actnum, dims, layer=6, quantity="SGAS")
```

Both simulators order reservoir values by active-cell index, so the same map
helper renders either one.

## Notebooks

**The notebooks are not in this repository.** They carry their outputs -- figures,
tables, saturation maps -- which is about 16 MB of binary data that a git history
would keep for ever. The scripts in `examples/` produce the same results, and the
table below says what each notebook covers, so it doubles as a map of what has
been done with these cases.

With the notebooks in `notebooks/` (they are ignored, so they stay where you put
them):

```bash
./runsim.sh setup            # registers the "runsim" Jupyter kernel
jupyter lab notebooks/
```

Select the **runsim (.venv)** kernel. They come in pairs: a *model* notebook
covering the dataset and the cross-simulator comparison, and an *optimization*
notebook that puts the same case to work.

| notebook | what it covers |
|---|---|
| `egg_model.ipynb` | The Egg dataset -- grid, channels, wells, schedule -- then the run through both simulators: production response, water cut, saturation map, and how far apart the two answers are |
| `brugge_model.ipynb` | Brugge's 43,474 active cells, 30 wells and staggered injector start-up, then both simulators: production, breakthrough, the `WECON` shut-in rule and where it bites |
| `norne_model.ipynb` | A real field's history match, both simulators against each other *and* against the artifact's own published reference, well by well |
| `johansen_co2.ipynb` | The Johansen dataset and what it is missing, the deck runsim assembles from it, then all five models through both simulators: mass balance, pressure, injectivity, plume, refinement study |
| `egg_optimization.ipynb` | Rate allocation for discounted NPV across all four backends, the optimized allocation, base case vs optimum, and the same search repeated on the other simulator |
| `brugge_optimization.ipynb` | The same on the benchmark built for it: five backends, a three-period schedule, an NSGA-II front trading discounted NPV against total recovery, and how many producers survive |
| `norne_optimization.ipynb` | Optimizing a *forecast* rather than the past -- how the forecast is constructed, why the objective starts at the end of history, and what a two-minute simulation does to the affordable budget |
| `johansen_optimization.ipynb` | Choosing a CO2 storage objective from the literature, then optimizing the injection *schedule*: discounting pulls volume early, the BHP limit pushes back |

Run time is a short closing section in each, not the subject.

## Container engine

`flow-docker` keeps its historical name -- PET and older scripts look it up by
that name -- but resolves the engine at run time: **`docker` first, then
`podman`, and the first one that is actually running wins.** `docker` here is
the Docker CLI in front of whatever `docker context` is current, so the engine
behind it (OrbStack, Docker Desktop, Colima, a remote host) is not runsim's
business.

| | |
|---|---|
| `RUNSIM_CONTAINER_ENGINE` | force one engine by name. It is then the *only* one tried: an explicit choice that quietly fell back would be worse than a clear refusal. |
| `RUNSIM_OPM_IMAGE` | override the image |
| `RUNSIM_MOUNT_ROOT` | one more host directory to expose (default `$HOME`) |

An engine that is installed but not running is skipped, not fatal, so a machine
with both installed and one started just works. When none will run,
`readiness()` names every engine it tried, the `docker context` it saw, and how
to start it (`orbctl start`, `podman machine start`, or the neutral advice for a
context it does not recognise).

Host paths are bind-mounted 1:1 inside the container, so decks, `INCLUDE` files
and `--output-dir` all work verbatim with no path rewriting. `$HOME` is mounted
by default; anything referenced outside it gets its own mount.

```bash
brew install --cask orbstack && orbctl start   # or: brew install podman
                                               #     podman machine init && podman machine start
./simulators/opm/install-docker.sh --test
```

The OPM releases image is multi-arch, so it runs natively on Apple Silicon --
no emulation.

## CLI

```
./runsim.sh <command> [args...]

  flow [flow-args...]           Run native OPM Flow (passthrough to binary)
  flow-docker [flow-args...]    Run OPM Flow in a container (passthrough)
  jutuldarcy [args...]          Run JutulDarcy simulation
  dumux [args...]               Run DuMux simulation
  pet [options] <example>       Run PET example (data assimilation / optimization)
  egg [args...]                 Run the Egg model with both simulators, plot + time
  johansen [args...]            Run the Johansen CO2 models with both simulators
  bench [args...]               Run every case with every simulator, report timings
  optimize <case> [args...]     Optimize injection rates (any case, any backend)
  setup                         Bootstrap environment
  help                          Show this help
```

## Benchmarking

```bash
./runsim.sh bench                                  # everything
./runsim.sh bench --skip-fullfield                 # skip the slow one
./runsim.sh bench --case egg --case johansen-npd5
./runsim.sh bench --injection-years 5 --migration-years 5
```

Writes `output/benchmark.csv`, `output/benchmark.json` and
`output/figures/benchmark_timings.png`.

A full sweep on an M-series Mac (OPM Flow 2026.04 under Podman, JutulDarcy.jl
0.3.10, Johansen at 25 yr injection + 25 yr migration) looks like this:

| case | cells | OPM Flow | JutulDarcy |
|---|---:|---:|---:|
| `egg` | 18,553 | 33.5 s | 29.7 s |
| `johansen-npd5` | 88,775 | 19.9 s | 36.9 s |
| `johansen-sector5` | 88,775 | 35.9 s | 27.7 s |
| `johansen-sector10` | 129,135 | 56.2 s | 44.2 s |
| `johansen-sector15` | 169,495 | 64.8 s | 56.6 s |
| `johansen-fullfield` | 244,521 | 85.0 s | 49.0 s |

Numbers from one machine and one thread setting -- treat them as a shape, not a
verdict. `npd5` is the outlier: it is the only sector model with heterogeneous
permeability, and JutulDarcy takes more non-linear iterations on it.

### Do the two agree?

They should, and the examples print enough to check.

| case | agreement |
|---|---|
| Egg | cumulative oil differs by 0.6% after 3600 days (496,486 vs 493,381 sm3); peak field oil rate under 1% |
| Brugge | FOPT 0.53% apart (14.25 vs 14.17 Msm3), FWIT identical, FPR 1.1 bar apart. FWPT differs by 3.9% because JutulDarcy does not implement `WECON` and so never shuts a watered-out producer in -- a modelling difference, not a numerical one |
| Norne | on the history match FOPT is 1.4% apart, FWIT 0.3%, FGIT identical; with a five-year forecast appended, FOPT 1.5%, FWIT 0.2%, FPR 0.8 bar. Against the artifact's own `REFERENCE.CSV`, OPM Flow's end-of-history field oil rate is within 0.1% and JutulDarcy's is 2.1% below -- so the gap is JutulDarcy drifting from the published run, not both drifting together |
| Johansen | every model ends with 87.5 Mt of CO2 in place and average pressures within 0.5 bar |

A real field deck exercises far more of each simulator than a synthetic one, so
a percent or two on cumulative oil across nine years of workovers, sidetracks
and shut-ins is a good result rather than a warning sign.

Reading the timings honestly:

* **`WALL (s)` and `SOLVER (s)` measure different things.** Wall-clock covers
  everything: for OPM Flow that is container start-up (about a second), deck
  parsing and writing Eclipse output to disk; for JutulDarcy it is deck parsing
  and mesh processing plus the solve, with no file output at all since results
  come back in memory. `SOLVER (s)` is OPM Flow's own "Simulation time", which
  *excludes* its setup, so it is not directly comparable to JutulDarcy's number.
  Compare wall-clock to wall-clock.
* **Setup is a real cost on big grids.** JutulDarcy re-parses the deck and
  processes the corner-point mesh on every run; on the 11 MB Johansen grids that
  is tens of seconds regardless of how short the schedule is. Short-schedule
  benchmarks therefore flatter OPM Flow.
* **Julia compiles on first use.** Warm-up is on by default; `--no-warmup`
  leaves that cost on the first case.
* **Neither is tuned.** OPM Flow picks its own thread count inside the
  container; JutulDarcy follows `PYTHON_JULIACALL_THREADS`.
* **Check the answers, not just the clock.** The example scripts print field
  totals for both simulators; a fast run that disagrees is not a faster simulator.

## Simulators

### OPM Flow (container) -- recommended

```bash
./simulators/opm/install-docker.sh          # pull image + create the wrapper
./simulators/opm/install-docker.sh --test   # + run SPE1 validation
```

### OPM Flow (native macOS)

Full ARM-native performance. Builds Dune 2.10 + OPM from source.

```bash
./simulators/opm/install.sh              # full build (~30-60 min, skips if installed)
./simulators/opm/install.sh --deps-only  # Homebrew + Dune only
./simulators/opm/install.sh --test       # build + SPE1 test
./simulators/opm/install.sh --rebuild    # force full rebuild
```

Requires: Xcode CLI tools, Homebrew, cmake, boost, suite-sparse, cjson, fmt.

### JutulDarcy

Differentiable reservoir simulator (Julia), driven through `juliacall`.

```bash
./simulators/jutuldarcy/install.sh              # Python mode (pip install jutuldarcy)
./simulators/jutuldarcy/install.sh --julia      # Julia mode (JutulDarcy.jl + juliacall)
./simulators/jutuldarcy/install.sh --both
./simulators/jutuldarcy/install.sh --test       # install + verify
```

First import installs and precompiles the Julia stack -- several minutes, once.

**macOS note.** JutulDarcy pulls in `HYPRE_jll`, whose bundled `libomp` collides
with the one already linked into a Homebrew-installed Julia, and precompilation
aborts with `OMP: Error #15 ... libomp.dylib already initialized`. The install
scripts and `runsim/jutuldarcy.py` set `KMP_DUPLICATE_LIB_OK=TRUE` to allow it;
if you would rather not, install Julia from
[julialang.org](https://julialang.org/downloads/) instead of Homebrew.

### DuMux

```bash
./simulators/dumux/install.sh              # full build (shares Dune with OPM if available)
./simulators/dumux/install.sh --deps-only
./simulators/dumux/install.sh --rebuild
```

### PET (Python Ensemble Toolbox)

```bash
./simulators/pet/install.sh                          # clone repos + pip install
./simulators/pet/install.sh --zip-dir /path/to/zips  # from local snapshots
./simulators/pet/install.sh --status
```

`--zip-dir` installs from local `PET-main.zip` / `SimulatorWrap-main.zip` /
`Examples-main.zip` / `Geostatistics-main.zip` archives instead of cloning.

### Verifying installations

```bash
./runsim.sh flow --version               # e.g. "flow 2026.04"
.venv/bin/python -c "from runsim import OPMFlow, JutulDarcy; \
  print(OPMFlow(mode='docker').version()); print(JutulDarcy().version())"
```

## Optimization

One interface, four backends, both cases, both simulators.

```bash
./runsim.sh optimize egg                                  # ensemble backend, OPM Flow
./runsim.sh optimize egg --backend ensemble --backend pet --backend scipy
./runsim.sh optimize egg --backend pymoo --algorithm ga   # genetic algorithm
./runsim.sh optimize egg --simulator jutuldarcy --backend adjoint
./runsim.sh optimize johansen-npd5 --periods 5 --injection-years 25
./runsim.sh optimize johansen-npd5 --backend pymoo --multi-objective
```

### How it fits together

```python
from runsim.cases import get_case
from runsim.optimize import OptimizationProblem, make_optimizer

case = get_case("egg")
problem = OptimizationProblem(
    case,                          # turns a control vector into a deck
    "opm-flow",                    # runs the deck
    case.default_objective(),      # scores the summary
    output_dir="output/opt-egg",
    spec=case.control_spec(),      # what may be varied, and within what bounds
    case_options={"days": 1800},
)

result = make_optimizer("ensemble", max_iterations=5).solve(problem)
print(result.summary_text())
```

A case exposes three things to the optimizer, and nothing more:

```python
case.control_spec(**options)      # -> ControlSpec: names, initial, bounds, total
case.apply_controls(x, output_dir=...)   # -> a deck realising x
case.default_objective()          # -> the objective it is usually scored against
```

Calling `apply_controls` with `control_spec().initial` reproduces the base case
exactly -- otherwise "improvement over baseline" would compare two different
models. There is a test for it.

### Backends

| backend | method | works with |
|---|---|---|
| `ensemble` | ensemble-perturbation gradient + backtracking line search (runsim's own) | any case, any simulator, numpy only |
| `pet` | PET's `popt` EnOpt through a runsim adapter | any case, any simulator |
| `pymoo` | evolutionary search -- GA, DE, PSO, CMA-ES -- and multi-objective NSGA-II/III | any case, any simulator |
| `scipy` | derivative-free `scipy.optimize` (Powell, Nelder-Mead, L-BFGS-B) | any case, any simulator |
| `adjoint` | JutulDarcy adjoint gradients + box-BFGS | JutulDarcy only; needs producers *and* an injector open at the first report step -- Egg yes, Brugge no |

```python
from runsim.optimize import available_optimizers
for name, status in available_optimizers().items():
    print(name, status)
```

**On PET.** `runsim.optimize.pet` implements PET's simulator contract
(`setup_fwd_run`, `run_fwd_sim`, `input_dict`, `true_order`) on top of a runsim
problem, so PET's optimizer drives OPM Flow *or* JutulDarcy. PET's parallel path
maps ensemble members with `p_map`, which pickles the simulator; JutulDarcy holds
a live Julia interpreter and cannot be pickled, so `parallel` is forced to 1 for
it. With `parallel > 1` the member evaluations run in child processes and do not
reach the parent's history -- the true count is in
`result.extra["simulations_including_children"]`.

**On pymoo.** It brings two things the others do not.

*Genetic algorithms.* A GA is a global search -- no gradient to be trapped by,
and tolerant of the noisy, occasionally discontinuous objectives a reservoir
simulator produces. A GA is also what PET's own example configs ask for with
`optimizer = 'GA'`, a scheme PET does not implement. This backend supplies it.

```bash
./runsim.sh optimize egg --backend pymoo --algorithm ga
./runsim.sh optimize egg --backend pymoo --algorithm cmaes
```

Algorithms: `ga`, `de`, `pso`, `cmaes`, `nelder-mead`, `pattern-search`, plus
`nsga2` and `nsga3` for multi-objective. `make_optimizer("ga")` is shorthand.

*Multi-objective search.* Storage problems are rarely one number -- "store more
CO2" and "stay further below the fracture pressure" pull against each other, and
the useful answer is the trade-off curve rather than one compromise. Pass
several objectives and the backend switches to NSGA-II and returns a Pareto
front:

```python
from runsim.optimize import CO2StorageNPV, PeakPressureMargin, make_optimizer

result = make_optimizer(
    "pymoo",
    objectives=[PeakPressureMargin(limit=500.0)],   # alongside the problem's own
    population_size=12,
    max_evaluations=96,
).solve(problem)

front = result.extra["pareto_objectives"]   # (n, 2), in maximisation terms
sets = result.extra["pareto_controls"]      # (n, n_controls)
```

```python
from runsim.viz import plot_pareto_front
plot_pareto_front(result)
```

`best_controls` is the front point best on the *primary* objective, so a
multi-objective result still slots into every single-objective comparison.

Secondary objectives are recorded on every evaluation via
`OptimizationProblem(extra_objectives=[...])`, which is also useful on its own
for watching a constraint you are not optimizing.

The cost is evaluations -- a population of 12 over 5 generations is 60
simulations -- so size it against how long one run of your case takes.

**On the adjoint backend.** JutulDarcy returns the gradient of the objective
with respect to the well controls from one forward-plus-backward pass instead of
one simulation per perturbation. Three limits are inherent:

* **JutulDarcy only** -- the adjoint lives in the simulator, so OPM Flow cannot
  use it.
* **The case needs producers.** `setup_rate_optimization_objective` weighs
  produced oil against produced and injected water, so a single-injector CO2
  case such as Johansen has nothing to weigh.
* **An injector must be open at the first report step.** With `steps=:first` the
  routine replaces every step's forces with the first step's, then scans what is
  left for injectors. Brugge opens its ten one a month through 2001-2002, so
  February 2000 has none, and flattening the schedule onto it would optimize a
  ten-year run of a field with one producer and no water. runsim refuses that up
  front with an explanation rather than letting Julia raise `No injectors found`.
  `steps=:each` sidesteps the flattening but yields one rate per injector *per
  report step* -- a different problem, not the same one solved differently.

`setup_rate_optimization_objective` is also internal to JutulDarcy rather than
exported, which is why `runsim.simulators.jutuldarcy.julia_module()` resolves the
real package module instead of going through PyJutulDarcy's sandbox.

Coarsening the model before taking gradients (as JutulDarcy's own example does)
is much cheaper, but the optimum found on a coarse model does not always
transfer to the fine one. The backend rescores its answer on the full model so
the transfer error is visible rather than hidden.

### Objectives

Objectives read the normalised `SummaryData`, so the same one scores an OPM Flow
run and a JutulDarcy run identically. All are maximised.

| objective | for | definition |
|---|---|---|
| `NPVOilWater` | Egg, Brugge, Norne | oil revenue - produced-water cost - injected-water cost, discounted per report step |
| `CO2StorageNPV` | Johansen | carbon credit on CO2 retained - injection cost - recycling penalty, discounted |
| `NetStoredCO2` | CO2 cases | `FGIT - 2.5 x FGPT`, the engineering objective, no economics |
| `PeakPressureMargin` | multi-objective | headroom in bar below a pressure limit -- pairs with the NPV objectives to pose store-more against stay-safer |

Cash flows are discounted **per report step**, not once at the end: the increment
over step *i* carries its own discount factor. That is what makes the *timing* of
production or injection matter, and therefore what makes a rate schedule worth
optimizing at all.

`NPVOilWater(start_day=...)` ignores everything before a given day and discounts
from it. A history-matched deck is identical across candidates up to the point
its forecast begins, so counting that history would add the same large constant
to every score and shrink every reported improvement. `NorneCase` sets it to the
end of history automatically.

`CO2StorageNPV` is a discounted value for a storage project: revenue per tonne
retained, less the cost of injection and of any CO2 produced back. The
engineering counterpart is `NetStoredCO2` -- but note it degenerates on a
single-injector model, where `FGPT` is identically zero and it reduces to
"inject as much as the pressure limit allows". The discounting in
`CO2StorageNPV` is what restores a real trade-off: it rewards injecting early,
while the injector's BHP limit caps how early. The full argument is in
`johansen_optimization.ipynb`, which is not
shipped with the repository -- see **Notebooks** above.

### Control specs

```python
spec = case.control_spec(periods=4)
print(spec.describe())            # bounds table
spec.enforce_total(x)             # project onto the fixed-total constraint
spec.scale(x), spec.unscale(u)    # to and from the unit box
```

`total` holds the sum of the controls fixed so the optimizer redistributes
rather than simply injecting more -- the same constraint JutulDarcy applies as
`:total_sum_injected`. `groups` applies it per control period.

### Optimization and history-matching setups

`OptimizationSetup` writes a whole job down as plain data -- parameters with bounds (rates per injector and period, or porosity and permeability
multipliers), a weighted objective whose terms can be misfit against observed data, penalties, NPV, formulas or Python, a derivative-free search and a
budget -- with `validate()` to say in words what is missing. Evaluations can be checkpointed to a file and resumed.

[Optimisation and history-matching setups](https://github.com/rmanasipov/runsim/blob/main/docs/optimization-setup.md) describes the fields, the objective terms, the
searches and the checkpoint. [CO2 injection strategies](https://github.com/rmanasipov/runsim/blob/main/docs/optimization-strategy.md) describes the `norne-co2` case:
its constraints, its two objectives and the ladder of strategies from an even split to a rate per well and period.

### Flaky simulations

`OptimizationProblem(retries=1)` gives a failed simulation one more attempt in a
fresh directory. Container starts are occasionally flaky under sustained load --
an optimization launches dozens of them back to back -- and one bad launch should
not end a search that has already run for an hour. A genuinely infeasible control
vector simply fails again, costing one extra run; retried attempts are not
recorded in the evaluation history. A failure the simulator marks as one the same
controls will always repeat is not retried: OPM Flow aborting on a diverging
Newton iteration is the one such case today (`extra["failure"] == "newton-divergence"`).

This matters most for PET: it recovers from a failed *ensemble member* by
substituting another, but has no path when the *mean state* fails -- `stateF`
stays `None` and the next gradient dies with
`TypeError: unsupported operand type(s) for -: 'float' and 'NoneType'` from
inside `GaussianEnsemble.gradient`. runsim translates that into a readable
message, and the retry usually prevents it.

## Adding a case

A case is the only place that knows anything model-specific. Implement four
methods and it works with every simulator, every backend and every plot.

```python
from runsim.cases.base import Case
from runsim.optimize.base import ControlSpec
from runsim.optimize.objectives import NPVOilWater


class MyCase(Case):
    name = "mycase"
    family = "mine"
    description = "..."

    def prepare(self, *, datasets_dir=None, output_dir=None, **options):
        """Return a runnable .DATA deck for the base case."""

    def control_spec(self, **options) -> ControlSpec:
        """Which wells and periods may be tuned, and within what bounds."""

    def apply_controls(self, controls, *, output_dir, **options):
        """Write a deck realising `controls`. With control_spec().initial this
        must reproduce prepare() exactly."""

    def default_objective(self, **options):
        return NPVOilWater(**options)
```

Register it in `runsim/cases/__init__.py`:

```python
CASES = {"egg": EggCase(), "mycase": MyCase(), **JOHANSEN_CASES}
```

**The `apply_controls(spec.initial) == prepare()` invariant is the one to test.**
If they differ, "improvement over baseline" is comparing two different models and
every percentage the optimizer reports is wrong. The cleanest way to guarantee it
is to route both through one writer with the controls optional --
`runsim/cases/brugge.py` does that, and `tests/test_brugge.py` asserts it.

A history-matched case is the exception: `NorneCase.prepare()` returns the
history, while `apply_controls` appends a forecast, so the two are deliberately
different decks. There the baseline is `apply_controls(spec.initial)`, which is
what `OptimizationProblem.baseline()` evaluates anyway -- but the objective then
needs a `start_day` so history is not counted.

That is all. `run_case("mycase")` runs it through both simulators;
`./runsim.sh optimize mycase --backend pet` optimizes it; the comparison and
optimization plots work unchanged.

Adding a **simulator** is the mirror image: subclass
`runsim.simulators.base.Simulator`, implement `_find_executable`, `run` and
`simulate`, and add it to the registry in `runsim/simulators/__init__.py`.

## PET examples

```
EXAMPLE                TYPE   SIMULATOR  NOTES
───────                ────   ─────────  ─────
LinearModel            DA     none
3dBox/tiny             DA     flow       needs data generation
3dBox/small            DA     flow       needs data generation
3dBox/medium           DA     flow       needs data generation
3dBox/large            DA     flow       needs data generation
3dBox/flowrock         DA     flow       needs data generation
Spe11b                 DA     flow       needs data generation
3Spot                  Opt    flow       needs 'GA' optimizer (see above)
3SpotRobust            Opt    flow       needs 'GA' optimizer; variants: bhp, rate
3SpotEcalc             Opt    flow       needs 'GA' optimizer
5SpotInverted          Opt    flow       needs 'GA' optimizer
5SpotLineSearch        Opt    flow
Rosenbrock             Opt    none
Quadratic              Opt    none
```

Type: **DA** = Data Assimilation (ES-MDA), **Opt** = Optimization

## Environment variables

| variable | effect |
|---|---|
| `RUNSIM_DATASETS_DIR` | Root of the reservoir datasets (default: `../datasets` in a checkout, the per-user data directory when installed) |
| `RUNSIM_OUTPUT_DIR` | Where decks, results and figures go (default: `./output` in a checkout, `./runsim-output` when installed) |
| `RUNSIM_CONTAINER_ENGINE` | Force `podman` or `docker` |
| `RUNSIM_OPM_MODE` | Force OPM Flow to `native` or `docker` (default: native if installed) |
| `RUNSIM_OPM_IMAGE` | Override the OPM container image |
| `RUNSIM_MOUNT_ROOT` | Extra host directory to expose to the container |
| `RUNSIM_PET_ZIP_DIR` | Default `--zip-dir` for the PET installer |
| `RUNSIM_PYTHON_VERSION` | Interpreter for the venv (default: 3.12) |
| `KMP_DUPLICATE_LIB_OK` | Set to `TRUE` automatically for JutulDarcy on macOS |

## Dependencies

- **Python 3.11+** (3.12 by default)
- **uv** (recommended) or pip
- **Podman** (preferred) or Docker
- [OPM Flow](https://opm-project.org/) -- reservoir simulator
- [JutulDarcy.jl](https://github.com/sintefmath/JutulDarcy.jl) -- differentiable simulator
- [PET](https://github.com/Python-Ensemble-Toolbox) -- data assimilation and optimization
- [SimulatorWrap](https://github.com/Python-Ensemble-Toolbox) -- simulator wrappers
- [resdata](https://github.com/equinor/resdata) -- reading Eclipse output
- [pymoo](https://pymoo.org/) -- evolutionary and multi-objective optimization (optional)
- [DuMux](https://dumux.org/) -- porous media simulator (optional)

## Parent repository layout

```
platform/
├── runsim/                   # This project
├── datasets/
│   ├── Egg_Model_Data_Files_v2/
│   ├── Johansen/
│   └── opm-data-master/
├── pet-repos/
│   ├── PET-main/
│   ├── SimulatorWrap-main/
│   ├── Examples-main/
│   └── Geostatistics-main/
├── opm-repos/
│   └── opm-data-master/      # Standard OPM test data (SPE1-9, Norne)
├── opm-build/                # Native OPM build artifacts (if built)
└── dumux-build/              # Native DuMux build artifacts (if built)
```
