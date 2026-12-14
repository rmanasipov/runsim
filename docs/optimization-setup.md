# Optimisation and history-matching setups

An `OptimizationSetup` is one job written down as plain data: which deck and simulator, what to vary, how to score a
run, which search to use and for how long. It converts to and from JSON, so a web form, an assistant or a script can
produce the same thing, and `validate()` says in sentences what is wrong before anything is simulated.

```python
from runsim.optimize import (
    MisfitTerm, ObservedData, OptimizationSetup, ParameterSet, ParameterSpec, WeightedObjective, run_setup,
)

observed = ObservedData.from_csv("history.csv", quantity_columns=["FOPR", "FPR"])   # columns: date, FOPR, FPR
setup = OptimizationSetup(
    name="match the field", mode="history_match", simulator="opm-flow", deck="field.DATA",
    parameters=ParameterSet([
        ParameterSpec("PORO@1", "multiplier", {"prop": "PORO", "region_keyword": "FIPNUM", "region_id": 1},
                      0.2, 5.0, 1.0, transform="log"),
    ]),
    objective=WeightedObjective([(1.0, MisfitTerm("rate", "FOPR", observed))]),
    observed=observed,
    optimiser={"name": "cma-es", "options": {}},
    budget={"max_evaluations": 200, "max_minutes": 120},
)
assert setup.validate() == []
result = run_setup(setup, output_dir="output/match")    # edits the deck for each candidate; no extra needed
```

`setup.to_dict()` gives the JSON form and `OptimizationSetup.from_dict(d)` rebuilds it. `run_setup` writes each
candidate's deck by editing the one the setup names. It takes `simulator=` for a simulator of your own: anything with
`simulate(deck, output_dir) -> RunResult`.

## What a setup holds

| Field | Meaning |
| --- | --- |
| `mode` | `production` (maximise a value, usually NPV, by changing rates) or `history_match` (minimise the misfit to observed data by changing multipliers) |
| `parameters` | A `ParameterSet` of `ParameterSpec`: an id, a kind (`rate` or `multiplier`), a target, lower and upper bounds, a starting value and an optional `log` transform. The set's `total` applies to the rate parameters and is a cap unless `total_mode` says otherwise |
| `objective` | A `WeightedObjective`: the weighted sum of its terms, signed by each term's sense so that higher is always better |
| `observed` | `ObservedData` from a CSV or Excel table, long or wide. A history match needs it |
| `optimiser` | `{"name": <registry name>, "options": {...}}` |
| `budget` | `max_evaluations` (at least 2: the baseline and one candidate) and `max_minutes` |
| `seed`, `concurrency` | A repeatable search; how many simulations run at once |

## Objective terms

Every term has an id and a sense: `max` terms are added, `min` terms subtracted. Each evaluation records every term's
own value, so a result can be explained term by term.

| Kind | What it is |
| --- | --- |
| `misfit` | Mean squared difference between a simulated and an observed series, each point scaled by its error: the row's own sigma, else the term's `sigma`, else `relative` times the observed value |
| `penalty` | A soft constraint: how far a series goes over an `upper` limit or under a `lower` one |
| `npv` | Discounted oil and gas revenue less the cost of produced and injected water |
| `formula` | Arithmetic over named series, reduced by `mean`, `sum`, `final` or `max` |
| `region` | Summary keywords added over FIPNUM regions, for a measure such as the CO2 in a box |
| `field` | A per-cell restart array reduced to a number, for a measure the summary does not hold |
| `python` | A function `term(summary, **context)` given as source. Off by default: see below |

**Formulas** are parsed once and evaluated by walking the tree; `eval` is never used. They allow numbers, names,
`+ - * / ** % //`, unary minus, comparisons, and the functions `abs`, `sqrt`, `log`, `exp`, `sum`, `mean`, `cumsum`,
`min`, `max` and `where(condition, a, b)`. Anything else (attributes, subscripts, other calls) is refused when the term
is built, as is a formula over 500 characters.

**Python terms** run arbitrary code. `OptimizationSetup.from_dict(d)` refuses a setup that holds one with
`PermissionError`; `from_dict(d, allow_python=True)` accepts it, and whoever passes that is trusting the author of the
source. The agent tools never pass it.

## Searches

`make_optimizer(name, **options)` builds any of these behind one interface, and `available_optimizers()` says which
can be used on this machine.

| Name | Needs | Notes |
| --- | --- | --- |
| `cma-es` | `runsim[cma]` | Evolution strategy; asks in batches, so it uses `concurrency` |
| `nevergrad` | `runsim[nevergrad]` | Its `CMA` by default; `optimizer="..."` for another |
| `optuna-tpe`, `optuna-cmaes` | `runsim[optuna]` | Bayesian and CMA samplers |
| `scipy-powell`, `scipy-nelder-mead` | `runsim[optimize]` | Deterministic local searches |
| `pymoo-ga`, `pymoo-de`, `pymoo-pso`, `pymoo-cmaes`, `pymoo-pattern`, `pymoo-nsga2` | `runsim[pymoo]` | Evolutionary; `pymoo-nsga2` is multi-objective |
| `ensemble` | nothing more | Ensemble gradient |
| `pet` | PET | Ensemble optimisation from the Python Ensemble Toolbox |
| `adjoint` | JutulDarcy | Gradients from the simulator |

Every search applies the bounds and the total before a candidate is simulated, so none is run outside them.

## Checkpoint and resume

Give the run an `EvaluationCache` and each finished evaluation is appended to a JSON-lines file as it completes:

```python
from runsim.optimize import EvaluationCache

cache = EvaluationCache("output/match/checkpoint.jsonl", signature=setup.signature())
result = run_setup(setup, output_dir="output/match", cache=cache)
```

- The file's first line is the setup's signature: parameters and bounds, the objective with a digest of its observed
  data, the deck and its contents, the simulator and the mode. A file with another signature is refused with
  `ValueError`, so results of two setups are never mixed. Budget, seed and concurrency are not part of it, so a resume
  may change them.
- A control vector already in the file is answered from it without simulating (`message="from checkpoint"`).
- A failed evaluation is recorded but run again on resume.
- A last line cut off by a crash is dropped; damage anywhere else is an error that names the line.
- `resume_x0(cache, spec)` gives the best vector in the file, to start a search from.

A search that asks for the same candidates again, such as a seeded `cma-es`, replays the cached ones and spends its
time on new ones.
