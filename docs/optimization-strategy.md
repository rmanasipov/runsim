# CO2 injection strategies: the `norne-co2` case

What is decided in the `norne-co2` case, what a schedule may not violate, how it is scored, and the ladder of
strategies runsim offers for searching it. The numbers are this case's defaults (`runsim/cases/norne_co2.py`) and can be
changed.

## What is decided

The case turns the Norne field into a CO2 store in brine. Nine wells inject CO2:

```
C-1H  C-2H  C-3H  C-4AH  C-4H  F-1H  F-2H  F-3H  F-4H
```

Eleven wells produce brine, to manage pressure:

```
B-1BH  B-2H  B-3H  B-4DH  D-1CH  D-2H  D-3BH  E-1H  E-2AH  E-3CH  K-3H
```

The decision is one injection rate per injector and control period. Injection lasts 24 years and a period is at least
6 months, so the finest schedule has 48 x 9 = 432 rates.

## Constraints

| Constraint | Default |
|---|---|
| Field total, the same in every period | 1.5 Mt CO2 a year (2.23 million sm3/day at 1.8434 kg/sm3) |
| Most one well may inject | 1000 t/day |
| Least one well may inject | 5 % of the field total |
| Shortest control period | 6 months; a finer schedule is refused |
| Injector bottom-hole pressure, at most | 413.7 bar |
| Producer bottom-hole pressure, at least | 206.8 bar |
| Brine production | in proportion to the CO2 injected (6600 sm3/day at the default rate), at most 10 334 sm3/day |

The total and the per-well bounds are applied to every candidate before it is simulated (`ControlSpec.enforce_total`),
so no search can step outside them.

## Objectives

`CO2StoreCashFlow`, the case's default, is the project's cash flow in the simulator's summary output:

```
J = 50 x CO2 retained - 15 x CO2 injected - 40 x CO2 produced back - 5 x brine produced
```

with CO2 in tonnes, brine in m3, and the CO2 retained taken as injected less produced. `CO2StoreRetention` is the
engineering measure: CO2 injected less 2.5 times the CO2 produced back, with no prices. Both are computed from the
cumulative gas injected and produced (`FGIT`, `FGPT`), and the cash flow also from the brine produced, so they work on
OPM Flow and on JutulDarcy. The case's deck also asks OPM Flow for its CO2 mass vectors (`FGMIP`, `FGMGP`, `FGMDS`,
`FGMTR`, `FGMMO`), which split the stored CO2 into mobile, trapped and dissolved; JutulDarcy does not write those.

## The ladder

Each stage is a valid schedule by itself and a starting point for the next, so the expensive fine search starts from
a good schedule.

| Stage | Strategy | Variables | How |
|---|---|---|---|
| A | The same rate for every well | 0 | `case.prepare()` |
| B | Rates in proportion to static well quality | 0 | `capacity_weights`, `capacity_allocation` in `runsim.optimize.strategies` |
| C | One constant rate per well | 9 | `case.control_spec(periods=1)` |
| D | A level and a linear trend per well | 18 | `ShapeCase` in `runsim.optimize.strategies` |
| E | A rate per well and period, refined from coarse to fine | 9 per period | `case.control_spec(periods=...)` |

Stage B weighs each injector by the pore volume around it and by its distance to the nearest producer; it needs the
grid and no simulation. Stage D gives well `i` the rate `a_i * (1 + b_i * (2t/T - 1))` with `b_i` between -1 and 1,
sampled at the middle of each period and then brought back to the field total period by period. `groups=` in
`control_spec` lets several wells share one rate, for a search with fewer variables still.

## Searching and keeping the result

Any registered search works on any stage: see [the searches](optimization-setup.md#searches). PET runs its ensemble
members in child processes, so count its simulations from `extra["simulations_including_children"]` of the result.

`RunStore` keeps a finished search: `result.json`, `evaluations.csv`, each evaluation's summary, `provenance.json` (the
commit and whether the tree had changes, the simulator's name and version, Python and the platform) and `deck.json`
(the deck's text and a hash of every file it includes).
`StoredRun.reproduce(case, output_dir=...)` writes the deck again and reports what differs from the stored one. Name a
stored run after the settings that define its problem, such as the field rate and the per-well limit, so that it is
never read as the answer to another problem.
