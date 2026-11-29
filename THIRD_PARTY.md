# Third-party material in runsim

Everything here is used under its own licence, which travels with it. runsim
itself is under `LICENSE`.

## SPE11 benchmark geometry (`runsim/data/spe11/`)

| file | from | licence |
|---|---|---|
| `points.geo` | [pyopmspe11](https://github.com/OPM/pyopmspe11), `src/pyopmspe11/reference_mesh/points.geo` | MIT |
| `facies_coordinates.geo` | the same, `reference_mesh/facies_coordinates.geo` | MIT |
| `LICENSE.pyopmspe11` | pyopmspe11's `LICENSE`, kept beside the files it covers | MIT |

Copyright 2023 Dennis Gläser \<dennis.glaeser@iws.uni-stuttgart.de\> and
2023-2026 NORCE Research AS. Both files carry their own SPDX headers, unchanged,
and are themselves modified from
[`11thSPE-CSP/geometries/spe11a.geo`](https://github.com/Simulation-Benchmarks/11thSPE-CSP/blob/main/geometries/spe11a.geo)
(MIT, Dennis Gläser).

They are the SPE11-A facies boundaries: 294 points and 32 closed curves over the
2.8 m x 1.2 m flow rig. `runsim/cases/spe11a.py` reads them.

**What is adapted and what is not.** The *data* above is vendored verbatim. The
code that reads it and maps facies onto cells is a reimplementation, not a copy:
pyopmspe11 tests cell centres with `shapely`, and runsim does ray casting in
numpy so that no dependency is added for a point-in-polygon test. It is checked
against pyopmspe11's own answer, cell for cell, on both a coarse grid and the
benchmark's 280x120 (`tests/data/spe11a_facies_*.npy`, produced by its code).

The benchmark's own numbers in `runsim/cases/spe11a.py` -- rock properties,
saturation-function parameters, the injection schedule, the reporting boxes, the
observation points -- come from the SPE11 description (Nordbotten et al., *The
11th Society of Petroleum Engineers Comparative Solution Project*) and from
pyopmspe11's `benchmark/spe11a/r1_Cart_1cm.toml`. Facts about a published
benchmark, cited where they are used.

## SPE11-A published results (`tests/data/spe11a_participants/`)

The sparse time series of the 21 SPE11-A submissions, used as the reference runsim's own
SPE11-A is checked against.

| | |
|---|---|
| **Dataset** | *The 11th SPE Comparative Solution Project: Submitted Data*, DaRUS, version 1.0, 2025 |
| **DOI** | [10.18419/DARUS-4750](https://doi.org/10.18419/DARUS-4750) |
| **Authors** | Flemisch, B., Nordbotten, J. M., Fernø, M., Lie, K.-A., Kovscek, A., Both, J., Møyner, O., Sandve, T. H., and 35 others (the full list is in the dataset record) |
| **Licence** | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| **Changes** | none to the content: each group's `spe11a_time_series.csv` extracted from its archive and renamed `<group>.csv`; 2.1 MB of the 28 GB dataset |

The credit, the licence and the statement of changes also travel with the files, in
`tests/data/spe11a_participants/README.md`. The authors and their institutions do not
endorse runsim.
