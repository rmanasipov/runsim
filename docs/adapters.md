# runsim.adapters: simulators that do not read decks

Run a reservoir simulator on an Eclipse deck and get Eclipse result files back. `runsim.adapters` is part of the
`runsim` package and imports nothing from the rest of it. Reading, checking and editing a deck needs numpy only;
writing Eclipse result files needs `resfo`, which the `adapters` extra installs; each simulator's own package is
needed only where that adapter runs.

```bash
pip install "runsim[adapters]"             # the Eclipse result writer (resfo)
pip install "runsim[adapters,opendarts]"   # + open-darts itself (Linux wheels)
```

`simulator_info()` and `Simulator.readiness()` say which of these is missing. An image that only runs an adapter
installs runsim too; a bare install is numpy and pure Python.

| Module | What |
|---|---|
| `runsim.adapters.deck` | reads the supported subset of a deck into a `DeckCase`; refuses an unsupported keyword **by name** |
| `runsim.adapters.schedule` | the deck's well controls resolved into plain `Control`s (deck units) |
| `runsim.adapters.convert` | FIELD to metric on the way in, summary series back to the deck's units on the way out |
| `runsim.adapters.cells` | cell geometry from `COORD`/`ZCORN` or `DX`/`DY`/`DZ`/`TOPS`, volumes, Peaceman well indices |
| `runsim.adapters.eclipse` | the simulator-neutral `Export` and the writer for EGRID / INIT / UNRST / SMSPEC / UNSMRY |
| `runsim.adapters.dumux` | `prepare` (stage the deck, write the input), run the `runsim_dumux_wo` application, `collect` the results; the C++ module is in `simulators/dumux/native` |
| `runsim.adapters.opendarts` | `run(deck, work_dir)`; `python -m runsim.adapters.opendarts --deck CASE.DATA --out DIR` writes the Eclipse files |
| `runsim.adapters.testcases` | small water-oil decks (block or corner-point, optional fault) for tests and comparisons |

```python
from runsim.adapters import dumux, opendarts
from runsim.adapters.eclipse.writer import write_eclipse

exp = dumux.run("CASE.DATA", "work/", binary="/path/to/runsim_dumux_wo")      # or opendarts.run(...)
write_eclipse(exp, "work/")
```

## Tests

```bash
pytest tests/adapters                                         # no simulator needed (fake application, fake physics)
RUNSIM_DUMUX_BIN=/path/to/runsim_dumux_wo pytest tests/adapters   # + the real DuMux against OPM Flow's numbers
<python with open-darts> -m pytest tests/adapters             # + the real open-darts run
```

## Supported deck subset and what to know

Water-oil and water-oil-gas decks in `METRIC` or `FIELD` units, one `SWOF`/`SGOF`/`PVTW`/`DENSITY`/`ROCK` table, oil by `PVCDO`
(or live oil `PVTO` with `DISGAS` on open-darts), dry gas by `PVDG`, initial state by `PRESSURE`, `SWAT`, `SGAS`, `RS`, vertical wells with
rate or BHP control, water or gas injection. Anything else raises `DeckError` naming the keyword.

Both simulators are GPL (DuMux/Dune/OPM) or declared GPL (open-darts: PyPI says GPL-3.0-or-later, the repository
says Apache-2.0). They stay in their own images; `runsim.adapters` only reads and writes files around them.

open-darts versions: Linux wheels start at 1.2.0 (1.1.3 is macOS only and gives identical numbers); 1.3.x/1.5.0 changed
the `Compositional` constructor and 2.0.0 replaced `darts.physics.super` with `dead_oil`/`black_oil` physics, which
would be the natural base for a port that also handles gas.
