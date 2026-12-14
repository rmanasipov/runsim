# Conventions in this repository

Short, and only the things that have actually caused defects here.

## Properties and methods

**A property is a cheap value. A method does something.**

- **Property** when it is a stored field, or derived from fields already in
  memory, cannot fail, and costs nothing to read: `SummaryData.well_names`,
  `ParameterSet.ids`, `ObservedData.quantities`, `ControlSpec.size`,
  `OptimizationProblem.n_evaluations`, `StaticModel.n_cells`.
- **Method** when it does work, touches the filesystem or a simulator, can
  raise, takes an argument, or costs enough that a caller should see the call:
  `RunStore.names()` (it walks the store), `SummaryData.region_total(...)`,
  `FieldReader.field(...)`, `Simulator.readiness()`.

Why it is written down: for a while `ObservedData.quantities()` was a method
while `ParameterSet.ids` and `SummaryData.well_names` were properties. Four
defects in one session came from that one inconsistency -- `.ids()` broke
`validate_setup` for every valid setup, `.well_names()` broke `read_summary` for
every call, and `.quantities` broke the history-match example. Each is a
`TypeError` or a bound method where a list was expected, so each ends a run
rather than quietly misbehaving; that is the only merciful part.

`tests/test_naming_rule.py` pins the convention on the public API, so the next
addition is checked rather than remembered.

**When a property would break the rule**, make it a method and say in its
docstring what it costs. A property that reads a file or starts a container is
worse than a verbose call: nobody expects an attribute to hang.

## The notebooks are not in git

`notebooks/` is ignored. They carry embedded figures (about 16 MB) and git is a
poor home for that; the scripts in `examples/` produce the same results, and
`README.md` says so. If they are ever wanted in the repository, strip the
outputs first.

## Nothing is committed without the owner asking

`runsim` is public. No merge into `main` and no push until the owner says so.

## A version carries `.dev0` until it is released

Between releases the version says `X.Y.Z.dev0`: the work towards `X.Y.Z`, which sorts before it. The release
commit drops the suffix, and the commit after it moves to the next number with the suffix back. `runsim` is one
distribution with one number, stated in `pyproject.toml`, in `runsim.__version__` and in `uv.lock` (run `uv lock` after
changing it). `tests/test_version.py` checks that they agree, because they once did not: the metadata said `0.1.0`
while `runsim.__version__` said `0.2.0`. `runsim.adapters` and `runsim.agent` state no version of their own.
