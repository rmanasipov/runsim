"""The property-versus-method convention, pinned where it has already bitten.

`AGENTS.md` states it: a property is a cheap value derived from what is already
in memory and cannot fail; a method does work, touches the filesystem or a
simulator, can raise, or takes an argument.

Four defects in one session came from one inconsistency -- `ObservedData`
exposing `quantities()` as a method while `ParameterSet.ids` and
`SummaryData.well_names` were properties. A wrong call raises, so each one ended
a run: `.ids()` broke `validate_setup` for every valid setup, `.well_names()`
broke `read_summary` for every call, and `.quantities` broke the history-match
example. This is the check that stops the next one being remembered instead.
"""

from __future__ import annotations

import pytest

# (class path, attribute, must be a property)
CONVENTION: list[tuple[str, str, str, bool]] = [
    # Cheap values over data already in memory: properties.
    ("runsim.io.summary", "SummaryData", "well_names", True),
    ("runsim.io.summary", "SummaryData", "region_names", True),
    ("runsim.io.summary", "SummaryData", "block_names", True),
    ("runsim.io.summary", "SummaryData", "other_names", True),
    ("runsim.optimize.observed", "ObservedData", "quantities", True),
    ("runsim.optimize.parameters", "ParameterSet", "ids", True),
    ("runsim.optimize.base", "ControlSpec", "size", True),
    ("runsim.optimize.base", "OptimizationProblem", "n_evaluations", True),
    ("runsim.optimize.base", "OptimizationProblem", "simulation_time", True),
    ("runsim.optimize.base", "OptimizationProblem", "out_of_time", True),
    ("runsim.optimize.base", "OptimizationProblem", "seconds_left", True),
    ("runsim.optimize.base", "OptimizationResult", "improvement", True),
    ("runsim.cases.spe11a", "StaticModel", "n_cells", True),
    # Work, I/O, an argument, or something that can fail: methods.
    ("runsim.io.store", "RunStore", "names", False),  # walks the store
    ("runsim.io.summary", "SummaryData", "region_total", False),
    ("runsim.io.summary", "SummaryData", "get", False),
    ("runsim.io.fields", "FieldReader", "field", False),
    ("runsim.io.fields", "FieldReader", "porv", False),
    ("runsim.optimize.observed", "ObservedData", "wells", False),
    ("runsim.optimize.base", "OptimizationProblem", "best", False),
    ("runsim.optimize.base", "OptimizationProblem", "evaluate", False),
    ("runsim.simulators.base", "Simulator", "readiness", False),
    ("runsim.simulators.base", "Simulator", "is_available", False),
    ("runsim.cases.base", "Case", "simulator_options", False),
    ("runsim.cases.base", "Case", "unsupported_reason", False),
    # These read the deck or the store's files from disk, so they are calls too.
    ("runsim.optimize.deckcase", "DeckCase", "start_date", False),
    ("runsim.io.store", "StoredRun", "provenance", False),
    ("runsim.io.store", "StoredRun", "deck", False),
    ("runsim.io.store", "StoredRun", "best_summary", False),
]


def resolve(module: str, class_name: str, attribute: str):
    import importlib

    cls = getattr(importlib.import_module(module), class_name)
    assert hasattr(cls, attribute), f"{class_name}.{attribute} is gone; update this table"
    return getattr(cls, attribute)


@pytest.mark.parametrize(
    ("module", "class_name", "attribute", "is_property"),
    CONVENTION,
    ids=[f"{c}.{a}" for _, c, a, _ in CONVENTION],
)
def test_the_convention_holds(module, class_name, attribute, is_property):
    attr = resolve(module, class_name, attribute)
    if is_property:
        assert isinstance(attr, property), (
            f"{class_name}.{attribute} should be a property: it is a cheap value. See AGENTS.md."
        )
    else:
        assert not isinstance(attr, property), (
            f"{class_name}.{attribute} should stay a method: it does work, takes an "
            "argument, or can fail. See AGENTS.md."
        )


def test_the_rule_is_written_down_where_a_person_would_look():
    from pathlib import Path

    agents = Path(__file__).parent.parent / "AGENTS.md"
    assert agents.is_file(), "AGENTS.md is where the convention lives"
    text = agents.read_text()
    assert "Properties and methods" in text
    assert "ObservedData.quantities" in text, "the rule should name the case that caused it"
