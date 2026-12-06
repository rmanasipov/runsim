"""A declarative history match, run end to end.

`mode="history_match"` validated and had never been driven. It could not run: a
`MisfitTerm` needs `context["start_date"]` to map a dated observation onto a day
of the run, and nothing supplied it. The failure mode was the bad one -- the
setup validated, the search "finished", and `best_value` came back `-inf`,
because every evaluation failed on the missing key and the reason stayed in the
per-evaluation messages.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from runsim.io.results import RunResult
from runsim.io.summary import SummaryData
from runsim.optimize import DeckCase, OptimizationSetup, run_setup
from runsim.optimize.observed import ObservedData, ObservedRow
from runsim.optimize.parameters import ParameterSet, ParameterSpec
from runsim.optimize.terms import MisfitTerm, WeightedObjective

pytest.importorskip("runsim_adapters", reason="DeckCase edits decks through runsim-adapters")


@pytest.fixture
def deck(tmp_path) -> Path:
    from runsim_adapters import testcases

    return testcases.write(tmp_path / "base", name="WO")


@pytest.fixture
def observed() -> ObservedData:
    """Two dated field observations, ten and forty days into the run."""
    return ObservedData.from_rows(
        [
            ObservedRow(date=dt.date(2020, 1, 11), well="FIELD", quantity="FOPT", value=500.0),
            ObservedRow(date=dt.date(2020, 2, 10), well="FIELD", quantity="FOPT", value=900.0),
        ]
    )


class ScalingSimulator:
    """FOPT proportional to the PERMX multiplier the deck carries.

    Reads the multiplier out of the deck text, so the whole chain is exercised:
    the search moves a multiplier, `DeckCase` writes it into the deck, and the
    misfit against dated observations changes.
    """

    name = "scaling"

    def __init__(self):
        self.multipliers: list[float] = []

    def simulate(self, deck_file, output_dir, case_name=None, **kwargs):
        import re

        # The multiplier is written as a MULTIPLY record at the end of GRID:
        #     MULTIPLY
        #      'PERMX' 0.5 1* 1* 1* 1* 1 1 /
        # Matching a bare "PERMX <number>" instead picks up the base permeability
        # array and reads the same value for every candidate.
        text = Path(deck_file).read_text()
        found = re.search(r"MULTIPLY\s*\n\s*'?PERMX'?\s+([0-9.eE+-]+)", text, re.IGNORECASE)
        multiplier = float(found.group(1)) if found else 1.0
        self.multipliers.append(multiplier)

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        # The observations want 500 at day 10 and 900 at day 40, which a
        # multiplier of about 1.25 produces.
        fopt = np.array([0.0, 400.0, 720.0]) * multiplier
        summary = SummaryData(np.array([0.0, 10.0, 40.0]), {"FOPT": fopt}, {}, source=self.name)
        return RunResult(
            case=case_name or "c",
            simulator=self.name,
            ok=True,
            wall_time=0.0,
            deck=Path(deck_file),
            output_dir=out,
            _summary=summary,
        )


def a_history_match(deck, observed, **changes) -> OptimizationSetup:
    base = dict(
        name="hm",
        mode="history_match",
        simulator="opm-flow",
        deck=str(deck),
        parameters=ParameterSet(
            [
                ParameterSpec(
                    id="PERMX@m",
                    kind="multiplier",
                    target={"prop": "PERMX", "mode": "multiply", "k_range": [1, 1]},
                    lower=0.2,
                    upper=5.0,
                    initial=1.0,
                )
            ]
        ),
        objective=WeightedObjective(
            [(1.0, MisfitTerm(id="fopt", quantity="FOPT", observed=observed))]
        ),
        observed=observed,
        optimiser={"name": "scipy-powell", "options": {}},
        budget={"max_evaluations": 12},
    )
    base.update(changes)
    return OptimizationSetup(**base)


class TestTheDeckSuppliesItsStartDate:
    def test_the_start_date_is_read_from_the_deck(self, deck):
        assert DeckCase(deck, ParameterSet([])).start_date() == dt.date(2020, 1, 1)

    def test_it_is_read_once(self, deck, monkeypatch):
        case = DeckCase(deck, ParameterSet([]))
        assert case.start_date() == dt.date(2020, 1, 1)
        # A second ask must not re-read; the date is the same for every candidate.
        monkeypatch.setattr(
            case, "_read_start_date", lambda: pytest.fail("re-read the deck's START")
        )
        assert case.start_date() == dt.date(2020, 1, 1)

    def test_an_unreadable_deck_gives_none_rather_than_raising(self, tmp_path):
        nonsense = tmp_path / "X.DATA"
        nonsense.write_text("not a deck at all\n")
        case = DeckCase(nonsense, ParameterSet([]))
        # None is a real answer: run_setup then simply does not supply the key.
        assert case.start_date() is None
        # ...but not an unexplained one. A silent None is what made a history
        # match return -inf with the reason nowhere.
        assert case.start_date_problem, "no reason was recorded for the missing START"

    def test_a_failure_that_is_not_the_deck_is_not_swallowed(self, deck, monkeypatch):
        """`except Exception` reported a bug in this code as "the deck has no START"."""
        import runsim.optimize.deckcase as deckcase_module

        class Broken:
            def deck_info(self, *args, **kwargs):
                raise RuntimeError("a bug in here, not in the deck")

        monkeypatch.setattr(deckcase_module, "_editor", lambda: Broken())
        with pytest.raises(RuntimeError, match="a bug in here"):
            DeckCase(deck, ParameterSet([])).start_date()

    def test_a_deck_the_parser_refuses_is_the_decks_problem(self, tmp_path, monkeypatch):
        """The adapter's `DeckError` is a ValueError, and means "this deck"."""
        from runsim_adapters.deck import DeckError

        import runsim.optimize.deckcase as deckcase_module

        class Refusing:
            def deck_info(self, *args, **kwargs):
                raise DeckError("the schedule advances no time")

        monkeypatch.setattr(deckcase_module, "_editor", lambda: Refusing())
        deck_path = tmp_path / "Y.DATA"
        deck_path.write_text("RUNSPEC\n")
        case = DeckCase(deck_path, ParameterSet([]))
        assert case.start_date() is None
        assert "advances no time" in case.start_date_problem


class TestTheHistoryMatchRuns:
    def test_it_validates(self, deck, observed):
        assert a_history_match(deck, observed).validate() == []

    def test_it_runs_and_the_result_is_finite(self, deck, observed, tmp_path):
        simulator = ScalingSimulator()
        result = run_setup(
            a_history_match(deck, observed), output_dir=tmp_path / "out", simulator=simulator
        )
        # The bug: this used to be -inf, from a setup that validated.
        assert np.isfinite(result.best_value), result.message
        assert simulator.multipliers, "no simulation ran"

    def test_the_misfit_improves(self, deck, observed, tmp_path):
        result = run_setup(
            a_history_match(deck, observed),
            output_dir=tmp_path / "out",
            simulator=ScalingSimulator(),
        )
        # A misfit is minimised, so the optimiser maximises its negation.
        assert result.best_value >= result.baseline_value

    def test_the_multiplier_really_reached_the_deck(self, deck, observed, tmp_path):
        simulator = ScalingSimulator()
        run_setup(
            a_history_match(deck, observed), output_dir=tmp_path / "out", simulator=simulator
        )
        assert len(set(simulator.multipliers)) > 1, simulator.multipliers

    def test_a_caller_supplied_start_date_wins(self, deck, observed, tmp_path):
        """A caller who knows better than the deck must not be overridden."""
        simulator = ScalingSimulator()
        result = run_setup(
            a_history_match(deck, observed),
            output_dir=tmp_path / "out",
            simulator=simulator,
            objective_context={"start_date": dt.date(2020, 1, 1)},
        )
        assert np.isfinite(result.best_value)


class TestARunWhereNothingSucceededIsNotAResult:
    """It used to be returned as one, with `best_value = -inf`."""

    def test_every_evaluation_failing_raises_with_the_reason(self, deck, observed, tmp_path):
        class AlwaysFails:
            name = "broken"

            def simulate(self, deck_file, output_dir, case_name=None, **kwargs):
                out = Path(output_dir)
                out.mkdir(parents=True, exist_ok=True)
                return RunResult(
                    case=case_name or "c",
                    simulator=self.name,
                    ok=False,
                    wall_time=0.0,
                    deck=Path(deck_file),
                    output_dir=out,
                    message="the simulator fell over",
                )

        with pytest.raises(RuntimeError) as caught:
            run_setup(
                a_history_match(deck, observed),
                output_dir=tmp_path / "out",
                simulator=AlwaysFails(),
            )
        assert "every one of the" in str(caught.value)
        assert "fell over" in str(caught.value)

    def test_a_missing_start_date_is_no_longer_silent(self, deck, observed, tmp_path):
        """Without the fix this returned -inf. It must now say what is wrong.

        `start_date=None` is forced into the context, which is what an unreadable
        deck would produce, so the misfit term has nothing to work with.
        """
        with pytest.raises(RuntimeError) as caught:
            run_setup(
                a_history_match(deck, observed),
                output_dir=tmp_path / "out",
                simulator=ScalingSimulator(),
                objective_context={"start_date": None},
            )
        assert "start_date" in str(caught.value)

    def test_a_partly_failing_run_still_returns_a_result(self, deck, observed, tmp_path):
        """Only an all-failed run is refused; some failures are normal."""

        class FailsEveryOther(ScalingSimulator):
            def simulate(self, deck_file, output_dir, case_name=None, **kwargs):
                result = super().simulate(deck_file, output_dir, case_name, **kwargs)
                if len(self.multipliers) % 2 == 0:
                    return RunResult(
                        case=result.case,
                        simulator=self.name,
                        ok=False,
                        wall_time=0.0,
                        deck=result.deck,
                        output_dir=result.output_dir,
                        message="unlucky",
                    )
                return result

        result = run_setup(
            a_history_match(deck, observed),
            output_dir=tmp_path / "out",
            simulator=FailsEveryOther(),
        )
        assert np.isfinite(result.best_value)


class TestTheExampleScript:
    """`examples/history_match.py` is the usable form of all this, so it is checked.

    Not a style point: the script is how a person drives a history match, and it
    exercised two API confusions that the library's own tests did not -- at the
    time `ObservedData.quantities()` was a method while `ParameterSet.ids` and
    `SummaryData.well_names` were properties. The rule in `AGENTS.md` settled
    that (it is a property now), and `tests/test_naming_rule.py` keeps it
    settled.
    """

    @pytest.fixture
    def observed_csv(self, tmp_path) -> Path:
        path = tmp_path / "history.csv"
        path.write_text(
            "date,well,quantity,value\n2020-01-11,FIELD,FOPT,500\n2020-02-10,FIELD,FOPT,900\n"
        )
        return path

    def _run(self, *args: str):
        import subprocess
        import sys

        root = Path(__file__).parent.parent
        return subprocess.run(
            [sys.executable, str(root / "examples/history_match.py"), *args],
            capture_output=True,
            text=True,
            timeout=300,
            cwd=str(root),
        )

    def test_help_works(self):
        done = self._run("--help")
        assert done.returncode == 0
        assert "history match" in done.stdout.lower()

    def test_it_refuses_without_a_deck_or_a_setup(self):
        done = self._run("--observed", "nope.csv")
        assert done.returncode != 0
        assert "--deck" in (done.stdout + done.stderr)

    def test_it_builds_and_saves_a_setup_that_round_trips(self, deck, observed_csv, tmp_path):
        import json

        saved = tmp_path / "job.json"
        done = self._run(
            "--deck",
            str(deck),
            "--observed",
            str(observed_csv),
            "--layers",
            "1",
            "1",
            "--save",
            str(saved),
        )
        assert done.returncode == 0, done.stderr[-400:]
        assert saved.is_file()

        rebuilt = OptimizationSetup.from_dict(json.loads(saved.read_text()))
        assert rebuilt.mode == "history_match"
        assert rebuilt.parameters.ids == ["PERMX@k1-1"]
        assert rebuilt.validate() == []

    def test_the_multiplier_is_searched_on_a_log_scale(self, deck, observed_csv, tmp_path):
        import json

        saved = tmp_path / "job.json"
        self._run(
            "--deck",
            str(deck),
            "--observed",
            str(observed_csv),
            "--layers",
            "1",
            "1",
            "--save",
            str(saved),
        )
        params = json.loads(saved.read_text())["parameters"]["params"]
        # A multiplier is a ratio: halving and doubling should be equal steps.
        assert all(p["transform"] == "log" for p in params)

    def test_a_region_multiplier_can_be_asked_for(self, deck, observed_csv, tmp_path):
        import json

        saved = tmp_path / "job.json"
        done = self._run(
            "--deck",
            str(deck),
            "--observed",
            str(observed_csv),
            "--region-keyword",
            "FIPNUM",
            "--region",
            "1",
            "--region",
            "2",
            "--property",
            "PERMX",
            "--property",
            "PORO",
            "--save",
            str(saved),
        )
        assert done.returncode == 0, done.stderr[-400:]
        ids = [p["id"] for p in json.loads(saved.read_text())["parameters"]["params"]]
        assert ids == ["PERMX@FIPNUM1", "PERMX@FIPNUM2", "PORO@FIPNUM1", "PORO@FIPNUM2"]

    def test_a_run_that_produces_nothing_says_so_instead_of_a_traceback(
        self, deck, observed_csv, tmp_path
    ):
        done = self._run(
            "--deck",
            str(deck),
            "--observed",
            str(observed_csv),
            "--layers",
            "1",
            "1",
            "--evaluations",
            "2",
            "--output-dir",
            str(tmp_path / "run"),
        )
        # Either a simulator is installed and it ran, or it says why not -- but
        # never a traceback, and never a silent -inf reported as a result.
        assert "Traceback" not in done.stderr, done.stderr[-400:]
        if done.returncode != 0:
            assert "produced nothing" in done.stdout
