"""`DeckCase` and `run_setup`: running a declarative setup against a real deck.

These use the small water-oil decks `runsim.adapters.testcases` writes, so the
edits are checked against real deck text rather than a mock. No simulator runs.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from runsim.optimize import DeckCase
from runsim.optimize.parameters import ParameterSet, ParameterSpec


def test_editing_a_deck_needs_no_extra():
    """The deck editor is part of runsim and uses numpy only: a bare install can build a DeckCase.

    ``None`` in ``sys.modules`` makes an import fail as if the package were not installed.
    """
    code = (
        "import sys\n"
        "for name in ('resfo', 'scipy', 'pydantic'):\n"
        "    sys.modules[name] = None\n"
        "import runsim.adapters.optimize_edit\n"
        "from runsim.optimize import DeckCase\n"
        "print('ok')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


@pytest.fixture
def deck(tmp_path) -> Path:
    """A water-oil deck with one water injector (INJ) and one producer (PROD)."""
    from runsim.adapters import testcases

    return testcases.write(tmp_path / "base", name="WO")


def rate_param(well="INJ", period=0, initial=100.0, **kw) -> ParameterSpec:
    return ParameterSpec(
        id=f"{well}@p{period}",
        kind="rate",
        target={"well": well, "period": period},
        lower=kw.pop("lower", 10.0),
        upper=kw.pop("upper", 500.0),
        initial=initial,
        **kw,
    )


def mult_param(prop="PERMX", initial=1.0, **target) -> ParameterSpec:
    return ParameterSpec(
        id=f"{prop}@m",
        kind="multiplier",
        target={"prop": prop, "mode": "multiply", **target},
        lower=0.1,
        upper=10.0,
        initial=initial,
    )


class TestItSatisfiesTheCaseProtocol:
    def test_it_is_accepted_as_a_caselike(self, deck):
        # Structural: OptimizationProblem never imports DeckCase, it just uses it.
        case = DeckCase(deck, ParameterSet([rate_param()]), name="job")
        assert case.name == "job"
        assert hasattr(case, "control_spec") and hasattr(case, "apply_controls")

    def test_the_control_spec_comes_from_the_parameter_set(self, deck):
        params = ParameterSet([rate_param(initial=100.0), rate_param(period=1, initial=200.0)])
        spec = DeckCase(deck, params).control_spec()
        assert list(spec.names) == ["INJ@p0", "INJ@p1"]
        assert spec.initial.tolist() == [100.0, 200.0]
        assert spec.lower.tolist() == [10.0, 10.0]
        assert spec.upper.tolist() == [500.0, 500.0]

    def test_a_total_reaches_the_spec(self, deck):
        params = ParameterSet([rate_param(), rate_param(period=1)], total=300.0, total_mode="max")
        spec = DeckCase(deck, params).control_spec()
        assert spec.total == 300.0
        assert spec.total_mode == "max"


class TestABadSetupIsRefusedBeforeAnythingIsWritten:
    def test_a_missing_deck_is_refused_at_construction(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="no deck at"):
            DeckCase(tmp_path / "nope.DATA", ParameterSet([rate_param()]))

    def test_a_rate_without_a_well_names_the_parameter(self, deck):
        bad = ParameterSpec(
            id="loose", kind="rate", target={"period": 0}, lower=1, upper=2, initial=1
        )
        with pytest.raises(ValueError, match=r"loose: a rate parameter needs target\['well'\]"):
            DeckCase(deck, ParameterSet([bad]))

    def test_a_multiplier_without_a_prop_names_the_parameter(self, deck):
        bad = ParameterSpec(
            id="loose",
            kind="multiplier",
            target={"k_range": [1, 1]},
            lower=0.1,
            upper=2,
            initial=1,
        )
        with pytest.raises(ValueError, match=r"loose: a multiplier parameter needs"):
            DeckCase(deck, ParameterSet([bad]))

    def test_a_multiplier_with_no_region_and_no_layers_is_refused(self, deck):
        bad = ParameterSpec(
            id="loose",
            kind="multiplier",
            target={"prop": "PERMX"},
            lower=0.1,
            upper=2,
            initial=1,
        )
        with pytest.raises(ValueError, match="k_range"):
            DeckCase(deck, ParameterSet([bad]))


class TestItWritesADeckThatDiffersWithTheControls:
    def test_the_written_deck_is_a_file_under_the_output_dir(self, deck, tmp_path):
        case = DeckCase(deck, ParameterSet([rate_param()]))
        out = tmp_path / "cand0"
        written = case.apply_controls(np.array([150.0]), output_dir=out)
        assert written.is_file()
        assert written.parent == out
        assert written.name == deck.name

    def test_the_original_deck_is_never_touched(self, deck, tmp_path):
        before = deck.read_bytes()
        case = DeckCase(deck, ParameterSet([rate_param()]))
        case.apply_controls(np.array([480.0]), output_dir=tmp_path / "c")
        assert deck.read_bytes() == before

    def test_two_different_controls_give_two_different_decks(self, deck, tmp_path):
        case = DeckCase(deck, ParameterSet([rate_param()]))
        low = case.apply_controls(np.array([20.0]), output_dir=tmp_path / "lo").read_text()
        high = case.apply_controls(np.array([480.0]), output_dir=tmp_path / "hi").read_text()
        assert low != high, "the controls did not reach the deck"

    def test_the_rate_itself_appears_in_the_deck(self, deck, tmp_path):
        case = DeckCase(deck, ParameterSet([rate_param()]))
        text = case.apply_controls(np.array([137.0]), output_dir=tmp_path / "c").read_text()
        assert "137" in text
        assert "WCONINJE" in text

    def test_the_injector_is_put_on_rate_control(self, deck, tmp_path):
        case = DeckCase(deck, ParameterSet([rate_param()]))
        case.apply_controls(np.array([137.0]), output_dir=tmp_path / "c")
        assert case.notes, "apply_rates reported nothing about what it changed"

    def test_a_log_transform_is_undone_before_the_deck_sees_it(self, deck, tmp_path):
        # The search works on log(rate); the deck must get the rate.
        param = rate_param(lower=10.0, upper=500.0, initial=100.0, transform="log")
        case = DeckCase(deck, ParameterSet([param]))
        text = case.apply_controls(
            np.array([np.log(250.0)]), output_dir=tmp_path / "c"
        ).read_text()
        assert "250" in text
        assert str(np.log(250.0))[:6] not in text


class TestMultipliers:
    def test_a_layer_multiplier_is_written(self, deck, tmp_path):
        case = DeckCase(deck, ParameterSet([mult_param(k_range=[1, 2])]))
        text = case.apply_controls(np.array([3.0]), output_dir=tmp_path / "c").read_text()
        assert "MULTIPLY" in text.upper() or "PERMX" in text.upper()
        assert case.notes

    def test_rates_and_multipliers_together(self, deck, tmp_path):
        params = ParameterSet([rate_param(), mult_param(k_range=[1, 1])])
        case = DeckCase(deck, params)
        text = case.apply_controls(np.array([222.0, 4.0]), output_dir=tmp_path / "c").read_text()
        assert "222" in text
        assert len(case.notes) >= 2


class TestIncludesSurviveTheMove:
    def test_a_relative_include_becomes_absolute(self, tmp_path):
        """A candidate deck lives elsewhere and cannot resolve a relative INCLUDE."""
        from runsim.adapters import testcases

        base = tmp_path / "base"
        deck = testcases.write(base, name="WO")

        # Put a keyword in an include next to the deck, referenced relatively.
        (base / "EXTRA.INC").write_text("-- extra\n")
        text = deck.read_text()
        deck.write_text(text.replace("RUNSPEC", "RUNSPEC\n\nINCLUDE\n  'EXTRA.INC' /\n", 1))

        case = DeckCase(deck, ParameterSet([rate_param()]))
        written = case.apply_controls(np.array([100.0]), output_dir=tmp_path / "cand")
        out = written.read_text()
        assert "'EXTRA.INC'" not in out, "the relative include was left relative"
        assert str(base / "EXTRA.INC") in out

    def test_an_include_that_does_not_exist_is_left_alone(self, tmp_path):
        from runsim.adapters import testcases

        base = tmp_path / "base"
        deck = testcases.write(base, name="WO")
        text = deck.read_text()
        deck.write_text(text.replace("RUNSPEC", "RUNSPEC\n\nINCLUDE\n  'GONE.INC' /\n", 1))

        case = DeckCase(deck, ParameterSet([rate_param()]))
        out = case.apply_controls(np.array([100.0]), output_dir=tmp_path / "c").read_text()
        # A deck that was already broken is not made to look different.
        assert "'GONE.INC'" in out


# ── run_setup: the whole chain, from JSON to a result ────────────────────────


class DeckReadingSimulator:
    """A stand-in that reads the deck text, so the whole chain is exercised.

    `FunctionSimulator` reads a JSON control vector; this reads the **deck**,
    which is the point: it proves the controls reached the deck as deck text and
    came back as an objective value.
    """

    name = "deck-reading"

    def __init__(self):
        self.rates: list[float] = []

    def simulate(self, deck_file, output_dir, case_name=None, **kwargs):
        import re

        from runsim.io.results import RunResult
        from runsim.io.summary import SummaryData

        text = Path(deck_file).read_text()
        # The rate the deck actually carries, from the WCONINJE record.
        # 'INJ' 'WATER' 'OPEN' 'RATE' <rate> 1* <bhp> /
        found = re.search(r"'?INJ'?\s+'?\w+'?\s+'?\w+'?\s+'?RATE'?\s+([0-9.eE+-]+)", text)
        rate = float(found.group(1)) if found else 0.0
        self.rates.append(rate)

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        days = np.array([0.0, 100.0])
        # A deliberate optimum at 300: the objective peaks there and falls away.
        value = 1000.0 - (rate - 300.0) ** 2 / 100.0
        summary = SummaryData(days, {"FOPT": np.array([0.0, value])}, {}, source=self.name)
        return RunResult(
            case=case_name or "case",
            simulator=self.name,
            ok=True,
            wall_time=0.0,
            deck=Path(deck_file),
            output_dir=out,
            _summary=summary,
        )


def a_setup(deck, **changes):
    from runsim.optimize import OptimizationSetup
    from runsim.optimize.terms import NpvTerm, WeightedObjective

    base = dict(
        name="job",
        mode="production",
        simulator="opm-flow",
        deck=str(deck),
        parameters=ParameterSet([rate_param(initial=100.0, lower=50.0, upper=500.0)]),
        # validate() requires a *maximised* term for a production run -- it is how
        # the setup says what the search is for. An NPV term is one way; see
        # TestAProductionSetupNeedsADirectionNotAnNpvTerm for a formula-only one.
        # FOPT drives it, and the stand-in simulator puts the optimum at 300.
        objective=WeightedObjective([(1.0, NpvTerm(id="npv", oil_price=1.0))]),
        optimiser={"name": "scipy-powell", "options": {}},
        budget={"max_evaluations": 12},
        seed=1,
    )
    base.update(changes)
    return OptimizationSetup(**base)


class TestRunSetup:
    def test_an_invalid_setup_is_refused_before_a_single_simulation(self, deck, tmp_path):
        from runsim.optimize import run_setup

        setup = a_setup(deck, optimiser={"name": "no-such-optimiser", "options": {}})
        simulator = DeckReadingSimulator()
        with pytest.raises(ValueError, match="does not validate"):
            run_setup(setup, output_dir=tmp_path / "out", simulator=simulator)
        assert simulator.rates == [], "a simulation was started despite the refusal"

    def test_a_setup_that_came_from_json_can_be_run(self, deck, tmp_path):
        """The whole point of the item: JSON in, optimisation out."""
        import json

        from runsim.optimize import OptimizationSetup, run_setup

        text = json.dumps(a_setup(deck).to_dict())
        setup = OptimizationSetup.from_dict(json.loads(text))

        simulator = DeckReadingSimulator()
        result = run_setup(setup, output_dir=tmp_path / "out", simulator=simulator)

        assert simulator.rates, "no simulation ran"
        assert result.n_evaluations >= 1
        # The rates the decks carried are the physical rates, inside the bounds.
        assert all(50.0 <= r <= 500.0 for r in simulator.rates), simulator.rates

    def test_the_search_improves_the_objective(self, deck, tmp_path):
        from runsim.optimize import run_setup

        simulator = DeckReadingSimulator()
        result = run_setup(a_setup(deck), output_dir=tmp_path / "out", simulator=simulator)
        assert result.best_value >= result.baseline_value

    def test_the_controls_really_reached_the_deck(self, deck, tmp_path):
        from runsim.optimize import run_setup

        simulator = DeckReadingSimulator()
        run_setup(a_setup(deck), output_dir=tmp_path / "out", simulator=simulator)
        # More than one distinct rate: the deck changed between candidates.
        assert len(set(simulator.rates)) > 1, f"every deck had the same rate: {simulator.rates}"


class TestBackendOptionsAreFiltered:
    """The backends do not share a constructor, so the budget must be adapted.

    And what is dropped has to be *said*. The docstring promised that; nothing
    did it, so `ensemble` and `pet` reported a budget they never enforced.
    """

    BOTH = {"max_evaluations", "seed"}

    def test_a_backend_that_takes_neither_still_builds(self):
        from runsim.optimize.deckcase import _accepted

        kept, dropped = _accepted("ensemble", {"max_evaluations": 10, "seed": 3}, added=self.BOTH)
        # ensemble takes seed but not max_evaluations.
        assert "seed" in kept
        assert "max_evaluations" not in kept
        assert dropped == ["max_evaluations"], "the dropped budget was not reported"

    def test_a_backend_that_takes_both_keeps_both(self):
        from runsim.optimize.deckcase import _accepted

        kept, dropped = _accepted("pymoo-ga", {"max_evaluations": 10, "seed": 3}, added=self.BOTH)
        assert kept == {"max_evaluations": 10, "seed": 3}
        assert dropped == []

    def test_scipy_keeps_the_budget_and_drops_the_seed(self):
        from runsim.optimize.deckcase import _accepted

        kept, dropped = _accepted(
            "scipy-powell", {"max_evaluations": 10, "seed": 3}, added=self.BOTH
        )
        assert kept == {"max_evaluations": 10}
        assert dropped == ["seed"]

    def test_an_option_the_caller_asked_for_is_not_silently_dropped(self):
        from runsim.optimize.deckcase import _accepted

        # Anything the caller set must reach the backend, or raise.
        with pytest.raises(TypeError):
            _accepted("scipy-powell", {"not_a_real_option": 1}, added=self.BOTH)

    def test_a_budget_the_caller_set_by_name_is_kept_and_refused_not_dropped(self):
        """`added` is the whole licence to drop: an explicit option raises instead.

        Asking `ensemble` for `max_evaluations` by name used to be answered by
        dropping it, so the caller's own words were discarded in silence.
        """
        from runsim.optimize.deckcase import _accepted

        with pytest.raises(TypeError):
            _accepted("ensemble", {"max_evaluations": 10}, added=set())

    def test_run_setup_warns_and_records_what_it_dropped(self, deck, tmp_path):
        """The report reaches the caller: a warning, and the result's own record."""
        from runsim.optimize import run_setup

        setup = a_setup(
            deck,
            optimiser={"name": "ensemble", "options": {"max_iterations": 1, "ensemble_size": 4}},
        )
        with pytest.warns(UserWarning, match="max_evaluations"):
            result = run_setup(
                setup, output_dir=tmp_path / "out", simulator=DeckReadingSimulator()
            )

        assert result.extra["dropped_options"] == ["max_evaluations"]


class TestTheBudgetIsHonoured:
    """`budget` is part of the setup, so it must actually reach the optimiser."""

    def test_a_small_budget_runs_fewer_simulations_than_a_large_one(self, deck, tmp_path):
        from runsim.optimize import run_setup

        counts = {}
        for label, budget in (("small", 4), ("large", 30)):
            simulator = DeckReadingSimulator()
            run_setup(
                a_setup(deck, budget={"max_evaluations": budget}),
                output_dir=tmp_path / label,
                simulator=simulator,
            )
            counts[label] = len(simulator.rates)

        assert counts["small"] < counts["large"], counts

    def test_a_small_budget_is_not_wildly_overrun(self, deck, tmp_path):
        from runsim.optimize import run_setup

        simulator = DeckReadingSimulator()
        run_setup(
            a_setup(deck, budget={"max_evaluations": 5}),
            output_dir=tmp_path / "out",
            simulator=simulator,
        )
        # A population-based search finishes its generation, so some overshoot is
        # expected; an order of magnitude is not.
        assert len(simulator.rates) <= 15, len(simulator.rates)


class TestNotesBelongToTheCandidateNotTheCase:
    """`notes` is per candidate, but one `DeckCase` serves every candidate.

    `apply_controls` wrote `self.notes`, and a `ThreadRunner` with
    `concurrency > 1` runs several candidates on that one case at once -- so the
    notes a caller read could describe a different candidate's deck. They are
    thread-local now: each thread sees what it wrote, and nothing else.
    """

    def a_case(self, deck):
        return DeckCase(deck, ParameterSet([rate_param()]))

    def test_a_thread_that_wrote_nothing_sees_no_notes(self, deck, tmp_path):
        import threading

        case = self.a_case(deck)
        case.apply_controls(np.array([0.3]), output_dir=tmp_path / "mine")
        assert case.notes, "the writing thread lost its own notes"

        seen: list[list[str]] = []
        watcher = threading.Thread(target=lambda: seen.append(case.notes))
        watcher.start()
        watcher.join(timeout=10)

        assert seen == [[]], f"another thread's notes leaked into this one: {seen}"

    def test_two_threads_writing_at_once_keep_separate_notes(self, deck, tmp_path):
        import threading

        case = self.a_case(deck)
        ready = threading.Barrier(2, timeout=30)
        seen: dict[str, list[str]] = {}

        def write(label: str, value: float) -> None:
            case.apply_controls(np.array([value]), output_dir=tmp_path / label)
            ready.wait()  # both have written before either reads
            seen[label] = case.notes

        threads = [
            threading.Thread(target=write, args=(label, value))
            for label, value in (("a", 0.1), ("b", 0.9))
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)

        assert set(seen) == {"a", "b"}, "a thread did not finish"
        assert seen["a"] and seen["b"]
        # The notes happen to read the same for both candidates, so identity is
        # the discriminator: one shared list would be the same object in both.
        assert seen["a"] is not seen["b"], "both threads read one shared notes list"


class TestAProductionSetupNeedsADirectionNotAnNpvTerm:
    """`validate()` used to demand a term of kind `npv` for a production run.

    That refused every objective which says "more of this is better" some other
    way -- oil recovery as `FOPT` final, or stored CO2 as a formula over `FGIT`,
    both of which are formula terms with `sense="max"` and no NPV anywhere. It
    also refused runsim's **own** SPE11-A case, whose `default_objective()` is a
    single region term with `sense="max"`: a rule the repository's own benchmark
    cannot satisfy is the rule that is wrong.

    What a production run actually needs is a direction. `score()` has always
    been sense-driven, so the check reads the sense now.
    """

    @staticmethod
    def _oil_recovery():
        """The web app's "oil recovery": one formula term, FOPT final, maximised."""
        from runsim.optimize.terms import FormulaTerm, WeightedObjective

        return WeightedObjective(
            [
                (
                    1.0,
                    FormulaTerm(
                        id="recovery",
                        expression="fopt",
                        series={"fopt": ("FOPT", None)},
                        reduce="final",
                        sense="max",
                    ),
                )
            ]
        )

    def test_a_formula_only_production_setup_validates(self, deck):
        assert a_setup(deck, objective=self._oil_recovery()).validate() == []

    def test_a_region_term_production_setup_validates(self, deck):
        """SPE11-A's own objective shape: a region term, maximised, no NPV."""
        from runsim.optimize.terms import RegionTerm, WeightedObjective

        objective = WeightedObjective(
            [(1.0, RegionTerm(id="stored", keywords=("RGMDS",), regions=("2", "5"), sense="max"))]
        )
        assert a_setup(deck, objective=objective).validate() == []

    def test_runsim_own_spe11a_objective_validates(self, deck):
        """The claim in this class's docstring, pinned against the real case.

        If `Spe11aCase.default_objective()` ever stops validating as a production
        setup, runsim refuses its own benchmark again and this fails."""
        from runsim.cases.spe11a import Spe11aCase

        assert a_setup(deck, objective=Spe11aCase().default_objective()).validate() == []

    def test_a_minimised_formula_alone_is_still_refused(self, deck):
        """The rule still bites: nothing here says what the search is *for*."""
        from runsim.optimize.terms import FormulaTerm, WeightedObjective

        objective = WeightedObjective(
            [
                (
                    1.0,
                    FormulaTerm(
                        id="water",
                        expression="fwpt",
                        series={"fwpt": ("FWPT", None)},
                        reduce="final",
                        sense="min",
                    ),
                )
            ]
        )
        problems = a_setup(deck, objective=objective).validate()
        assert any("maximised" in p for p in problems), problems

    def test_a_penalty_only_production_setup_is_still_refused(self, deck):
        from runsim.optimize.terms import PenaltyTerm, WeightedObjective

        objective = WeightedObjective(
            [(1.0, PenaltyTerm("cap", "FPR", 300.0, kind="upper", scale=10.0))]
        )
        problems = a_setup(deck, objective=objective).validate()
        assert any("maximised" in p for p in problems), problems

    def test_a_formula_only_production_setup_runs_and_improves(self, deck, tmp_path):
        """Validating is not enough -- the thing the app saves has to actually run."""
        from runsim.optimize import run_setup

        setup = a_setup(deck, objective=self._oil_recovery())
        simulator = DeckReadingSimulator()
        result = run_setup(setup, output_dir=tmp_path / "out", simulator=simulator)

        assert simulator.rates, "no simulation was run"
        assert result.n_evaluations >= 2
        # The stand-in puts the FOPT optimum at a rate of 300, and the formula is
        # FOPT itself, so the search must move towards it and end up better than
        # the baseline it started from.
        assert result.best_value > result.baseline_value
        assert result.best_controls[0] == pytest.approx(300.0, abs=25.0)

    def test_the_formula_only_setup_survives_a_json_round_trip(self, deck):
        """The app stores these as JSON, so the sense has to survive it."""
        import json

        from runsim.optimize import OptimizationSetup

        setup = a_setup(deck, objective=self._oil_recovery())
        rebuilt = OptimizationSetup.from_dict(json.loads(json.dumps(setup.to_dict())))
        assert rebuilt.validate() == []
        assert rebuilt.objective.terms[0][1].sense == "max"
