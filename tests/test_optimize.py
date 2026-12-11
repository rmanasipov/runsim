"""Tests for the optimization interface.

The backends are exercised against a stub case and a stub simulator, so the
search logic is tested without running a reservoir simulation.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from runsim.io.results import RunResult
from runsim.io.summary import SummaryData
from runsim.optimize import (
    OPTIMIZERS,
    CO2StorageNPV,
    ControlSpec,
    NetStoredCO2,
    NPVOilWater,
    OptimizationProblem,
    discount_factors,
    make_optimizer,
)

# ── Stubs ────────────────────────────────────────────────────────────────


class QuadraticCase:
    """A case whose 'simulation' has a known optimum at ``target``.

    ``apply_controls`` writes the controls to a file the stub simulator reads
    back, which exercises the same deck-on-disk path a real case uses.
    """

    name = "quadratic"
    family = "test"

    def __init__(self, target=(3.0, 7.0)):
        self.target = np.asarray(target, dtype=float)

    def control_spec(self, *, total=None, **_):
        return ControlSpec(
            names=["a", "b"],
            initial=np.array([1.0, 1.0]),
            lower=np.array([0.0, 0.0]),
            upper=np.array([10.0, 10.0]),
            unit="-",
            total=total,
        )

    def apply_controls(self, controls, *, output_dir, **_):
        deck = Path(output_dir) / "CASE.DATA"
        deck.parent.mkdir(parents=True, exist_ok=True)
        deck.write_text(" ".join(str(v) for v in np.asarray(controls, dtype=float)))
        return deck

    def default_objective(self, **_):
        return NPVOilWater()


class StubSimulator:
    """Reads the controls back out of the deck and fakes a summary."""

    name = "stub"

    def __init__(self, target, fail_on=None):
        self.target = np.asarray(target, dtype=float)
        self.fail_on = fail_on  # controls close to this value "crash"
        self.calls = 0

    def simulate(self, deck, output_dir, *, case_name=None, **_):
        self.calls += 1
        controls = np.array([float(v) for v in Path(deck).read_text().split()])
        ok = self.fail_on is None or not np.allclose(controls, self.fail_on, atol=1e-6)

        # A concave paraboloid, peaking at target: FOPT encodes the score.
        score = 100.0 - float(np.sum((controls - self.target) ** 2))
        summary = SummaryData(
            days=np.array([0.0, 365.25]),
            field={"FOPT": np.array([0.0, score / NPVOilWater().oil_price * 1e6])},
            wells={},
            source="stub",
        )
        return RunResult(
            case=case_name or "stub",
            simulator=self.name,
            ok=ok,
            wall_time=0.001,
            deck=Path(deck),
            output_dir=Path(output_dir),
            message="" if ok else "stub failure",
            _summary=summary if ok else None,
        )


@pytest.fixture
def problem(tmp_path):
    case = QuadraticCase()
    return OptimizationProblem(
        case,
        StubSimulator(case.target),
        case.default_objective(),
        output_dir=tmp_path / "opt",
    )


# ── ControlSpec ──────────────────────────────────────────────────────────


class TestControlSpec:
    def test_rejects_mismatched_lengths(self):
        with pytest.raises(ValueError, match="lower"):
            ControlSpec(
                names=["a", "b"],
                initial=np.ones(2),
                lower=np.zeros(3),
                upper=np.ones(2),
            )

    def test_rejects_inverted_bounds(self):
        with pytest.raises(ValueError, match="exceeds upper"):
            ControlSpec(names=["a"], initial=np.ones(1), lower=np.ones(1), upper=np.zeros(1))

    def test_scale_round_trip(self):
        spec = ControlSpec(
            names=["a", "b"],
            initial=np.array([2.0, 8.0]),
            lower=np.array([0.0, 4.0]),
            upper=np.array([10.0, 12.0]),
        )
        np.testing.assert_allclose(spec.unscale(spec.scale(spec.initial)), spec.initial)
        np.testing.assert_allclose(spec.scale(spec.lower), [0.0, 0.0])
        np.testing.assert_allclose(spec.scale(spec.upper), [1.0, 1.0])

    def test_clip_projects_onto_the_box(self):
        spec = ControlSpec(
            names=["a"], initial=np.ones(1), lower=np.zeros(1), upper=np.full(1, 5.0)
        )
        assert spec.clip(np.array([9.0]))[0] == 5.0
        assert spec.clip(np.array([-3.0]))[0] == 0.0

    def test_enforce_total_holds_the_sum(self):
        spec = ControlSpec(
            names=["a", "b", "c"],
            initial=np.full(3, 10.0),
            lower=np.zeros(3),
            upper=np.full(3, 100.0),
            total=30.0,
        )
        result = spec.enforce_total(np.array([5.0, 20.0, 35.0]))
        assert result.sum() == pytest.approx(30.0)
        # Proportions are preserved when nothing hits a bound.
        assert result[2] > result[1] > result[0]

    def test_enforce_total_respects_bounds(self):
        spec = ControlSpec(
            names=["a", "b"],
            initial=np.full(2, 10.0),
            lower=np.array([8.0, 0.0]),
            upper=np.array([100.0, 100.0]),
            total=20.0,
        )
        result = spec.enforce_total(np.array([1.0, 100.0]))
        assert result[0] >= 8.0

    def test_enforce_total_per_group(self):
        spec = ControlSpec(
            names=["a1", "a2", "b1", "b2"],
            initial=np.full(4, 5.0),
            lower=np.zeros(4),
            upper=np.full(4, 50.0),
            total=10.0,
            groups=[[0, 1], [2, 3]],
        )
        result = spec.enforce_total(np.array([1.0, 3.0, 20.0, 20.0]))
        assert result[:2].sum() == pytest.approx(10.0)
        assert result[2:].sum() == pytest.approx(10.0)

    def test_no_total_means_clip_only(self):
        spec = ControlSpec(
            names=["a"], initial=np.ones(1), lower=np.zeros(1), upper=np.full(1, 5.0)
        )
        assert spec.enforce_total(np.array([3.0]))[0] == 3.0

    def test_describe_mentions_every_control(self):
        spec = ControlSpec(
            names=["INJ1", "INJ2"],
            initial=np.ones(2),
            lower=np.zeros(2),
            upper=np.full(2, 2.0),
        )
        text = spec.describe()
        assert "INJ1" in text and "INJ2" in text and "TOTAL" in text


# ── Objectives ───────────────────────────────────────────────────────────


class TestObjectives:
    def test_discount_factors_decrease_with_time(self):
        factors = discount_factors(np.array([0.0, 365.25, 730.5]), 0.1)
        np.testing.assert_allclose(factors, [1.0, 1 / 1.1, 1 / 1.21], rtol=1e-9)

    def test_zero_discount_is_unity(self):
        np.testing.assert_allclose(discount_factors(np.array([0.0, 1000.0]), 0.0), [1.0, 1.0])

    def test_npv_oil_water_rewards_oil_and_penalises_water(self):
        objective = NPVOilWater(discount_rate=0.0, scale=1.0)
        summary = SummaryData(
            days=np.array([0.0, 365.25]),
            field={
                "FOPT": np.array([0.0, 100.0]),
                "FWPT": np.array([0.0, 10.0]),
                "FWIT": np.array([0.0, 20.0]),
            },
            wells={},
        )
        expected = 100 * 283.05 - 10 * 37.74 - 20 * 12.58
        assert objective(summary) == pytest.approx(expected)

    def test_npv_discounting_prefers_early_production(self):
        objective = NPVOilWater(discount_rate=0.5, scale=1.0)
        early = SummaryData(
            days=np.array([365.25, 730.5]),
            field={"FOPT": np.array([100.0, 100.0])},
            wells={},
        )
        late = SummaryData(
            days=np.array([365.25, 730.5]),
            field={"FOPT": np.array([0.0, 100.0])},
            wells={},
        )
        assert objective(early) > objective(late)

    def test_npv_breakdown_sums_to_the_total(self):
        objective = NPVOilWater()
        summary = SummaryData(
            days=np.array([0.0, 365.25]),
            field={
                "FOPT": np.array([0.0, 1000.0]),
                "FWPT": np.array([0.0, 500.0]),
                "FWIT": np.array([0.0, 900.0]),
            },
            wells={},
        )
        breakdown = objective.breakdown(summary)
        assert breakdown["NPV"] == pytest.approx(objective(summary))

    def test_an_individually_missing_term_contributes_zero(self):
        """A term the simulator did not report drops out; the rest still counts.

        This is the safe half of the missing-keyword question: as long as *some*
        expected keyword is present the run was evaluated, so an absent
        component genuinely contributed nothing. The unsafe half -- nothing at
        all reported -- is covered by TestMissingKeywordsFailLoudly.
        """
        objective = NPVOilWater(discount_rate=0.0, scale=1.0)
        summary = SummaryData(
            days=np.array([0.0, 365.25]),
            field={"FOPT": np.array([0.0, 100.0])},  # no water reported
            wells={},
        )
        assert objective(summary) == pytest.approx(100 * objective.oil_price)

    def test_co2_storage_npv_rewards_retained_co2(self):
        objective = CO2StorageNPV(discount_rate=0.0, scale=1.0, recycled_penalty=0.0)
        # 1e9 sm3 at 1.87 kg/sm3 is 1.87 Mt.
        summary = SummaryData(
            days=np.array([0.0, 365.25]),
            field={"FGIT": np.array([0.0, 1.0e9])},
            wells={},
        )
        tonnes = 1.0e9 * 1.87 / 1000.0
        expected = tonnes * (objective.carbon_price - objective.injection_cost)
        assert objective(summary) == pytest.approx(expected)

    def test_co2_storage_npv_prefers_early_injection(self):
        objective = CO2StorageNPV(discount_rate=0.3, scale=1.0)
        early = SummaryData(
            days=np.array([365.25, 730.5]),
            field={"FGIT": np.array([1.0e9, 1.0e9])},
            wells={},
        )
        late = SummaryData(
            days=np.array([365.25, 730.5]),
            field={"FGIT": np.array([0.0, 1.0e9])},
            wells={},
        )
        assert objective(early) > objective(late)

    def test_co2_storage_breakdown_reports_mass(self):
        objective = CO2StorageNPV()
        summary = SummaryData(
            days=np.array([0.0, 365.25]),
            field={"FGIT": np.array([0.0, 1.0e10])},
            wells={},
        )
        breakdown = objective.breakdown(summary)
        assert breakdown["CO2 stored [Mt]"] == pytest.approx(1.0e10 * 1.87 / 1000.0 / 1e6)

    def test_net_stored_co2_penalises_production(self):
        objective = NetStoredCO2(recycled_penalty=2.5)
        without = SummaryData(days=np.array([1.0]), field={"FGIT": np.array([1.0e9])}, wells={})
        recycled = SummaryData(
            days=np.array([1.0]),
            field={"FGIT": np.array([1.0e9]), "FGPT": np.array([1.0e8])},
            wells={},
        )
        assert objective(recycled) < objective(without)


# ── Problem ──────────────────────────────────────────────────────────────


class TestOptimizationProblem:
    def test_evaluate_records_history(self, problem):
        problem.evaluate(np.array([1.0, 1.0]))
        problem.evaluate(np.array([2.0, 2.0]))
        assert problem.n_evaluations == 2
        assert [e.index for e in problem.history] == [0, 1]

    def test_evaluation_directories_never_collide(self, problem, tmp_path):
        problem.keep_runs = True
        first = problem.evaluate(np.array([1.0, 1.0]), label="same")
        second = problem.evaluate(np.array([2.0, 2.0]), label="same")
        assert first.run.output_dir != second.run.output_dir

    def test_best_picks_the_highest_value(self, problem):
        problem.evaluate(np.array([1.0, 1.0]))
        problem.evaluate(problem.case.target)
        assert problem.best().value == pytest.approx(max(e.value for e in problem.history if e.ok))

    def test_failed_simulation_is_recorded_not_raised(self, tmp_path):
        case = QuadraticCase()
        simulator = StubSimulator(case.target, fail_on=np.array([1.0, 1.0]))
        problem = OptimizationProblem(
            case, simulator, case.default_objective(), output_dir=tmp_path / "opt"
        )
        evaluation = problem.evaluate(np.array([1.0, 1.0]))
        assert not evaluation.ok
        assert evaluation.value == -np.inf
        assert problem.best() is None

    def test_baseline_uses_the_spec_initial(self, problem):
        baseline = problem.baseline()
        np.testing.assert_allclose(baseline.controls, problem.spec.initial)

    def test_simulation_time_accumulates(self, problem):
        problem.evaluate(np.array([1.0, 1.0]))
        problem.evaluate(np.array([2.0, 2.0]))
        assert problem.simulation_time > 0


# ── Backends ─────────────────────────────────────────────────────────────


class TestRegistry:
    @pytest.mark.parametrize("name", OPTIMIZERS)
    def test_every_registered_backend_constructs(self, name):
        """Either the backend builds, or it refuses with the install line.

        nevergrad, optuna, PET and JutulDarcy are optional extras and are not
        installed everywhere. Not being installed is not a failure here --
        refusing without telling the caller how to install it is, because that
        message is the only thing a user or an agent has to act on.
        """
        try:
            assert make_optimizer(name) is not None
        except ImportError as exc:
            assert "pip install" in str(exc) or "install.sh" in str(exc), (
                f"{name} is unavailable and does not say how to install it: {exc}"
            )

    def test_unknown_backend(self):
        with pytest.raises(ValueError, match="Unknown optimizer"):
            make_optimizer("nope")

    def test_pet_rejects_an_unimplemented_update_scheme(self):
        with pytest.raises(ValueError, match="does not implement"):
            make_optimizer("pet", update_scheme="GA")

    def test_adjoint_rejects_a_bad_steps_argument(self):
        with pytest.raises(ValueError, match="steps must be"):
            make_optimizer("adjoint", steps="sometimes")


class TestEnsembleBackend:
    def test_improves_on_the_baseline(self, problem):
        result = make_optimizer("ensemble", max_iterations=6, ensemble_size=6, seed=3).solve(
            problem
        )
        assert result.best_value > result.baseline_value
        assert result.improvement > 0

    def test_moves_towards_the_known_optimum(self, problem):
        result = make_optimizer("ensemble", max_iterations=12, ensemble_size=8, seed=3).solve(
            problem
        )
        start = np.linalg.norm(problem.spec.initial - problem.case.target)
        end = np.linalg.norm(result.best_controls - problem.case.target)
        assert end < start

    def test_respects_the_bounds(self, problem):
        result = make_optimizer("ensemble", max_iterations=6, seed=1).solve(problem)
        assert np.all(result.best_controls >= problem.spec.lower - 1e-9)
        assert np.all(result.best_controls <= problem.spec.upper + 1e-9)

    def test_respects_a_total_constraint(self, tmp_path):
        case = QuadraticCase()
        problem = OptimizationProblem(
            case,
            StubSimulator(case.target),
            case.default_objective(),
            output_dir=tmp_path / "opt",
            spec=case.control_spec(total=6.0),
        )
        result = make_optimizer("ensemble", max_iterations=5, seed=2).solve(problem)
        assert result.best_controls.sum() == pytest.approx(6.0, rel=1e-6)

    def test_reports_a_failed_baseline(self, tmp_path):
        case = QuadraticCase()
        problem = OptimizationProblem(
            case,
            StubSimulator(case.target, fail_on=case.control_spec().initial),
            case.default_objective(),
            output_dir=tmp_path / "opt",
        )
        result = make_optimizer("ensemble", max_iterations=2).solve(problem)
        assert "baseline simulation failed" in result.message

    def test_history_is_monotonic(self, problem):
        result = make_optimizer("ensemble", max_iterations=5, seed=4).solve(problem)
        values = [v for _, v in result.history]
        assert values == sorted(values)


class TestScipyBackend:
    def test_improves_on_the_baseline(self, problem):
        result = make_optimizer("scipy", method="Powell", max_evaluations=60).solve(problem)
        assert result.best_value > result.baseline_value

    def test_honours_the_evaluation_budget(self, problem):
        budget = 15
        make_optimizer("scipy", method="Powell", max_evaluations=budget).solve(problem)
        # One extra for the final re-score of the best point.
        assert problem.n_evaluations <= budget + 2


class TestOptimizationResult:
    def test_improvement_is_relative_to_the_baseline(self, problem):
        result = make_optimizer("ensemble", max_iterations=4, seed=5).solve(problem)
        expected = (result.best_value - result.baseline_value) / abs(result.baseline_value)
        assert result.improvement == pytest.approx(expected)

    def test_summary_text_covers_the_essentials(self, problem):
        result = make_optimizer("ensemble", max_iterations=2, seed=6).solve(problem)
        text = result.summary_text()
        for fragment in ("baseline", "best", "improvement", "evaluations"):
            assert fragment in text


# ── pymoo backend ────────────────────────────────────────────────────────


class TwoGoalSimulator(StubSimulator):
    """Adds a second, conflicting quantity so a Pareto front exists.

    ``FOPT`` peaks at ``target`` while ``FWPT`` -- a cost -- grows with the
    first control, so the two objectives genuinely disagree.
    """

    def simulate(self, deck, output_dir, *, case_name=None, **_):
        run = super().simulate(deck, output_dir, case_name=case_name)
        if not run.ok:
            return run
        controls = np.array([float(v) for v in Path(deck).read_text().split()])
        run.summary().field["FWPT"] = np.array([0.0, controls[0] * 1e4])
        return run


@dataclass(frozen=True)
class LowWater:
    """Maximised, so less produced water scores higher."""

    name: str = "low water"
    unit: str = "-"

    def __call__(self, summary, **_):
        return -float(summary.final("FWPT")) / 1e6


pymoo = pytest.importorskip("pymoo")


class TestPymooBackend:
    @pytest.mark.parametrize(
        "algorithm", ["ga", "de", "pso", "cmaes", "nelder-mead", "pattern-search"]
    )
    def test_every_single_objective_algorithm_finds_the_optimum(self, tmp_path, algorithm):
        case = QuadraticCase()
        problem = OptimizationProblem(
            case,
            StubSimulator(case.target),
            case.default_objective(),
            output_dir=tmp_path / algorithm,
        )
        result = make_optimizer(
            "pymoo", algorithm=algorithm, max_evaluations=60, population_size=10, seed=2
        ).solve(problem)

        # The stub scores 100 at the target, discounted one year at 8%.
        attainable = 100.0 / 1.08
        assert result.best_value > result.baseline_value
        assert result.best_value > 0.98 * attainable, "did not get close to the known optimum"
        # These are stochastic searches on a 60-simulation budget, so allow the
        # coordinates to be loose as long as the objective is essentially there.
        assert np.linalg.norm(result.best_controls - case.target) < 1.0

    def test_honours_the_evaluation_budget(self, problem):
        budget = 20
        make_optimizer("pymoo", algorithm="ga", max_evaluations=budget, population_size=6).solve(
            problem
        )
        # pymoo finishes the generation it is in, so allow one population over.
        assert problem.n_evaluations <= budget + 8

    def test_respects_the_bounds(self, problem):
        result = make_optimizer(
            "pymoo", algorithm="ga", max_evaluations=30, population_size=6
        ).solve(problem)
        assert np.all(result.best_controls >= problem.spec.lower - 1e-9)
        assert np.all(result.best_controls <= problem.spec.upper + 1e-9)

    def test_respects_a_total_constraint(self, tmp_path):
        case = QuadraticCase()
        problem = OptimizationProblem(
            case,
            StubSimulator(case.target),
            case.default_objective(),
            output_dir=tmp_path / "total",
            spec=case.control_spec(total=6.0),
        )
        result = make_optimizer(
            "pymoo", algorithm="ga", max_evaluations=30, population_size=6
        ).solve(problem)
        assert result.best_controls.sum() == pytest.approx(6.0, rel=1e-6)

    def test_seeds_the_population_with_the_base_case(self, problem):
        """The reported optimum must never be worse than the starting point."""
        result = make_optimizer(
            "pymoo", algorithm="ga", max_evaluations=16, population_size=8
        ).solve(problem)
        assert result.best_value >= result.baseline_value

    def test_rejects_an_unknown_algorithm(self):
        with pytest.raises(ValueError, match="Unknown pymoo algorithm"):
            make_optimizer("pymoo", algorithm="simulated-annealing")

    def test_ga_shorthand(self):
        assert make_optimizer("ga").name == "pymoo-ga"

    def test_reports_a_failed_baseline(self, tmp_path):
        case = QuadraticCase()
        problem = OptimizationProblem(
            case,
            StubSimulator(case.target, fail_on=case.control_spec().initial),
            case.default_objective(),
            output_dir=tmp_path / "bad",
        )
        result = make_optimizer("pymoo", max_evaluations=10).solve(problem)
        assert "baseline simulation failed" in result.message

    def test_reports_the_generation_count(self, problem):
        """pymoo 0.6 keeps n_gen on the algorithm; result.n_gen is always None."""
        result = make_optimizer(
            "pymoo", algorithm="ga", max_evaluations=40, population_size=8, seed=2
        ).solve(problem)
        assert result.extra["generations"] > 1


class TestPymooMultiObjective:
    @pytest.fixture
    def result(self, tmp_path):
        case = QuadraticCase()
        problem = OptimizationProblem(
            case,
            TwoGoalSimulator(case.target),
            case.default_objective(),
            output_dir=tmp_path / "mo",
        )
        return make_optimizer(
            "pymoo", objectives=[LowWater()], max_evaluations=48, population_size=10, seed=3
        ).solve(problem)

    def test_several_objectives_switch_to_nsga2(self, result):
        assert result.optimizer == "pymoo-nsga2"

    def test_returns_a_pareto_front(self, result):
        front = result.extra["pareto_objectives"]
        controls = result.extra["pareto_controls"]
        assert front.ndim == 2 and front.shape[1] == 2
        assert len(controls) == len(front)
        assert result.extra["objective_names"] == ["NPV (oil/water)", "low water"]

    def test_the_front_is_non_dominated(self, result):
        """No point may beat another on both objectives at once."""
        front = np.atleast_2d(result.extra["pareto_objectives"])
        for i, a in enumerate(front):
            for j, b in enumerate(front):
                if i == j:
                    continue
                dominated = np.all(b >= a) and np.any(b > a)
                assert not dominated, "front contains a dominated point"

    def test_the_objectives_genuinely_trade_off(self, result):
        front = np.atleast_2d(result.extra["pareto_objectives"])
        if len(front) > 2:
            # Anti-correlated: more NPV costs water score.
            assert np.corrcoef(front[:, 0], front[:, 1])[0, 1] < 0.5

    def test_best_controls_is_best_on_the_primary_objective(self, result):
        front = np.atleast_2d(result.extra["pareto_objectives"])
        assert result.best_value == pytest.approx(front[:, 0].max(), rel=1e-6)

    def test_a_constant_objective_is_called_out(self, tmp_path):
        """A one-point front looks converged but usually means a flat objective."""

        @dataclass(frozen=True)
        class Constant:
            name: str = "constant"
            unit: str = "-"

            def __call__(self, summary, **_):
                return 1.0

        case = QuadraticCase()
        problem = OptimizationProblem(
            case,
            StubSimulator(case.target),
            case.default_objective(),
            output_dir=tmp_path / "degenerate",
        )
        result = make_optimizer(
            "pymoo", objectives=[Constant()], max_evaluations=24, population_size=6, seed=2
        ).solve(problem)

        assert len(np.atleast_2d(result.extra["pareto_objectives"])) == 1
        assert "no trade-off to resolve" in result.message

    def test_extra_objectives_are_recorded_on_every_evaluation(self, tmp_path):
        case = QuadraticCase()
        problem = OptimizationProblem(
            case,
            TwoGoalSimulator(case.target),
            case.default_objective(),
            output_dir=tmp_path / "record",
            extra_objectives=[LowWater()],
        )
        evaluation = problem.evaluate(np.array([2.0, 5.0]))
        assert set(evaluation.values) == {"NPV (oil/water)", "low water"}
        assert problem.objective_names == ["NPV (oil/water)", "low water"]


class TestPeakPressureMargin:
    def test_margin_below_the_limit(self):
        from runsim.optimize import PeakPressureMargin

        summary = SummaryData(
            days=np.array([1.0, 2.0]),
            field={},
            wells={"INJ": {"WBHP": np.array([300.0, 420.0])}},
        )
        assert PeakPressureMargin(limit=500.0)(summary) == pytest.approx(80.0)

    def test_ignores_shut_in_zeros(self):
        from runsim.optimize import PeakPressureMargin

        summary = SummaryData(
            days=np.array([1.0, 2.0, 3.0]),
            field={},
            wells={"INJ": {"WBHP": np.array([300.0, 420.0, 0.0])}},
        )
        assert PeakPressureMargin(limit=500.0)(summary) == pytest.approx(80.0)

    def test_a_series_the_run_does_not_have_fails_loudly(self):
        """It used to score 0.0, which a multi-objective search reads as a constant objective: the
        default watches well INJ, and a deck whose injector is named otherwise got no trade-off."""
        from runsim.optimize import PeakPressureMargin

        summary = SummaryData(
            days=np.array([1.0]),
            field={},
            wells={"I1": {"WBHP": np.array([300.0])}},
        )
        # Not a KeyError: str(KeyError(...)) is the quoted repr, which is what a failed
        # evaluation would show the user.
        with pytest.raises(ValueError, match="WBHP.*INJ"):
            PeakPressureMargin(limit=500.0)(summary)


class TestRetries:
    """A flaky simulation should not end a search that has run for an hour."""

    def test_a_transient_failure_is_retried(self, tmp_path):
        case = QuadraticCase()

        class FlakySimulator(StubSimulator):
            """Fails the first call, succeeds afterwards."""

            def simulate(self, deck, output_dir, *, case_name=None, **_):
                run = super().simulate(deck, output_dir, case_name=case_name)
                if self.calls == 1:
                    run.ok = False
                    run.message = "Error: statfs ...: no such file or directory"
                    run._summary = None
                return run

        problem = OptimizationProblem(
            case,
            FlakySimulator(case.target),
            case.default_objective(),
            output_dir=tmp_path / "flaky",
            retries=1,
        )
        evaluation = problem.evaluate(np.array([1.0, 1.0]))

        assert evaluation.ok, "the retry should have succeeded"
        assert problem.n_evaluations == 1, "a retried attempt must not pollute the history"

    def test_a_real_failure_still_fails(self, tmp_path):
        case = QuadraticCase()
        problem = OptimizationProblem(
            case,
            StubSimulator(case.target, fail_on=np.array([1.0, 1.0])),
            case.default_objective(),
            output_dir=tmp_path / "broken",
            retries=2,
        )
        evaluation = problem.evaluate(np.array([1.0, 1.0]))

        assert not evaluation.ok
        assert problem.n_evaluations == 1

    def test_a_diverging_solve_is_not_retried(self, tmp_path):
        """The same controls abort the same way, so a second run only costs time."""
        case = QuadraticCase()

        class DivergingSimulator(StubSimulator):
            def simulate(self, deck, output_dir, *, case_name=None, **_):
                run = super().simulate(deck, output_dir, case_name=case_name)
                run.ok = False
                run.message = "OPM Flow aborted on a failed assertion"
                run.extra["failure"] = "newton-divergence"
                run._summary = None
                return run

        simulator = DivergingSimulator(case.target)
        problem = OptimizationProblem(
            case,
            simulator,
            case.default_objective(),
            output_dir=tmp_path / "diverging",
            retries=2,
        )
        evaluation = problem.evaluate(np.array([1.0, 1.0]))

        assert simulator.calls == 1
        assert not evaluation.ok
        assert evaluation.message == "OPM Flow aborted on a failed assertion"
        assert evaluation.failure == "newton-divergence"
        assert problem.n_evaluations == 1

    def test_the_reason_code_is_in_the_checkpoint(self, tmp_path):
        """A checkpoint is read long after the run: the message alone would have to be parsed."""
        from runsim.optimize.checkpoint import EvaluationCache

        case = QuadraticCase()

        class DivergingSimulator(StubSimulator):
            def simulate(self, deck, output_dir, *, case_name=None, **_):
                run = super().simulate(deck, output_dir, case_name=case_name)
                run.ok = False
                run.message = "OPM Flow aborted on a failed assertion"
                run.extra["failure"] = "newton-divergence"
                run._summary = None
                return run

        path = tmp_path / "ckpt.jsonl"
        problem = OptimizationProblem(
            case,
            DivergingSimulator(case.target),
            case.default_objective(),
            output_dir=tmp_path / "diverging",
            cache=EvaluationCache(path, signature="reason-code"),
        )
        problem.evaluate(np.array([1.0, 1.0]))

        (record,) = EvaluationCache(path, signature="reason-code").records()
        assert record["ok"] is False
        assert record["failure"] == "newton-divergence"

    def test_retries_can_be_switched_off(self, tmp_path):
        case = QuadraticCase()
        simulator = StubSimulator(case.target, fail_on=np.array([1.0, 1.0]))
        problem = OptimizationProblem(
            case,
            simulator,
            case.default_objective(),
            output_dir=tmp_path / "noretry",
            retries=0,
        )
        problem.evaluate(np.array([1.0, 1.0]))
        assert simulator.calls == 1


class TestMissingKeywordsFailLoudly:
    """A missing keyword must not score as zero.

    Simulators differ in what they report -- JutulDarcy's CO2STORE-to-co2brine
    conversion emits no FGIP at all. Treating that as zero would hand an
    optimiser a finite, plausible score for a run it cannot actually evaluate.
    """

    def test_co2_objective_rejects_a_summary_with_no_gas_keys(self):
        from runsim.optimize import CO2StorageNPV

        summary = SummaryData(
            days=np.array([0.0, 365.25]),
            field={"FGIPR": np.array([0.0, 1.0])},  # reservoir volume only
            wells={},
            source="jutuldarcy",
        )
        with pytest.raises(KeyError, match="FGIT"):
            CO2StorageNPV()(summary)

    def test_the_error_names_what_was_available(self):
        from runsim.optimize import CO2StorageNPV

        summary = SummaryData(
            days=np.array([0.0]), field={"FPR": np.array([1.0])}, wells={}, source="jutuldarcy"
        )
        with pytest.raises(KeyError, match="FPR"):
            CO2StorageNPV()(summary)

    def test_one_of_the_keywords_is_enough(self):
        from runsim.optimize import CO2StorageNPV

        summary = SummaryData(
            days=np.array([0.0, 365.25]), field={"FGIT": np.array([0.0, 1e9])}, wells={}
        )
        assert CO2StorageNPV()(summary) > 0

    def test_waterflood_objective_rejects_an_empty_summary(self):
        summary = SummaryData(days=np.array([0.0, 1.0]), field={}, wells={}, source="stub")
        with pytest.raises(KeyError, match="NPV"):
            NPVOilWater()(summary)


class TestFixedTotalProjection:
    """Projecting onto ``sum == total`` inside box bounds.

    The one hard optimizer-side constraint. Scaling alone cannot satisfy
    it once a floor binds -- scaling down pushes wells under the floor, clipping
    lifts them back, and the sum lands high -- so the projection has to fall
    back to a shift.
    """

    def spec(self, *, lower, upper, total, size=4, groups=None):
        return ControlSpec(
            names=[f"W{i}" for i in range(size)],
            initial=np.full(size, total / size),
            lower=np.full(size, lower),
            upper=np.full(size, upper),
            total=total,
            groups=groups,
        )

    def test_scaling_is_used_when_nothing_binds(self):
        """With a zero floor the ratios between wells should be preserved."""
        spec = self.spec(lower=0.0, upper=100.0, total=40.0)
        out = spec.enforce_total(np.array([1.0, 2.0, 3.0, 4.0]))
        assert out.sum() == pytest.approx(40.0)
        assert out == pytest.approx([4.0, 8.0, 12.0, 16.0])

    def test_a_binding_floor_still_hits_the_total(self):
        """Scaling [90,1,1,1] down to sum 40 puts three wells under a floor of
        5; clipping them back would leave the sum at 55."""
        spec = self.spec(lower=5.0, upper=100.0, total=40.0)
        out = spec.enforce_total(np.array([90.0, 1.0, 1.0, 1.0]))
        assert out.sum() == pytest.approx(40.0, abs=1e-6)
        assert np.all(out >= 5.0 - 1e-9)

    def test_a_binding_ceiling_still_hits_the_total(self):
        spec = self.spec(lower=0.0, upper=12.0, total=40.0)
        out = spec.enforce_total(np.array([100.0, 1.0, 1.0, 1.0]))
        assert out.sum() == pytest.approx(40.0, abs=1e-6)
        assert np.all(out <= 12.0 + 1e-9)

    def test_every_group_gets_the_total_separately(self):
        """With control periods the total is per period, not overall."""
        spec = self.spec(
            lower=5.0, upper=100.0, total=40.0, size=8, groups=[[0, 1, 2, 3], [4, 5, 6, 7]]
        )
        out = spec.enforce_total(np.array([90.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 60.0]))
        assert out[:4].sum() == pytest.approx(40.0, abs=1e-6)
        assert out[4:].sum() == pytest.approx(40.0, abs=1e-6)

    @pytest.mark.parametrize("seed", range(5))
    def test_random_points_land_feasible(self, seed):
        spec = self.spec(lower=5.0, upper=30.0, total=40.0)
        rng = np.random.default_rng(seed)
        for _ in range(500):
            out = spec.enforce_total(rng.uniform(-10.0, 100.0, spec.size))
            assert out.sum() == pytest.approx(40.0, abs=1e-6)
            assert np.all(out >= 5.0 - 1e-9)
            assert np.all(out <= 30.0 + 1e-9)

    def test_an_all_zero_input_is_still_projected(self):
        """Scaling cannot rescue a zero vector; the shift has to."""
        spec = self.spec(lower=0.0, upper=100.0, total=40.0)
        out = spec.enforce_total(np.zeros(4))
        assert out.sum() == pytest.approx(40.0, abs=1e-6)

    def test_a_total_below_the_floors_is_refused(self):
        """Silently missing the total would break the one constraint the
        optimizer is responsible for."""
        spec = self.spec(lower=20.0, upper=100.0, total=40.0)
        with pytest.raises(ValueError, match="cannot be met within bounds"):
            spec.enforce_total(np.full(4, 10.0))

    def test_a_total_above_the_ceilings_is_refused(self):
        spec = self.spec(lower=0.0, upper=5.0, total=40.0)
        with pytest.raises(ValueError, match="cannot be met within bounds"):
            spec.enforce_total(np.full(4, 1.0))
