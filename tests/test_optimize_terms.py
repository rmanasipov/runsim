"""Objective terms: misfit against observed data, penalties, and the weighted sum that turns them
into one maximised number."""

import datetime as dt
import math

import numpy as np
import pytest

from runsim.optimize.base import OptimizationProblem
from runsim.optimize.observed import ObservedData, ObservedRow
from runsim.optimize.terms import MisfitTerm, PenaltyTerm, WeightedObjective
from tests.helpers_optimize import FunctionSimulator, VectorCase, box, summary_of

START = dt.date(2000, 1, 1)
DAYS = np.arange(0, 101, 10, dtype=float)


def observed(values, quantity="WOPR", well="P1", sigma=None, days=DAYS):
    return ObservedData.from_rows(
        [
            ObservedRow(START + dt.timedelta(days=int(d)), well, quantity, float(v), sigma)
            for d, v in zip(days, values, strict=True)
        ]
    )


def run(values, quantity="WOPR", well="P1"):
    return summary_of(DAYS, wells={well: {quantity: np.asarray(values, dtype=float)}})


def test_misfit_is_zero_for_an_identical_series_and_grows_with_error():
    truth = np.linspace(100, 50, len(DAYS))
    term = MisfitTerm(id="m", quantity="WOPR", well="P1", observed=observed(truth))
    assert term.value(run(truth), start_date=START) == 0.0
    assert term.value(run(truth + 5), start_date=START) == pytest.approx(
        25.0
    )  # sigma 1: mean of 5^2
    assert term.value(run(truth + 10), start_date=START) > term.value(
        run(truth + 5), start_date=START
    )


def test_misfit_uses_only_overlapping_points_and_the_window():
    truth = np.full(len(DAYS), 10.0)
    obs = observed(
        np.append(truth, 999.0), days=np.append(DAYS, 500.0)
    )  # a point far beyond the run
    term = MisfitTerm(id="m", quantity="WOPR", well="P1", observed=obs)
    assert term.value(run(truth), start_date=START) == 0.0  # the day-500 point is ignored
    windowed = MisfitTerm(
        id="m", quantity="WOPR", well="P1", observed=observed(truth + 1.0), window=(0.0, 20.0)
    )
    assert windowed.value(run(truth), start_date=START) == pytest.approx(
        1.0
    )  # error 1 over 3 points inside the window


def test_sigma_per_row_beats_term_sigma_beats_relative():
    sim = np.full(len(DAYS), 12.0)
    obs_values = np.full(len(DAYS), 10.0)  # error 2 everywhere
    per_row = MisfitTerm(
        id="a",
        quantity="WOPR",
        well="P1",
        observed=observed(obs_values, sigma=2.0),
        sigma=100.0,
        relative=0.5,
    )
    term_sigma = MisfitTerm(
        id="b", quantity="WOPR", well="P1", observed=observed(obs_values), sigma=4.0, relative=0.5
    )
    relative = MisfitTerm(
        id="c", quantity="WOPR", well="P1", observed=observed(obs_values), relative=0.1
    )
    assert per_row.value(run(sim), start_date=START) == pytest.approx((2 / 2) ** 2)
    assert term_sigma.value(run(sim), start_date=START) == pytest.approx((2 / 4) ** 2)
    assert relative.value(run(sim), start_date=START) == pytest.approx((2 / (0.1 * 10)) ** 2)


def test_no_overlap_or_no_series_gives_nan():
    term = MisfitTerm(id="m", quantity="WOPR", well="P1", observed=observed([1.0], days=[500.0]))
    assert math.isnan(term.value(run(np.ones(len(DAYS))), start_date=START))
    missing_well = MisfitTerm(
        id="m", quantity="WOPR", well="P9", observed=observed(np.ones(len(DAYS)), well="P9")
    )
    assert math.isnan(missing_well.value(run(np.ones(len(DAYS))), start_date=START))


def test_misfit_needs_the_start_date():
    term = MisfitTerm(id="m", quantity="WOPR", well="P1", observed=observed(np.ones(len(DAYS))))
    with pytest.raises(ValueError, match="start_date"):
        term.value(run(np.ones(len(DAYS))))


def test_field_level_quantities_use_the_field_series():
    obs = observed(np.full(len(DAYS), 300.0), quantity="FPR", well="FIELD")
    term = MisfitTerm(id="p", quantity="FPR", observed=obs)
    assert (
        term.value(summary_of(DAYS, field={"FPR": np.full(len(DAYS), 300.0)}), start_date=START)
        == 0.0
    )


def test_penalty_is_zero_inside_the_limit_and_positive_outside():
    upper = PenaltyTerm(id="p", quantity="WBHP", well="P1", limit=300.0, kind="upper", scale=10.0)
    inside = upper.value(run(np.full(len(DAYS), 250.0), "WBHP"))
    outside = upper.value(run(np.full(len(DAYS), 330.0), "WBHP"))
    assert inside == 0.0 and outside == pytest.approx((30.0 / 10.0) ** 2)
    lower = PenaltyTerm(id="q", quantity="WBHP", well="P1", limit=200.0, kind="lower")
    assert lower.value(run(np.full(len(DAYS), 150.0), "WBHP")) == pytest.approx(50.0**2)


def test_weighted_objective_maximises_so_a_misfit_counts_negative():
    class Fixed:
        def __init__(self, id, v, sense):
            self.id, self._v, self.sense = id, v, sense

        def value(self, summary, **context):
            return self._v

    objective = WeightedObjective([(0.5, Fixed("m", 4.0, "min")), (1.0, Fixed("n", 10.0, "max"))])
    s = summary_of(DAYS)
    assert objective(s) == pytest.approx(-2.0 + 10.0)
    assert objective.breakdown(s) == {"m": 4.0, "n": 10.0}


def test_a_term_returning_nan_makes_the_objective_nan_and_a_zero_weight_term_is_skipped():
    class Nan:
        id, sense = "x", "min"

        def value(self, summary, **context):
            return float("nan")

    assert math.isnan(WeightedObjective([(1.0, Nan())])(summary_of(DAYS)))
    assert WeightedObjective([(0.0, Nan())])(summary_of(DAYS)) == 0.0


def test_term_ids_must_be_unique_and_weights_finite_and_not_negative():
    t = PenaltyTerm(id="p", quantity="WBHP", limit=1.0, kind="upper")
    with pytest.raises(ValueError, match="duplicate"):
        WeightedObjective([(1.0, t), (1.0, t)])
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="weight"):
            WeightedObjective([(bad, t)])


def test_the_problem_records_terms_on_each_evaluation(tmp_path):
    truth = np.full(len(DAYS), 100.0)
    term = MisfitTerm(id="rate", quantity="WOPR", well="P1", observed=observed(truth))
    objective = WeightedObjective([(1.0, term)], name="history misfit")
    simulator = FunctionSimulator(lambda x: run(x[0] * truth))
    problem = OptimizationProblem(
        VectorCase(box(1, 0.5, 1.5, 1.0)),
        simulator,
        objective,
        output_dir=tmp_path,
        objective_context={"start_date": START},
    )
    good = problem.evaluate(np.array([1.0]))
    bad = problem.evaluate(np.array([1.1]))
    assert good.ok and good.terms == {"rate": 0.0} and good.value == 0.0
    assert bad.terms["rate"] == pytest.approx(100.0) and bad.value == pytest.approx(-100.0)


def test_no_overlap_becomes_a_failed_evaluation_with_the_failure_value(tmp_path):
    term = MisfitTerm(
        id="rate", quantity="WOPR", well="P1", observed=observed([1.0], days=[500.0])
    )
    simulator = FunctionSimulator(lambda x: run(np.ones(len(DAYS))))
    problem = OptimizationProblem(
        VectorCase(box(1)),
        simulator,
        WeightedObjective([(1.0, term)]),
        output_dir=tmp_path,
        objective_context={"start_date": START},
        failure_value=-1e9,
    )
    e = problem.evaluate(np.array([0.5]))
    assert not e.ok and e.value == -1e9 and "rate" in e.message


def test_objective_round_trips_through_a_dict():
    obs = observed(np.ones(len(DAYS)))
    objective = WeightedObjective(
        [
            (
                2.0,
                MisfitTerm(
                    id="m",
                    quantity="WOPR",
                    well="P1",
                    observed=obs,
                    relative=0.05,
                    window=(0.0, 50.0),
                ),
            ),
            (
                0.5,
                PenaltyTerm(
                    id="p", quantity="WBHP", well="P1", limit=300.0, kind="upper", scale=5.0
                ),
            ),
        ],
        name="o",
    )
    again = WeightedObjective.from_dict(objective.to_dict(), observed=obs)
    assert again.to_dict() == objective.to_dict()
    both = summary_of(
        DAYS, wells={"P1": {"WOPR": np.ones(len(DAYS)), "WBHP": np.full(len(DAYS), 250.0)}}
    )
    assert again(both, start_date=START) == objective(both, start_date=START) == 0.0
    with pytest.raises(ValueError, match="observed"):
        WeightedObjective.from_dict(objective.to_dict(), observed=None)


# ── Task 6: NPV and Python terms ─────────────────────────────────────────────

from runsim.optimize.objectives import NPVOilWater  # noqa: E402
from runsim.optimize.terms import NpvTerm, PythonTerm  # noqa: E402

TWO_STEPS = summary_of(
    [0.0, 365.25, 730.5],
    field={
        "FOPT": [0.0, 100.0, 300.0],
        "FGPT": [0.0, 1000.0, 1500.0],
        "FWPT": [0.0, 10.0, 30.0],
        "FWIT": [0.0, 50.0, 100.0],
    },
)


def test_npv_matches_hand_arithmetic_on_a_two_step_summary():
    term = NpvTerm(
        id="npv",
        oil_price=70.0,
        gas_price=0.2,
        water_production_cost=5.0,
        water_injection_cost=2.0,
        discount_rate=0.1,
    )
    expected = (
        70.0 * (100 / 1.1 + 200 / 1.21)
        + 0.2 * (1000 / 1.1 + 500 / 1.21)
        - 5.0 * (10 / 1.1 + 20 / 1.21)
        - 2.0 * (50 / 1.1 + 50 / 1.21)
    )
    assert term.value(TWO_STEPS) == pytest.approx(expected)
    assert term.sense == "max"


def test_npv_with_zero_rates_equals_the_undiscounted_sum():
    term = NpvTerm(
        id="npv",
        oil_price=70.0,
        gas_price=0.2,
        water_production_cost=5.0,
        water_injection_cost=2.0,
    )
    assert term.value(TWO_STEPS) == pytest.approx(70.0 * 300 + 0.2 * 1500 - 5.0 * 30 - 2.0 * 100)


def test_npv_without_gas_agrees_with_the_existing_objective():
    term = NpvTerm(
        id="npv",
        oil_price=70.0,
        water_production_cost=5.0,
        water_injection_cost=2.0,
        discount_rate=0.1,
    )
    reference = NPVOilWater(
        oil_price=70.0,
        water_production_cost=5.0,
        water_injection_cost=2.0,
        discount_rate=0.1,
        scale=1.0,
    )
    assert term.value(TWO_STEPS) == pytest.approx(reference(TWO_STEPS))


def test_npv_round_trips_and_has_a_helpful_failure_when_nothing_was_reported():
    term = NpvTerm(id="npv", oil_price=70.0, gas_price=0.2, discount_rate=0.1, start_day=100.0)
    assert NpvTerm.from_dict(term.to_dict()) == term
    with pytest.raises(KeyError, match="reported none"):
        term.value(summary_of([0.0, 10.0]))


def test_python_term_is_refused_by_default():
    term = PythonTerm(
        id="py", source="def term(summary, **context):\n    return 1.0\n", sense="max"
    )
    with pytest.raises(PermissionError, match="switched off"):
        term.value(TWO_STEPS)


def test_python_term_runs_when_enabled():
    source = (
        "def term(summary, **context):\n"
        "    return float(summary.final('FOPT')) * context.get('k', 1.0)\n"
    )
    term = PythonTerm(id="py", source=source, sense="max", allow_python=True)
    assert term.value(TWO_STEPS) == 300.0
    assert term.value(TWO_STEPS, k=2.0) == 600.0


def test_a_python_source_without_a_term_function_is_a_clear_error():
    term = PythonTerm(id="py", source="x = 1\n", sense="max", allow_python=True)
    with pytest.raises(ValueError, match="term"):
        term.value(TWO_STEPS)


def test_loading_an_objective_with_a_python_term_is_refused_unless_allowed():
    objective = WeightedObjective(
        [
            (
                1.0,
                PythonTerm(
                    id="py",
                    source="def term(summary, **context):\n    return 2.0\n",
                    sense="max",
                    allow_python=True,
                ),
            )
        ]
    )
    with pytest.raises(PermissionError, match="switched off"):
        WeightedObjective.from_dict(objective.to_dict())
    allowed = WeightedObjective.from_dict(objective.to_dict(), allow_python=True)
    assert allowed(TWO_STEPS) == 2.0


def test_the_problem_works_with_an_objective_whose_breakdown_takes_no_context(tmp_path):
    simulator = FunctionSimulator(lambda x: TWO_STEPS)
    problem = OptimizationProblem(
        VectorCase(box(1)),
        simulator,
        NPVOilWater(oil_price=70.0, scale=1.0),
        output_dir=tmp_path,
        objective_context={"start_date": START},
    )
    e = problem.evaluate(np.array([0.5]))
    assert e.ok and "oil revenue" in e.terms


class TestRegionTerm:
    """A term summed over FIPNUM regions: how a CO2 box measure is optimised.

    The box masses of a CO2 benchmark are region summary vectors, not field
    ones -- SPE11 reports mobile, trapped and dissolved CO2 per region -- so
    without this a box could be read from a finished run but not optimised
    against.
    """

    def summary(self, *, regions=(1, 2, 3, 4, 5, 6, 7), keywords=("RGKMO", "RGKTR", "RGMDS")):
        import numpy as np

        from runsim.io.summary import SummaryData

        series = {str(r): {k: np.array([0.0, float(r)]) for k in keywords} for r in regions}
        return SummaryData(np.array([0.0, 1.0]), {}, {}, regions=series)

    def term(self, **changes):
        from runsim.optimize.terms import RegionTerm

        settings = {
            "id": "boxA",
            "keywords": ("RGKMO", "RGKTR", "RGMDS"),
            "regions": (2, 5, 4, 12),
        }
        settings.update(changes)
        return RegionTerm(**settings)

    def test_it_adds_the_keywords_over_the_regions(self):
        # Regions 2, 5 and 4 at the final step over three keywords; 12 is absent.
        assert self.term().value(self.summary()) == pytest.approx((2 + 5 + 4) * 3)

    def test_a_region_the_run_does_not_have_is_skipped(self):
        """A FIPNUM with no cells is never written; SPE11-A really has none for 12."""
        assert self.term().value(self.summary(regions=(2, 4, 5))) == pytest.approx((2 + 5 + 4) * 3)

    def test_a_keyword_the_run_never_measured_is_refused(self):
        """Zero would read as "no CO2 arrived" when the truth is "nobody measured"."""
        with pytest.raises(ValueError, match="has no RGKTR"):
            self.term().value(self.summary(keywords=("RGKMO", "RGMDS")))

    def test_the_error_says_what_the_run_does_have(self):
        with pytest.raises(ValueError, match="2, 3, 4, 5, 6, 7"):
            self.term(regions=(99,)).value(self.summary(regions=(2, 3, 4, 5, 6, 7)))

    def test_final_is_the_default_because_a_box_measure_is_a_state(self):
        assert self.term().reduce == "final"
        later = self.term(reduce="max")
        assert later.value(self.summary()) == pytest.approx((2 + 5 + 4) * 3)

    def test_a_bad_reducer_or_sense_is_refused_at_construction(self):
        with pytest.raises(ValueError, match="reduce must be one of"):
            self.term(reduce="median")
        with pytest.raises(ValueError, match="sense must be"):
            self.term(sense="sideways")

    def test_it_needs_a_keyword_and_a_region(self):
        with pytest.raises(ValueError, match="at least one summary keyword"):
            self.term(keywords=())
        with pytest.raises(ValueError, match="at least one FIPNUM region"):
            self.term(regions=())

    def test_one_keyword_may_be_given_as_a_string(self):
        assert self.term(keywords="RGKMO").value(self.summary()) == pytest.approx(2 + 5 + 4)

    def test_it_round_trips_through_json(self):
        import json

        from runsim.optimize.terms import RegionTerm

        term = self.term()
        assert RegionTerm.from_dict(json.loads(json.dumps(term.to_dict()))) == term

    def test_it_is_registered_so_a_setup_can_name_it(self):
        from runsim.optimize.terms import TERM_KINDS

        assert "region" in TERM_KINDS
