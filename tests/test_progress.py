"""Views of how an optimisation got where it got.

The trap these guard is stage D. Its decision variables are shape parameters,
not rates, so anything that reads a stored control vector as sm3/day measures
the parameterisation instead of the schedule -- and produces a plausible number
while doing it. A constraint check written that way reported a 100% violation on
a schedule that was exact to a thousandth of a ppm.
"""

from __future__ import annotations

import numpy as np
import pytest

from runsim.cases import get_case
from runsim.cases.norne_co2 import INJECTORS, TOTAL_INJECTION_RATE
from runsim.config import default_output_dir
from runsim.io import RunStore
from runsim.optimize.objectives import CO2StoreCashFlow
from runsim.optimize.strategies import ShapeCase
from runsim.viz.progress import evaluation_physics

STORE = default_output_dir() / "runs-co2" / "1.5mtpa-1000tpd" / "opm"


@pytest.fixture(scope="module")
def store():
    if not (STORE / "E" / "result.json").is_file():
        pytest.skip("no stored CO2 ladder; run notebooks/norne_co2_opm.ipynb")
    return RunStore(STORE)


@pytest.fixture(scope="module")
def objective():
    return CO2StoreCashFlow()


class TestEvaluationPhysics:
    def test_it_reports_one_row_per_successful_evaluation(self, store, objective):
        stored = store.load("E")
        physics = evaluation_physics(stored, objective)
        successful = sum(1 for r in stored.evaluations if r.get("ok"))
        assert physics["index"].size == successful

    def test_the_mass_balance_closes(self, store, objective):
        physics = evaluation_physics(store.load("E"), objective)
        assert physics["retained_mt"] == pytest.approx(
            physics["injected_mt"] - physics["recycled_mt"]
        )

    def test_every_candidate_injected_the_same_mass(self, store, objective):
        """The constant-total constraint, seen from the physics rather than the
        controls: if candidates differ in how much they put in, the objective is
        comparing quantity and not placement, and the study means nothing."""
        physics = evaluation_physics(store.load("E"), objective)
        injected = physics["injected_mt"]
        assert injected.std() / injected.mean() < 1e-4

    def test_brine_is_reported_and_moves_the_right_way(self, store, objective):
        """Brine rises with the better schedules, which reads backwards until
        you see why: the producers are on a water rate target, so one that has
        taken CO2 breakthrough makes gas instead and under-delivers its brine.
        More water means the producers stayed on water longer."""
        physics = evaluation_physics(store.load("E"), objective)
        assert (physics["brine_mm3"] > 0).all()
        top = int(np.argmax(physics["value"]))
        worst = int(np.argmin(physics["value"]))
        assert physics["brine_mm3"][top] > physics["brine_mm3"][worst]

    def test_retention_is_a_percentage(self, store, objective):
        physics = evaluation_physics(store.load("E"), objective)
        assert (physics["retention_pct"] > 0).all()
        assert (physics["retention_pct"] <= 100).all()

    def test_the_best_evaluation_matches_the_stored_result(self, store, objective):
        stored = store.load("E")
        physics = evaluation_physics(stored, objective)
        assert physics["value"].max() == pytest.approx(stored.result.best_value)


class TestScheduleEvolution:
    def test_it_refuses_a_schedule_with_the_wrong_well_count(self):
        """Plotting the wrong well against the wrong name is worse than not
        plotting: the figure looks right and says something false."""
        import matplotlib

        matplotlib.use("Agg")
        from runsim.viz.progress import plot_schedule_evolution

        with pytest.raises(ValueError, match="columns for"):
            plot_schedule_evolution({"a": np.ones((1, 3))}, INJECTORS, years=24)

    def test_a_single_period_schedule_is_accepted_as_one_row(self):
        import matplotlib

        matplotlib.use("Agg")
        from runsim.viz.progress import plot_schedule_evolution

        flat = np.full(len(INJECTORS), TOTAL_INJECTION_RATE / len(INJECTORS))
        figure = plot_schedule_evolution({"flat": flat}, INJECTORS, years=24)
        assert len(figure.axes) == 1

    def test_panels_share_one_rate_axis(self):
        """The comparison the figure exists to make. Independently scaled panels
        would let a small reallocation look like a large one."""
        import matplotlib

        matplotlib.use("Agg")
        from runsim.viz.progress import plot_schedule_evolution

        n = len(INJECTORS)
        even = TOTAL_INJECTION_RATE / n
        figure = plot_schedule_evolution(
            {
                "a": np.full((1, n), even),
                "b": np.linspace(even * 0.5, even * 1.5, n).reshape(1, n),
            },
            INJECTORS,
            years=24,
        )
        panels = [ax for ax in figure.axes if ax.get_xlabel()]
        assert len({tuple(round(v, 6) for v in ax.get_ylim()) for ax in panels}) == 1


class TestScheduleLayout:
    def _four(self):
        n = len(INJECTORS)
        even = TOTAL_INJECTION_RATE / n
        return {f"s{i}": np.full((1, n), even) for i in range(4)}

    def test_ncols_lays_panels_out_in_a_grid(self):
        import matplotlib

        matplotlib.use("Agg")
        from runsim.viz.progress import plot_schedule_evolution

        figure = plot_schedule_evolution(self._four(), INJECTORS, years=24, ncols=2)
        visible = [ax for ax in figure.axes if ax.get_visible()]
        assert len(visible) == 4
        # Two distinct row positions means two rows.
        tops = {round(ax.get_position().y1, 3) for ax in visible}
        assert len(tops) == 2

    def test_legend_can_be_turned_off(self):
        import matplotlib

        matplotlib.use("Agg")
        from runsim.viz.progress import plot_schedule_evolution

        assert (
            plot_schedule_evolution(self._four(), INJECTORS, years=24, legend=False).legends == []
        )
        assert (
            plot_schedule_evolution(self._four(), INJECTORS, years=24, legend=True).legends != []
        )

    def test_the_bounds_are_named_when_there_is_a_legend(self):
        """They were drawn unlabelled at first, which is worse than not drawing
        them: a reader cannot infer that a dotted red line is a tubing limit."""
        import matplotlib

        matplotlib.use("Agg")
        from runsim.cases.norne_co2 import MAX_WELL_RATE, MIN_WELL_RATE
        from runsim.viz.progress import plot_schedule_evolution

        figure = plot_schedule_evolution(
            self._four(), INJECTORS, years=24, floor=MIN_WELL_RATE, ceiling=MAX_WELL_RATE
        )
        entries = [t.get_text() for t in figure.legends[0].get_texts()]
        assert any("ceiling" in e for e in entries)
        assert any("floor" in e for e in entries)

    def test_every_panel_carries_its_own_time_axis(self):
        """sharex would hide tick labels on all but the grid's bottom row, which
        leaves the upper panels of a multi-row figure with no readable abscissa.
        A panel a reader has to trace downwards to date is one they misread."""
        import matplotlib

        matplotlib.use("Agg")
        from runsim.viz.progress import plot_schedule_evolution

        n = len(INJECTORS)
        five = {f"s{i}": np.full((1, n), TOTAL_INJECTION_RATE / n) for i in range(5)}
        figure = plot_schedule_evolution(five, INJECTORS, years=24, ncols=3, legend=False)
        panels = [ax for ax in figure.axes if ax.get_visible()]
        assert len(panels) == 5
        for ax in panels:
            assert ax.get_xlabel() == "Time [years]"
            assert ax.get_xticklabels()[0].get_text() != ""

    def test_a_spare_grid_cell_holds_the_legend(self):
        """A grid that does not divide evenly leaves a cell doing nothing.
        Putting the legend there costs no figure area and keeps it beside the
        panels rather than stranded under them."""
        import matplotlib

        matplotlib.use("Agg")
        from runsim.viz.progress import plot_schedule_evolution

        three = {k: v for k, v in list(self._four().items())[:3]}
        figure = plot_schedule_evolution(three, INJECTORS, years=24, ncols=2, legend=True)
        holders = [ax for ax in figure.axes if ax.get_legend() is not None]
        assert len(holders) == 1
        # The cell holding it is not a panel: no frame, no data.
        assert not holders[0].axison
        assert len(holders[0].lines) == 0

    def test_a_spare_cell_stays_hidden_without_a_legend(self):
        import matplotlib

        matplotlib.use("Agg")
        from runsim.viz.progress import plot_schedule_evolution

        three = {k: v for k, v in list(self._four().items())[:3]}
        figure = plot_schedule_evolution(three, INJECTORS, years=24, ncols=2, legend=False)
        assert sum(ax.get_visible() for ax in figure.axes) == 3


class TestStagePerformance:
    def _perf(self):
        return {
            f"{c} stage": {
                "injected_mt": 36.0,
                "retained_mt": 29.0 + i,
                "recycled_mt": 7.0 - i,
                "brine_mm3": 54.0 + i,
                "retention_pct": 80.0 + i,
                "requested_mt": 36.0,
            }
            for i, c in enumerate("ABCDE")
        }

    def test_panels_can_be_chosen_and_ordered(self):
        import matplotlib

        matplotlib.use("Agg")
        from runsim.viz.progress import plot_stage_performance

        figure = plot_stage_performance(
            self._perf(), panels=["retained_mt", "recycled_mt", "retention_pct", "brine_mm3"]
        )
        panels = [ax for ax in figure.axes if ax.get_visible()]
        assert len(panels) == 4
        assert panels[0].get_title() == "(a) CO2 stored"
        assert panels[3].get_title() == "(d) cumulative brine produced"

    def test_it_refuses_an_unknown_panel(self):
        import matplotlib

        matplotlib.use("Agg")
        from runsim.viz.progress import plot_stage_performance

        with pytest.raises(ValueError, match="Unknown panel"):
            plot_stage_performance(self._perf(), panels=["retained_mt", "nonsense"])

    def test_ticks_are_the_stage_letters(self):
        import matplotlib

        matplotlib.use("Agg")
        from runsim.viz.progress import plot_stage_performance

        figure = plot_stage_performance(self._perf(), panels=["retained_mt"])
        ticks = [t.get_text() for t in figure.axes[0].get_xticklabels()]
        assert ticks == list("ABCDE")

    def test_an_all_but_identical_panel_is_zero_based(self):
        """The five injected totals agree to nine figures, not to the bit. An
        auto-scaled axis magnifies that last figure into visible bars, which
        reads as a difference where there is none."""
        import matplotlib

        matplotlib.use("Agg")
        from runsim.viz.progress import plot_stage_performance

        perf = self._perf()
        for i, key in enumerate(perf):
            perf[key]["injected_mt"] = 36.0 + i * 1e-9
        figure = plot_stage_performance(perf, panels=["injected_mt"])
        assert figure.axes[0].get_ylim()[0] == 0.0


class TestFinancialFigure:
    def test_the_waterfall_closes_on_the_objective(self, store, objective):
        """The decomposition is differences of the terms the objective summed,
        not independent estimates. Recomputing from reported masses agrees to
        about a tenth of a MEUR -- by luck -- and a waterfall that does not close
        is worse than none."""
        from runsim.viz.progress import CASH_TERMS, financial_breakdown

        cash = financial_breakdown(
            {"A": store.load_summary("A"), "E": store.load("E").best_summary()}, objective
        )
        steps = sum(cash["E"][key] - cash["A"][key] for key, _ in CASH_TERMS)
        assert steps == pytest.approx(cash["E"]["cash flow"] - cash["A"]["cash flow"], abs=1e-9)

    def test_the_injection_term_does_not_move(self, store, objective):
        """Both schedules inject the same mass, so the cost of buying and
        pumping the CO2 is identical. It is kept in the figure precisely to show
        that the gain is not obtained by injecting more."""
        from runsim.viz.progress import financial_breakdown

        cash = financial_breakdown(
            {"A": store.load_summary("A"), "E": store.load("E").best_summary()}, objective
        )
        assert cash["E"]["injection cost"] == pytest.approx(cash["A"]["injection cost"], rel=1e-6)

    def test_panel_a_is_zero_based(self, store, objective):
        """A truncated axis would make a real 39% improvement look dramatic."""
        import matplotlib

        matplotlib.use("Agg")
        from runsim.viz.progress import financial_breakdown, plot_financial_performance

        cash = financial_breakdown(
            {
                "A": store.load_summary("A"),
                "C": store.load("C").best_summary(),
                "E": store.load("E").best_summary(),
            },
            objective,
        )
        figure = plot_financial_performance(cash)
        assert figure.axes[0].get_ylim()[0] == 0.0


class TestWellAllocation:
    def _rates(self):
        n = len(INJECTORS)
        even = TOTAL_INJECTION_RATE / n
        skewed = np.linspace(even * 0.5, even * 1.5, n)
        return {
            "A": np.full((1, n), even),
            "C": (skewed / skewed.sum() * TOTAL_INJECTION_RATE).reshape(1, n),
            "E": np.tile(even, (4, n)),
        }

    def test_every_representation_totals_the_same_mass(self, objective):
        """The identity that makes the two panels comparable. A schedule that
        quietly missed the field total would still plot."""
        from runsim.viz.progress import well_allocation

        alloc = well_allocation(self._rates(), INJECTORS, objective, years=24)
        totals = [v.sum() for v in alloc.values()]
        assert totals == pytest.approx([totals[0]] * len(totals))

    def test_the_equal_split_gives_every_well_the_same_share(self, objective):
        from runsim.viz.progress import well_allocation

        alloc = well_allocation(self._rates(), INJECTORS, objective, years=24)
        assert alloc["A"] == pytest.approx(np.full(len(INJECTORS), alloc["A"][0]))

    def test_changes_against_the_reference_sum_to_zero(self, objective):
        from runsim.viz.progress import well_allocation

        alloc = well_allocation(self._rates(), INJECTORS, objective, years=24)
        for label, values in alloc.items():
            assert (values - alloc["A"]).sum() == pytest.approx(0.0, abs=1e-9), label

    def test_period_count_does_not_change_the_cumulative(self, objective):
        """A schedule split into four identical periods injects what the same
        rate held for one period injects. If the integration double-counted the
        horizon this is where it would show."""
        from runsim.viz.progress import well_allocation

        alloc = well_allocation(self._rates(), INJECTORS, objective, years=24)
        assert alloc["E"] == pytest.approx(alloc["A"])

    def test_it_refuses_a_mismatched_well_count(self, objective):
        from runsim.viz.progress import well_allocation

        with pytest.raises(ValueError, match="columns for"):
            well_allocation({"A": np.ones((1, 3))}, INJECTORS, objective, years=24)


class TestConstraintCompliance:
    """The shape-decode trap, checked on the stored run rather than in the abstract."""

    def _errors(self, stored, decode=None):
        keys = [k for k in stored.evaluations[0] if k.startswith("x::")]
        worst = 0.0
        for row in stored.evaluations:
            if not row.get("ok"):
                continue
            raw = np.asarray([float(row[k]) for k in keys])
            rates = np.asarray(decode(raw), dtype=float) if decode else raw
            x = rates.reshape(-1, len(INJECTORS))
            worst = max(worst, float(np.abs(x.sum(axis=1) - TOTAL_INJECTION_RATE).max()))
        return worst / TOTAL_INJECTION_RATE

    def test_rate_stages_hold_the_total_exactly(self, store):
        for stage in ("C", "E"):
            assert self._errors(store.load(stage)) < 1e-9, stage

    def test_the_shape_stage_holds_it_once_decoded(self, store):
        case = get_case("norne-co2")
        periods = 4
        shape = ShapeCase(case, case.control_spec(periods=periods), len(INJECTORS), periods)
        assert self._errors(store.load("D"), shape.decode) < 1e-9

    def test_reading_shape_parameters_as_rates_is_wrong(self, store):
        """The failure this module's `decoders` argument exists to prevent. Half
        of stage D's vector is dimensionless trend coefficients in [-1, 1]; summed
        as though they were sm3/day they come to about zero, which reads as the
        field total being missed entirely."""
        assert self._errors(store.load("D")) > 0.5
