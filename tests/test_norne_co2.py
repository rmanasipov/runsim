"""Tests for the Norne CO2 store and its objectives.

The objective tests matter more than usual: the cash-flow objective uses ``FGIP`` to mean
something the summary vector of that name does not, and reading the wrong one
would score every candidate against the wrong quantity while still returning a
plausible number.
"""

import importlib.util
import re

import numpy as np
import pytest

from runsim.cases import get_case
from runsim.cases.norne_co2 import (
    BRINE_PRODUCERS,
    CO2_SURFACE_DENSITY,
    INJECTOR_BHP_MAX,
    INJECTORS,
    MAX_WELL_RATE,
    MIN_WELL_RATE,
    PRODUCER_BHP_MIN,
    TOTAL_INJECTION_RATE,
    _groups,
    extract_wells,
)
from runsim.io.summary import SummaryData
from runsim.optimize.objectives import (
    CASH_FLOW_CO2_SURFACE_DENSITY,
    CO2StoreCashFlow,
    CO2StoreRetention,
    brine_total,
)

MSCF_IN_SM3 = 28.3168

needs_jutuldarcy = pytest.mark.skipif(
    importlib.util.find_spec("jutuldarcy") is None,
    reason="building this deck goes through JutulDarcy (Julia), which is not installed",
)

try:
    from runsim.cases.norne import NorneCase

    DECK = NorneCase.deck_path()
except Exception:  # pragma: no cover - depends on the environment
    DECK = None
needs_deck = pytest.mark.skipif(DECK is None, reason="NORNE_NOHYST artifact not available")


def summary(fgit=0.0, fgpt=0.0, fwpt=0.0, fgip=None, days=(0.0, 365.25)):
    """A two-step summary whose totals land entirely in the second step."""
    field = {
        "FGIT": np.array([0.0, fgit]),
        "FGPT": np.array([0.0, fgpt]),
        "FWPT": np.array([0.0, fwpt]),
    }
    if fgip is not None:
        field["FGIP"] = np.array([0.0, fgip])
    return SummaryData(np.array(days), field, {})


class TestMoneyCoefficients:
    """The economics hinge on one conversion; everything downstream follows it."""

    def test_density_matches_the_coefficient_conversion(self):
        """50 EUR/t is 2.61 EUR/Mscf, i.e. 1 Mscf = 0.0522 t."""
        tonnes = MSCF_IN_SM3 * CASH_FLOW_CO2_SURFACE_DENSITY / 1000.0
        assert tonnes == pytest.approx(0.0522, abs=5e-5)

    @pytest.mark.parametrize(
        ("per_tonne", "per_mscf"),
        [(50.0, 2.61), (15.0, 0.783), (40.0, 2.088)],
    )
    def test_every_co2_coefficient_converts(self, per_tonne, per_mscf):
        objective = CO2StoreCashFlow()
        assert objective.tonnes(MSCF_IN_SM3) * per_tonne == pytest.approx(per_mscf, abs=5e-3)

    def test_brine_coefficient_converts(self):
        """5 EUR/m3 is 0.7949 EUR/bbl, since 1 bbl = 0.158987 m3."""
        assert CO2StoreCashFlow().brine_cost * 0.158987 == pytest.approx(0.7949, abs=5e-5)

    def test_opm_reports_a_different_surface_density(self):
        """OPM's CO2STORE computes 1.868433 kg/sm3 at its reference conditions.

        1.4% away from the cash-flow density, which lands on every money
        term -- hence the parameter rather than a constant.
        """
        assert CO2_SURFACE_DENSITY == pytest.approx(CASH_FLOW_CO2_SURFACE_DENSITY)
        assert CO2StoreCashFlow(co2_surface_density=1.868433).tonnes(1000.0) == pytest.approx(
            1.868433, rel=1e-9
        )


class TestCO2StoreRetention:
    """J = FGIT - lambda * FGPT."""

    def test_hand_calculation(self):
        objective = CO2StoreRetention(recycling_penalty=2.5, scale=1.0)
        assert objective(summary(fgit=1000.0, fgpt=100.0)) == pytest.approx(750.0)

    def test_the_penalty_exceeds_one_so_recycling_costs_more_than_it_earned(self):
        """That asymmetry is the whole point: a unit that comes back is worse
        than a unit never injected."""
        objective = CO2StoreRetention(scale=1.0)
        assert objective.recycling_penalty > 1.0
        injected_only = objective(summary(fgit=1000.0))
        recycled = objective(summary(fgit=1000.0, fgpt=200.0))
        assert recycled < injected_only - 200.0

    def test_it_is_undiscounted(self):
        """Time value belongs to the cash-flow objective only."""
        early = summary(fgit=1000.0, days=(0.0, 365.25))
        late = summary(fgit=1000.0, days=(0.0, 36525.0))
        objective = CO2StoreRetention(scale=1.0)
        assert objective(early) == pytest.approx(objective(late))

    def test_breakdown_sums_to_the_objective(self):
        objective = CO2StoreRetention(scale=1.0)
        s = summary(fgit=1000.0, fgpt=120.0)
        assert objective.breakdown(s)["net"] == pytest.approx(objective(s))

    def test_a_run_without_gas_keywords_is_refused(self):
        with pytest.raises(KeyError, match="FGIT"):
            CO2StoreRetention()(SummaryData(np.array([0.0, 1.0]), {"FPR": np.zeros(2)}, {}))


class TestCO2StoreCashFlow:
    """J = l0*FGIP - l1*FGIT - l2*FGPT - l3*FWPT."""

    def test_hand_calculation(self):
        objective = CO2StoreCashFlow(scale=1.0)
        fgit, fgpt, fwpt = 1.0e6, 1.0e5, 5.0e4
        expected = (
            50.0 * objective.tonnes(fgit - fgpt)
            - 15.0 * objective.tonnes(fgit)
            - 40.0 * objective.tonnes(fgpt)
            - 5.0 * fwpt
        )
        assert objective(summary(fgit, fgpt, fwpt)) == pytest.approx(expected, rel=1e-9)

    def test_fgip_is_computed_not_read(self):
        """FGIP in this objective is FGIT - FGPT. The summary vector of that name is
        an instantaneous inventory and a different number -- reading it would
        score every candidate against the wrong quantity."""
        objective = CO2StoreCashFlow(scale=1.0)
        without = objective(summary(fgit=1.0e6, fgpt=1.0e5, fwpt=0.0))
        with_misleading = objective(summary(fgit=1.0e6, fgpt=1.0e5, fwpt=0.0, fgip=4.2e5))
        assert without == pytest.approx(with_misleading)

    def test_recycled_co2_is_charged_twice(self):
        """It loses its tariff and is charged the recycling cost, so a produced
        tonne costs 90 EUR against a retained one."""
        objective = CO2StoreCashFlow(scale=1.0)
        retained = objective(summary(fgit=1.0e6, fgpt=0.0))
        recycled = objective(summary(fgit=1.0e6, fgpt=1.0e5))
        delta = objective.tonnes(1.0e5) * (50.0 + 40.0)
        assert retained - recycled == pytest.approx(delta, rel=1e-9)

    def test_breakdown_sums_to_the_objective(self):
        objective = CO2StoreCashFlow(scale=1.0)
        s = summary(fgit=1.0e6, fgpt=1.0e5, fwpt=5.0e4)
        assert objective.breakdown(s)["cash flow"] == pytest.approx(objective(s))

    def test_undiscounted_by_default(self):
        objective = CO2StoreCashFlow(scale=1.0)
        assert objective.discount_rate == 0.0
        early = summary(fgit=1.0e6, days=(0.0, 365.25))
        late = summary(fgit=1.0e6, days=(0.0, 36525.0))
        assert objective(early) == pytest.approx(objective(late))

    def test_discounting_can_be_switched_on(self):
        objective = CO2StoreCashFlow(scale=1.0, discount_rate=0.1)
        one_year = summary(fgit=1.0e6, days=(0.0, 365.25))
        undiscounted = CO2StoreCashFlow(scale=1.0)(one_year)
        assert objective(one_year) == pytest.approx(undiscounted / 1.1, rel=1e-9)

    def test_brine_is_charged_per_cubic_metre_not_per_tonne(self):
        objective = CO2StoreCashFlow(scale=1.0)
        dry = objective(summary(fgit=1.0e6))
        wet = objective(summary(fgit=1.0e6, fwpt=1000.0))
        assert dry - wet == pytest.approx(5.0 * 1000.0)


class TestWellGroups:
    def test_zero_means_one_group_per_well(self):
        assert _groups(["a", "b", "c"], 0) == [["a"], ["b"], ["c"]]

    def test_one_group_holds_every_well(self):
        assert _groups(["a", "b", "c"], 1) == [["a", "b", "c"]]

    def test_two_groups_split_evenly(self):
        assert _groups(["a", "b", "c", "d"], 2) == [["a", "b"], ["c", "d"]]

    def test_more_groups_than_wells_degrades_to_one_each(self):
        assert _groups(["a", "b"], 9) == [["a"], ["b"]]


class TestControlSpec:
    def test_base_case_splits_the_design_rate_evenly(self):
        spec = get_case("norne-co2").control_spec()
        assert spec.size == len(INJECTORS)
        assert spec.initial == pytest.approx(TOTAL_INJECTION_RATE / len(INJECTORS))
        assert spec.total == pytest.approx(TOTAL_INJECTION_RATE)

    @pytest.mark.parametrize(
        ("options", "size"),
        [
            ({"groups": 1}, 1),
            ({"groups": 2}, 2),
            ({"groups": 2, "periods": 2}, 4),
            ({"periods": 2}, 18),
            ({"periods": 4}, 36),
        ],
    )
    def test_the_discretisations(self, options, size):
        """Refinement alternates between space and time."""
        assert get_case("norne-co2").control_spec(**options).size == size

    def test_the_total_is_held_across_every_stage(self):
        for options in ({"groups": 1}, {"groups": 2, "periods": 2}, {"periods": 4}):
            spec = get_case("norne-co2").control_spec(**options)
            assert spec.total == pytest.approx(TOTAL_INJECTION_RATE)
            for group in spec.groups or [list(range(spec.size))]:
                assert spec.initial[group].sum() == pytest.approx(TOTAL_INJECTION_RATE)

    def test_a_grouped_variable_carries_its_whole_group(self):
        """One number stands for several wells, so its ceiling is the sum of
        theirs -- otherwise a two-group spec could not reach the design rate."""
        spec = get_case("norne-co2").control_spec(groups=1)
        assert spec.upper[0] == pytest.approx(MAX_WELL_RATE * len(INJECTORS))

    def test_per_well_ceiling_is_the_mechanical_limit(self):
        spec = get_case("norne-co2").control_spec()
        assert spec.upper == pytest.approx(MAX_WELL_RATE)

    def test_shutting_a_well_is_opt_in(self):
        """The default floor is 0.1 Mtpa, so a well cannot be parked at zero
        unless the caller asks for that explicitly."""
        case = get_case("norne-co2")
        assert case.control_spec().lower.min() > 0.0
        assert case.control_spec(min_rate=0.0).lower.min() == 0.0


@needs_deck
class TestWellExtraction:
    def test_every_chosen_well_is_found(self):
        schedule = DECK.parent / "INCLUDE" / "BC0407_HIST01122006.SCH"
        welspecs, compdat = extract_wells(schedule.read_text(errors="replace"))
        for well in INJECTORS + BRINE_PRODUCERS:
            assert well in welspecs, well
            assert compdat.get(well), well

    def test_quoted_group_names_do_not_shift_the_fields(self):
        """'GROUP 1' contains a space; splitting on whitespace would put the
        group's second word where the I index belongs."""
        text = "WELSPECS\n  'W1' 'GROUP 1' 12 85 1* 'OIL' /\n/\n"
        welspecs, _ = extract_wells(text)
        assert welspecs["W1"][2] == "12"
        assert welspecs["W1"][3] == "85"

    def test_later_records_win(self):
        text = "WELSPECS\n  'W1' 'G' 1 1 1* 'OIL' /\n/\nWELSPECS\n  'W1' 'G' 9 9 1* 'OIL' /\n/\n"
        welspecs, _ = extract_wells(text)
        assert welspecs["W1"][2:4] == ["9", "9"]


@needs_deck
class TestDeck:
    def test_dialects_differ_only_where_they_must(self, tmp_path):
        case = get_case("norne-co2")
        opm = case.prepare(output_dir=tmp_path / "opm", dialect="opm").read_text()
        jutul = case.prepare(output_dir=tmp_path / "jd", dialect="jutuldarcy").read_text()

        assert re.search(r"^DISGASW$", opm, re.MULTILINE)
        assert not re.search(r"^DISGASW$", jutul, re.MULTILINE)

        # Everything else -- grid, fluids, regions, wells, injection -- is shared.
        def strip(text):
            skip = ("DISGASW", "Dialect:", "NORNE CO2 STORE", "'OPEN' 'WRAT'", "'OPEN' 'BHP'")
            return [line for line in text.splitlines() if not any(s in line for s in skip)]

        assert strip(opm) == strip(jutul)

    def test_an_unknown_dialect_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="dialect"):
            get_case("norne-co2").apply_controls(
                np.full(9, 1.0), output_dir=tmp_path, dialect="eclipse"
            )

    def test_it_is_a_gas_water_co2store_deck(self, tmp_path):
        deck = get_case("norne-co2").prepare(output_dir=tmp_path).read_text()
        for keyword in ("GAS", "WATER", "CO2STORE", "METRIC"):
            assert re.search(rf"^{keyword}$", deck, re.MULTILINE), keyword
        for keyword in ("OIL", "DISGAS", "VAPOIL", "PVTO", "PVTG", "PVDG"):
            assert not re.search(rf"^{keyword}$", deck, re.MULTILINE), keyword

    def test_saturation_tables_are_split_for_jutuldarcy(self, tmp_path):
        """JutulDarcy rejects the combined SGWFN table outright."""
        deck = get_case("norne-co2").prepare(output_dir=tmp_path).read_text()
        assert re.search(r"^SGFN$", deck, re.MULTILINE)
        assert re.search(r"^SWFN$", deck, re.MULTILINE)
        assert not re.search(r"^SGWFN$", deck, re.MULTILINE)

    def test_salinity_not_saltmf(self, tmp_path):
        """JutulDarcy parses SALINITY; SALTMF stops it."""
        deck = get_case("norne-co2").prepare(output_dir=tmp_path).read_text()
        assert re.search(r"^SALINITY$", deck, re.MULTILINE)
        assert not re.search(r"^SALTMF$", deck, re.MULTILINE)

    def test_bhp_limits_are_in_the_deck_not_the_optimizer(self, tmp_path):
        """The simulator curtails a rate that would breach
        pressure, so every candidate is feasible without the optimiser testing
        anything."""
        deck = get_case("norne-co2").prepare(output_dir=tmp_path).read_text()
        assert f"{INJECTOR_BHP_MAX}" in deck
        assert f"{PRODUCER_BHP_MIN}" in deck

    def test_brine_producers_stay_open(self, tmp_path):
        """Shutting them zeroes FGPT and FWPT and collapses two of the four
        terms in the financial objective."""
        deck = get_case("norne-co2").prepare(output_dir=tmp_path).read_text()
        block = re.search(r"^WCONPROD.*?^/", deck, re.MULTILINE | re.DOTALL).group(0)
        for well in BRINE_PRODUCERS:
            assert re.search(rf"'{re.escape(well)}'\s+'OPEN'\s+'WRAT'", block), well

    def test_injectors_are_gas_wells(self, tmp_path):
        """The published headers say OIL, which is meaningless in a gas-water run."""
        deck = get_case("norne-co2").prepare(output_dir=tmp_path).read_text()
        block = re.search(r"^WELSPECS.*?^/", deck, re.MULTILINE | re.DOTALL).group(0)
        for well in INJECTORS:
            assert re.search(rf"'{re.escape(well)}'[^\n]*'GAS'", block), well
        for well in BRINE_PRODUCERS:
            assert re.search(rf"'{re.escape(well)}'[^\n]*'WATER'", block), well

    def test_controls_reach_the_wells(self, tmp_path):
        case = get_case("norne-co2")
        controls = np.linspace(1.0e5, 9.0e5, len(INJECTORS))
        deck = case.apply_controls(controls, output_dir=tmp_path).read_text()
        for well, rate in zip(INJECTORS, controls, strict=True):
            assert re.search(rf"'{re.escape(well)}' 'GAS' 'OPEN' 'RATE' {rate:.2f}", deck)

    def test_a_grouped_control_is_shared_inside_its_group(self, tmp_path):
        case = get_case("norne-co2")
        deck = case.apply_controls(np.array([9.0e5]), output_dir=tmp_path, groups=1).read_text()
        share = 9.0e5 / len(INJECTORS)
        for well in INJECTORS:
            assert re.search(rf"'{re.escape(well)}' 'GAS' 'OPEN' 'RATE' {share:.2f}", deck)

    def test_the_grid_is_the_published_one(self, tmp_path):
        """Geometry, faults and NNCs are the whole reason for using Norne."""
        from pathlib import Path as P

        deck = get_case("norne-co2").prepare(output_dir=tmp_path).read_text()
        includes = re.findall(r"^INCLUDE[^\n]*\n\s*'([^']+)'", deck, re.MULTILINE)
        assert includes
        assert all(P(name).is_absolute() and P(name).exists() for name in includes)
        assert any("FAULT" in name.upper() for name in includes)

    def test_containment_regions_are_declared(self, tmp_path):
        """RGMIP in region 2 is CO2 that has left the licensed compartment."""
        deck = get_case("norne-co2").prepare(output_dir=tmp_path).read_text()
        assert "'FIPNUM'" in deck
        assert re.search(r"^RGMIP$", deck, re.MULTILINE)


class TestBrineKeyword:
    """Which phase carries brine depends on the simulator, and guessing wrong
    returns a confident zero rather than an error."""

    def _summary(self, **totals):
        days = np.array([0.0, 365.25])
        field = {k: np.array([0.0, v]) for k, v in totals.items()}
        return SummaryData(days, field, {})

    def test_opm_reports_brine_as_water(self):
        s = self._summary(FWPT=1000.0)
        assert brine_total(s).sum() == pytest.approx(1000.0)

    def test_jutuldarcy_reports_brine_as_liquid(self):
        """Its co2brine model has Liquid and Vapour phases, so FWPT is present
        and identically zero while the brine sits in FLPT/FOPT."""
        s = self._summary(FWPT=0.0, FLPT=2500.0, FOPT=2500.0)
        assert brine_total(s).sum() == pytest.approx(2500.0)

    def test_a_present_but_empty_keyword_does_not_win(self):
        """'First keyword present' would pick FWPT=0 on every JutulDarcy run."""
        s = self._summary(FWPT=0.0, FOPT=1234.0)
        assert brine_total(s).sum() == pytest.approx(1234.0)

    def test_water_wins_when_both_carry_something(self):
        s = self._summary(FWPT=100.0, FOPT=999.0)
        assert brine_total(s).sum() == pytest.approx(100.0)

    def test_no_brine_anywhere_is_zero_not_an_error(self):
        assert brine_total(self._summary(FGIT=1.0e6)).sum() == pytest.approx(0.0)

    def test_the_financial_objective_charges_liquid_brine(self):
        """A JutulDarcy-shaped summary must cost the same as an OPM-shaped one."""
        objective = CO2StoreCashFlow(scale=1.0)
        opm = self._summary(FGIT=1.0e6, FGPT=0.0, FWPT=5000.0)
        jutul = self._summary(FGIT=1.0e6, FGPT=0.0, FWPT=0.0, FOPT=5000.0, FLPT=5000.0)
        assert objective(opm) == pytest.approx(objective(jutul))


class TestProducerControl:
    """Each simulator accepts only one producer control mode here."""

    def test_opm_uses_a_water_rate_target(self):
        from runsim.cases.norne_co2 import _producer_record

        record = _producer_record("W1", 800.0, "opm")
        assert "'WRAT'" in record and "800.00" in record

    def test_jutuldarcy_uses_bhp_with_a_liquid_ceiling(self):
        """A WRAT target asks its compositional model for a phase that carries
        no flow, and the linear system comes back singular."""
        from runsim.cases.norne_co2 import _producer_record

        record = _producer_record("W1", 800.0, "jutuldarcy")
        assert "'BHP'" in record and "800.00" in record

    def test_both_carry_the_pressure_floor(self):
        from runsim.cases.norne_co2 import PRODUCER_BHP_MIN, _producer_record

        for dialect in ("opm", "jutuldarcy"):
            assert str(PRODUCER_BHP_MIN) in _producer_record("W1", 800.0, dialect)


class TestRateBounds:
    """The 0.1 Mtpa floor, and the bounds it has to stay consistent with."""

    def test_the_floor_is_five_percent_of_the_field_total(self):
        """Expressed as a fraction so a rate study does not silently retune it:
        at the 1.5 Mt/yr design rate that is 0.075 Mt/yr, or 205 tonnes a day."""
        from runsim.cases.norne_co2 import MIN_WELL_FRACTION, TOTAL_INJECTION_RATE

        assert MIN_WELL_RATE == pytest.approx(MIN_WELL_FRACTION * TOTAL_INJECTION_RATE)
        objective = CO2StoreCashFlow()
        assert objective.tonnes(MIN_WELL_RATE) * 365.25 == pytest.approx(7.5e4, rel=1e-6)

    def test_the_floor_leaves_the_optimiser_most_of_the_field_to_move(self):
        """Nine wells at the floor commit 45%, so 55% is genuinely free. This is
        the quantity the fractional floor exists to hold constant across rates."""
        from runsim.cases.norne_co2 import INJECTORS, TOTAL_INJECTION_RATE

        committed = len(INJECTORS) * MIN_WELL_RATE / TOTAL_INJECTION_RATE
        assert committed == pytest.approx(0.45, abs=1e-9)

    def test_the_ceiling_is_the_thermally_derated_tubing_limit(self):
        """5.5-inch tubing takes 1500 t/DAY, derated to 1000
        t/day for thermal stress. Reading those as megatonnes per YEAR -- which
        the 1500/1.5 coincidence invites -- loosens the cap 2.7x and stops it
        binding, so the units are asserted directly."""
        from runsim.cases.norne_co2 import MAX_WELL_TONNES_PER_DAY

        objective = CO2StoreCashFlow()
        assert MAX_WELL_TONNES_PER_DAY == 1000.0
        assert objective.tonnes(MAX_WELL_RATE) == pytest.approx(1000.0, rel=1e-6)
        assert objective.tonnes(MAX_WELL_RATE) * 365.25 == pytest.approx(3.6525e5, rel=1e-6)

    def test_the_ceiling_actually_binds(self):
        """A cap no single well could reach is not a constraint. At the design
        rate at least three of the nine injectors must sit near the ceiling."""
        import math

        from runsim.cases.norne_co2 import INJECTORS, TOTAL_INJECTION_RATE

        n = len(INJECTORS)
        assert MAX_WELL_RATE < TOTAL_INJECTION_RATE - (n - 1) * MIN_WELL_RATE
        at_cap = math.ceil(
            (TOTAL_INJECTION_RATE - n * MIN_WELL_RATE) / (MAX_WELL_RATE - MIN_WELL_RATE)
        )
        assert at_cap == 3

    def test_the_floor_is_the_default(self):
        assert get_case("norne-co2").control_spec().lower == pytest.approx(MIN_WELL_RATE)

    def test_the_baseline_clears_the_floor(self):
        """0.222 Mt/yr per well against a 0.1 Mt/yr floor -- the base case has
        to be a feasible point or every gain is measured from outside the set."""
        spec = get_case("norne-co2").control_spec()
        assert np.all(spec.initial >= spec.lower)
        assert np.all(spec.initial <= spec.upper)

    def test_the_floor_commits_most_but_not_all_of_the_total(self):
        """Nine wells at the floor take 45% of the field total, so a bit over
        half of it is what the optimiser actually redistributes."""
        committed = len(INJECTORS) * MIN_WELL_RATE
        assert committed < TOTAL_INJECTION_RATE
        assert committed / TOTAL_INJECTION_RATE == pytest.approx(0.45, abs=0.01)

    def test_it_can_still_be_switched_off(self):
        assert get_case("norne-co2").control_spec(min_rate=0.0).lower.max() == 0.0

    def test_a_floor_the_total_cannot_cover_is_refused(self):
        """Nine wells at 4e5 sm3/day need 3.6e6, above the design rate. The floor
        must stay under the ceiling or the earlier guard fires instead."""
        with pytest.raises(ValueError, match="above the"):
            get_case("norne-co2").control_spec(min_rate=4.0e5)

    def test_a_ceiling_the_total_cannot_reach_is_refused(self):
        """Nine wells capped at 1e5 sm3/day deliver 9e5, short of the design
        rate -- infeasible from the other side."""
        with pytest.raises(ValueError, match="below the"):
            get_case("norne-co2").control_spec(max_rate=1.0e5, min_rate=0.0)

    def test_a_ceiling_that_cannot_reach_the_total_is_refused(self):
        """min_rate=0 so the floor-above-ceiling check does not fire first."""
        with pytest.raises(ValueError, match="below the"):
            get_case("norne-co2").control_spec(min_rate=0.0, max_rate=1.0e4)

    def test_a_floor_above_the_ceiling_is_refused(self):
        with pytest.raises(ValueError, match="exceeds max_rate"):
            get_case("norne-co2").control_spec(min_rate=5.0e5, max_rate=1.0e5)

    def test_projection_respects_the_floor_and_the_total(self):
        spec = get_case("norne-co2").control_spec()
        rng = np.random.default_rng(7)
        for _ in range(300):
            x = spec.enforce_total(rng.uniform(0.0, spec.upper.max(), spec.size))
            assert np.all(x >= spec.lower - 1e-9)
            assert x.sum() == pytest.approx(spec.total, rel=1e-9)


class TestCompletionLayers:
    """Restricting where a well is perforated.

    Measured on the 12-year case, moving the injectors from the published
    layers 1-22 down to 12-22 changed recycling from 2.01 Mt to 2.04 Mt -- no
    effect, because the published completions already reach the bottom of the
    column. The option stays because it is a reasonable thing to vary; the
    default leaves the published model alone.
    """

    def test_the_default_keeps_every_published_completion(self):
        from runsim.cases.norne_co2 import INJECTOR_LAYERS, PRODUCER_LAYERS

        assert INJECTOR_LAYERS is None
        assert PRODUCER_LAYERS is None

    @needs_jutuldarcy
    def test_a_window_drops_completions_outside_it(self, tmp_path):
        case = get_case("norne-co2")
        published = case.prepare(output_dir=tmp_path / "all", injection_years=2).read_text()
        deep = case.prepare(
            output_dir=tmp_path / "deep", injection_years=2, injector_layers=(12, 22)
        ).read_text()

        def injector_layers(deck):
            block = re.search(r"^COMPDAT.*?^/", deck, re.MULTILINE | re.DOTALL).group(0)
            found = re.findall(r"'(?:C|F)-[\w-]+' \d+ \d+ (\d+) (\d+)", block)
            return [int(top) for top, _ in found]

        assert min(injector_layers(published)) == 1
        assert min(injector_layers(deep)) == 12

    @needs_jutuldarcy
    def test_an_interval_is_clipped_not_just_filtered(self, tmp_path):
        """A completion spanning the window's edge must not perforate outside
        it -- filtering whole records alone would leave layers above the window."""
        case = get_case("norne-co2")
        deck = case.prepare(
            output_dir=tmp_path, injection_years=2, injector_layers=(12, 22)
        ).read_text()
        block = re.search(r"^COMPDAT.*?^/", deck, re.MULTILINE | re.DOTALL).group(0)
        for top, bottom in re.findall(r"'(?:C|F)-[\w-]+' \d+ \d+ (\d+) (\d+)", block):
            assert 12 <= int(top) <= int(bottom) <= 22

    @needs_jutuldarcy
    def test_a_window_no_well_can_reach_is_refused(self, tmp_path):
        """C-4AH stops at layer 15; a window below that leaves it with nothing,
        and a silently uncompleted injector would just stop injecting."""
        case = get_case("norne-co2")
        with pytest.raises(ValueError, match="no completion inside layers"):
            case.prepare(output_dir=tmp_path, injection_years=2, injector_layers=(16, 22))

    @needs_jutuldarcy
    def test_restart_output_is_off_by_default(self, tmp_path):
        case = get_case("norne-co2")
        deck = case.prepare(output_dir=tmp_path / "off", injection_years=2).read_text()
        assert not re.search(r"^RPTRST\b", deck, re.MULTILINE)

    @needs_jutuldarcy
    def test_restart_output_can_be_asked_for(self, tmp_path):
        """Well totals say what came out; only the restart says where the plume is."""
        case = get_case("norne-co2")
        deck = case.prepare(
            output_dir=tmp_path / "on", injection_years=2, restart_output=True
        ).read_text()
        assert re.search(r"^RPTRST\b", deck, re.MULTILINE)


class TestBrineVoidage:
    """Brine production sized against what is actually being injected.

    The producers exist for pressure management, so a fixed target silently
    changes the study when the field rate changes: 8,800 sm3/day is roughly
    voidage-balanced at 2 Mt/yr but twice the voidage at 1 Mt/yr, which draws
    the field down and charges disposal on brine it did not need to lift.
    """

    def _target(self, deck_text):
        rates = re.findall(r"'OPEN' 'WRAT' 1\* ([\d.]+)", deck_text)
        return sum(float(r) for r in rates)

    @needs_jutuldarcy
    def test_it_scales_with_the_injected_volume(self, tmp_path):
        from runsim.cases.norne_co2 import CO2_SURFACE_DENSITY

        case = get_case("norne-co2")
        targets = {}
        for mt in (2.0, 1.0):
            total = mt * 1e9 / CO2_SURFACE_DENSITY / 365.25
            spec = case.control_spec(total_rate=total, min_rate=0.0)
            deck = case.apply_controls(
                spec.initial, output_dir=tmp_path / f"{mt}", injection_years=2
            )
            targets[mt] = self._target(deck.read_text())
        assert targets[2.0] / targets[1.0] == pytest.approx(2.0, rel=1e-6)

    @needs_jutuldarcy
    def test_the_design_rate_writes_the_voidage_matched_target(self, tmp_path):
        from runsim.cases.norne_co2 import BRINE_TARGET_RATE

        case = get_case("norne-co2")
        deck = case.prepare(output_dir=tmp_path, injection_years=2)
        assert self._target(deck.read_text()) == pytest.approx(BRINE_TARGET_RATE, rel=1e-6)

    def test_the_target_tracks_the_design_rate(self):
        """The 8,800 sm3/day figure was measured at 2 Mt/yr. At the 1.5 Mt/yr
        design rate voidage scales with it, giving 6,600 -- if this is ever
        pinned to a constant again, a rate study stops being controlled."""
        from runsim.cases.norne_co2 import BRINE_TARGET_RATE, DESIGN_RATE_MTPA

        assert DESIGN_RATE_MTPA == 1.5
        assert BRINE_TARGET_RATE == pytest.approx(8800.0 * 1.5 / 2.0, rel=1e-6)

    @needs_jutuldarcy
    def test_it_never_exceeds_the_facility_cap(self, tmp_path):
        """The 65,000 bbl/day limit is a facility constraint, so a large
        injection rate must not scale brine past it."""
        from runsim.cases.norne_co2 import BRINE_RATE_CAP, CO2_SURFACE_DENSITY

        case = get_case("norne-co2")
        total = 8.0 * 1e9 / CO2_SURFACE_DENSITY / 365.25
        # The per-well ceiling is a tubing limit, so nine wells cannot deliver
        # 8 Mt/yr; lift it for this test, which is about the brine facility.
        spec = case.control_spec(total_rate=total, min_rate=0.0, max_rate=total)
        deck = case.apply_controls(spec.initial, output_dir=tmp_path, injection_years=2)
        # Each producer's rate is written to two decimals, so the field total
        # carries up to 11 x 0.005 sm3/day of rounding -- far below anything
        # that matters, but more than a 1e-6 relative tolerance allows.
        assert self._target(deck.read_text()) == pytest.approx(BRINE_RATE_CAP, abs=0.1)

    @needs_jutuldarcy
    def test_an_explicit_rate_still_wins(self, tmp_path):
        case = get_case("norne-co2")
        deck = case.apply_controls(
            case.control_spec().initial,
            output_dir=tmp_path,
            injection_years=2,
            brine_rate=5500.0,
        )
        assert self._target(deck.read_text()) == pytest.approx(5500.0, rel=1e-6)

    def test_the_cap_is_65000_barrels_per_day(self):
        from runsim.cases.norne_co2 import BRINE_RATE_CAP

        assert BRINE_RATE_CAP / 0.158987 == pytest.approx(65_000.0, rel=1e-6)
