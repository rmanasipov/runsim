"""Rate unit conversions.

The factor depends on the CO2 surface density assumed, so the property that
matters is not the arithmetic -- it is that the display conversion and the
objective's pricing use the same density. A study quoting Mt/yr under one
density while scoring under another is inconsistent in a way no plot reveals.
"""

from __future__ import annotations

import numpy as np
import pytest

from runsim.cases.norne_co2 import (
    CO2_SURFACE_DENSITY,
    DESIGN_RATE_MTPA,
    MAX_WELL_RATE,
    MAX_WELL_TONNES_PER_DAY,
    MIN_WELL_FRACTION,
    MIN_WELL_RATE,
    TOTAL_INJECTION_RATE,
)
from runsim.optimize.objectives import CASH_FLOW_CO2_SURFACE_DENSITY, CO2StoreCashFlow
from runsim.units import from_mtpa, mtpa_per_sm3_day, to_mtpa, tonnes_per_day


class TestAgreementWithTheObjective:
    def test_the_case_and_the_objective_share_one_density(self):
        """If these ever diverge, every rate in the notebook is quoted under a
        different density from the one the money is computed with."""
        assert CO2_SURFACE_DENSITY == CASH_FLOW_CO2_SURFACE_DENSITY

    def test_conversion_matches_the_objective_tonnes(self):
        objective = CO2StoreCashFlow()
        rate = TOTAL_INJECTION_RATE
        assert float(to_mtpa(rate, CASH_FLOW_CO2_SURFACE_DENSITY)) == pytest.approx(
            objective.tonnes(rate) * 365.25 / 1e6
        )


class TestConversions:
    def test_the_design_rate_round_trips_to_its_own_name(self):
        assert float(to_mtpa(TOTAL_INJECTION_RATE, CO2_SURFACE_DENSITY)) == pytest.approx(
            DESIGN_RATE_MTPA
        )

    def test_the_ceiling_is_in_tonnes_per_day(self):
        assert float(tonnes_per_day(MAX_WELL_RATE, CO2_SURFACE_DENSITY)) == pytest.approx(
            MAX_WELL_TONNES_PER_DAY
        )

    def test_the_floor_is_its_fraction_of_the_field(self):
        assert float(to_mtpa(MIN_WELL_RATE, CO2_SURFACE_DENSITY)) == pytest.approx(
            MIN_WELL_FRACTION * DESIGN_RATE_MTPA
        )

    def test_it_round_trips(self):
        rates = np.array([1.0, 1e3, TOTAL_INJECTION_RATE])
        back = from_mtpa(to_mtpa(rates, CO2_SURFACE_DENSITY), CO2_SURFACE_DENSITY)
        assert back == pytest.approx(rates)

    def test_it_is_linear_so_a_sum_converts_like_its_parts(self):
        """Rates are summed across wells before and after conversion in different
        places; the two orders must agree."""
        parts = np.array([111_391.0, 247_536.0, 542_476.0])
        assert float(to_mtpa(parts.sum(), CO2_SURFACE_DENSITY)) == pytest.approx(
            float(to_mtpa(parts, CO2_SURFACE_DENSITY).sum())
        )

    def test_it_accepts_arrays_and_keeps_their_shape(self):
        schedule = np.full((4, 9), TOTAL_INJECTION_RATE / 9)
        converted = to_mtpa(schedule, CO2_SURFACE_DENSITY)
        assert converted.shape == (4, 9)
        assert converted.sum(axis=1) == pytest.approx(np.full(4, DESIGN_RATE_MTPA))


class TestBrineIsNotConverted:
    def test_the_factor_is_documented_as_co2_only(self):
        """Produced brine is water. Nothing stops a caller passing a brine rate
        to `to_mtpa`, so the guard is that the notebooks and plot functions never
        do -- `plot_production_rates` scales the CO2 row only, and
        `control_table` scales injector targets only. Both are tested where they
        live; this records why."""
        assert mtpa_per_sm3_day(CO2_SURFACE_DENSITY) > 0
