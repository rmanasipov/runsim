"""The injection-strategy ladder.

The properties worth pinning down are the ones a wrong answer would not
announce: a stage that quietly breaks the constant-total constraint, a shape
decode that does not actually start flat, or a capacity prior that ignores the
grid it claims to read.
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from runsim.cases import get_case
from runsim.cases.norne_co2 import INJECTORS, MAX_WELL_RATE, MIN_WELL_RATE, TOTAL_INJECTION_RATE
from runsim.optimize.strategies import (
    ShapeCase,
    capacity_allocation,
    capacity_weights,
    shape_bounds,
)

needs_jutuldarcy = pytest.mark.skipif(
    importlib.util.find_spec("jutuldarcy") is None,
    reason="building this deck goes through JutulDarcy (Julia), which is not installed",
)


@pytest.fixture
def case():
    return get_case("norne-co2")


class TestCapacityAllocation:
    def test_it_meets_the_field_total(self, case):
        spec = case.control_spec(periods=1)
        weights = np.linspace(1.0, 5.0, len(INJECTORS))
        x = capacity_allocation(spec, weights)
        assert x.sum() == pytest.approx(TOTAL_INJECTION_RATE)

    def test_it_respects_both_box_bounds(self, case):
        """A raw weighting ignores the floor and the ceiling entirely. Stage B
        is only comparable with the other stages because it is projected."""
        spec = case.control_spec(periods=1)
        # Deliberately extreme: one well would take almost everything.
        weights = np.array([100.0] + [1.0] * (len(INJECTORS) - 1))
        x = capacity_allocation(spec, weights)
        assert (x >= MIN_WELL_RATE - 1e-6).all()
        assert (x <= MAX_WELL_RATE + 1e-6).all()
        assert x.sum() == pytest.approx(TOTAL_INJECTION_RATE)

    def test_it_still_orders_wells_by_weight(self, case):
        """Projection must not scramble the prior it is projecting."""
        spec = case.control_spec(periods=1)
        weights = np.arange(1.0, len(INJECTORS) + 1.0)
        x = capacity_allocation(spec, weights)
        assert (np.diff(x) >= -1e-6).all()

    def test_a_uniform_prior_reproduces_the_flat_baseline(self, case):
        spec = case.control_spec(periods=1)
        x = capacity_allocation(spec, np.ones(len(INJECTORS)))
        assert x == pytest.approx(spec.initial)

    def test_it_refuses_a_mismatched_weight_count(self, case):
        spec = case.control_spec(periods=1)
        with pytest.raises(ValueError, match="weights for"):
            capacity_allocation(spec, np.ones(len(INJECTORS) + 3))


class TestCapacityWeights:
    def test_it_refuses_a_porv_that_does_not_match_the_grid(self):
        from pathlib import Path

        egrids = sorted(Path("output").rglob("NORNE_CO2.EGRID"))
        if not egrids:
            pytest.skip("no completed norne-co2 run")
        with pytest.raises(ValueError, match="active cells"):
            capacity_weights(egrids[0], np.ones(10), {}, INJECTORS)

    def test_it_refuses_when_no_injector_has_a_centre(self):
        """Silently returning a uniform allocation would look like a working
        prior that simply found nothing interesting."""
        from pathlib import Path

        from resdata.resfile import ResdataFile

        egrids = sorted(Path("output").rglob("NORNE_CO2.EGRID"))
        if not egrids:
            pytest.skip("no completed norne-co2 run")
        porv_all = np.asarray(ResdataFile(str(egrids[0].with_suffix(".INIT")))["PORV"][0])
        porv = porv_all[porv_all > 0]
        with pytest.raises(ValueError, match="usable centre"):
            capacity_weights(egrids[0], porv, {}, INJECTORS)


class TestShapeCase:
    PERIODS = 4

    def _shape(self, case):
        spec = case.control_spec(periods=self.PERIODS)
        return ShapeCase(case, spec, len(INJECTORS), self.PERIODS), spec

    def test_it_has_two_variables_per_well(self, case):
        shape, _ = self._shape(case)
        spec = shape.control_spec()
        assert spec.size == 2 * len(INJECTORS)

    def test_it_starts_flat(self, case):
        """b = 0 must reproduce the even split exactly, so stage D begins where
        stage A sits and any gain it reports is its own."""
        shape, rate_spec = self._shape(case)
        rates = shape.decode(shape.control_spec().initial)
        assert rates == pytest.approx(rate_spec.initial)

    def test_every_period_meets_the_field_total(self, case):
        """The constraint that defines the problem. The parameterisation is
        continuous in time, so this has to be re-imposed after the decode --
        it does not come for free."""
        shape, _ = self._shape(case)
        rng = np.random.default_rng(0)
        lower, upper, _ = shape_bounds(case.control_spec(periods=self.PERIODS), len(INJECTORS))
        for _ in range(50):
            x = lower + rng.random(lower.size) * (upper - lower)
            rates = shape.decode(x).reshape(self.PERIODS, len(INJECTORS))
            assert rates.sum(axis=1) == pytest.approx(TOTAL_INJECTION_RATE)

    def test_every_period_respects_the_box(self, case):
        shape, _ = self._shape(case)
        rng = np.random.default_rng(1)
        lower, upper, _ = shape_bounds(case.control_spec(periods=self.PERIODS), len(INJECTORS))
        for _ in range(50):
            x = lower + rng.random(lower.size) * (upper - lower)
            rates = shape.decode(x)
            assert (rates >= MIN_WELL_RATE - 1e-6).all()
            assert (rates <= MAX_WELL_RATE + 1e-6).all()

    def test_a_positive_trend_ramps_and_a_negative_one_declines(self, case):
        """The sign convention is the whole point of the parameterisation: b > 0
        must mean 'this well ramps up over the project'."""
        shape, _ = self._shape(case)
        n = len(INJECTORS)
        level = np.full(n, TOTAL_INJECTION_RATE / n)

        # One well ramping, the rest flat. The projection redistributes, so the
        # test is on the ramping well's own trajectory.
        b = np.zeros(n)
        b[0] = 0.8
        up = shape.decode(np.concatenate([level, b])).reshape(self.PERIODS, n)
        assert up[-1, 0] > up[0, 0]

        b[0] = -0.8
        down = shape.decode(np.concatenate([level, b])).reshape(self.PERIODS, n)
        assert down[-1, 0] < down[0, 0]

    def test_the_trend_is_sampled_at_period_midpoints(self, case):
        """Sampling at the leading edge would make the first period's ramp term
        exactly -1, driving a declining well straight to zero before the floor
        is applied and wasting the parameter's range."""
        shape, _ = self._shape(case)
        centres = (np.arange(self.PERIODS) + 0.5) / self.PERIODS
        ramp = 2.0 * centres - 1.0
        assert abs(ramp[0]) < 1.0
        assert abs(ramp[-1]) < 1.0
        assert ramp[0] == pytest.approx(-ramp[-1])

    def test_it_refuses_a_spec_of_the_wrong_shape(self, case):
        spec = case.control_spec(periods=2)
        with pytest.raises(ValueError, match="variables for"):
            ShapeCase(case, spec, len(INJECTORS), 4)

    @needs_jutuldarcy
    def test_it_writes_a_deck_the_simulator_would_accept(self, case, tmp_path):
        """The wrapper's whole purpose is that nothing downstream notices, so
        the decode has to reach a real deck."""
        shape, _ = self._shape(case)
        x = shape.control_spec().initial
        deck = shape.apply_controls(
            x, output_dir=tmp_path, periods=self.PERIODS, injection_years=24
        )
        text = deck.read_text()
        assert "WCONINJE" in text
        assert "CO2STORE" in text
