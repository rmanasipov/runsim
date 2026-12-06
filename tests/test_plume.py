"""Plan views of the CO2 plume.

The thing worth guarding here is the difference between the two map modes.
Saturation and volume answer different questions, and the one that looks right
at every step -- saturation -- is the one that stops discriminating late in a
project, which is exactly when the figure gets used.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from runsim.viz.plume import (
    PLUME_THRESHOLD,
    plume_footprint,
    plume_map,
    plume_volume_map,
    restart_steps,
)

SNAPSHOTS = Path(__file__).resolve().parent.parent / "output" / "nb-co2-opm" / "snapshots"


def _case(tag: str) -> tuple[Path, Path, Path]:
    out = SNAPSHOTS / tag / "out"
    unrst = out / "NORNE_CO2.UNRST"
    if not unrst.is_file():
        pytest.skip(f"no restart output for {tag}; run the CO2 notebook's snapshot cell")
    return out / "NORNE_CO2.EGRID", out / "NORNE_CO2.INIT", unrst


@pytest.fixture(scope="module")
def best():
    return _case("best")


class TestPlumeMap:
    def test_it_returns_a_plan_view_of_the_grid(self, best):
        egrid, _, unrst = best
        plan = plume_map(egrid, unrst, step=-1)
        assert plan.shape == (112, 46)

    def test_inactive_columns_are_nan_not_zero(self, best):
        """Zero would plot as 'no CO2 here', which is a claim about the
        reservoir. NaN plots as 'not reservoir', which is the truth."""
        egrid, _, unrst = best
        plan = plume_map(egrid, unrst, step=-1)
        assert np.isnan(plan).any()

    def test_the_plume_grows(self, best):
        egrid, _, unrst = best
        early = plume_map(egrid, unrst, step=4)
        late = plume_map(egrid, unrst, step=-1)
        assert np.count_nonzero(late > PLUME_THRESHOLD) > np.count_nonzero(early > PLUME_THRESHOLD)

    def test_it_refuses_an_unknown_reduction(self, best):
        egrid, _, unrst = best
        with pytest.raises(ValueError, match="reduce must be"):
            plume_map(egrid, unrst, reduce="median")


class TestVolumeMap:
    def test_it_weights_saturation_by_pore_volume(self, best):
        """A thick high-porosity column and a thin tight one hold different
        amounts of CO2 at the same saturation. The saturation map cannot say so."""
        egrid, init, unrst = best
        volume = plume_volume_map(egrid, init, unrst, step=-1)
        assert np.nansum(volume) > 0
        assert np.nanmax(volume) > 0

    def test_it_discriminates_where_saturation_has_saturated(self, best):
        """The reason this function exists. By the end of injection the
        saturation footprint is near-uniform over the swept area, so it can no
        longer tell two schedules apart; the volume map still varies."""
        egrid, init, unrst = best
        swept = plume_map(egrid, unrst, step=-1) > PLUME_THRESHOLD
        saturation = plume_map(egrid, unrst, step=-1)[swept]
        volume = plume_volume_map(egrid, init, unrst, step=-1)[swept]

        def spread(a):
            return float(np.nanstd(a) / np.nanmean(a))

        assert spread(volume) > spread(saturation)

    def test_it_refuses_a_porv_that_does_not_match(self, best, tmp_path):
        egrid, _, unrst = best
        with pytest.raises((ValueError, OSError, KeyError)):
            plume_volume_map(egrid, tmp_path / "missing.INIT", unrst)


class TestFootprint:
    def test_area_is_monotone_while_injecting(self, best):
        """CO2 keeps going in for the whole 24 years, so the swept area can
        level off but must never shrink."""
        egrid, _, unrst = best
        _, area = plume_footprint(egrid, unrst)
        assert (np.diff(area) >= -1e-9).all()

    def test_it_covers_every_restart_step(self, best):
        egrid, _, unrst = best
        steps, area = plume_footprint(egrid, unrst)
        assert steps.size == restart_steps(unrst) == area.size

    def test_it_starts_empty(self, best):
        """EQUIL puts the gas-water contact above the model, so the field
        initialises fully brine-filled and step zero has no plume at all."""
        egrid, _, unrst = best
        _, area = plume_footprint(egrid, unrst)
        assert area[0] == 0.0
