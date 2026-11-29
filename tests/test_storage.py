"""Tests for the CO2 storage capacity helpers.

The trapping breakdown is easy to get subtly wrong -- one of the keywords that
looks like it belongs in it does not -- so the arithmetic is pinned here.
"""

import numpy as np
import pytest

from runsim.io.summary import SummaryData
from runsim.viz.storage import TRAPPING_MECHANISMS, trapping_inventory


def summary(**totals):
    days = np.array([0.0, 365.25, 730.5])
    field = {k: np.asarray(v, dtype=float) for k, v in totals.items()}
    return SummaryData(days, field, {}, source="opm-flow")


class TestTrappingInventory:
    def test_masses_come_back_in_tonnes(self):
        """The CO2STORE keywords are in kilogrammes."""
        inventory = trapping_inventory(
            summary(
                FGMIP=[0.0, 1_000_000.0, 2_000_000.0],
                FGMGP=[0.0, 600_000.0, 1_200_000.0],
                FGMDS=[0.0, 400_000.0, 800_000.0],
                FGMMO=[0.0, 500_000.0, 900_000.0],
            )
        )
        assert inventory["total"][-1] == pytest.approx(2000.0)
        assert inventory["dissolved in brine"][-1] == pytest.approx(800.0)

    def test_residual_is_free_gas_that_is_not_mobile(self):
        inventory = trapping_inventory(
            summary(
                FGMIP=[0.0, 1000.0, 1000.0],
                FGMGP=[0.0, 600.0, 600.0],
                FGMDS=[0.0, 400.0, 400.0],
                FGMMO=[0.0, 250.0, 250.0],
            )
        )
        assert inventory["mobile free gas"][-1] == pytest.approx(0.25)
        assert inventory["residually trapped"][-1] == pytest.approx(0.35)

    def test_the_mechanisms_sum_to_the_total(self):
        s = summary(
            FGMIP=[0.0, 1000.0, 3000.0],
            FGMGP=[0.0, 700.0, 2200.0],
            FGMDS=[0.0, 300.0, 800.0],
            FGMMO=[0.0, 400.0, 1500.0],
        )
        inventory = trapping_inventory(s)
        parts = sum(inventory[name] for name, _ in TRAPPING_MECHANISMS)
        assert parts == pytest.approx(inventory["total"])

    def test_mobile_can_never_exceed_the_free_phase(self):
        """A simulator reporting FGMMO > FGMGP would otherwise produce a
        negative residual band."""
        inventory = trapping_inventory(
            summary(
                FGMIP=[0.0, 1000.0, 1000.0],
                FGMGP=[0.0, 600.0, 600.0],
                FGMDS=[0.0, 400.0, 400.0],
                FGMMO=[0.0, 900.0, 900.0],
            )
        )
        assert inventory["residually trapped"][-1] == pytest.approx(0.0)
        assert inventory["mobile free gas"][-1] == pytest.approx(0.6)

    def test_without_fgmmo_everything_free_counts_as_mobile(self):
        """Better to say all of it is mobile than to invent a split."""
        inventory = trapping_inventory(
            summary(
                FGMIP=[0.0, 1000.0, 1000.0],
                FGMGP=[0.0, 600.0, 600.0],
                FGMDS=[0.0, 400.0, 400.0],
            )
        )
        assert inventory["mobile free gas"][-1] == pytest.approx(0.6)
        assert inventory["residually trapped"][-1] == pytest.approx(0.0)

    def test_fgmtr_is_ignored(self):
        """OPM's FGMTR comes back many times larger than the total in place --
        781 Mt against 37.5 Mt on the Norne CO2 case -- so it is not an
        inventory and must not reach the breakdown."""
        inventory = trapping_inventory(
            summary(
                FGMIP=[0.0, 1000.0, 1000.0],
                FGMGP=[0.0, 600.0, 600.0],
                FGMDS=[0.0, 400.0, 400.0],
                FGMMO=[0.0, 250.0, 250.0],
                FGMTR=[0.0, 21_000.0, 21_000.0],
            )
        )
        assert inventory["total"][-1] == pytest.approx(1.0)
        assert sum(inventory[n][-1] for n, _ in TRAPPING_MECHANISMS) == pytest.approx(1.0)

    def test_a_run_without_mass_keywords_says_so(self):
        """JutulDarcy reports none of them; a silent zero would read as 'no CO2
        stored' rather than 'not measured here'."""
        with pytest.raises(KeyError, match="CO2 mass keywords"):
            trapping_inventory(summary(FGIT=[0.0, 1e6, 2e6], FGPT=np.zeros(3)))

    def test_the_error_names_the_simulator_that_does_report_them(self):
        with pytest.raises(KeyError, match="OPM Flow"):
            trapping_inventory(summary(FGIT=[0.0, 1e6, 2e6]))


class TestMechanismOrder:
    def test_least_secure_first(self):
        """The stack plots bottom-up, so mobile gas has to lead for the figure
        to read as increasing security."""
        assert [name for name, _ in TRAPPING_MECHANISMS] == [
            "mobile free gas",
            "residually trapped",
            "dissolved in brine",
        ]

    def test_every_mechanism_has_a_colour(self):
        assert all(colour.startswith("#") for _, colour in TRAPPING_MECHANISMS)
