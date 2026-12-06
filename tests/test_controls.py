"""Reading well controls back out of a deck.

The whole file exists because of one detail: Eclipse abbreviates runs of
defaulted items as ``N*``, which is one token occupying N positions. Splitting a
record on whitespace and indexing the result reads the wrong item -- a
producer's BHP limit comes back as its liquid rate, which is a plausible-looking
number in the wrong units.
"""

from __future__ import annotations

import numpy as np
import pytest

from runsim.viz.controls import _expand, control_table, parse_well_controls

INJECTOR_DECK = """\
WCONINJE
  'C-1H' 'GAS' 'OPEN' 'RATE' 144923.86 1* 413.7 /
  'C-2H' 'GAS' 'OPEN' 'RATE' 324302.55 1* 413.7 /
/
WCONPROD
  'B-1BH' 'OPEN' 'WRAT' 1* 600.00 3* 206.8 /
  'K-3H' 'OPEN' 'WRAT' 1* 600.00 3* 206.8 /
/
"""

TWO_PERIODS = (
    INJECTOR_DECK
    + """\
WCONINJE
  'C-1H' 'GAS' 'OPEN' 'RATE' 172329.15 1* 413.7 /
  'C-2H' 'GAS' 'OPEN' 'RATE' 295774.38 1* 413.7 /
/
"""
)


class TestExpand:
    def test_it_expands_a_run_of_defaults(self):
        assert _expand("'A' 'OPEN' 'WRAT' 1* 600.0 3* 206.8 /") == [
            "A",
            "OPEN",
            "WRAT",
            "*",
            "600.0",
            "*",
            "*",
            "*",
            "206.8",
        ]

    def test_a_bare_star_is_one_item(self):
        assert _expand("'A' * 1.0 /") == ["A", "*", "1.0"]

    def test_it_strips_quotes_and_the_terminator(self):
        assert _expand("'C-1H' 'GAS' /")[0] == "C-1H"


class TestParse:
    def test_injector_items_land_in_the_right_places(self):
        controls = parse_well_controls(INJECTOR_DECK)
        first = controls["C-1H"][0]
        assert first["duty"] == "injector"
        assert first["phase"] == "GAS"
        assert first["mode"] == "RATE"
        assert first["target"] == pytest.approx(144923.86)
        assert first["bhp_limit"] == pytest.approx(413.7)
        assert first["bhp_kind"] == "max"

    def test_producer_bhp_is_not_confused_with_its_rate(self):
        """The bug this guards. Without expanding ``3*``, item 9 lands on the
        liquid rate and the BHP limit is read as 600 sm3/day -- a number that
        looks like a pressure only if you are not checking."""
        first = parse_well_controls(INJECTOR_DECK)["B-1BH"][0]
        assert first["target"] == pytest.approx(600.0)
        assert first["bhp_limit"] == pytest.approx(206.8)
        assert first["bhp_kind"] == "min"

    def test_every_control_block_becomes_a_period(self):
        controls = parse_well_controls(TWO_PERIODS)
        assert [p["period"] for p in controls["C-1H"]] == [0, 1]
        assert controls["C-1H"][1]["target"] == pytest.approx(172329.15)

    def test_producers_and_injectors_are_both_found(self):
        controls = parse_well_controls(INJECTOR_DECK)
        assert set(controls) == {"C-1H", "C-2H", "B-1BH", "K-3H"}


class _Summary:
    """Just enough SummaryData for the table."""

    def __init__(self, wells):
        self.wells = wells
        self.days = np.arange(len(next(iter(wells.values()))["WBHP"])) * 182.625


class TestFieldInjectionRate:
    def test_it_sums_the_injectors(self):
        from runsim.viz.controls import field_injection_rate

        summary = _Summary(
            {
                "C-1H": {"WBHP": [250.0, 250.0], "WGIR": [100.0, 120.0]},
                "C-2H": {"WBHP": [250.0, 250.0], "WGIR": [200.0, 180.0]},
            }
        )
        total = field_injection_rate(summary, ["C-1H", "C-2H"])
        assert total == pytest.approx([300.0, 300.0])

    def test_a_missing_well_contributes_nothing_rather_than_raising(self):
        """A partial well list should still total. Raising here would make the
        constraint check fail on a run that merely did not report one well."""
        from runsim.viz.controls import field_injection_rate

        summary = _Summary({"C-1H": {"WBHP": [250.0], "WGIR": [100.0]}})
        assert field_injection_rate(summary, ["C-1H", "GONE"]) == pytest.approx([100.0])

    def test_producers_are_excluded_by_the_caller(self):
        """WGIR exists for every well and is zero on a producer, so including
        one is harmless -- but the total must come from the injector list."""
        from runsim.viz.controls import field_injection_rate

        summary = _Summary(
            {
                "C-1H": {"WBHP": [250.0], "WGIR": [100.0]},
                "K-3H": {"WBHP": [250.0], "WGIR": [0.0]},
            }
        )
        assert field_injection_rate(summary, ["C-1H"]) == pytest.approx([100.0])


class TestFieldProductionRate:
    def test_it_sums_the_named_keyword(self):
        from runsim.viz.controls import field_production_rate

        summary = _Summary(
            {
                "K-3H": {"WBHP": [250.0, 250.0], "WGPR": [10.0, 500.0], "WWPR": [600.0, 100.0]},
                "B-1BH": {"WBHP": [250.0, 250.0], "WGPR": [0.0, 5.0], "WWPR": [600.0, 600.0]},
            }
        )
        wells = ["K-3H", "B-1BH"]
        assert field_production_rate(summary, wells, "WGPR") == pytest.approx([10.0, 505.0])
        assert field_production_rate(summary, wells, "WWPR") == pytest.approx([1200.0, 700.0])

    def test_brine_falls_as_gas_rises_on_the_same_well(self):
        """The mechanism the figure exists to show: a producer that takes CO2
        breakthrough makes gas instead of water, drops onto its BHP floor and
        under-delivers its share of the brine target."""
        from runsim.viz.controls import field_production_rate

        summary = _Summary(
            {"K-3H": {"WBHP": [250.0, 206.8], "WGPR": [0.0, 500.0], "WWPR": [600.0, 96.0]}}
        )
        gas = field_production_rate(summary, ["K-3H"], "WGPR")
        brine = field_production_rate(summary, ["K-3H"], "WWPR")
        assert gas[-1] > gas[0]
        assert brine[-1] < brine[0]


class TestControlTable:
    def test_it_reports_the_span_of_targets_across_periods(self):
        summary = _Summary({w: {"WBHP": [250.0, 260.0]} for w in ("C-1H", "C-2H")})
        table = control_table(TWO_PERIODS, summary, injectors=["C-1H"])
        assert table.loc["C-1H", "target min"] == pytest.approx(144923.86)
        assert table.loc["C-1H", "target max"] == pytest.approx(172329.15)

    def test_a_producer_sitting_on_its_floor_is_flagged(self):
        """A producer at its BHP floor has left rate control: it is on pressure
        and no longer delivering its water target, which is invisible in the
        deck and in the rate columns."""
        summary = _Summary({"B-1BH": {"WBHP": [260.0, 206.8]}, "K-3H": {"WBHP": [260.0, 240.0]}})
        table = control_table(INJECTOR_DECK, summary, producers=["B-1BH", "K-3H"])
        assert bool(table.loc["B-1BH", "limit reached"])
        assert not bool(table.loc["K-3H", "limit reached"])

    def test_shut_in_zeros_do_not_count_as_the_minimum(self):
        """A closed well reports 0 bar. Taken as a pressure it is below every
        floor, so every well that ever shut in would report as limit-reached."""
        summary = _Summary({"K-3H": {"WBHP": [0.0, 260.0, 240.0]}})
        table = control_table(INJECTOR_DECK, summary, producers=["K-3H"])
        assert table.loc["K-3H", "BHP min"] == pytest.approx(240.0)
        assert not bool(table.loc["K-3H", "limit reached"])

    def test_an_injector_far_from_its_ceiling_is_not_flagged(self):
        summary = _Summary({"C-1H": {"WBHP": [270.0, 280.0]}})
        table = control_table(INJECTOR_DECK, summary, injectors=["C-1H"])
        assert not bool(table.loc["C-1H", "limit reached"])
        assert table.loc["C-1H", "margin to limit"] == pytest.approx(413.7 - 280.0)


class TestUnitScaling:
    """Only CO2 rates convert. Brine is water, and a CO2 density applied to it
    gives a number with the right units and no meaning."""

    def test_injector_targets_scale_but_producer_targets_do_not(self):
        summary = _Summary(
            {w: {"WBHP": [250.0, 250.0]} for w in ("C-1H", "C-2H", "B-1BH", "K-3H")}
        )
        plain = control_table(INJECTOR_DECK, summary, injectors=["C-1H"], producers=["B-1BH"])
        scaled = control_table(
            INJECTOR_DECK,
            summary,
            injectors=["C-1H"],
            producers=["B-1BH"],
            injector_rate_scale=2.0,
        )
        assert scaled.loc["C-1H", "target min"] == pytest.approx(
            plain.loc["C-1H", "target min"] * 2.0
        )
        assert scaled.loc["B-1BH", "target min"] == pytest.approx(plain.loc["B-1BH", "target min"])

    def test_scaling_leaves_pressures_alone(self):
        summary = _Summary({w: {"WBHP": [250.0, 250.0]} for w in ("C-1H", "B-1BH")})
        scaled = control_table(
            INJECTOR_DECK, summary, injectors=["C-1H"], injector_rate_scale=6.7e-7
        )
        assert scaled.loc["C-1H", "BHP limit"] == pytest.approx(413.7)
        assert scaled.loc["C-1H", "BHP max"] == pytest.approx(250.0)
