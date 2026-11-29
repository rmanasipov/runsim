"""Tests for the plotting helpers that do not need matplotlib."""

import numpy as np
import pytest

from runsim.viz.comparison import _declares, _phase_row, layer_grid, simulated_actnum


@pytest.fixture
def oil_water_deck(tmp_path):
    deck = tmp_path / "OW.DATA"
    deck.write_text("RUNSPEC\nOIL\nWATER\nMETRIC\n")
    return deck


@pytest.fixture
def gas_water_deck(tmp_path):
    deck = tmp_path / "GW.DATA"
    deck.write_text("RUNSPEC\nWATER\nGAS\nMETRIC\n")
    return deck


class TestDeclares:
    def test_matches_a_bare_keyword_line(self):
        assert _declares("RUNSPEC\nWATER\n", "WATER")

    def test_ignores_a_keyword_inside_a_comment(self):
        assert not _declares("-- WATER is not declared\nOIL\n", "WATER")

    def test_ignores_a_keyword_inside_a_longer_word(self):
        assert not _declares("WATERTIGHT\n", "WATER")


class TestPhaseRow:
    def test_two_phase_oil_water(self, oil_water_deck):
        assert _phase_row("SWAT", 2, oil_water_deck) == 0
        assert _phase_row("SOIL", 2, oil_water_deck) == 1

    def test_two_phase_gas_water(self, gas_water_deck):
        assert _phase_row("SWAT", 2, gas_water_deck) == 0
        assert _phase_row("SGAS", 2, gas_water_deck) == 1

    def test_three_phase_uses_canonical_order(self, gas_water_deck):
        assert _phase_row("SWAT", 3, gas_water_deck) == 0
        assert _phase_row("SOIL", 3, gas_water_deck) == 1
        assert _phase_row("SGAS", 3, gas_water_deck) == 2

    def test_absent_phase_raises(self, oil_water_deck):
        with pytest.raises(KeyError, match="no SGAS"):
            _phase_row("SGAS", 2, oil_water_deck)

    def test_falls_back_when_the_deck_is_unreadable(self, tmp_path):
        assert _phase_row("SGAS", 2, tmp_path / "missing.DATA") == 1


class TestLayerGrid:
    def test_scatters_active_values_into_the_layer(self):
        actnum = np.array([1, 1, 0, 1])  # 2x2x1
        grid = layer_grid(np.array([10.0, 20.0, 30.0]), actnum, (2, 2, 1), layer=1)
        assert grid.shape == (2, 2)
        np.testing.assert_array_equal(grid[0], [10.0, 20.0])
        assert np.isnan(grid[1, 0])
        assert grid[1, 1] == 30.0

    def test_selects_the_requested_layer(self):
        actnum = np.ones(8)  # 2x2x2
        values = np.arange(8, dtype=float)
        np.testing.assert_array_equal(
            layer_grid(values, actnum, (2, 2, 2), layer=2).ravel(), [4, 5, 6, 7]
        )

    def test_a_count_mismatch_is_an_error(self):
        """The deck's ACTNUM and the simulator's processed grid can disagree --
        Norne loses 496 cells to MINPV and pinch-out. Scattering anyway would
        put every value in the wrong cell instead of failing visibly."""
        actnum = np.array([1, 1, 0, 1])
        with pytest.raises(ValueError, match="active cells"):
            layer_grid(np.array([10.0, 20.0]), actnum, (2, 2, 1), layer=1)

    def test_inactive_cells_are_nan(self):
        grid = layer_grid(np.array([]), np.zeros(4), (2, 2, 1), layer=1)
        assert np.isnan(grid).all()


class TestSimulatedActnum:
    """What the simulator settled on, not what the deck declared."""

    def _result(self, tmp_path, stem="CASE"):
        from runsim.io.results import RunResult

        return RunResult(
            case="c",
            simulator="opm-flow",
            ok=True,
            wall_time=0.0,
            deck=tmp_path / f"{stem}.DATA",
            output_dir=tmp_path,
        )

    def test_falls_back_when_there_is_no_egrid(self, tmp_path):
        """JutulDarcy keeps its mesh in memory, so there is nothing to read."""
        fallback = np.array([1, 0, 1, 1])
        got = simulated_actnum(self._result(tmp_path), fallback)
        assert got.tolist() == [1, 0, 1, 1]

    def test_no_egrid_and_no_fallback_is_an_error(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="EGRID"):
            simulated_actnum(self._result(tmp_path))
