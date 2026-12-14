from __future__ import annotations

import math

import numpy as np
import pytest

from runsim.adapters import cells, deck, testcases


@pytest.mark.parametrize("kind", ["block", "corner_point"])
def test_regular_grid_sizes_and_volumes(tmp_path, kind):
    c = deck.parse(
        testcases.write(tmp_path, kind=kind, n=(4, 3, 2), dx=50, dy=40, dz=10, top=1500)
    )
    corners = cells.corner_points(c.grid)
    dx, dy, dz = cells.cell_sizes(corners)
    assert np.allclose(dx, 50) and np.allclose(dy, 40) and np.allclose(dz, 10)
    assert np.allclose(cells.cell_volumes(corners), 50 * 40 * 10)
    assert corners[:, :, 2].min() == 1500 and corners[:, :, 2].max() == 1520


def test_block_and_corner_point_describe_the_same_cells(tmp_path):
    a = cells.corner_points(
        deck.parse(testcases.write(tmp_path / "a", kind="block", n=(3, 3, 2))).grid
    )
    b = cells.corner_points(
        deck.parse(testcases.write(tmp_path / "b", kind="corner_point", n=(3, 3, 2))).grid
    )
    assert np.allclose(np.sort(a, axis=1), np.sort(b, axis=1))


def test_fault_throw_moves_one_side_down(tmp_path):
    c = deck.parse(
        testcases.write(tmp_path, kind="corner_point", n=(4, 2, 1), top=1000, dz=10, fault_throw=3)
    )
    z = cells.corner_points(c.grid)[:, :, 2]
    assert z[0].min() == 1000 and z[3].min() == 1003  # the right half of the grid dropped by 3 m


def test_peaceman_matches_the_textbook_value(tmp_path):
    c = deck.parse(testcases.write(tmp_path, n=(3, 3, 1), dx=100, dy=100, dz=10, perm=100))
    wi = cells.peaceman_wi(c, cells.corner_points(c.grid))["INJ"][0]
    k = 100 * cells.MD
    r0 = 0.28 * math.sqrt(2) * 100 / 2  # isotropic: r0 = 0.198 dx
    assert wi == pytest.approx(
        2 * math.pi * k * 10 / math.log(r0 / 0.1), rel=1e-9
    )  # diameter 0.2 m in the deck


def test_a_transmissibility_factor_is_converted(tmp_path):
    text = testcases.water_oil(n=(3, 3, 1)).replace(
        "'OPEN' 1* 1* 0.2 /\n 'PROD'", "'OPEN' 1* 5.0 /\n 'PROD'"
    )
    p = tmp_path / "X.DATA"
    p.write_text(text)
    c = deck.parse(p)
    assert c.wells["INJ"].connections[0].cf == 5.0
    wi = cells.peaceman_wi(c, cells.corner_points(c.grid))["INJ"][0]
    assert wi == pytest.approx(5.0 * 1e-3 / 1e5 / 86400)


def test_connections_to_inactive_cells_and_other_units_are_refused(tmp_path):
    c = deck.parse(testcases.write(tmp_path, n=(3, 3, 1)))
    c.grid.actnum[0] = 0
    with pytest.raises(deck.DeckError, match="inactive cell"):
        cells.peaceman_wi(c, cells.corner_points(c.grid))
    c.grid.actnum[0] = 1
    c.unit_system = "field"
    with pytest.raises(deck.DeckError, match="FIELD is not supported"):
        cells.peaceman_wi(c, cells.corner_points(c.grid))


@pytest.mark.parametrize("n", [(3, 2, 2), (4, 3, 1)])
def test_a_block_grid_converts_to_the_same_corner_point_grid(tmp_path, n):
    block = deck.parse(testcases.write(tmp_path / "b", kind="block", n=n, dx=30, dy=20, dz=5)).grid
    cp = deck.parse(
        testcases.write(tmp_path / "c", kind="corner_point", n=n, dx=30, dy=20, dz=5)
    ).grid
    coord, zcorn = cells.to_corner_point(block)
    assert np.allclose(coord, cp.arrays["coord"]) and np.allclose(zcorn, cp.arrays["zcorn"])
    assert (
        cells.to_corner_point(cp)[0] is cp.arrays["coord"]
    )  # already corner-point: passed through
