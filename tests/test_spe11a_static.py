"""The SPE11-A static model: facies from the benchmark geometry, and the reporting regions.

Three things can go wrong here and only one of them is a crash:

* the facies map can be *subtly* wrong -- a polygon traversed the wrong way, a
  line index off by one -- and the deck would still run, with the wrong rock;
* the vertical frame can be flipped, putting box A at the top of the rig instead
  of the bottom, which changes every reported number;
* a cell can fall in no polygon and be given rock the benchmark does not have.

The strongest check available without a simulator is against `pyopmspe11`'s own
answer: `tests/data/spe11a_facies_28x12.npy` is its shapely mapping of the same
geometry, computed with its own parsing code and committed here as a fixture.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from runsim.cases import spe11a

REFERENCE = Path(__file__).parent / "data" / "spe11a_facies_28x12.npy"
REFERENCE_BENCHMARK = Path(__file__).parent / "data" / "spe11a_facies_280x120.npy"


def _source_blocks(text: str) -> list[list[tuple[int, int, float]]]:
    """Each `SOURCE` record of the schedule as ``[(i, k, kg/day), ...]``, one list per period."""
    schedule = text.split("SCHEDULE")[-1]
    blocks = []
    for body in re.findall(r"^SOURCE\n(.*?)^/", schedule, flags=re.S | re.M):
        records = []
        for line in body.strip().splitlines():
            i, _j, k, phase, rate = line.rstrip(" /").split()
            assert phase == "GAS", line
            records.append((int(i), int(k), float(rate)))
        blocks.append(records)
    return blocks


class TestTheBenchmarkGeometryLoads:
    def test_there_are_thirty_two_polygons_over_seven_facies(self):
        polygons = spe11a.facies_polygons()
        assert len(polygons) == 32
        assert sorted({facies for facies, _ in polygons}) == [1, 2, 3, 4, 5, 6, 7]

    def test_every_polygon_is_closed_and_has_an_area(self):
        for facies, polygon in spe11a.facies_polygons():
            assert polygon.shape[1] == 2
            assert np.allclose(polygon[0], polygon[-1]), f"facies {facies} polygon is not closed"
            # The shoelace area, which is zero for a degenerate loop.
            x, z = polygon[:, 0], polygon[:, 1]
            area = 0.5 * abs(np.dot(x[:-1], z[1:]) - np.dot(x[1:], z[:-1]))
            assert area > 0, f"facies {facies} polygon encloses nothing"

    def test_the_polygons_tile_the_rig(self):
        """Their areas should add up to 2.8 x 1.2 m, give or take the seal's slivers."""
        total = 0.0
        for _, polygon in spe11a.facies_polygons():
            x, z = polygon[:, 0], polygon[:, 1]
            total += 0.5 * abs(np.dot(x[:-1], z[1:]) - np.dot(x[1:], z[:-1]))
        assert total == pytest.approx(spe11a.DIMS[0] * spe11a.DIMS[2], rel=0.02), total

    def test_the_geometry_stays_inside_the_rig(self):
        for facies, polygon in spe11a.facies_polygons():
            assert polygon[:, 0].min() >= -1e-9, facies
            assert polygon[:, 0].max() <= spe11a.DIMS[0] + 1e-9, facies
            assert polygon[:, 1].min() >= -1e-9, facies
            assert polygon[:, 1].max() <= spe11a.DIMS[2] + 1e-9, facies


class TestTheFaciesMapMatchesPyopmspe11:
    """The fixture was produced by pyopmspe11's own code (shapely, its parsing).

    Without this the map could be plausibly wrong in a way no other assertion
    here would notice.
    """

    @pytest.mark.parametrize(
        ("fixture", "nx", "nz"),
        [(REFERENCE, 28, 12), (REFERENCE_BENCHMARK, 280, 120)],
        ids=["coarse", "benchmark-1cm"],
    )
    def test_the_whole_map_agrees_cell_for_cell(self, fixture, nx, nz):
        if not fixture.is_file():
            pytest.skip(f"no reference fixture at {fixture}")
        reference = np.load(fixture)
        mine = spe11a.static_model(nx, nz).facies
        assert mine.shape == reference.shape
        differing = int((mine != reference).sum())
        assert differing == 0, f"{differing} of {reference.size} cells disagree"

    def test_the_mapping_is_arithmetically_quiet(self):
        """No divide-by-zero on the geometry's horizontal edges.

        A horizontal edge cannot cross a horizontal ray, so skipping it changes
        no facies -- but without the skip every such edge divides by zero and
        numpy says so, 20 times per build. The guard exists for that, so that is
        what is asserted; otherwise removing it looks harmless.
        """
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            spe11a.facies_polygons.cache_clear()
            spe11a.static_model(28, 12)

    def test_the_benchmark_grid_is_built_quickly(self):
        """Ray casting in numpy, not a Python loop over 33,600 shapely queries.

        Not a micro-benchmark: the reference implementation takes minutes for
        this, which is why a sweep over refinements was impractical.
        """
        import time

        spe11a.facies_polygons()  # the geometry is cached; time the mapping
        start = time.perf_counter()
        spe11a.static_model(280, 120)
        assert time.perf_counter() - start < 10.0


class TestEveryCellGetsRock:
    @pytest.fixture(scope="class")
    def model(self):
        return spe11a.static_model(56, 24)

    def test_no_cell_is_left_without_a_facies(self, model):
        assert set(np.unique(model.facies)) <= {1, 2, 3, 4, 5, 6, 7}
        assert 0 not in np.unique(model.facies)

    def test_a_point_outside_the_rig_is_refused_not_defaulted(self):
        with pytest.raises(ValueError, match="no SPE11-A facies"):
            spe11a.facies_at(np.array([5.0]), np.array([0.5]))

    def test_the_rock_follows_the_facies(self, model):
        for facies in range(1, 8):
            cells = model.facies == facies
            if not cells.any():
                continue
            permeability, porosity = spe11a.ROCK[facies - 1]
            assert np.allclose(model.permx[cells], permeability)
            assert np.allclose(model.poro[cells], porosity)

    def test_the_seal_holds_nothing_and_transmits_nothing(self, model):
        seal = model.facies == 7
        assert seal.any(), "the fixture grid found no facies 7 at all"
        assert np.all(model.permx[seal] == 0.0)
        assert np.all(model.poro[seal] == 0.0)

    def test_the_grid_covers_the_rig(self, model):
        assert model.x_vertices[0] == 0.0
        assert model.x_vertices[-1] == pytest.approx(spe11a.DIMS[0])
        assert model.z_vertices[-1] == pytest.approx(spe11a.DIMS[2])
        assert model.n_cells == 56 * 24

    def test_an_empty_grid_is_refused(self):
        with pytest.raises(ValueError, match="at least one cell"):
            spe11a.static_model(0, 10)


class TestTheReportingRegions:
    """FIPNUM is how the sparse measurables are summed on OPM Flow.

    `RGKMO`/`RGKTR`/`RGMDS` per region, added over the regions making up a box,
    so a wrong region here is a wrong number in the benchmark's own table.
    """

    @pytest.fixture(scope="class")
    def model(self):
        return spe11a.static_model(140, 60)

    def test_only_known_regions_are_used(self, model):
        assert set(np.unique(model.fipnum)) <= set(spe11a.FIPNUM_MEANING)

    def test_each_box_has_cells_and_they_are_where_the_box_is(self, model):
        x_centres = 0.5 * (model.x_vertices[:-1] + model.x_vertices[1:])
        z_centres = 0.5 * (model.z_vertices[:-1] + model.z_vertices[1:])
        x_grid, z_grid = np.meshgrid(x_centres, z_centres)
        height = spe11a.DIMS[2] - z_grid.ravel()
        x_flat = x_grid.ravel()

        for box, (xmin, xmax, zmin, zmax) in spe11a.BOXES.items():
            cells = model.box_cells(box)
            assert cells.any(), f"box {box} is empty"
            assert x_flat[cells].min() >= xmin - 1e-9, box
            assert x_flat[cells].max() <= xmax + 1e-9, box
            assert height[cells].min() >= zmin - 1e-9, box
            assert height[cells].max() <= zmax + 1e-9, box

    def test_box_a_is_at_the_bottom_and_box_b_at_the_top(self, model):
        """The frame check. Flipped, every reported number is wrong but nothing fails."""
        z_centres = 0.5 * (model.z_vertices[:-1] + model.z_vertices[1:])
        _, z_grid = np.meshgrid(0.5 * (model.x_vertices[:-1] + model.x_vertices[1:]), z_centres)
        height = spe11a.DIMS[2] - z_grid.ravel()

        assert height[model.box_cells("A")].mean() < 0.6
        assert height[model.box_cells("B")].mean() > 0.6

    def test_a_cell_in_both_a_and_c_is_reported_as_c(self, model):
        """Box C lies inside box A's span; the benchmark's order is B, C, A."""
        overlap = model.box_cells("A") & model.box_cells("C")
        assert not overlap.any(), "a cell was counted in two boxes"

        x_centres = 0.5 * (model.x_vertices[:-1] + model.x_vertices[1:])
        z_centres = 0.5 * (model.z_vertices[:-1] + model.z_vertices[1:])
        x_grid, z_grid = np.meshgrid(x_centres, z_centres)
        height = spe11a.DIMS[2] - z_grid.ravel()
        # A point that is geometrically in both must have landed in C.
        in_both = (
            (x_grid.ravel() >= 1.1) & (x_grid.ravel() <= 2.6) & (height >= 0.1) & (height <= 0.4)
        )
        assert in_both.any()
        assert np.all(np.isin(model.fipnum[in_both], spe11a.BOX_REGIONS["C"]))

    def test_facies_one_is_split_out_of_every_box(self, model):
        """The benchmark reports the facies-1 seal separately from the box around it."""
        for box, (other, facies_one) in spe11a.BOX_REGIONS.items():
            cells = model.box_cells(box)
            assert np.all(model.facies[model.fipnum == facies_one] == 1), box
            assert np.all(model.facies[(model.fipnum == other)] != 1), box
            assert (
                cells.sum() == (model.fipnum == other).sum() + (model.fipnum == facies_one).sum()
            )

    def test_facies_one_outside_the_boxes_has_its_own_region(self, model):
        assert np.all(model.facies[model.fipnum == 7] == 1)
        assert np.all(model.facies[model.fipnum == 1] != 1)


class TestTheObservationPoints:
    """P1, the first sparse measurable, is the pressure at these two points."""

    def test_they_land_where_the_description_puts_them(self):
        model = spe11a.static_model(280, 120)
        (i1, k1), (i2, k2) = model.observation_cells
        # POP 1 at (1.5, 0.5), POP 2 at (1.7, 1.1), heights above the bottom.
        assert (i1, k1) == (149, 69), (i1, k1)
        assert (i2, k2) == (169, 9), (i2, k2)

    def test_they_are_read_as_blocks_so_the_boxes_stay_whole(self):
        """pyopmspe11 gives them their own FIPNUM, which takes a cell out of box A."""
        model = spe11a.static_model(280, 120)
        assert 8 not in np.unique(model.fipnum)
        assert 9 not in np.unique(model.fipnum)
        i, k = model.observation_cells[0]
        # POP 1 is inside box A and still counted in it.
        assert model.fipnum[i + k * model.nx] in spe11a.BOX_REGIONS["A"]


class TestTheWellsAndTheSchedule:
    def test_the_wells_land_in_the_cells_the_benchmark_names(self):
        model = spe11a.static_model(280, 120)
        (i1, k1), (i2, k2) = model.well_cells
        # 1 cm cells: well 1 at x=0.9, 0.3 above the bottom; well 2 at 1.7, 0.7.
        assert (i1, k1) == (89, 89), (i1, k1)
        assert (i2, k2) == (169, 49), (i2, k2)

    def test_both_wells_are_in_permeable_rock(self):
        model = spe11a.static_model(280, 120)
        for i, k in model.well_cells:
            facies = model.facies[i + k * model.nx]
            assert facies != 7, f"well cell ({i}, {k}) is in the impermeable seal"
            assert model.permx[i + k * model.nx] > 0

    def test_the_schedule_is_the_benchmark_one(self):
        hours = sum(period[0] for period in spe11a.SCHEDULE)
        assert hours == pytest.approx(120.0)
        # Well 1 alone first, then both, then neither.
        assert spe11a.SCHEDULE[0][2] > 0 and spe11a.SCHEDULE[0][3] == 0
        assert spe11a.SCHEDULE[1][2] > 0 and spe11a.SCHEDULE[1][3] > 0
        assert spe11a.SCHEDULE[2][2] == 0 and spe11a.SCHEDULE[2][3] == 0

    def test_the_injected_mass_matches_the_benchmark(self):
        """1.7e-7 kg/s per well: 2.5 h of one well, then 2.5 h of two."""
        seconds = 3600.0
        injected = sum(period[0] * seconds * (period[2] + period[3]) for period in spe11a.SCHEDULE)
        assert injected == pytest.approx(1.7e-7 * seconds * (2.5 + 5.0))


class TestTheDeck:
    """The deck text. No simulator has run it here -- podman is down -- so what
    can be checked is its structure, and that every number in it is the
    benchmark's.
    """

    @pytest.fixture(scope="class")
    def written(self, tmp_path_factory):
        directory = tmp_path_factory.mktemp("spe11a")
        deck = spe11a.write_deck(directory, nx=28, nz=12)
        return deck, deck.read_text()

    def test_the_sections_are_all_there_and_in_order(self, written):
        _, text = written
        expected = [
            "RUNSPEC",
            "GRID",
            "PROPS",
            "REGIONS",
            "SOLUTION",
            "SUMMARY",
            "SCHEDULE",
        ]
        found = [line for line in text.splitlines() if line in expected]
        assert found == expected, found

    def test_it_is_a_co2store_deck_with_dissolution(self, written):
        _, text = written
        for keyword in ("CO2STORE", "DISGASW", "VAPWAT", "WATER", "GAS", "METRIC"):
            assert f"\n{keyword}\n" in text, keyword

    def test_the_includes_exist_and_are_named_relatively(self, written):
        deck, text = written
        for name in ("FLUXNUM", "FIPNUM", "TABLES"):
            include = f"'SPE11A_{name}.INC'"
            assert include in text, include
            assert (deck.parent / f"SPE11A_{name}.INC").is_file()
        assert str(deck.parent) not in text, "an absolute path leaked into the deck"

    def test_the_region_arrays_are_the_static_model(self, written):
        deck, _ = written
        model = spe11a.static_model(28, 12)
        for name, expected in (("FLUXNUM", model.facies), ("FIPNUM", model.fipnum)):
            body = (deck.parent / f"SPE11A_{name}.INC").read_text().splitlines()
            start = body.index(name) + 1
            values = [int(token) for line in body[start:] if line != "/" for token in line.split()]
            assert np.array_equal(np.asarray(values), expected.astype(int)), name

    def test_the_sources_are_where_the_static_model_puts_the_wells(self, written):
        _, text = written
        model = spe11a.static_model(28, 12)
        (i1, k1), (i2, k2) = model.well_cells
        blocks = _source_blocks(text)
        assert len(blocks) == 3, blocks
        for block in blocks:
            assert [(i, k) for i, k, _ in block] == [(i1 + 1, k1 + 1), (i2 + 1, k2 + 1)]

    def test_the_observation_points_are_summary_blocks(self, written):
        _, text = written
        model = spe11a.static_model(28, 12)
        assert "\nBWPR\n" in text
        for i, k in model.observation_cells:
            assert f"{i + 1} 1 {k + 1} /" in text

    def test_there_are_no_wells_and_so_no_well_vectors(self, written):
        """Injection is a `SOURCE`, as in the benchmark's own 280 x 120 setup.

        The first version used wells, and the well model did not converge at
        1.7e-7 kg/s into a 1 cm cell. `FGIT`/`WGIT` read zero for a source, so
        asking for them would only look like a failure.
        """
        _, text = written
        for keyword in ("WELSPECS", "COMPDAT", "WCONINJE", "WELLDIMS"):
            assert f"\n{keyword}\n" not in text, keyword
        for keyword in ("FGIT", "WGIT", "WGIR"):
            assert f"\n{keyword}\n" not in text, keyword
        assert "\nFGMIP\n" in text

    def test_the_summary_asks_for_what_the_box_measures_need(self, written):
        _, text = written
        # On OPM Flow the sparse measurables are region vectors summed over a
        # box's regions; without these three keywords they cannot be assembled.
        for keyword in ("RGKMO", "RGKTR", "RGMDS"):
            assert f"\n{keyword}\n/" in text, keyword

    def test_the_mass_rate_is_a_source_in_kilograms_per_day(self, written):
        """`SOURCE` takes mass, so the benchmark's 1.7e-7 kg/s is only a unit change."""
        _, text = written
        rates = [rate for block in _source_blocks(text) for _, _, rate in block]
        assert any(rate == pytest.approx(1.7e-7 * 86400.0, rel=1e-6) for rate in rates), rates

    def test_the_schedule_is_the_protocol(self, written):
        _, text = written
        # Only the TSTEP lines: DX/DY/DZ are also `n*value /`, which is what a
        # looser filter picked up.
        lines = text.split("SCHEDULE")[-1].splitlines()
        tsteps = [
            lines[index + 1].strip() for index, line in enumerate(lines) if line.strip() == "TSTEP"
        ]
        assert len(tsteps) == 3, tsteps

        total_days = 0.0
        for line in tsteps:
            count, length = line.rstrip(" /").split("*")
            total_days += int(count) * float(length)
        assert total_days * 24.0 == pytest.approx(120.0, abs=1e-6), total_days

    def test_well_two_is_off_for_the_first_period_only(self, written):
        _, text = written
        rates = [block[1][2] for block in _source_blocks(text)]
        assert rates[0] == 0.0, "the protocol's first period has well 2 off"
        assert rates[1] == pytest.approx(1.7e-7 * 86400.0, rel=1e-6)
        assert rates[2] == 0.0, "well 2 keeps injecting after the protocol ends"

    def test_well_one_injects_for_the_first_two_periods(self, written):
        _, text = written
        rates = [block[0][2] for block in _source_blocks(text)]
        assert rates[0] == rates[1] == pytest.approx(1.7e-7 * 86400.0, rel=1e-6)
        assert rates[2] == 0.0

    def test_a_caller_can_change_the_rate_but_not_the_pattern(self, tmp_path):
        deck = spe11a.write_deck(tmp_path, nx=28, nz=12, rates=(3.4e-7, 1.7e-7))
        blocks = _source_blocks(deck.read_text())
        assert blocks[0][0][2] == pytest.approx(3.4e-7 * 86400.0, rel=1e-6)
        assert blocks[1][1][2] == pytest.approx(1.7e-7 * 86400.0, rel=1e-6)
        assert blocks[0][1][2] == 0.0, "the protocol's first period must still have well 2 off"

    def test_a_negative_rate_is_refused(self, tmp_path):
        with pytest.raises(ValueError, match="cannot be negative"):
            spe11a.write_deck(tmp_path, nx=28, nz=12, rates=(-1.0, 0.0))


def _reachable_from_well_one(nx: int, nz: int, allowed: tuple[int, ...]) -> np.ndarray:
    """Cells reachable from well 1's cell through 4-neighbours whose facies is in ``allowed``."""
    from collections import deque

    model = spe11a.static_model(nx, nz)
    facies = np.asarray(model.facies).reshape(nz, nx)
    i0, k0 = model.well_cells[0]
    seen = np.zeros((nz, nx), dtype=bool)
    seen[k0, i0] = True
    queue = deque([(k0, i0)])
    while queue:
        k, i = queue.popleft()
        for dk, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            kk, ii = k + dk, i + di
            if 0 <= kk < nz and 0 <= ii < nx and not seen[kk, ii] and facies[kk, ii] in allowed:
                seen[kk, ii] = True
                queue.append((kk, ii))
    return seen


class TestTheRouteIntoBoxB:
    """Why box B is empty on a coarse grid, as a fact about the facies map.

    In 20 of the 21 published submissions free gas is in box B by 5 h, reaching it
    up a channel that is about 4 cm across at its narrowest. A grid whose cells are
    wider than the channel cannot carry gas up it, so box B is empty there for a
    reason that has nothing to do with the physics. These pin the geometry, so a
    change to the facies map that closed the channel -- or that opened it on a grid
    where it should not be open -- is seen here and not in a 20-hour simulation.
    """

    @staticmethod
    def _box_b_cells(nx: int, nz: int) -> np.ndarray:
        x = (np.arange(nx) + 0.5) * (2.8 / nx)
        height = 1.2 - (np.arange(nz) + 0.5) * (1.2 / nz)
        heights, xs = np.meshgrid(height, x, indexing="ij")
        return (xs <= 1.1) & (heights >= 0.6)

    def test_the_benchmark_grid_has_a_permeable_route_into_box_b(self):
        reached = _reachable_from_well_one(280, 120, (2, 3, 4, 5, 6))
        in_b = self._box_b_cells(280, 120)
        assert (reached & in_b).sum() > 0.5 * in_b.sum()
        height = 1.2 - (np.arange(120) + 0.5) * 0.01
        assert height[np.flatnonzero(reached.any(axis=1)).min()] > 1.0, (
            "the route stops short of the top"
        )

    def test_a_ten_centimetre_grid_has_no_such_route(self):
        """The 28 x 12 grid, the only one that ran for most of this work, cannot show box B."""
        reached = _reachable_from_well_one(28, 12, (2, 3, 4, 5, 6))
        assert (reached & self._box_b_cells(28, 12)).sum() == 0

    def test_the_route_exists_on_every_grid_from_56_by_24_up(self):
        """4-connected in the facies map -- which, at 5 cm cells, is not yet a flow path."""
        for nx, nz in ((56, 24), (84, 36), (140, 60), (280, 120)):
            reached = _reachable_from_well_one(nx, nz, (2, 3, 4, 5, 6))
            assert (reached & self._box_b_cells(nx, nz)).any(), (nx, nz)


class TestTheSaturationTables:
    @pytest.fixture(scope="class")
    def tables(self):
        return spe11a.saturation_tables()

    def test_there_is_one_table_per_facies(self, tables):
        assert tables.count("\n/\n") == 7
        assert tables.lstrip().splitlines()[0].startswith("--")
        assert "\nSGWFN\n" in tables

    def test_each_table_has_the_sample_points_the_benchmark_asks_for(self, tables):
        bodies = [block for block in tables.split("\n/\n") if block.strip()]
        rows_per_table = [
            len([line for line in block.splitlines() if line and line[0].isdigit()])
            for block in bodies
        ]
        assert rows_per_table == [points for *_, points in spe11a.SATURATION], rows_per_table

    def test_the_columns_are_saturation_and_two_permeabilities_and_a_pressure(self, tables):
        for line in tables.splitlines():
            if not line or not line[0].isdigit():
                continue
            s_gas, krg, krw, pcgw = (float(token) for token in line.split())
            assert 0.0 <= s_gas <= 1.0
            assert 0.0 <= krg <= 1.0
            assert 0.0 <= krw <= 1.0
            assert np.isfinite(pcgw)
            assert 0.0 <= pcgw <= 9.5e4 / 1.0e5 + 1e-12

    def test_gas_saturation_rises_and_brine_permeability_falls(self, tables):
        """A table that is not monotone is rejected by the simulator, if you are lucky."""
        for block in tables.split("\n/\n"):
            rows = [
                [float(token) for token in line.split()]
                for line in block.splitlines()
                if line and line[0].isdigit()
            ]
            if len(rows) < 2:
                continue
            columns = np.asarray(rows)
            assert np.all(np.diff(columns[:, 0]) > 0), "s_g is not increasing"
            assert np.all(np.diff(columns[:, 2]) <= 1e-12), "krw is not falling"
            assert np.all(np.diff(columns[:, 1]) >= -1e-12), "krg is not rising"

    def test_the_capillary_pressure_is_capped_not_infinite(self, tables):
        """It diverges at residual brine; the cap is what makes the table usable."""
        first = [
            [float(token) for token in line.split()]
            for line in tables.split("\n/\n")[0].splitlines()
            if line and line[0].isdigit()
        ]
        assert first[-1][3] == pytest.approx(9.5e4 / 1.0e5), first[-1]
