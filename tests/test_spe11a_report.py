"""SPE11-A dense reporting: the resampling onto the benchmark's 1 cm grid.

The reporting grid is the benchmark's, not the simulation's, so every number in
a spatial map has been through a resampling. Two ways that can go wrong without
anything failing:

* an **extensive** quantity sampled like an intensive one -- the field's CO2 mass
  then scales with the refinement ratio, and the file still looks plausible;
* the **vertical frame** flipped -- the benchmark's z is a height above the
  bottom, a deck's k is a depth from the top, so a plume reported upside down
  reads as a perfectly good plume somewhere else.

No simulator has run an SPE11-A deck here, so the arrays come from a stand-in.
"""

from __future__ import annotations

import numpy as np
import pytest

from runsim.cases import spe11a
from runsim.cases import spe11a_report as report


class Stub:
    """A run's per-cell arrays, as `FieldReader` would hand them over."""

    def __init__(self, nx: int, nz: int, *, inactive: int = 0, **arrays: np.ndarray):
        self.nx, self.nz = nx, nz
        # Which grid cells the run actually has. SPE11-A's facies 7 has no pore
        # volume, so OPM drops those cells and every restart array is shorter
        # than the grid: a 28x12 run carries 312 values, not 336.
        self.active = np.arange(inactive, nx * nz)
        n = nx * nz - inactive
        self.arrays = {
            "PRESSURE": np.full(n, 1.1),
            "PCGW": np.zeros(n),
            "SGAS": np.zeros(n),
            "GAS_DEN": np.full(n, 1.9),
            "WAT_DEN": np.full(n, 998.0),
            "RSW": np.zeros(n),
            "RVW": np.zeros(n),
        }
        self.arrays.update(arrays)
        self.pore_volume = np.full(n, 1.0e-6)

    def field(self, quantity: str, step: int = -1) -> np.ndarray:
        try:
            return self.arrays[quantity]
        except KeyError:
            raise ValueError(f"the stub has no {quantity}") from None

    def porv(self) -> np.ndarray:
        return self.pore_volume

    def keywords(self) -> list[str]:
        return list(self.arrays)

    def scatter(self, values: np.ndarray, fill: float = np.nan) -> np.ndarray:
        """Place an active-cell array in the full grid, as `FieldReader` does."""
        full = np.full(self.nx * self.nz, fill, dtype=float)
        full[self.active] = values
        return full


def table(stub: Stub, step: int = -1) -> np.ndarray:
    return report.dense_table(stub, step=step, nx=stub.nx, nz=stub.nz)


class TestTheShapeTheBenchmarkChecks:
    def test_it_is_thirty_three_thousand_six_hundred_rows_of_nine(self):
        rows = table(Stub(28, 12))
        assert rows.shape == (report.REPORTING_NX * report.REPORTING_NZ, 9)
        assert len(report.DENSE_COLUMNS) == 9

    def test_there_are_one_hundred_and_twenty_one_report_times(self):
        assert report.DENSE_TIMES_HOURS[0] == 0
        assert report.DENSE_TIMES_HOURS[-1] == 120
        assert len(report.DENSE_TIMES_HOURS) == 121

    def test_the_rows_are_ordered_by_z_then_x(self):
        """The checker sorts with `lexsort((x, z))`; writing them sorted is kinder."""
        rows = table(Stub(28, 12))
        order = np.lexsort((rows[:, 0], rows[:, 1]))
        assert np.array_equal(order, np.arange(rows.shape[0]))

    def test_the_coordinates_cover_the_rig_and_are_cell_centres(self):
        rows = table(Stub(28, 12))
        assert rows[:, 0].min() == pytest.approx(0.005)
        assert rows[:, 0].max() == pytest.approx(spe11a.DIMS[0] - 0.005)
        assert rows[:, 1].min() == pytest.approx(0.005)
        assert rows[:, 1].max() == pytest.approx(spe11a.DIMS[2] - 0.005)


class TestTheQuantities:
    def test_the_pressure_is_the_water_phase_one_in_pascals(self):
        stub = Stub(28, 12)
        stub.arrays["PRESSURE"] = np.full(28 * 12, 1.5)
        stub.arrays["PCGW"] = np.full(28 * 12, 0.2)
        rows = table(stub)
        assert np.allclose(rows[:, 2], 1.0e5 * (1.5 - 0.2))

    def test_the_mass_fractions_come_from_the_dissolution_ratios(self):
        stub = Stub(28, 12)
        stub.arrays["RSW"] = np.full(28 * 12, 0.05)
        expected = 0.05 / (0.05 + report.WATER_DENSITY_REFERENCE / report.GAS_DENSITY_REFERENCE)
        assert np.allclose(table(stub)[:, 4], expected)

    def test_a_run_without_rvw_reports_no_water_in_the_gas(self):
        """An immiscible run, or one that did not ask for RVW. Zero, not a crash."""
        stub = Stub(28, 12)
        del stub.arrays["RVW"]
        rows = table(stub)
        assert np.all(rows[:, 5] == 0.0)

    def test_dust_is_masked_out_of_the_reported_plume(self):
        stub = Stub(28, 12)
        stub.arrays["SGAS"] = np.full(28 * 12, report.SGAS_THRESHOLD / 2.0)
        rows = table(stub)
        assert np.all(rows[:, 3] == 0.0), "a saturation below the threshold was reported"
        assert np.all(rows[:, 6] == 0.0), "gas density was reported for no gas"

    def test_but_not_out_of_the_mass(self):
        """The reported plume edge is cleaned up; the mass balance is not.

        Masking the mass too would lose CO2 that the simulator is holding, and
        the loss would grow with every cell at the plume's edge.
        """
        stub = Stub(28, 12)
        stub.arrays["SGAS"] = np.full(28 * 12, report.SGAS_THRESHOLD / 2.0)
        rows = table(stub)
        assert rows[:, 8].sum() > 0.0, "the mass was masked away with the saturation"

    def test_the_water_density_is_never_masked(self):
        stub = Stub(28, 12)
        rows = table(stub)
        assert np.all(rows[:, 7] == pytest.approx(998.0))


class TestExtensiveQuantitiesAreDistributedNotSampled:
    """The mass on the reporting grid must equal the mass in the run."""

    @pytest.mark.parametrize(("nx", "nz"), [(28, 12), (280, 120), (560, 240)])
    def test_the_total_mass_survives_the_resampling(self, nx, nz):
        stub = Stub(nx, nz)
        stub.arrays["SGAS"] = np.full(nx * nz, 0.5)
        rows = table(stub)

        pore = stub.porv()[0]
        expected = nx * nz * 0.5 * 1.9 * pore
        assert rows[:, 8].sum() == pytest.approx(expected, rel=1e-9)

    def test_sampling_it_instead_would_have_been_caught(self):
        """Guards the distinction: on a coarse run, sampling inflates the mass."""
        nx, nz = 28, 12
        stub = Stub(nx, nz)
        stub.arrays["SGAS"] = np.full(nx * nz, 0.5)
        rows = table(stub)
        sampled = report._intensive(0.5 * 1.9 * stub.porv(), nx, nz).sum()
        assert not np.isclose(rows[:, 8].sum(), sampled)
        # 280*120 / (28*12) = 100 reporting cells per simulation cell.
        assert sampled == pytest.approx(100 * rows[:, 8].sum(), rel=1e-9)

    def test_a_cell_that_only_touches_gets_no_mass(self):
        """Shared edges are not bit-identical, so a toleranceless overlap leaks.

        It leaks about 1e-16 of a cell, which no total would notice and which
        puts a halo of trace-mass cells around every plume.
        """
        nx, nz = 28, 12
        stub = Stub(nx, nz)
        sgas = np.zeros(nx * nz)
        sgas[9 + 8 * nx] = 1.0
        stub.arrays["SGAS"] = sgas
        rows = table(stub)

        carrying = rows[rows[:, 8] > 0.0]
        # The source cell is 10 x 10 reporting cells; a halo would make it more.
        assert carrying.shape[0] == 100, carrying.shape

    def test_mass_in_one_cell_lands_at_that_cell_s_height(self):
        """The frame check: the benchmark's z is a height, a deck's k is a depth."""
        nx, nz = 28, 12
        stub = Stub(nx, nz)
        sgas = np.zeros(nx * nz)
        # k = 8 of 12 is depth [0.8, 0.9] m, which is height [0.3, 0.4].
        sgas[9 + 8 * nx] = 1.0
        stub.arrays["SGAS"] = sgas
        rows = table(stub)

        carrying = rows[rows[:, 8] > 0]
        assert carrying.size, "the mass vanished"
        assert carrying[:, 1].min() >= 0.3 - 1e-9
        assert carrying[:, 1].max() <= 0.4 + 1e-9
        assert carrying[:, 0].min() >= 0.9 - 1e-9
        assert carrying[:, 0].max() <= 1.0 + 1e-9


class TestIntensiveQuantitiesAreSampled:
    def test_a_refinement_repeats_the_value_it_came_from(self):
        nx, nz = 28, 12
        stub = Stub(nx, nz)
        pressure = np.arange(nx * nz, dtype=float)
        stub.arrays["PRESSURE"] = pressure
        rows = table(stub)
        # Every reporting cell takes the value of the simulation cell it sits in,
        # so the set of reported pressures is the set of simulated ones.
        assert np.allclose(np.unique(rows[:, 2]), np.unique(1.0e5 * pressure))

    def test_at_the_benchmark_resolution_nothing_is_resampled_at_all(self):
        stub = Stub(report.REPORTING_NX, report.REPORTING_NZ)
        pressure = np.arange(stub.nx * stub.nz, dtype=float)
        stub.arrays["PRESSURE"] = pressure
        rows = table(stub)
        # Depth order to height order is a flip of the rows, and nothing else.
        expected = np.flipud(pressure.reshape(stub.nz, stub.nx)).ravel()
        assert np.allclose(rows[:, 2], 1.0e5 * expected)


class TestTheReportTimes:
    def test_every_whole_hour_has_a_restart_step(self):
        for hour in report.DENSE_TIMES_HOURS:
            assert report.restart_index_for_hour(hour) >= 0

    def test_the_steps_follow_the_schedule_not_a_guess(self):
        # Half-hourly for the first five hours, hourly after: hour 5 is step 10,
        # hour 6 is step 11, hour 120 is the last.
        assert report.restart_index_for_hour(0) == 0
        assert report.restart_index_for_hour(5) == 10
        assert report.restart_index_for_hour(6) == 11
        assert report.restart_index_for_hour(120) == 125

    def test_a_time_the_deck_does_not_report_is_refused(self):
        with pytest.raises(ValueError, match="no report time"):
            report.restart_index_for_hour(0.25)


class TestWritingTheFiles:
    def test_the_names_are_the_ones_the_checker_looks_for(self, tmp_path):
        stub = Stub(28, 12)
        written = report.write_dense(tmp_path, stub, nx=28, nz=12, hours=(0, 24, 120))
        assert [path.name for path in written] == [
            "spe11a_spatial_map_0h.csv",
            "spe11a_spatial_map_24h.csv",
            "spe11a_spatial_map_120h.csv",
        ]

    def test_a_written_file_reads_back_the_way_the_checker_reads_it(self, tmp_path):
        stub = Stub(28, 12)
        stub.arrays["SGAS"] = np.full(28 * 12, 0.4)
        path = report.write_dense(tmp_path, stub, nx=28, nz=12, hours=(0,))[0]

        with path.open() as handle:
            skip = 0 if handle.readline()[0].isnumeric() else 1
        data = np.genfromtxt(path, delimiter=",", skip_header=skip)

        assert data.shape == (report.REPORTING_NX * report.REPORTING_NZ, 9)
        assert np.isfinite(data).all(), "a nan or inf reached the file"

        assert data[:, 8].sum() == pytest.approx(table(stub)[:, 8].sum(), rel=1e-5), (
            "the mass changed on the way through the file"
        )

    def test_writing_without_a_header_starts_with_a_number(self, tmp_path):
        stub = Stub(28, 12)
        path = report.write_dense(tmp_path, stub, nx=28, nz=12, hours=(0,), header=False)[0]
        assert path.read_text().lstrip()[0].isnumeric()


def a_summary(model, *, steps=3, regions=(1, 2, 3, 4, 5, 6, 7), pressures=True, keywords=None):
    """A finished run's summary, with one unit of CO2 mass per region per keyword.

    One unit per region makes every sum readable: mobA over regions 2, 5 and 4 is
    11, so a wrong region set is a wrong number rather than a plausible one.
    """
    from runsim.io.summary import SummaryData

    days = np.linspace(0.0, 120.0 / 24.0, steps)
    wanted = ("RGKMO", "RGKTR", "RGMDS") if keywords is None else keywords
    region_series = {
        str(region): {keyword: np.full(steps, float(region)) for keyword in wanted}
        for region in regions
    }
    blocks = {}
    if pressures:
        (i1, k1), (i2, k2) = model.observation_cells
        blocks = {
            f"{i1 + 1},1,{k1 + 1}": {"BWPR": np.full(steps, 1.1)},
            f"{i2 + 1},1,{k2 + 1}": {"BWPR": np.full(steps, 1.05)},
        }
    return SummaryData(
        days,
        {"FGMIP": np.zeros(steps)},
        {},
        source="test",
        regions=region_series,
        blocks=blocks,
    )


class TestTheSparseSeries:
    @pytest.fixture(scope="class")
    def model(self):
        return spe11a.static_model(28, 12)

    def test_it_has_the_thirteen_columns_the_checker_counts(self, model):
        table, _ = report.sparse_series(a_summary(model), model)
        assert table.shape == (3, 13)
        assert len(report.SPARSE_COLUMNS) == 13

    def test_time_is_in_seconds_not_days(self, model):
        """A METRIC summary reports days; the benchmark's last row must be 4.32e5."""
        table, _ = report.sparse_series(a_summary(model), model)
        assert table[0, 0] == 0.0
        assert table[-1, 0] == pytest.approx(4.32e5)

    def test_the_pressures_are_in_pascals_at_the_observation_cells(self, model):
        table, _ = report.sparse_series(a_summary(model), model)
        assert table[0, 1] == pytest.approx(1.1e5)
        assert table[0, 2] == pytest.approx(1.05e5)

    def test_box_a_includes_the_box_c_regions_inside_it(self, model):
        """Box C lies inside box A's span, so its cells were taken out of A's regions.

        Leaving them out makes box A short of exactly the CO2 that reached box C,
        which is the part the benchmark is most interested in.
        """
        table, _ = report.sparse_series(a_summary(model), model)
        # Regions 2 + 5 + 4 at one unit each; 12 has no cells in this geometry.
        assert table[0, 3] == pytest.approx(2 + 5 + 4)

    def test_the_seal_is_the_facies_one_part_of_the_box(self, model):
        table, _ = report.sparse_series(a_summary(model), model)
        assert table[0, 6] == pytest.approx(5 * 3), "sealA is region 5 over three keywords"
        assert table[0, 10] == pytest.approx(6 * 3), "sealB is region 6"

    def test_box_b_is_its_own_two_regions(self, model):
        table, _ = report.sparse_series(a_summary(model), model)
        assert table[0, 7] == pytest.approx(3 + 6)

    def test_seal_total_adds_the_seal_outside_the_boxes(self, model):
        table, _ = report.sparse_series(a_summary(model), model)
        assert table[0, 12] == pytest.approx(5 * 3 + 6 * 3 + 7 * 3)

    def test_a_region_with_no_cells_is_skipped_not_demanded(self, model):
        """Region 12 (box C and facies 1) is empty in this geometry.

        `region_total` refuses a missing region on purpose, so asking for every
        region on the list would refuse a perfectly good run.
        """
        table, notes = report.sparse_series(a_summary(model), model)
        assert np.isfinite(table[0, 3])
        assert not any("12" in note for note in notes)

    def test_the_convection_measure_is_nan_with_its_reason(self, model):
        table, notes = report.sparse_series(a_summary(model), model)
        assert np.isnan(table[:, 11]).all()
        assert any("MC is nan by design" in note for note in notes)

    def test_a_run_without_the_region_vectors_reports_nan_not_zero(self, model):
        """Zero would read as "no CO2 arrived"; nan is what the benchmark asks for."""
        summary = a_summary(model, keywords=("RGKMO",))
        table, notes = report.sparse_series(summary, model)
        assert np.isfinite(table[:, 3]).all(), "mobile mass was available"
        assert np.isnan(table[:, 4]).all(), "trapped mass was invented"
        assert any("immA is nan" in note for note in notes)
        assert np.isnan(table[:, 12]).all(), "sealTot was built from a missing part"

    def test_a_run_without_bwpr_says_which_block_is_missing(self, model):
        summary = a_summary(model, pressures=False)
        table, notes = report.sparse_series(summary, model)
        assert np.isnan(table[:, 1]).all()
        (i, k) = model.observation_cells[0]
        assert any(f"{i + 1},1,{k + 1}" in note for note in notes)

    def test_the_file_reads_back_the_way_the_checker_reads_it(self, model, tmp_path):
        path, notes = report.write_sparse(tmp_path, a_summary(model), model)
        assert path.name == "spe11a_time_series.csv"

        with path.open() as handle:
            skip = 0 if handle.readline()[0].isnumeric() else 1
        data = np.genfromtxt(path, delimiter=",", skip_header=skip)
        assert data.shape[1] == 13
        assert data[0][0] == 0.0
        assert abs(data[-1][0] - 4.32e5) / 4.32e5 < 1e-6
        assert not any("not the 4.32e5" in note for note in notes)

    def test_a_run_that_stopped_early_is_reported_not_padded(self, model, tmp_path):
        from runsim.io.summary import SummaryData

        short = SummaryData(
            np.array([0.0, 1.0]),
            {"FGMIP": np.zeros(2)},
            {},
            source="test",
            regions={
                str(r): {k: np.zeros(2) for k in ("RGKMO", "RGKTR", "RGMDS")}
                for r in (2, 3, 5, 6, 7)
            },
        )
        _, notes = report.write_sparse(tmp_path, short, model)
        assert any("not the 4.32e5" in note for note in notes)


class TestTheBenchmarksTimeGrid:
    """The sparse file is on the benchmark's own times, not on the solver's.

    The benchmark's series are one row every 600 s from 0 to 4.32e5 s, 721 of them. A
    run reports one row per solver step -- 17,741 of them at 84 x 36 -- at whatever
    times the step controller chose. The file is those, linearly interpolated, which is
    what the reference implementation does, with one difference: nothing is extrapolated
    past the time the run reached.
    """

    @pytest.fixture(scope="class")
    def model(self):
        return spe11a.static_model(28, 12)

    @staticmethod
    def a_ramp(model, seconds, values):
        """A summary whose every region holds ``values`` of mobile CO2 at ``seconds``."""
        from runsim.io.summary import SummaryData

        values = np.asarray(values, dtype=float)
        regions = {
            str(r): {"RGKMO": values, "RGKTR": values * 0.0, "RGMDS": values * 0.0}
            for r in (2, 3, 5, 6, 7)
        }
        (i1, k1), (i2, k2) = model.observation_cells
        blocks = {
            f"{i1 + 1},1,{k1 + 1}": {"BWPR": 1.0 + values / 1000.0},
            f"{i2 + 1},1,{k2 + 1}": {"BWPR": np.full(values.shape, 1.05)},
        }
        days = np.asarray(seconds, dtype=float) / 86400.0
        return SummaryData(
            days, {"FGMIP": np.zeros(values.shape)}, {}, regions=regions, blocks=blocks
        )

    @staticmethod
    def read(path):
        return np.genfromtxt(path, delimiter=",", comments="#")

    def test_a_full_run_gives_the_721_rows_the_benchmark_expects(self, model, tmp_path):
        summary = self.a_ramp(model, [0.0, 7.0, 913.0, 5000.5, 4.32e5], [0, 1, 2, 3, 4])
        path, notes = report.write_sparse(tmp_path, summary, model)
        data = self.read(path)

        assert data.shape == (721, 13)
        assert data[:, 0] == pytest.approx(np.arange(721) * 600.0)
        assert not any("4.32e5" in note or "not 0 s" in note for note in notes), notes

    def test_values_between_solver_steps_are_linear(self, model, tmp_path):
        # Mobile CO2 rises from 0 at t=0 to 9 at t=900 in each region, then holds.
        summary = self.a_ramp(model, [0.0, 900.0, 4.32e5], [0.0, 9.0, 9.0])
        data = self.read(report.write_sparse(tmp_path, summary, model)[0])
        mob = next(i for i, name in enumerate(report.SPARSE_COLUMNS) if name.startswith("mobA"))
        assert data[1, mob] == pytest.approx(data[2, mob] * 600.0 / 900.0)
        assert data[2, mob] == pytest.approx(data[-1, mob])
        # pressures go through the same interpolation: 1.0 bar rising with the ramp
        assert data[1, 1] == pytest.approx((1.0 + 6.0 / 1000.0) * 1.0e5)

    def test_a_run_that_stopped_early_ends_where_it_stopped(self, model, tmp_path):
        summary = self.a_ramp(model, [0.0, 3 * 3600.0 + 100.0], [0.0, 1.0])
        path, notes = report.write_sparse(tmp_path, summary, model)
        data = self.read(path)

        assert data[-1, 0] == pytest.approx(3 * 3600.0), "no row may lie beyond what ran"
        assert data.shape[0] == 19
        assert any("not the 4.32e5" in note for note in notes), notes

    def test_a_run_ending_a_hair_short_still_gets_its_last_row(self, model, tmp_path):
        """Summary times come through single precision; the run is complete."""
        summary = self.a_ramp(model, [0.0, 431999.96], [0.0, 1.0])
        path, notes = report.write_sparse(tmp_path, summary, model)

        assert self.read(path)[-1, 0] == pytest.approx(4.32e5)
        assert not any("4.32e5" in note for note in notes), notes

    def test_without_the_initial_state_no_zero_row_is_invented(self, model, tmp_path):
        summary = self.a_ramp(model, [1799.999, 4.32e5], [1.0, 2.0])
        path, notes = report.write_sparse(tmp_path, summary, model)

        assert self.read(path)[0, 0] == pytest.approx(1800.0)
        assert any("not 0 s" in note for note in notes), notes

    def test_a_nan_column_stays_nan_and_touches_nothing_else(self, model, tmp_path):
        summary = self.a_ramp(model, [0.0, 4.32e5], [0.0, 1.0])
        data = self.read(report.write_sparse(tmp_path, summary, model)[0])

        assert np.isnan(data[:, 11]).all(), "MC is nan by design"
        assert np.isfinite(np.delete(data, 11, axis=1)).all()

    def test_the_solver_steps_can_still_be_written(self, model, tmp_path):
        summary = self.a_ramp(model, [0.0, 7.0, 913.0, 4.32e5], [0, 1, 2, 3])
        data = self.read(report.write_sparse(tmp_path, summary, model, step=None)[0])
        assert data[:, 0] == pytest.approx([0.0, 7.0, 913.0, 4.32e5], rel=1e-6)

    def test_the_series_itself_is_left_as_the_run_reported_it(self, model):
        summary = self.a_ramp(model, [0.0, 7.0, 913.0, 4.32e5], [0, 1, 2, 3])
        table_, _ = report.sparse_series(summary, model)
        assert table_.shape[0] == 4

    def test_a_step_must_be_positive(self, model, tmp_path):
        with pytest.raises(ValueError, match="positive"):
            report.write_sparse(tmp_path, self.a_ramp(model, [0.0, 10.0], [0, 1]), model, step=0.0)


class TestARunWithInactiveCells:
    """A restart array has one value per **active** cell, not per grid cell.

    SPE11-A's facies 7 has no pore volume, so OPM drops those cells: the first
    real run of the deck carried 312 values on a 28x12 grid and this module
    raised `cannot reshape array of size 312`. It is the same misalignment item
    5 found between PORV and a restart array, one level up -- and on a grid
    where the active count happened to divide it would have silently produced a
    rotated field instead of an error.
    """

    def test_the_arrays_are_placed_before_they_are_reshaped(self):
        stub = Stub(28, 12, inactive=24)
        assert stub.field("SGAS").size == 28 * 12 - 24
        rows = table(stub)
        assert rows.shape == (report.REPORTING_NX * report.REPORTING_NZ, 9)

    def test_an_inactive_cell_reports_no_value_rather_than_a_wrong_one(self):
        stub = Stub(28, 12, inactive=24)
        rows = table(stub)
        # The first 24 cells of the grid are not in the run; the benchmark's way
        # of saying "not reported" is nan, and a pressure of 0 there would read
        # as a vacuum.
        assert np.isnan(rows[:, 2]).any(), "an inactive cell was given a pressure"
        assert np.isfinite(rows[:, 2]).any(), "every cell came out nan"

    def test_an_inactive_cell_holds_no_mass_rather_than_nan(self):
        """A cell with no pore volume holds no CO2, and the total must still add up."""
        stub = Stub(28, 12, inactive=24)
        stub.arrays["SGAS"] = np.full(28 * 12 - 24, 0.5)
        rows = table(stub)
        assert np.isfinite(rows[:, 8]).all(), "a nan in the mass column breaks the sum"
        expected = (28 * 12 - 24) * 0.5 * 1.9 * stub.porv()[0]
        assert rows[:, 8].sum() == pytest.approx(expected, rel=1e-9)

    def test_a_grid_that_does_not_match_the_run_is_refused(self):
        stub = Stub(28, 12, inactive=24)
        with pytest.raises(ValueError, match="active cells in a grid"):
            report.dense_table(stub, step=-1, nx=14, nz=6)


class TestTheInitialRow:
    """An OPM summary starts at the **end** of the first report step, not at zero.

    The real run's first row was at 1799.999 s, and the benchmark's format check
    requires `t = 0`. The row is prepended from restart step 0 -- the pressures
    as they were, and zero mass, because nothing has been injected yet -- or not
    at all, with a note, rather than a zero row being invented.
    """

    def summary_from(self, model, first_seconds: float):
        from runsim.io.summary import SummaryData

        days = np.array([first_seconds, 4.32e5]) / 86400.0
        regions = {
            str(r): {k: np.full(2, 1.0) for k in ("RGKMO", "RGKTR", "RGMDS")}
            for r in (2, 3, 5, 6, 7)
        }
        (i1, k1), (i2, k2) = model.observation_cells
        blocks = {
            f"{i1 + 1},1,{k1 + 1}": {"BWPR": np.full(2, 1.1)},
            f"{i2 + 1},1,{k2 + 1}": {"BWPR": np.full(2, 1.05)},
        }
        return SummaryData(days, {"FGMIP": np.zeros(2)}, {}, regions=regions, blocks=blocks)

    def test_without_a_reader_it_says_the_first_time_is_wrong(self):
        model = spe11a.static_model(28, 12)
        _, notes = report.sparse_series(self.summary_from(model, 1799.999), model)
        assert any("not the 0 s" in note or "not 0 s" in note for note in notes), notes

    def test_with_a_reader_the_zero_row_is_prepended(self):
        model = spe11a.static_model(28, 12)
        stub = Stub(28, 12)
        stub.arrays["PRESSURE"] = np.full(28 * 12, 1.2)
        stub.arrays["PCGW"] = np.zeros(28 * 12)

        table_, notes = report.sparse_series(
            self.summary_from(model, 1799.999), model, fields=stub
        )

        assert table_.shape[0] == 3, "the initial row was not prepended"
        assert table_[0, 0] == 0.0
        assert table_[0, 1] == pytest.approx(1.2e5), "the initial pressure is not the run's"
        assert (table_[0, 3:11] == 0.0).all(), "mass at t=0 must be zero, not carried back"
        assert np.isnan(table_[0, 11]), "MC stays nan in the initial row too"
        assert not any("not 0 s" in note for note in notes)

    def test_a_summary_that_already_starts_at_zero_is_left_alone(self):
        model = spe11a.static_model(28, 12)
        stub = Stub(28, 12)
        table_, _ = report.sparse_series(self.summary_from(model, 0.0), model, fields=stub)
        assert table_.shape[0] == 2
