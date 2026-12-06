"""Tests for the Johansen deck builder.

The heavy path (unpacking the real dataset) is covered by an integration test
that skips when the dataset is not present; the rest exercises the deck-building
pieces on synthetic input.
"""

import numpy as np
import pytest

from runsim.cases import default_datasets_dir
from runsim.cases.johansen import (
    CO2_SURFACE_DENSITY,
    JOHANSEN_MODELS,
    _boundary_multpv,
    _pvdg_table,
    _pvtw_record,
    _saturation_tables,
    johansen_dataset_dir,
    prepare_johansen,
)

DATASET = default_datasets_dir() / "Johansen"
needs_dataset = pytest.mark.skipif(
    not (DATASET / "sector_model" / "data").is_dir(),
    reason="Johansen dataset not available",
)


class TestModelRegistry:
    def test_all_models_present(self):
        assert set(JOHANSEN_MODELS) == {
            "npd5",
            "sector5",
            "sector10",
            "sector15",
            "fullfield",
        }

    @pytest.mark.parametrize("name", list(JOHANSEN_MODELS))
    def test_perforation_lies_inside_the_grid(self, name):
        model = JOHANSEN_MODELS[name]
        nx, ny, nz = model.dims
        i, j = model.well_ij
        k1, k2 = model.perf_k
        assert 1 <= i <= nx and 1 <= j <= ny
        assert 1 <= k1 <= k2 <= nz

    def test_dataset_dir_validation(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="sector_model"):
            johansen_dataset_dir(tmp_path)


class TestBoundaryMultpv:
    def test_outer_ring_is_multiplied(self):
        multpv = _boundary_multpv((4, 4, 2), 1000.0).reshape(2, 4, 4)
        assert multpv[0, 0, 0] == 1000.0
        assert multpv[0, 3, 3] == 1000.0
        assert multpv[0, 1, 1] == 1.0

    def test_interior_untouched_in_every_layer(self):
        multpv = _boundary_multpv((5, 5, 3), 7.0).reshape(3, 5, 5)
        for layer in multpv:
            np.testing.assert_array_equal(layer[1:-1, 1:-1], 1.0)


class TestFluidTables:
    def test_pvdg_converts_density_to_formation_volume_factor(self):
        pvt = np.array([[230.0, 580.0, 0.045], [400.0, 776.0, 0.069]])
        rows = _pvdg_table(pvt).splitlines()
        assert rows[0] == "PVDG"
        # Bg = rho_surface / rho(p): denser CO2 means a smaller Bg.
        first = float(rows[1].split()[1])
        last = float(rows[2].split()[1])
        assert first == pytest.approx(CO2_SURFACE_DENSITY / 580.0, rel=1e-4)
        assert last < first

    def test_pvtw_reference_is_the_mid_table_point(self):
        pvt = np.array([[200.0, 970.0, 0.30], [300.0, 975.0, 0.31], [400.0, 980.0, 0.32]])
        record = _pvtw_record(pvt).splitlines()[1].split()
        assert float(record[0]) == pytest.approx(300.0)
        assert float(record[1]) == pytest.approx(1000.0 / 975.0, rel=1e-6)

    def test_saturation_tables_are_closed_at_the_endpoints(self):
        krw = np.array([[0.1, 0.0], [0.8, 0.85]])
        krg = np.array([[0.2, 0.0], [0.9, 0.21]])
        text = _saturation_tables(krw, krg)

        swfn = text.split("SWFN")[1].split("/")[0].strip().splitlines()
        sgfn = text.split("SGFN")[1].split("/")[0].strip().splitlines()

        # Eclipse wants SWFN to reach Sw = 1 and SGFN to start at Sg = 0.
        assert float(swfn[-1].split()[0]) == pytest.approx(1.0)
        assert float(sgfn[0].split()[0]) == pytest.approx(0.0)
        # Capillary pressure is neglected in this benchmark.
        assert all(row.split()[2] == "0" for row in swfn + sgfn)

    def test_saturation_tables_left_alone_when_already_closed(self):
        krw = np.array([[0.1, 0.0], [1.0, 1.0]])
        krg = np.array([[0.0, 0.0], [0.9, 0.21]])
        text = _saturation_tables(krw, krg)
        assert len(text.split("SWFN")[1].split("/")[0].strip().splitlines()) == 2


class TestPrepare:
    def test_unknown_model(self, tmp_path):
        with pytest.raises(KeyError, match="Unknown Johansen model"):
            prepare_johansen("nope", dataset_dir=tmp_path, work_dir=tmp_path)


@needs_dataset
class TestPrepareIntegration:
    """End-to-end deck generation against the real dataset."""

    def test_builds_a_complete_deck(self, tmp_path):
        deck = prepare_johansen(
            "npd5",
            dataset_dir=DATASET,
            work_dir=tmp_path,
            injection_years=1,
            migration_years=0,
        )
        assert deck.is_file()
        text = deck.read_text()

        for section in ("RUNSPEC", "GRID", "PROPS", "SOLUTION", "SUMMARY", "SCHEDULE", "END"):
            assert section in text
        for keyword in ("DIMENS", "WATER", "GAS", "EQUIL", "WCONINJE", "SWFN", "SGFN", "PVDG"):
            assert keyword in text

        include = deck.parent / "include"
        assert (include / "GEOMETRY.INC").is_file()
        assert (include / "PROPS_GRID.INC").is_file()

    def test_contact_sits_above_the_model_so_it_starts_brine_filled(self, tmp_path):
        deck = prepare_johansen(
            "npd5",
            dataset_dir=DATASET,
            work_dir=tmp_path,
            injection_years=1,
            migration_years=0,
        )
        equil = [
            line
            for line in deck.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("--")
        ]
        record = next(
            equil[i + 1] for i, line in enumerate(equil) if line.strip() == "EQUIL"
        ).split()
        datum_depth, _, contact = float(record[0]), float(record[1]), float(record[2])
        assert contact < datum_depth

    def test_injection_rate_matches_35_mt_per_year(self, tmp_path):
        deck = prepare_johansen(
            "npd5",
            dataset_dir=DATASET,
            work_dir=tmp_path,
            injection_years=1,
            migration_years=0,
        )
        line = next(line for line in deck.read_text().splitlines() if "'INJ' 'GAS'" in line)
        rate = float(line.split("'RATE'")[1].split()[0])
        megatonnes_per_year = rate * 365.25 * CO2_SURFACE_DENSITY / 1e9
        assert megatonnes_per_year == pytest.approx(3.5, rel=1e-3)

    def test_migration_step_is_omitted_when_not_requested(self, tmp_path):
        deck = prepare_johansen(
            "npd5",
            dataset_dir=DATASET,
            work_dir=tmp_path,
            injection_years=1,
            migration_years=0,
        )
        assert "WELOPEN" not in deck.read_text()

    def test_caches_include_files(self, tmp_path):
        prepare_johansen(
            "npd5",
            dataset_dir=DATASET,
            work_dir=tmp_path,
            injection_years=1,
            migration_years=0,
        )
        geometry = tmp_path / "npd5" / "include" / "GEOMETRY.INC"
        stamp = geometry.stat().st_mtime_ns

        prepare_johansen(
            "npd5",
            dataset_dir=DATASET,
            work_dir=tmp_path,
            injection_years=2,
            migration_years=0,
        )
        assert geometry.stat().st_mtime_ns == stamp, "include files should be reused"
