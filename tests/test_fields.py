"""`runsim.io.fields` and `FieldTerm`: per-cell state, and objectives that use it.

runsim could already read cell fields, but only inside `runsim.viz`, as private
helpers -- so nothing outside the plotting code could use them and an objective
could not. These cover the lifted reader and the term that reaches it through the
`**context` that `Term.value` already took.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from runsim.io import fields
from runsim.optimize.terms import FieldTerm

DATA = Path(__file__).parent.parent / "packages/runsim-adapters/tests/data"


@pytest.fixture(autouse=True)
def no_stale_cache():
    fields.clear_cache()
    yield
    fields.clear_cache()


@pytest.fixture
def run_dir() -> Path:
    """A real run's output: EGRID, INIT, UNRST from the adapters' test data."""
    folder = DATA / "flores_3x1x1"
    if not (folder / "WO.UNRST").is_file():
        pytest.skip("no restart fixture available")
    return folder


class TestTheReader:
    def test_it_reads_a_cell_field(self, run_dir):
        values = fields.cell_field(run_dir / "WO.UNRST", "PRESSURE")
        assert values.ndim == 1
        assert values.size > 0
        assert np.all(np.isfinite(values))

    def test_a_missing_restart_file_says_what_to_enable(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="RPTRST"):
            fields.cell_field(tmp_path / "NOPE.UNRST", "SGAS")

    def test_an_unknown_keyword_lists_what_the_run_has(self, run_dir):
        with pytest.raises(KeyError) as caught:
            fields.cell_field(run_dir / "WO.UNRST", "NOTAKEYWORD")
        assert "PRESSURE" in str(caught.value)

    def test_the_file_is_opened_once(self, run_dir):
        fields.cell_field(run_dir / "WO.UNRST", "PRESSURE")
        before = fields.restart.cache_info()
        fields.cell_field(run_dir / "WO.UNRST", "PRESSURE", 0)
        after = fields.restart.cache_info()
        # A footprint history reads every step; reopening a 55 MB restart each
        # time turns a two-second loop into a two-minute one.
        assert after.hits > before.hits - 1

    def test_keywords_are_reported(self, run_dir):
        found = fields.available_keywords(run_dir / "WO.UNRST")
        assert "PRESSURE" in found
        assert found == sorted(found)


class TestTheFieldReader:
    def test_it_infers_the_base_name(self, run_dir):
        reader = fields.FieldReader(run_dir)
        assert reader.base == "WO"
        assert reader.unrst.is_file()

    def test_a_directory_with_no_restart_is_refused(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="no .UNRST"):
            fields.FieldReader(tmp_path)

    def test_it_reads_fields_and_dimensions(self, run_dir):
        reader = fields.FieldReader(run_dir)
        pressure = reader.field("PRESSURE")
        nx, ny, nz = reader.dimensions()
        assert nx * ny * nz >= pressure.size
        assert reader.steps("PRESSURE") >= 1

    def test_porv_lines_up_with_a_restart_array(self, run_dir):
        reader = fields.FieldReader(run_dir)
        assert reader.porv().size == reader.field("PRESSURE").size

    def test_scatter_places_active_values_in_the_full_grid(self, run_dir):
        reader = fields.FieldReader(run_dir)
        pressure = reader.field("PRESSURE")
        nx, ny, nz = reader.dimensions()
        full = reader.scatter(pressure)
        assert full.size == nx * ny * nz
        assert np.count_nonzero(np.isfinite(full)) == pressure.size


class TestVizUsesTheSharedReader:
    """The point of lifting it: one reader, not four ad-hoc call sites."""

    def test_plume_delegates_to_it(self):
        from runsim.viz import plume

        assert plume._restart is fields.restart
        assert plume._grid is fields.grid
        assert plume._active_index is fields.active_index

    def test_comparison_delegates_to_it(self):
        import inspect

        from runsim.viz import comparison

        source = inspect.getsource(comparison.reservoir_field)
        assert "cell_field" in source
        assert "ResdataFile" not in source


class TestFieldTerm:
    def test_it_refuses_rather_than_scoring_zero_without_fields(self):
        # A silent zero would read as a bad candidate instead of a missing RPTRST.
        term = FieldTerm(id="plume", quantity="SGAS")
        with pytest.raises(ValueError, match="RPTRST"):
            term.value(None, fields=None)

    def test_it_reduces_a_real_field(self, run_dir):
        reader = fields.FieldReader(run_dir)
        term = FieldTerm(id="p", quantity="PRESSURE", reduce="mean")
        assert term.value(None, fields=reader) == pytest.approx(
            float(np.mean(reader.field("PRESSURE")))
        )

    def test_a_threshold_counts_only_cells_above_it(self, run_dir):
        reader = fields.FieldReader(run_dir)
        pressure = reader.field("PRESSURE")
        cut = float(np.median(pressure))
        term = FieldTerm(id="p", quantity="PRESSURE", reduce="sum", threshold=cut)
        assert term.value(None, fields=reader) == pytest.approx(
            float(np.sum(pressure[pressure >= cut]))
        )

    def test_nothing_above_the_threshold_is_zero_not_an_error(self, run_dir):
        reader = fields.FieldReader(run_dir)
        term = FieldTerm(id="p", quantity="PRESSURE", reduce="sum", threshold=1e30)
        assert term.value(None, fields=reader) == 0.0

    def test_a_pore_volume_weighting_turns_a_saturation_into_a_volume(self, run_dir):
        reader = fields.FieldReader(run_dir)
        term = FieldTerm(id="v", quantity="PRESSURE", reduce="pore_volume")
        expected = float(np.sum(reader.field("PRESSURE") * reader.porv()))
        assert term.value(None, fields=reader) == pytest.approx(expected)

    def test_a_pore_volume_weighting_takes_a_threshold_by_masking(self, run_dir):
        """A plume *volume* is exactly this: PORV summed over the cells above a cut.

        It used to be refused, because the threshold compacted the array and the
        survivors no longer lined up with PORV. Masking keeps them aligned, so
        the two combine.
        """
        reader = fields.FieldReader(run_dir)
        pressure, porv = reader.field("PRESSURE"), reader.porv()
        cut = float(np.median(pressure))
        term = FieldTerm(id="v", quantity="PRESSURE", reduce="pore_volume", threshold=cut)

        mask = pressure >= cut
        assert mask.any() and not mask.all(), "the fixture must have cells on both sides"
        assert term.value(None, fields=reader) == pytest.approx(
            float(np.sum(pressure[mask] * porv[mask]))
        )

    def test_the_masked_weighting_is_not_the_unmasked_one(self, run_dir):
        """Guards against a threshold that is accepted and then ignored."""
        reader = fields.FieldReader(run_dir)
        pressure = reader.field("PRESSURE")
        cut = float(np.median(pressure))
        everything = FieldTerm(id="v", quantity="PRESSURE", reduce="pore_volume")
        above = FieldTerm(id="v", quantity="PRESSURE", reduce="pore_volume", threshold=cut)

        assert above.value(None, fields=reader) < everything.value(None, fields=reader)

    def test_no_cell_above_the_threshold_weighs_nothing(self, run_dir):
        """Zero for a plume that has not arrived -- not for data that is missing."""
        reader = fields.FieldReader(run_dir)
        term = FieldTerm(id="v", quantity="PRESSURE", reduce="pore_volume", threshold=1e30)
        assert term.value(None, fields=reader) == 0.0

    def test_a_porv_mismatch_is_still_refused(self, run_dir, monkeypatch):
        """The size check must compare the *full* array, which PORV is indexed by."""
        reader = fields.FieldReader(run_dir)
        monkeypatch.setattr(
            type(reader), "porv", lambda self: np.ones(reader.field("PRESSURE").size + 3)
        )
        term = FieldTerm(id="v", quantity="PRESSURE", reduce="pore_volume", threshold=0.0)
        with pytest.raises(ValueError, match="PORV has"):
            term.value(None, fields=reader)

    def test_a_bad_reducer_is_refused_at_construction(self):
        with pytest.raises(ValueError, match="reduce must be one of"):
            FieldTerm(id="x", quantity="SGAS", reduce="median")

    def test_it_round_trips_through_json(self):
        import json

        term = FieldTerm(id="p", quantity="SGAS", reduce="max", step=3, threshold=0.02)
        again = FieldTerm.from_dict(json.loads(json.dumps(term.to_dict())))
        assert again == term

    def test_it_is_registered_so_a_setup_can_name_it(self):
        from runsim.optimize.terms import TERM_KINDS

        assert "field" in TERM_KINDS


class TestTheProblemSuppliesTheReader:
    """The seam: an objective gets `fields` without the term interface changing."""

    def test_the_context_carries_a_field_reader(self, run_dir, tmp_path):
        from runsim.io.results import RunResult
        from runsim.optimize.base import OptimizationProblem

        problem = OptimizationProblem.__new__(OptimizationProblem)
        problem.objective_context = {}
        run = RunResult(
            case="WO",
            simulator="opm-flow",
            ok=True,
            wall_time=0.0,
            deck=run_dir / "WO.DATA",
            output_dir=run_dir,
        )
        context = problem._context_for(run)
        assert isinstance(context["fields"], fields.FieldReader)
        assert context["fields"].base == "WO"

    def test_a_run_with_no_restart_still_gets_a_reader(self, tmp_path):
        """Building the reader must not fail an evaluation.

        RPTRST is off by default -- a search would multiply restart output by
        every candidate -- so most runs have no restart file. Constructing the
        reader therefore touches no files; only asking it for a field does, and
        that is where the actionable message belongs.
        """
        from runsim.io.results import RunResult
        from runsim.optimize.base import OptimizationProblem

        problem = OptimizationProblem.__new__(OptimizationProblem)
        problem.objective_context = {}
        run = RunResult(
            case="X",
            simulator="opm-flow",
            ok=True,
            wall_time=0.0,
            deck=tmp_path / "X.DATA",
            output_dir=tmp_path,
        )
        reader = problem._context_for(run)["fields"]
        assert isinstance(reader, fields.FieldReader)
        with pytest.raises(FileNotFoundError, match="RPTRST"):
            reader.field("SGAS")

    def test_a_term_asking_for_a_field_it_cannot_have_says_what_to_enable(self, tmp_path):
        from runsim.io.results import RunResult
        from runsim.optimize.base import OptimizationProblem

        problem = OptimizationProblem.__new__(OptimizationProblem)
        problem.objective_context = {}
        run = RunResult(
            case="X",
            simulator="opm-flow",
            ok=True,
            wall_time=0.0,
            deck=tmp_path / "X.DATA",
            output_dir=tmp_path,
        )
        context = problem._context_for(run)
        term = FieldTerm(id="plume", quantity="SGAS")
        with pytest.raises(FileNotFoundError, match="RPTRST"):
            term.value(None, **context)

    def test_a_caller_supplied_reader_is_not_overwritten(self, tmp_path):
        from runsim.io.results import RunResult
        from runsim.optimize.base import OptimizationProblem

        problem = OptimizationProblem.__new__(OptimizationProblem)
        problem.objective_context = {"fields": "mine"}
        run = RunResult(
            case="X",
            simulator="opm-flow",
            ok=True,
            wall_time=0.0,
            deck=tmp_path / "X.DATA",
            output_dir=tmp_path,
        )
        assert problem._context_for(run)["fields"] == "mine"


class TestInactiveCells:
    """PORV is written for every cell of the grid; the inactive ones are zero.

    Without trimming them a restart array and PORV do not line up, and a
    pore-volume weighting is silently wrong. The 3x1x1 fixture has no inactive
    cells, so it cannot show this -- these use the 4x3x1 one, which has one.
    """

    @pytest.fixture
    def inactive_run(self) -> Path:
        folder = DATA / "flores_inactive_4x3x1"
        if not (folder / "WO.UNRST").is_file():
            pytest.skip("no inactive-cell fixture available")
        return folder

    def test_porv_is_trimmed_to_the_active_cells(self, inactive_run):
        reader = fields.FieldReader(inactive_run)
        pressure = reader.field("PRESSURE")
        raw = np.asarray(fields._init(str(reader.init))["PORV"][0], dtype=float)

        assert raw.size > pressure.size, "this fixture has no inactive cells to trim"
        assert int((raw == 0).sum()) >= 1
        assert reader.porv().size == pressure.size

    def test_a_pore_volume_weighting_uses_the_trimmed_porv(self, inactive_run):
        reader = fields.FieldReader(inactive_run)
        term = FieldTerm(id="v", quantity="PRESSURE", reduce="pore_volume")
        expected = float(np.sum(reader.field("PRESSURE") * reader.porv()))
        assert term.value(None, fields=reader) == pytest.approx(expected)
        # And it is not the same as the untrimmed sum, or the test proves nothing.
        raw = np.asarray(fields._init(str(reader.init))["PORV"][0], dtype=float)
        assert reader.porv().tolist() != raw.tolist()

    def test_a_mismatch_that_trimming_cannot_fix_is_reported(self, inactive_run):
        reader = fields.FieldReader(inactive_run)
        with pytest.raises(ValueError, match="usable values"):
            fields.pore_volume(reader.init, n_cells=999)

    def test_scatter_fills_inactive_cells_with_nan(self, inactive_run):
        reader = fields.FieldReader(inactive_run)
        pressure = reader.field("PRESSURE")
        full = reader.scatter(pressure)
        nx, ny, nz = reader.dimensions()
        assert full.size == nx * ny * nz
        assert np.count_nonzero(np.isnan(full)) == full.size - pressure.size
