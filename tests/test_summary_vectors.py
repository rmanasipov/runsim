"""How a summary's vectors are classified, and why it matters for SPE11.

`from_eclipse` filed every `KEYWORD:NAME` vector as a *well*. So SPE1's
`BGSAT:1,1,1` became a well named "1,1,1" -- `well_names` reported 18 wells for
a two-well model -- and a region vector could not be reached at all.

That last part is not academic. On OPM Flow, SPE11's box measurables are region
summary vectors: CO2 mass split into mobile (`RGKMO`), trapped (`RGKTR`) and
dissolved (`RGMDS`) per FIPNUM region, summed over the regions making up a box.
That is how `pyopmspe11` assembles them. Without region support they were
unreachable, which is why this is a prerequisite for SPE11 on OPM.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from runsim.io.summary import SummaryData

DATA = Path(__file__).parent.parent / "packages/runsim-adapters/tests/data"


def synthetic() -> SummaryData:
    """A summary with one of each kind of vector."""
    days = np.array([0.0, 1.0, 2.0])
    return SummaryData(
        days,
        {"FOPT": np.array([0.0, 10.0, 20.0])},
        {"PROD": {"WBHP": np.array([200.0, 190.0, 180.0])}},
        source="test",
        regions={
            "1": {"RGKMO": np.array([0.0, 1.0, 2.0]), "RGKTR": np.array([0.0, 0.5, 1.0])},
            "2": {"RGKMO": np.array([0.0, 3.0, 6.0]), "RGKTR": np.array([0.0, 1.5, 3.0])},
            "10": {"RGKMO": np.array([0.0, 0.1, 0.2])},
        },
        blocks={"1,1,1": {"BGSAT": np.array([0.0, 0.2, 0.4])}},
        groups={"FIELD": {"GOPR": np.array([0.0, 5.0, 5.0])}},
    )


class TestClassificationOnRealData:
    @pytest.fixture
    def spe1(self) -> SummaryData:
        base = DATA / "spe1_case1" / "SPE1CASE1"
        if not base.with_suffix(".SMSPEC").is_file():
            pytest.skip("no SPE1 summary fixture")
        return SummaryData.from_eclipse(base)

    def test_only_real_wells_are_wells(self, spe1):
        # SPE1 has exactly two wells. Before this, it reported 18.
        assert spe1.well_names == ["INJ", "PROD"]

    def test_block_vectors_are_blocks_not_wells(self, spe1):
        assert spe1.block_names, "the fixture's BGSAT:i,j,k vectors went somewhere else"
        assert not any("," in name for name in spe1.well_names)

    def test_a_block_vector_can_be_read(self, spe1):
        name = next(n for n in spe1.block_names if "," in n)
        values = spe1.block("BGSAT", name)
        assert values is not None
        assert values.size == len(spe1.days)

    def test_well_vectors_still_work(self, spe1):
        assert spe1.get("WBHP", "PROD") is not None

    def test_field_vectors_still_work(self, spe1):
        # This fixture reports FOPR/FGPT; it has no FOPT.
        assert spe1.get("FGPT") is not None
        assert spe1.get("FOPR") is not None


class TestRegions:
    def test_a_region_vector_can_be_read_by_number_or_string(self):
        summary = synthetic()
        assert np.array_equal(summary.region("RGKMO", 1), summary.region("RGKMO", "1"))

    def test_an_absent_region_vector_is_none(self):
        assert synthetic().region("RGKMO", 99) is None
        assert synthetic().region("NOSUCH", 1) is None

    def test_region_names_sort_numerically(self):
        # "10" must not sort before "2".
        assert synthetic().region_names == ["1", "2", "10"]

    def test_a_box_is_the_sum_over_its_regions(self):
        """SPE11's Box A measure is the sum of a keyword over the box's regions."""
        summary = synthetic()
        total = summary.region_total("RGKMO", [1, 2])
        assert np.array_equal(total, np.array([0.0, 4.0, 8.0]))

    def test_a_missing_region_is_refused_not_silently_dropped(self):
        # A short sum is a wrong number, not a gap: it would read as less CO2.
        with pytest.raises(KeyError, match="missing for region"):
            synthetic().region_total("RGKMO", [1, 99])

    def test_the_error_names_what_the_run_does_have(self):
        with pytest.raises(KeyError, match="1, 2, 10"):
            synthetic().region_total("RGKMO", [42])

    def test_a_region_keyword_absent_everywhere_is_refused(self):
        with pytest.raises(KeyError, match="NOSUCH"):
            synthetic().region_total("NOSUCH", [1, 2])

    def test_the_spe11_split_assembles(self):
        """Mobile, trapped and dissolved over a two-region box, as SPE11 wants."""
        summary = synthetic()
        mobile = summary.region_total("RGKMO", [1, 2])
        trapped = summary.region_total("RGKTR", [1, 2])
        assert mobile[-1] == pytest.approx(8.0)
        assert trapped[-1] == pytest.approx(4.0)
        # Free-phase CO2 is the two together; dissolved is a separate keyword.
        assert (mobile + trapped)[-1] == pytest.approx(12.0)


class TestTheConstructorStaysCompatible:
    def test_the_old_three_positional_arguments_still_work(self):
        summary = SummaryData(
            np.array([0.0, 1.0]),
            {"FOPT": np.array([0.0, 1.0])},
            {"P": {"WBHP": np.array([1.0, 2.0])}},
        )
        assert summary.well_names == ["P"]
        assert summary.regions == {}
        assert summary.blocks == {}

    def test_repr_reports_the_new_buckets(self):
        assert "regions=3" in repr(synthetic())
        assert "blocks=1" in repr(synthetic())


class TestWhatIsNotAWellIsNotFiledAsOne:
    """`wells` used to absorb every vector whose letter was not W, G, R or B.

    The unknown bucket was merged straight into `wells`, so a completion,
    segment, aquifer or local-grid vector arrived as a well: `AAQR:1` became a
    well named "1" in `well_names`, and anything looping over wells asking for
    `WOPR` got nothing back from it. They are kept -- they are real data -- in
    `other`, which is not `wells`.
    """

    def test_every_known_letter_has_its_own_kind(self):
        from runsim.io.summary import VECTOR_KINDS, _vector_kind

        for letter, kind in VECTOR_KINDS.items():
            assert _vector_kind(letter + "OPR") == letter, kind

    def test_a_lowercase_keyword_classifies_the_same(self):
        from runsim.io.summary import _vector_kind

        assert _vector_kind("wopr") == "W"

    def test_an_unknown_letter_is_not_guessed_at(self):
        from runsim.io.summary import _vector_kind

        # A vendor extension, or a keyword that is simply new. "?" keeps it out
        # of every named bucket instead of inventing a well for it.
        assert _vector_kind("XYZZY") == "?"
        assert _vector_kind("") == "?"

    def test_the_aquifer_and_completion_buckets_are_reachable_and_separate(self):
        summary = SummaryData(
            np.array([0.0, 1.0]),
            {"FOPT": np.array([0.0, 1.0])},
            {"PROD": {"WBHP": np.array([200.0, 190.0])}},
            other={
                "1": {"AAQR": np.array([0.0, 7.0])},
                "PROD:1,1,1": {"CWIR": np.array([0.0, 3.0])},
            },
        )

        assert summary.well_names == ["PROD"], "a non-well vector reached well_names"
        assert summary.other_names == ["1", "PROD:1,1,1"]
        assert summary.other["1"]["AAQR"][1] == 7.0
        assert "other=2" in repr(summary)

    def test_an_aquifer_vector_read_from_a_real_summary_is_not_a_well(self):
        """On the real fixture, nothing nameless-looking is left among the wells."""
        base = DATA / "spe1_case1" / "SPE1CASE1"
        if not base.with_suffix(".SMSPEC").is_file():
            pytest.skip("no SPE1 summary fixture")
        summary = SummaryData.from_eclipse(base)

        assert summary.well_names == ["INJ", "PROD"]
        # Whatever else the fixture carries, no well name is a bare number: that
        # was the shape of the bug (an aquifer or block index read as a well).
        assert not any(name.strip().isdigit() for name in summary.well_names)

    @pytest.fixture
    def written(self, tmp_path) -> SummaryData:
        """A summary written here, carrying one vector of each awkward kind.

        The SPE1 fixture has no aquifer, completion or segment vectors, so a test
        against it says nothing about them: merging the unknown bucket back into
        `wells` passed every other test in this file. This drives the real
        `from_eclipse` on a summary that does have them.
        """
        import datetime

        summary_module = pytest.importorskip("resdata.summary")

        writer = summary_module.Summary.writer(
            str(tmp_path / "SYNTH"), datetime.datetime(2020, 1, 1), 3, 1, 1
        )
        nodes = {
            "field": writer.add_variable("FOPT", unit="SM3"),
            "well": writer.add_variable("WBHP", wgname="PROD", unit="BARSA"),
            "aquifer": writer.add_variable("AAQR", num=1, unit="SM3/DAY"),
            "completion": writer.add_variable("COPR", wgname="PROD", num=2, unit="SM3/DAY"),
            "segment": writer.add_variable("SOFR", wgname="PROD", num=1, unit="SM3/DAY"),
        }
        for step, day in enumerate([0.0, 10.0, 20.0], start=1):
            t_step = writer.add_t_step(step, sim_days=day)
            for factor, node in enumerate(nodes.values(), start=1):
                t_step[node.get_key1()] = day * factor
        writer.fwrite()

        return SummaryData.from_eclipse(tmp_path / "SYNTH")

    def test_an_aquifer_vector_is_not_read_as_a_well(self, written):
        assert written.well_names == ["PROD"], (
            f"a non-well vector was filed as a well: {written.well_names}"
        )

    def test_the_aquifer_completion_and_segment_vectors_are_all_kept(self, written):
        keywords = {kw for series in written.other.values() for kw in series}
        assert {"AAQR", "COPR", "SOFR"} <= keywords, f"vectors were lost: {keywords}"
        assert written.other["1"]["AAQR"].size == len(written.days)

    def test_the_well_and_field_vectors_are_untouched_by_the_split(self, written):
        assert written.get("WBHP", "PROD") is not None
        assert written.get("FOPT") is not None
