"""runsim's SPE11-A against the 21 published submissions.

The reference is the sparse time series of every group that submitted SPE11-A to the 11th
SPE Comparative Solution Project (``tests/data/spe11a_participants/``, CC BY 4.0, see
``THIRD_PARTY.md``). The 21 agree with each other to within a factor of 1.3, which is what
makes them a usable reference at all.

**Why this exists.** For months this case ran, reported ``ok``, and had simulated nothing: OPM
accepted every one of 126 report steps without converging and the solution never moved, with
about 7% of the CO2 in place. Nothing compared it with anything. This compares the one
number the benchmark is built around -- the CO2 in boxes A and B -- with every group's, and
the injected mass with the protocol's, so a run that is frozen, lost or wrong by a factor of
two fails here, in about a minute, instead of surviving for a quarter.

**What is not asserted.** Box B on its own. It is not reproduced at the grids that can be run
here (the route gas takes into it is about 4 cm across and the coarse grids cannot carry it),
and a test that asserted it would either fail or be tuned to pass.

The first half needs no simulator. The second half runs OPM Flow in its container and is
skipped, with its reason, where that is not available.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data" / "spe11a_participants"

COLUMNS = (
    "t", "p1", "p2", "mobA", "immA", "dissA", "sealA",
    "mobB", "immB", "dissB", "sealB", "mC", "sealTot",
)  # fmt: skip
INDEX = {name: i for i, name in enumerate(COLUMNS)}

#: Mobile + immobile + dissolved CO2 in boxes A and B. The ``seal`` columns are *subsets* of
#: these (the facies-1 part of each box), so adding them double-counts that mass, which an
#: earlier version of this comparison did -- on both sides, so it was consistent and wrong.
TOTAL_COLUMNS = ("mobA", "immA", "dissA", "mobB", "immB", "dissB")

#: What the protocol injects: 1.7e-7 kg/s, well 1 for 5 h and well 2 for 2.5 h.
INJECTED_KG = 1.7e-7 * (5.0 + 2.5) * 3600.0

END_OF_RUN = 4.32e5  # s


def _load(path: Path) -> np.ndarray:
    return np.genfromtxt(path, delimiter=",", comments="#")


@pytest.fixture(scope="module")
def participants() -> dict[str, np.ndarray]:
    return {path.stem: _load(path) for path in sorted(DATA.glob("*.csv"))}


def _total(series: np.ndarray, row: int = -1) -> float:
    return float(sum(series[row, INDEX[name]] for name in TOTAL_COLUMNS))


class TestTheReferenceItself:
    """No simulator: that the data is the data."""

    def test_every_file_is_what_was_vendored(self):
        listed = dict(
            line.split()[::-1] for line in (DATA / "SHA256SUMS").read_text().splitlines()
        )
        assert len(listed) == 21, "the participants list should have 21 files"
        for name, expected in listed.items():
            actual = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
            assert actual == expected, f"{name} differs from what was vendored"

    def test_there_are_twenty_one_complete_series(self, participants):
        assert len(participants) == 21
        for group, series in participants.items():
            assert series.shape[1] == 13, group
            assert series[0, 0] == 0.0, f"{group} does not start at t = 0"
            assert series[-1, 0] == pytest.approx(END_OF_RUN), f"{group} stops early"

    def test_the_total_in_boxes_a_and_b_is_finite_for_every_group(self, participants):
        """Some groups leave the seal columns and ``mC`` empty; none leave these empty."""
        for group, series in participants.items():
            assert np.isfinite([series[-1, INDEX[c]] for c in TOTAL_COLUMNS]).all(), group

    def test_the_groups_agree_with_each_other_to_within_a_factor_of_1_3(self, participants):
        """What makes them a reference. If this fails, the reference is not the thing it was."""
        totals = np.array([_total(series) for series in participants.values()])
        assert totals.max() / totals.min() < 1.3
        assert totals.min() == pytest.approx(2.059e-3, rel=1e-3)
        assert np.median(totals) == pytest.approx(2.165e-3, rel=1e-3)
        assert totals.max() == pytest.approx(2.518e-3, rel=1e-3)

    def test_no_group_holds_more_in_the_boxes_than_the_protocol_injected(self, participants):
        """A floor and a ceiling, not a balance: the rest of the CO2 is outside A and B."""
        for group, series in participants.items():
            row = int(np.searchsorted(series[:, 0], 6 * 3600.0))
            assert 0.2 * INJECTED_KG < _total(series, row) < 1.05 * INJECTED_KG, group


@pytest.fixture(scope="module")
def run_56_by_24(tmp_path_factory):
    """The shipped SPE11-A on OPM Flow at 56 x 24, exactly as the case ships it.

    About 45 seconds. Skipped, with the reason, where OPM Flow cannot run now.
    """
    from runsim.cases.spe11a import Spe11aCase
    from runsim.simulators.opm import OPMFlow

    pytest.importorskip("resdata", reason="resdata is needed to read the summary")
    simulator = OPMFlow(mode="docker")
    ready, why = simulator.readiness()
    if not ready:
        pytest.skip(f"OPM Flow cannot run here: {why}")

    out = tmp_path_factory.mktemp("spe11a_56x24")
    case = Spe11aCase()
    deck = case.prepare(output_dir=out, nx=56, nz=24)
    result = simulator.simulate(
        deck, out, case_name="SPE11A", **case.simulator_options("opm-flow")
    )
    return result, out


class TestRunsimAgainstTheParticipants:
    def test_the_run_converged(self, run_56_by_24):
        """The frozen run's signature: no step, or nearly none, converging."""
        result, _ = run_56_by_24
        assert result.ok, result.message
        assert result.extra["time_steps"] > 100
        assert result.extra["unconverged_steps"] == 0, result.message

    def test_the_mass_in_place_is_the_mass_injected(self, run_56_by_24):
        """Conservation, from the summary alone: the frozen run held 6.7% of it."""
        from runsim.io.summary import SummaryData

        result, out = run_56_by_24
        summary = SummaryData.from_eclipse(str(out / "SPE11A"))
        in_place = float(np.asarray(summary.get("FGMIP"), dtype=float)[-1])
        assert in_place == pytest.approx(INJECTED_KG, rel=0.03)

    def test_the_total_in_boxes_a_and_b_is_inside_what_the_participants_got(
        self, run_56_by_24, participants
    ):
        """The one number the benchmark is built around, against all 21 groups."""
        from runsim.cases import spe11a_report as report
        from runsim.cases.spe11a import static_model
        from runsim.io.fields import FieldReader
        from runsim.io.summary import SummaryData

        _, out = run_56_by_24
        table, _ = report.sparse_series(
            SummaryData.from_eclipse(str(out / "SPE11A")),
            static_model(56, 24),
            fields=FieldReader(out, "SPE11A"),
        )
        mine = np.asarray(table, dtype=float)
        assert mine[0, 0] == 0.0 and mine[-1, 0] == pytest.approx(END_OF_RUN)

        theirs = np.array([_total(series) for series in participants.values()])
        total = _total(mine)
        assert theirs.min() <= total <= theirs.max(), (
            f"{total:.3e} kg is outside the participants' {theirs.min():.3e} to {theirs.max():.3e}"
        )

    def test_the_written_series_is_on_the_participants_times(
        self, run_56_by_24, participants, tmp_path
    ):
        """Row for row comparable: 721 rows at exactly the times every group used.

        The run itself reports one row per solver step -- thousands of them, at times
        nobody else has.
        """
        from runsim.cases import spe11a_report as report
        from runsim.cases.spe11a import static_model
        from runsim.io.fields import FieldReader
        from runsim.io.summary import SummaryData

        _, out = run_56_by_24
        path, notes = report.write_sparse(
            tmp_path,
            SummaryData.from_eclipse(str(out / "SPE11A")),
            static_model(56, 24),
            fields=FieldReader(out, "SPE11A"),
        )
        mine = _load(path)

        assert mine.shape == (721, 13), notes
        assert np.array_equal(mine[:, 0], np.arange(721) * 600.0)
        # Every group reported these times, to the digits they wrote them with.
        for group, series in participants.items():
            assert series[:, 0] == pytest.approx(mine[:, 0], rel=1e-3), group
        assert not any("4.32e5" in note or "not 0 s" in note for note in notes), notes

    def test_the_dissolved_co2_in_box_a_is_inside_what_the_participants_got(
        self, run_56_by_24, participants
    ):
        from runsim.cases import spe11a_report as report
        from runsim.cases.spe11a import static_model
        from runsim.io.fields import FieldReader
        from runsim.io.summary import SummaryData

        _, out = run_56_by_24
        table, _ = report.sparse_series(
            SummaryData.from_eclipse(str(out / "SPE11A")),
            static_model(56, 24),
            fields=FieldReader(out, "SPE11A"),
        )
        mine = float(np.asarray(table, dtype=float)[-1, INDEX["dissA"]])
        theirs = np.array([series[-1, INDEX["dissA"]] for series in participants.values()])
        assert theirs.min() <= mine <= theirs.max(), (
            f"{mine:.3e} kg is outside the participants' {theirs.min():.3e} to {theirs.max():.3e}"
        )
