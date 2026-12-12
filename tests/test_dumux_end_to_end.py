"""DuMux through runsim's own door, against the compiled application.

The adapter's tests run the real application through ``runsim_adapters.dumux.run``. What a
person calls is ``make_simulator("dumux").simulate(...)``, which also writes the Eclipse files
and hands back a ``RunResult`` whose summary the objectives read. That last stretch is what this
file runs, and it needs the application, which installing runsim does not build: set
``RUNSIM_DUMUX_BIN`` to a command that starts it (see ``packages/runsim-adapters/native/dumux``).
Without it the test is skipped and says so.
"""

from __future__ import annotations

import os

import pytest

from runsim.simulators import make_simulator

testcases = pytest.importorskip("runsim_adapters.testcases")

needs_the_application = pytest.mark.skipif(
    not os.environ.get("RUNSIM_DUMUX_BIN"),
    reason="set RUNSIM_DUMUX_BIN to a command that starts runsim_dumux_wo",
)


@needs_the_application
def test_simulate_runs_the_reference_deck_and_the_summary_can_be_scored(tmp_path):
    """OPM Flow 2026.04 on this deck: FOPT 173357 sm3 and FWIT 200000 sm3 after 1000 days."""
    deck = testcases.write(tmp_path / "in", kind="corner_point", n=(10, 10, 3), units="metric")

    result = make_simulator("dumux").simulate(deck, tmp_path / "out")

    assert result.ok, result.message
    assert result.simulator == "dumux"
    summary = result.summary()
    assert summary.days[-1] == pytest.approx(1000.0)
    assert summary.get("FOPT")[-1] == pytest.approx(173357, rel=0.005)
    assert summary.get("FWIT")[-1] == pytest.approx(200000, rel=0.001)
    assert set(summary.well_names) == {"INJ", "PROD"}
