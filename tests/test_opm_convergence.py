"""OPM accepts steps it could not converge, and says so only in its log.

When the solver fails on a step it is not allowed to cut any further, OPM Flow
does not stop. It prints one ``Problem:`` line, keeps the result and goes on, so
the run ends with exit code 0 and a full set of output files. SPE11-A was run
that way -- every one of 126 report steps -- and runsim called it ``ok``. These
tests pin that it now says otherwise, against the log OPM actually wrote.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from runsim.simulators.opm import OPMFlow, convergence_counts

#: Verbatim from the ``.PRT`` of the SPE11-A run whose 126 of 126 steps were
#: accepted unconverged (OPM Flow, 2026-11-14). Not paraphrased: a pattern tested
#: against text one wrote oneself proves only that it matches what one wrote.
REAL_LOG_UNCONVERGED = """\
Report step  0/125 at day 0/5, date = 01-Jan-2025
Using Newton nonlinear solver.

Starting time step 0, stepsize 0.0208333 days, at day 0/0.0208333, date = 01-Jan-2025
Restart file written for report step   0/125, date = 01-Jan-2025 00:00:00
    Oscillating behavior detected: Relaxation set to 0.900000

Problem: Solver failed to converge but timestep 1799.999 is smaller or equal to 8640
which is the minimum threshold given by option --solver-min-time-step

 Newton its=12, linearizations=12 (0.6sec), linear its= 56 (0.9sec)


Report step  1/125 at day 0.0208333/5, date = 01-Jan-2025

Starting time step 0, stepsize 0.0104167 days, at day 0.0208333/0.0416666, date = 01-Jan-2025
Restart file written for report step   1/125, date = 01-Jan-2025 00:29:59

Problem: Solver failed to converge but timestep 899.9995 is smaller or equal to 8640
which is the minimum threshold given by option --solver-min-time-step

 Newton its= 1, linearizations= 1 (0.1sec), linear its= 20 (0.3sec)

Starting time step 1, stepsize 0.0104167 days, at day 0.03125/0.0416666, date = 01-Jan-2025

 Newton its= 3, linearizations= 4 (0.1sec), linear its= 12 (0.2sec)
"""

#: Every step of the log failed, as in the real run (126 of 126). Built from the
#: same verbatim lines as above, so its two ``Problem:`` lines are OPM's.
REAL_LOG_ALL_UNCONVERGED = """\
Starting time step 0, stepsize 0.0208333 days, at day 0/0.0208333, date = 01-Jan-2025

Problem: Solver failed to converge but timestep 1799.999 is smaller or equal to 8640
which is the minimum threshold given by option --solver-min-time-step

 Newton its=12, linearizations=12 (0.6sec), linear its= 56 (0.9sec)

Starting time step 1, stepsize 0.0104167 days, at day 0.0208333/0.0416666, date = 01-Jan-2025

Problem: Solver failed to converge but timestep 899.9995 is smaller or equal to 8640
which is the minimum threshold given by option --solver-min-time-step

 Newton its= 1, linearizations= 1 (0.1sec), linear its= 20 (0.3sec)
"""

CLEAN_LOG = """\
Report step  0/125 at day 0/5, date = 01-Jan-2025

Starting time step 0, stepsize 0.0208333 days, at day 0/0.0208333, date = 01-Jan-2025
 Newton its= 3, linearizations= 4 (0.0sec), linear its= 9 (0.0sec)

Starting time step 1, stepsize 0.0208333 days, at day 0.0208333/0.0416666, date = 01-Jan-2025
 Newton its= 2, linearizations= 3 (0.0sec), linear its= 7 (0.0sec)
"""


class TestCountingFromTheLog:
    def test_it_counts_the_steps_opm_accepted_unconverged(self, tmp_path):
        log = tmp_path / "CASE.PRT"
        log.write_text(REAL_LOG_UNCONVERGED)
        assert convergence_counts(log) == (2, 3)

    def test_a_clean_log_counts_none(self, tmp_path):
        log = tmp_path / "CASE.PRT"
        log.write_text(CLEAN_LOG)
        assert convergence_counts(log) == (0, 2)

    def test_a_missing_log_says_nothing_either_way(self, tmp_path):
        assert convergence_counts(tmp_path / "ABSENT.PRT") == (0, 0)

    def test_the_options_echo_is_not_a_failure(self, tmp_path):
        """The log prints every parameter, and one of them is named like the problem.

        ``ContinueOnConvergenceError`` and ``SolverContinueOnConvergenceFailure``
        appear in the parameter dump of *every* run, converged or not.
        """
        log = tmp_path / "CASE.PRT"
        log.write_text(
            'ContinueOnConvergenceError="0"\nSolverContinueOnConvergenceFailure="0"\n' + CLEAN_LOG
        )
        assert convergence_counts(log)[0] == 0


class TestWhatASimulateCallReports:
    @staticmethod
    def _opm_that_wrote(log_text: str | None, *, returncode: int = 0):
        """An `OPMFlow` whose `run` is a stand-in that leaves a ``.PRT`` behind."""
        opm = OPMFlow(executable="/usr/bin/false")

        def run(deck_file, output_dir, **kwargs):
            if log_text is not None:
                (Path(output_dir) / f"{Path(deck_file).stem}.PRT").write_text(log_text)
            stderr = "boom" if returncode else ""
            return subprocess.CompletedProcess(["flow"], returncode, stdout="", stderr=stderr)

        opm.run = run  # type: ignore[method-assign]
        return opm

    def test_a_run_with_unconverged_steps_says_so_and_stays_ok(self, tmp_path):
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        result = self._opm_that_wrote(REAL_LOG_UNCONVERGED).simulate(deck, tmp_path)

        assert result.ok, "the simulator finished; whether it matters is the caller's judgement"
        assert result.extra["unconverged_steps"] == 2
        assert result.extra["time_steps"] == 3
        assert "2 of 3 time steps" in result.message
        assert "without converging" in result.message
        assert "TUNING" in result.message, "the usual cause should be in the sentence"

    def test_a_run_in_which_no_step_converged_is_not_ok(self, tmp_path):
        """Not one step converged: there is no answer, and it must not be scored as one.

        This is the SPE11-A failure itself. It finished, exit code 0, with a full
        set of output files, and the optimiser would have optimised a frozen
        solution without complaint.
        """
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        result = self._opm_that_wrote(REAL_LOG_ALL_UNCONVERGED).simulate(deck, tmp_path)

        assert not result.ok
        assert result.extra["unconverged_steps"] == result.extra["time_steps"] == 2
        assert "every one of 2 time steps" in result.message
        assert "no valid solution" in result.message
        assert "TUNING" in result.message

    def test_one_converged_step_among_failures_keeps_the_run_ok(self, tmp_path):
        """The boundary of the rule: "every" means every. Partial trouble only warns."""
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        # REAL_LOG_UNCONVERGED has two failed steps and a third that converged.
        result = self._opm_that_wrote(REAL_LOG_UNCONVERGED).simulate(deck, tmp_path)
        assert result.ok
        assert result.extra["unconverged_steps"] < result.extra["time_steps"]

    def test_a_single_unconverged_step_is_every_step(self, tmp_path):
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        one = (
            "Starting time step 0, stepsize 1 days\n"
            "Problem: Solver failed to converge but timestep 1 is smaller or equal to 8640\n"
        )
        result = self._opm_that_wrote(one).simulate(deck, tmp_path)
        assert not result.ok
        assert "every one of 1 time steps" in result.message

    def test_a_clean_run_has_no_message(self, tmp_path):
        """No false alarms: a message on every run would be read by nobody."""
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        result = self._opm_that_wrote(CLEAN_LOG).simulate(deck, tmp_path)

        assert result.ok
        assert result.message == ""
        assert result.extra["unconverged_steps"] == 0
        assert result.extra["time_steps"] == 2

    def test_a_run_without_a_log_is_not_accused_of_anything(self, tmp_path):
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        result = self._opm_that_wrote(None).simulate(deck, tmp_path)

        assert result.ok
        assert result.message == ""

    def test_a_crashed_run_keeps_its_own_message(self, tmp_path):
        """The crash text is the useful one; the log of a dead run is not read."""
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        result = self._opm_that_wrote(REAL_LOG_UNCONVERGED, returncode=1).simulate(deck, tmp_path)

        assert not result.ok
        assert result.message == "boom"
        assert result.extra["unconverged_steps"] == 0


@pytest.mark.parametrize("n", [1, 7])
def test_the_count_scales_with_the_log(tmp_path, n):
    log = tmp_path / "CASE.PRT"
    log.write_text(
        "".join(
            f"Starting time step {i}, stepsize 1 days\n"
            "Problem: Solver failed to converge but timestep 1 is smaller or equal to 8640\n"
            for i in range(n)
        )
    )
    assert convergence_counts(log) == (n, n)
