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


#: What OPM Flow 2026.04 in the container printed on stderr when a Newton iteration diverged and a
#: density stopped being finite (SPE11-A at 28 x 12 with the NLDD solver, 2026-12-11, exit status
#: 133). Verbatim but for the container's id.
ABORT_STDERR = (Path(__file__).parent / "data" / "opm_abort_newton_divergence.txt").read_text()


class TestAnAssertionAbortIsNamed:
    """A build with assertions on does not cut the step when the solve diverges: it aborts.

    The exit status was already non-zero, so the run was never called ok. What it said was the
    last five lines of the output, which are a stack trace.
    """

    @staticmethod
    def _opm_that_died(stderr: str, returncode: int) -> OPMFlow:
        opm = OPMFlow(executable="/usr/bin/false")

        def run(deck_file, output_dir, **kwargs):
            return subprocess.CompletedProcess(["flow"], returncode, stdout="", stderr=stderr)

        opm.run = run  # type: ignore[method-assign]
        return opm

    @staticmethod
    def _deck(tmp_path: Path) -> Path:
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        return deck

    def test_the_message_says_what_happened_and_what_to_try(self, tmp_path):
        result = self._opm_that_died(ABORT_STDERR, 133).simulate(self._deck(tmp_path), tmp_path)

        assert not result.ok
        assert "aborted on a failed assertion" in result.message
        assert "isfinite(fluidState_.density(phaseIdx))" in result.message
        assert "--newton-max-iterations" in result.message
        assert "End of error message" not in result.message, "the stack trace is not the message"

    def test_the_reason_is_there_for_code(self, tmp_path):
        result = self._opm_that_died(ABORT_STDERR, 133).simulate(self._deck(tmp_path), tmp_path)

        assert result.extra["failure"] == "newton-divergence"
        assert result.extra["returncode"] == 133

    def test_an_ordinary_failure_is_not_called_a_divergence(self, tmp_path):
        result = self._opm_that_died("Error: Unrecognized keyword FOO", 1).simulate(
            self._deck(tmp_path), tmp_path
        )

        assert not result.ok
        assert result.message == "Error: Unrecognized keyword FOO"
        assert "failure" not in result.extra

    def test_another_assertion_is_reported_but_not_as_a_divergence(self, tmp_path):
        stderr = "flow: ./opm/grid/x.hh:12: void f(): Assertion `n > 0' failed.\nAborted"
        result = self._opm_that_died(stderr, 134).simulate(self._deck(tmp_path), tmp_path)

        assert "aborted on a failed assertion" in result.message
        assert "`n > 0'" in result.message
        assert "failure" not in result.extra, "only a non-finite state is known to be a divergence"

    def test_a_process_killed_without_a_word_says_so(self, tmp_path):
        result = self._opm_that_died("", -9).simulate(self._deck(tmp_path), tmp_path)

        assert not result.ok
        assert "signal" in result.message and "9" in result.message

    def test_a_run_that_already_capped_the_iterations_is_not_told_to_cap_them(self, tmp_path):
        """SPE11-A always runs with the cap at 6, and still aborted on the finer grids."""
        result = self._opm_that_died(ABORT_STDERR, 133).simulate(
            self._deck(tmp_path), tmp_path, newton_max_iterations=6
        )

        assert result.extra["failure"] == "newton-divergence"
        assert "Try --newton-max-iterations" not in result.message
        assert "already capped at 6" in result.message
        assert "--time-step-control-growth-rate" in result.message

    def test_a_cap_set_on_the_simulator_counts_too(self, tmp_path):
        opm = self._opm_that_died(ABORT_STDERR, 133)
        opm.run_options = {"newton_max_iterations": 4}

        result = opm.simulate(self._deck(tmp_path), tmp_path)

        assert "already capped at 4" in result.message

    def test_a_loose_cap_is_still_told_to_tighten(self, tmp_path):
        result = self._opm_that_died(ABORT_STDERR, 133).simulate(
            self._deck(tmp_path), tmp_path, newton_max_iterations=20
        )

        assert "Try --newton-max-iterations=6" in result.message

    def test_a_finite_check_elsewhere_in_the_log_does_not_make_it_a_divergence(self, tmp_path):
        """Only the assertion that failed says what failed; the rest of the log is a log."""
        stderr = (
            "Warning: skipped the isfinite( check for a closed well\n"
            "flow: ./opm/grid/x.hh:12: void f(): Assertion `n > 0' failed.\n"
            "#4 Opm::BlackOilIntensiveQuantities::assertFiniteMembers()\n"
        )
        result = self._opm_that_died(stderr, 134).simulate(self._deck(tmp_path), tmp_path)

        assert "`n > 0'" in result.message
        assert "failure" not in result.extra
        assert "Newton" not in result.message

    def test_an_exit_status_that_is_no_signal_is_not_called_one(self, tmp_path):
        """A wrapper that exits 255 was not killed by signal 127: there is no such signal."""
        result = self._opm_that_died("", 255).simulate(self._deck(tmp_path), tmp_path)

        assert result.message == "exit 255"

    def test_a_shell_reporting_a_signal_is_read_as_one(self, tmp_path):
        result = self._opm_that_died("", 137).simulate(self._deck(tmp_path), tmp_path)

        assert "signal 9" in result.message

    def test_an_empty_line_on_stderr_does_not_hide_what_stdout_said(self, tmp_path):
        opm = OPMFlow(executable="/usr/bin/false")

        def run(deck_file, output_dir, **kwargs):
            return subprocess.CompletedProcess(
                ["flow"], 1, stdout="Error: no such deck\n", stderr="\n"
            )

        opm.run = run  # type: ignore[method-assign]
        result = opm.simulate(self._deck(tmp_path), tmp_path)

        assert result.message == "Error: no such deck"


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
