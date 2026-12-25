"""open-darts and DuMux as first-class simulators.

Both run through `runsim.adapters`, which builds their model from a deck and
writes Eclipse result files -- which is what lets the same summary reader and the
same objectives score them as they score OPM Flow.

Neither is installed on a typical development machine (open-darts publishes Linux
wheels only from 1.2.0, and the DuMux application has to be compiled), so most of
what is pinned here is that they say so *usefully* rather than failing obscurely.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from runsim.simulators import (
    DEFAULT_COMPARISON,
    SIMULATORS,
    canonical_name,
    make_simulator,
)
from runsim.simulators.dumux import DuMux


class TestTheyAreInTheRegistry:
    def test_both_are_canonical_names(self):
        assert "open-darts" in SIMULATORS
        assert "dumux" in SIMULATORS

    @pytest.mark.parametrize(
        "alias,expected",
        [
            ("open-darts", "open-darts"),
            ("opendarts", "open-darts"),
            ("darts", "open-darts"),
            ("dumux", "dumux"),
            ("opm", "opm-flow"),
            ("jd", "jutuldarcy"),
        ],
    )
    def test_aliases_resolve(self, alias, expected):
        assert canonical_name(alias) == expected

    def test_make_simulator_builds_them(self):
        assert make_simulator("open-darts").id == "open-darts"
        assert make_simulator("darts").id == "open-darts"
        assert make_simulator("dumux").id == "dumux"

    def test_the_comparison_default_is_still_the_two_full_deck_simulators(self):
        """Adding a backend to the registry must not change what a comparison runs.

        open-darts and DuMux support a water-oil / black-oil subset, so putting
        them in a Norne comparison would report failures, not a comparison.
        """
        assert DEFAULT_COMPARISON == ("opm-flow", "jutuldarcy")
        assert set(DEFAULT_COMPARISON) < set(SIMULATORS)

    def test_run_case_defaults_to_the_comparison_pair(self):
        import inspect

        from runsim.cases import run_case

        default = inspect.signature(run_case).parameters["simulators"].default
        assert default == DEFAULT_COMPARISON


class TestTheyDeclareThemselves:
    @pytest.mark.parametrize("name", ["open-darts", "dumux"])
    def test_metadata_is_complete(self, name):
        backend = make_simulator(name)
        assert backend.id and backend.licence and backend.capabilities
        assert backend.cost_class in ("cheap", "moderate", "expensive")
        assert backend.needs_main_thread is False

    def test_open_darts_records_the_licence_disagreement(self):
        # PyPI says GPL-3.0-or-later; the repository root says Apache-2.0. The
        # stricter one is recorded, and the disagreement with it.
        licence = make_simulator("open-darts").licence
        assert "GPL" in licence
        assert "Apache" in licence

    @pytest.mark.parametrize("name", ["open-darts", "dumux"])
    def test_info_round_trips_to_json(self, name):
        import json

        json.dumps(make_simulator(name).info(probe_version=False).as_row())


class TestTheySayWhyTheyCannotRun:
    """Both branches are pinned deterministically, not left to the machine.

    Asserting only inside `if not ready:` says nothing on a machine where the
    backend happens to be installed -- and a `readiness()` that returned
    `(True, "")` unconditionally passed tests written that way.
    """

    @staticmethod
    def _without(monkeypatch, missing: str) -> None:
        """Make ``find_spec`` answer that ``missing`` is not installed."""
        import importlib.util

        real = importlib.util.find_spec
        monkeypatch.setattr(
            importlib.util,
            "find_spec",
            lambda name, *a, **k: None if name == missing else real(name, *a, **k),
        )

    def test_open_darts_without_the_extra_names_the_extra(self, monkeypatch):
        """The adapters are part of runsim; what can be missing is what they write results with."""
        monkeypatch.setattr("runsim.adapters.opendarts.common.available", lambda: (True, None))
        self._without(monkeypatch, "resfo")

        ready, reason = make_simulator("open-darts").readiness()

        assert ready is False
        assert "runsim[adapters]" in reason
        assert "resfo" in reason

    def test_dumux_without_the_extra_names_the_extra(self, monkeypatch, tmp_path):
        binary = tmp_path / "runsim_dumux_wo"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        monkeypatch.setattr(
            "runsim.adapters.dumux.runner.find_binary", lambda *a, **k: [str(binary)]
        )
        self._without(monkeypatch, "resfo")

        ready, reason = make_simulator("dumux").readiness()

        assert ready is False
        assert "runsim[adapters]" in reason
        assert "resfo" in reason

    def test_dumux_is_available_only_when_it_is_ready(self, monkeypatch, tmp_path):
        """One answer: a binary that is there does not make DuMux available without the extra."""
        binary = tmp_path / "runsim_dumux_wo"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        monkeypatch.setattr(
            "runsim.adapters.dumux.runner.find_binary", lambda *a, **k: [str(binary)]
        )
        dumux = make_simulator("dumux")
        assert dumux.is_available() is True

        self._without(monkeypatch, "resfo")

        assert dumux.is_available() is False
        assert dumux.version() == "not installed"

    def test_the_open_darts_command_names_the_extra_instead_of_a_traceback(self, tmp_path):
        """The run is ``python -m runsim.adapters.opendarts`` in a child: it has to say it too."""
        code = (
            "import sys\n"
            "sys.modules['resfo'] = None\n"
            "from runsim.adapters.opendarts.__main__ import main\n"
            f"raise SystemExit(main(['--deck', 'CASE.DATA', '--out', {str(tmp_path)!r}]))\n"
        )
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

        assert done.returncode == 1
        assert "pip install 'runsim[adapters]'" in done.stdout
        assert "Traceback" not in done.stderr

    def test_nothing_is_missing_when_the_extra_is_installed(self):
        from runsim.adapters import missing_extra

        assert missing_extra() == ""

    def test_the_missing_extra_is_one_sentence_for_every_caller(self, monkeypatch):
        from runsim.adapters import missing_extra

        self._without(monkeypatch, "resfo")

        assert "pip install 'runsim[adapters]'" in missing_extra()

    def test_open_darts_without_the_package_names_the_package(self, monkeypatch):
        monkeypatch.setattr(
            "runsim.adapters.opendarts.common.available",
            lambda: (False, "the open-darts package is not installed in this Python environment"),
        )
        ready, reason = make_simulator("open-darts").readiness()
        assert ready is False
        assert "open-darts" in reason

    def test_open_darts_with_everything_present_is_ready(self, monkeypatch):
        monkeypatch.setattr("runsim.adapters.opendarts.common.available", lambda: (True, None))
        assert make_simulator("open-darts").readiness() == (True, "")

    def test_dumux_without_the_binary_says_where_it_comes_from(self, monkeypatch, tmp_path):
        """Installing runsim does not build it, so the reason has to say what does."""
        monkeypatch.delenv("RUNSIM_DUMUX_BIN", raising=False)
        monkeypatch.setenv("PATH", str(tmp_path))  # an empty folder: nothing is on PATH

        ready, reason = make_simulator("dumux").readiness()

        assert ready is False
        assert "RUNSIM_DUMUX_BIN" in reason
        assert "simulators/dumux/native" in reason
        assert "not built by installing" in reason

    def test_dumux_with_a_binary_is_ready(self, monkeypatch, tmp_path):
        binary = tmp_path / "runsim_dumux_wo"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        monkeypatch.setattr(
            "runsim.adapters.dumux.runner.find_binary", lambda *a, **k: [str(binary)]
        )
        assert make_simulator("dumux").readiness() == (True, "")

    @staticmethod
    def _script(path, body="exit 0", mode=0o755):
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(mode)
        return path

    def test_dumux_named_by_argument_has_to_exist(self, monkeypatch, tmp_path):
        monkeypatch.delenv("RUNSIM_DUMUX_BIN", raising=False)
        dumux = DuMux(executable=str(tmp_path / "gone"))

        ready, reason = dumux.readiness()

        assert ready is False
        assert str(tmp_path / "gone") in reason
        assert "RUNSIM_DUMUX_BIN" not in reason, "the variable did not name it"
        assert dumux.is_available() is False

    def test_dumux_named_by_the_variable_has_to_exist(self, monkeypatch, tmp_path):
        monkeypatch.setenv("RUNSIM_DUMUX_BIN", str(tmp_path / "gone"))
        dumux = make_simulator("dumux")

        ready, reason = dumux.readiness()

        assert ready is False
        assert str(tmp_path / "gone") in reason
        assert "RUNSIM_DUMUX_BIN" in reason, "it has to say where the name came from"
        assert dumux.is_available() is False

    def test_dumux_that_is_not_executable_is_not_ready(self, monkeypatch, tmp_path):
        binary = self._script(tmp_path / "runsim_dumux_wo", mode=0o644)
        monkeypatch.setenv("RUNSIM_DUMUX_BIN", str(binary))
        dumux = make_simulator("dumux")

        assert dumux.readiness()[0] is False
        assert dumux.is_available() is False

    def test_dumux_behind_a_launcher_is_available(self, monkeypatch, tmp_path):
        """The variable may hold ``podman run ... image``: the first word is found on ``PATH``."""
        ran = tmp_path / "ran"
        self._script(tmp_path / "launch", f"touch '{ran}'; echo launcher 9.9")
        monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
        monkeypatch.setenv("RUNSIM_DUMUX_BIN", "launch run --rm image")
        dumux = make_simulator("dumux")

        assert dumux.readiness() == (True, "")
        assert dumux.is_available() is True
        assert dumux.version() == "unknown", "the launcher's version is not DuMux's"
        assert not ran.exists(), "asking must not start the launcher"

    def test_dumux_may_be_named_by_a_path_object(self, tmp_path):
        binary = self._script(tmp_path / "runsim_dumux_wo", "echo 3.10")
        dumux = DuMux(executable=binary)

        assert dumux.readiness() == (True, "")
        assert dumux.is_available() is True
        assert dumux.version() == "3.10"

    def test_dumux_reports_the_version_of_the_application_it_would_run(
        self, monkeypatch, tmp_path
    ):
        """The variable is read at each run, so the version has to follow it too."""
        old = self._script(tmp_path / "old", "echo old")
        new = self._script(tmp_path / "new", "echo new")
        monkeypatch.setenv("RUNSIM_DUMUX_BIN", str(old))
        dumux = make_simulator("dumux")
        monkeypatch.setenv("RUNSIM_DUMUX_BIN", str(new))

        assert dumux.version() == "new"

    def test_dumux_that_cannot_start_is_refused_before_the_deck_is_staged(self, tmp_path):
        deck = tmp_path / "deck" / "CASE.DATA"
        deck.parent.mkdir()
        deck.write_text("RUNSPEC\n")

        result = DuMux(executable=str(tmp_path / "gone")).simulate(deck, tmp_path / "out")

        assert result.ok is False
        assert str(tmp_path / "gone") in result.message
        assert not (tmp_path / "out").exists()

    def test_readiness_does_not_import_the_backend(self):
        """Asking must be cheap: `find_spec`, not an import.

        The adapter answers this the same way, with the same reasoning -- and
        JutulDarcy's version of this mistake used to hang the whole server.
        """
        code = (
            "import sys; from runsim.simulators import make_simulator; "
            "make_simulator('open-darts').readiness(); "
            "print('darts' in sys.modules)"
        )
        done = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=180,
            cwd=str(Path(__file__).parent.parent),
        )
        if done.returncode == 0:
            assert done.stdout.strip() == "False"

    @pytest.mark.parametrize("name", ["open-darts", "dumux"])
    def test_simulate_reports_a_failure_rather_than_raising(self, name, tmp_path):
        """A sweep over simulators must finish and report, not stop at the first."""
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        result = make_simulator(name).simulate(deck, tmp_path / "out")
        assert result.ok is False
        assert result.message, "a failed run said nothing about why"
        assert result.simulator == name
        assert result.case == "CASE"


class TestOpenDartsInvokesTheAdapter:
    def test_run_calls_the_adapter_module(self, tmp_path, monkeypatch):
        seen: dict = {}

        def fake_run(command, **kwargs):
            seen["command"] = command
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        make_simulator("open-darts").run(deck, tmp_path / "out")

        assert "-m" in seen["command"]
        assert "runsim.adapters.opendarts" in seen["command"]
        assert "--deck" in seen["command"] and "--out" in seen["command"]

    def test_max_dt_days_reaches_the_command(self, tmp_path, monkeypatch):
        seen: dict = {}
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda command, **kw: (
                seen.update(command=command),
                subprocess.CompletedProcess(command, 0, stdout="", stderr=""),
            )[1],
        )
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        make_simulator("open-darts", max_dt_days=2.5).run(deck, tmp_path / "out")
        assert "2.5" in seen["command"]

    def test_exiting_zero_without_a_summary_is_not_success(self, tmp_path, monkeypatch):
        """The adapter prints errors and exits 0 in some paths, so a zero exit
        code alone must not be read as a successful run."""
        from runsim.simulators.opendarts import OpenDarts

        monkeypatch.setattr(OpenDarts, "readiness", lambda self: (True, ""))
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="done", stderr=""),
        )
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        result = make_simulator("open-darts").simulate(deck, tmp_path / "out")
        assert result.ok is False
        assert "no summary" in result.message

    def test_the_active_cell_count_is_read_from_the_log(self):
        from runsim.simulators.opendarts import _active_cells

        log = "Simulation complete. 10 report steps, 12,345 active cells; wrote"
        assert _active_cells(log) == 12345
        assert _active_cells("nothing useful") is None


class TestARunCanBeBounded:
    """A deadlocked solver used to block its caller for ever.

    `run` took no deadline at all, and `simulate` did not catch one either, so a
    timeout would have escaped the one method whose contract is that failures
    come back as a `RunResult`.
    """

    def deck(self, tmp_path):
        path = tmp_path / "CASE.DATA"
        path.write_text("RUNSPEC\n")
        return path

    def test_a_timeout_reaches_subprocess_run(self, tmp_path, monkeypatch):
        seen: dict = {}

        def fake_run(command, **kwargs):
            seen.update(kwargs)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        make_simulator("open-darts").run(self.deck(tmp_path), tmp_path / "out", timeout=12.0)

        assert seen.get("timeout") == 12.0, f"the deadline did not reach the process: {seen}"

    def test_without_one_there_is_no_deadline(self, tmp_path, monkeypatch):
        """A real run takes minutes to hours, so a default here would kill real work."""
        seen: dict = {}

        def fake_run(command, **kwargs):
            seen.update(kwargs)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        make_simulator("open-darts").run(self.deck(tmp_path), tmp_path / "out")

        assert seen.get("timeout") is None

    def test_a_timeout_is_reported_not_raised(self, tmp_path, monkeypatch):
        from runsim.simulators.opendarts import OpenDarts

        monkeypatch.setattr(OpenDarts, "readiness", lambda self: (True, ""))

        def times_out(*args, **kwargs):
            raise subprocess.TimeoutExpired(cmd="open-darts", timeout=1.0)

        monkeypatch.setattr(subprocess, "run", times_out)
        result = make_simulator("open-darts").simulate(
            self.deck(tmp_path), tmp_path / "out", timeout=1.0
        )

        assert result.ok is False
        assert "TimeoutExpired" in result.message
        assert result.wall_time >= 0.0

    def test_dumux_run_refuses_by_name_when_the_binary_is_missing(self, tmp_path, monkeypatch):
        """It used to execute a placeholder called `dumux`, which never exists."""
        # Missing for real, by both lookups. Patching `_adapter_command` alone left `readiness()`
        # free to find an application named in the environment, and then the message was empty:
        # the test failed on any machine that had RUNSIM_DUMUX_BIN set.
        monkeypatch.delenv("RUNSIM_DUMUX_BIN", raising=False)
        monkeypatch.setenv("PATH", str(tmp_path / "empty"))
        with pytest.raises(FileNotFoundError, match="not found|not installed"):
            make_simulator("dumux").run(self.deck(tmp_path), tmp_path / "out")

    def test_dumux_runs_the_command_the_adapter_resolved(self, tmp_path, monkeypatch):
        """`is_available`, `version`, `run` and `readiness` must mean one binary."""
        from runsim.simulators.dumux import DuMux

        launcher = ["mpirun", "-n", "2", "runsim_dumux_wo"]
        monkeypatch.setattr(DuMux, "_adapter_command", lambda self: list(launcher))
        seen: dict = {}

        def fake_run(command, **kwargs):
            seen["command"] = command
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        make_simulator("dumux").run(self.deck(tmp_path), tmp_path / "out")

        assert seen["command"][: len(launcher)] == launcher, seen["command"]


class TestDuMuxSimulateCallsTheAdapterAsItIsWritten:
    """`simulate` once called `run(prepared, ...)`, but the adapter's `run` takes a deck and a
    directory."""

    def test_simulate_hands_the_deck_and_directory_to_run(self, tmp_path, monkeypatch):
        import runsim.adapters.dumux as adapter
        import runsim.adapters.eclipse.writer as writer
        from runsim.simulators.dumux import DuMux

        seen: dict = {}

        # The adapter's own signature, so a call with the wrong arguments fails here too.
        def fake_run(deck_path, work_dir, *, binary=None, **_unused):
            seen["deck"], seen["work_dir"], seen["binary"] = deck_path, work_dir, binary
            return SimpleNamespace(n_active=7)

        def fake_write(export, out_dir):
            seen["export"] = export
            (Path(out_dir) / "CASE.SMSPEC").write_text("x")

        monkeypatch.setattr(DuMux, "readiness", lambda self: (True, ""))
        monkeypatch.setattr(adapter, "run", fake_run)
        monkeypatch.setattr(writer, "write_eclipse", fake_write)

        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        result = make_simulator("dumux").simulate(deck, tmp_path / "out")

        assert "TypeError" not in result.message, result.message
        assert result.ok is True, result.message
        assert seen["deck"] == deck.resolve()
        assert seen["work_dir"] == (tmp_path / "out").resolve()
        assert result.n_cells == 7
