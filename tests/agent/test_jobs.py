"""The job layer: a child process per job.

Jobs used to run in daemon threads. That could not run a Julia backend (Julia
only initialises on the main thread, and the import blocks for ever off it),
could not really be cancelled (a thread cannot be killed), and let a crashing
simulator take the server with it. Each job is now a child process.
"""

from __future__ import annotations

import json
import os
import time

import pytest

from runsim.agent.jobs import JobStore

SIMULATION = "runsim.agent.work:run_simulation"


@pytest.fixture
def store(tmp_path):
    return JobStore(tmp_path / "jobs")


def settle(store: JobStore, job_id: str, timeout: float = 120.0):
    """Poll until the job finishes, or fail the test saying it did not."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        job = store.get(job_id)
        if job.done:
            return job
        time.sleep(0.2)
    pytest.fail(f"job {job_id} did not finish within {timeout}s")


class TestWorkRunsAndIsReported:
    def test_a_job_starts_running_and_returns_at_once(self, store):
        job = store.submit("simulation", SIMULATION, {"deck": "/nowhere/X.DATA"})
        assert job.state == "running"
        assert job.id
        settle(store, job.id)

    def test_a_failing_job_reports_the_error_not_a_traceback(self, store):
        job = store.submit("simulation", SIMULATION, {"deck": "/nowhere/X.DATA"})
        final = settle(store, job.id)
        assert final.state == "failed"
        assert final.detail, "a failed job said nothing about why"
        # The traceback is kept on disk for a human, not put on the Job.
        error = json.loads((store.root / job.id / "error.json").read_text())
        assert "traceback" in error
        assert "traceback" not in final.model_dump()

    def test_a_succeeding_job_carries_its_result(self, store, tmp_path):
        """A real deck through a real simulator is minutes; use the optimiser path
        with a tiny budget on a case that needs no simulator binary... which does
        not exist. So this checks the mechanism with a payload that succeeds:
        preparing is not a job, so the smallest succeeding job is one whose
        entrypoint finds its deck and whose simulator reports failure as data."""
        from runsim.adapters import testcases

        deck = testcases.write(tmp_path / "base", name="WO")
        job = store.submit("simulation", SIMULATION, {"deck": str(deck), "simulator": "opm-flow"})
        final = settle(store, job.id)
        # Whether OPM Flow is installed or not, the job must settle and say so.
        assert final.state in ("succeeded", "failed")
        if final.state == "succeeded":
            assert final.result is not None
            assert "ok" in final.result


class TestTheStoreDoesNotLieAboutState:
    def test_a_job_whose_process_vanished_is_failed_not_running(self, store):
        job = store.submit("simulation", SIMULATION, {"deck": "/nowhere/X.DATA"})
        settle(store, job.id)
        # Wait for the child to actually exit, not just to have written
        # error.json. It settles the job as soon as that file appears, and for
        # the few milliseconds of interpreter teardown after it the process is
        # still alive -- so without this the store would rightly answer "still
        # running" below and the test would fail about once in fifty runs.
        store._processes[job.id].wait(timeout=20)

        # Force it back to running with a pid that cannot exist, as a restarted
        # server would see a job abandoned by a dead process.
        folder = store.root / job.id
        record = json.loads((folder / "job.json").read_text())
        record.update(state="running", pid=2**22, finished=None)
        (folder / "job.json").write_text(json.dumps(record))
        for name in ("result.json", "error.json"):
            (folder / name).unlink(missing_ok=True)

        assert store.get(job.id).state == "failed"
        assert "without a result" in store.get(job.id).detail

    def test_pid_and_entrypoint_never_reach_the_caller(self, store):
        job = store.submit("simulation", SIMULATION, {"deck": "/nowhere/X.DATA"})
        assert "pid" not in job.model_dump()
        assert "entrypoint" not in job.model_dump()
        settle(store, job.id)

    def test_a_job_id_from_a_caller_cannot_escape_the_store(self, store):
        with pytest.raises(ValueError):
            store.get("../../etc/passwd")

    def test_listing_skips_folders_that_are_not_jobs(self, store):
        job = store.submit("simulation", SIMULATION, {"deck": "/nowhere/X.DATA"})
        settle(store, job.id)
        (store.root / "notes").mkdir()
        (store.root / "notes" / "scratch.txt").write_text("not a job")
        assert len(store.list().jobs) == 1

    def test_a_settled_state_is_written_back_not_recomputed(self, store):
        job = store.submit("simulation", SIMULATION, {"deck": "/nowhere/X.DATA"})
        settle(store, job.id)
        record = json.loads((store.root / job.id / "job.json").read_text())
        assert record["state"] == "failed"
        assert record["finished"]


class TestOnlyKnownWorkCanRun:
    """`entrypoint` names code to import. A request must not choose it."""

    def test_an_unknown_entrypoint_is_refused_before_a_process_starts(self, store):
        with pytest.raises(ValueError, match="unknown job entrypoint"):
            store.submit("simulation", "os:system", {"cmd": "echo pwned"})
        assert not store.root.exists() or not list(store.root.glob("*/work.json"))

    def test_the_child_refuses_an_entrypoint_that_is_not_allowed(self, store, tmp_path):
        """Belt and braces: even if work.json is edited on disk, the child checks."""
        import subprocess
        import sys

        folder = tmp_path / "handmade"
        folder.mkdir()
        (folder / "work.json").write_text(json.dumps({"entrypoint": "os:system", "payload": {}}))
        done = subprocess.run(
            [sys.executable, "-m", "runsim.agent._child", str(folder)],
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert done.returncode == 1
        error = json.loads((folder / "error.json").read_text())
        assert "not a known entrypoint" in error["detail"]


class TestCancellationIsRealNow:
    """A thread could not be killed; a process group can."""

    def test_cancelling_stops_the_process(self, store):
        from runsim.optimize.parameters import ParameterSet, ParameterSpec
        from runsim.optimize.setup import OptimizationSetup
        from runsim.optimize.terms import NpvTerm, WeightedObjective

        # A job that will sit there: a setup whose deck does not exist fails fast,
        # so use one that will be busy -- the ensemble backend on a case needing a
        # simulator that is absent still spends time in Python first.
        setup = OptimizationSetup(
            name="long",
            mode="production",
            simulator="opm-flow",
            deck="/nowhere/X.DATA",
            parameters=ParameterSet(
                [
                    ParameterSpec(
                        id="I@p0",
                        kind="rate",
                        target={"well": "I", "period": 0},
                        lower=1.0,
                        upper=9.0,
                        initial=5.0,
                    )
                ]
            ),
            objective=WeightedObjective([(1.0, NpvTerm(id="npv", oil_price=1.0))]),
            optimiser={"name": "scipy-powell", "options": {}},
            budget={"max_evaluations": 10_000},
        )
        job = store.submit(
            "optimization",
            "runsim.agent.work:run_setup_optimization",
            {"setup": setup.to_dict(), "output_dir": str(store.root / "out")},
        )
        pid = json.loads((store.root / job.id / "job.json").read_text())["pid"]

        cancelled = store.cancel(job.id)
        assert cancelled.state == "cancelled"
        assert "signalled" in cancelled.detail or "already gone" in cancelled.detail

        # The process really is gone, rather than left to finish.
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            pytest.fail(f"process {pid} survived cancellation")

    def test_cancelling_a_finished_job_leaves_it_alone(self, store):
        job = store.submit("simulation", SIMULATION, {"deck": "/nowhere/X.DATA"})
        final = settle(store, job.id)
        again = store.cancel(job.id)
        assert again.state == final.state

    def test_a_cancelled_job_stays_cancelled(self, store):
        job = store.submit("simulation", SIMULATION, {"deck": "/nowhere/X.DATA"})
        store.cancel(job.id)
        assert store.get(job.id).state == "cancelled"


class TestAJuliaBackendCanBeAJobNow:
    """The reason the job layer moved to processes at all."""

    def test_a_jutuldarcy_job_is_no_longer_refused(self, tmp_path):
        from runsim.agent.schemas import SimulationRequest
        from runsim.agent.tools import start_simulation

        pytest.importorskip("jutuldarcy")
        from runsim.adapters import testcases

        deck = testcases.write(tmp_path / "base", name="WO")
        store = JobStore(tmp_path / "jobs")
        # It used to raise RuntimeError("needs the main thread") here.
        job = start_simulation(
            SimulationRequest(deck=str(deck), simulator="jutuldarcy"), jobs=store
        )
        assert job.state == "running"
        store.cancel(job.id)

    def test_the_child_can_import_a_julia_backend(self):
        """In a child process Julia has a main thread, so the import completes.

        This is the whole point: in a worker thread it would block for ever.
        """
        import subprocess
        import sys

        pytest.importorskip("jutuldarcy")
        done = subprocess.run(
            [sys.executable, "-c", "import jutuldarcy; print('imported')"],
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert done.returncode == 0, done.stderr[-500:]
        assert "imported" in done.stdout


class TestTheKillMechanismItself:
    """Tested directly, because a job that dies on its own proves nothing.

    The end-to-end cancellation test above used a job that failed fast, so three
    mutations passed it: not signalling at all, signalling only the child instead
    of its process group, and never reaping. These close that.
    """

    def test_signalling_the_group_kills_a_grandchild_too(self):
        """Why the group and not the pid: the simulator is the child's child.

        A job's process spawns the simulator. Signalling only the job's own pid
        leaves the simulator running, which is precisely the thing cancellation
        is supposed to stop.
        """
        import signal as signal_module
        import subprocess
        import sys

        from runsim.agent.jobs import _signal_group

        # A parent that spawns a long-lived grandchild and prints its pid.
        code = (
            "import subprocess, sys, time\n"
            "kid = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            "print(kid.pid, flush=True)\n"
            "time.sleep(120)\n"
        )
        parent = subprocess.Popen(
            [sys.executable, "-c", code],
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            grandchild = int(parent.stdout.readline().strip())
            assert _signal_group(parent.pid, signal_module.SIGKILL) is True
            parent.wait(timeout=20)

            # The grandchild must be gone too. It is not ours, so poll the pid.
            for _ in range(100):
                try:
                    os.kill(grandchild, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
            else:
                pytest.fail(f"grandchild {grandchild} survived the group signal")
        finally:
            if parent.poll() is None:
                parent.kill()
                parent.wait(timeout=10)

    def test_signalling_a_pid_that_is_gone_is_reported_not_raised(self):
        import signal as signal_module

        from runsim.agent.jobs import _signal_group

        assert _signal_group(2**22, signal_module.SIGTERM) is False
        assert _signal_group(None, signal_module.SIGTERM) is False

    def test_cancel_really_signals_the_jobs_process(self, store, monkeypatch):
        """Pinned with a spy, so a `cancel` that stops signalling is caught.

        Making `killed = True` without signalling passed every other test here,
        because the job under test had already exited.
        """
        from runsim.agent import jobs as jobs_module

        seen: list[tuple[int, int]] = []
        real = jobs_module._signal_group

        def spy(pid, sig):
            seen.append((pid, sig))
            return real(pid, sig)

        monkeypatch.setattr(jobs_module, "_signal_group", spy)

        job = store.submit("simulation", SIMULATION, {"deck": "/nowhere/X.DATA"})
        pid = json.loads((store.root / job.id / "job.json").read_text())["pid"]
        store.cancel(job.id)

        assert seen, "cancel did not signal anything"
        assert seen[0][0] == pid, f"cancel signalled {seen[0][0]}, not the job's pid {pid}"

    @staticmethod
    def process_state(pid: int) -> str:
        """What `ps` says about a pid: empty when it is gone, "Z..." for a zombie."""
        import subprocess

        return subprocess.run(
            ["ps", "-o", "state=", "-p", str(pid)], capture_output=True, text=True
        ).stdout.strip()

    def test_a_finished_jobs_process_is_reaped_not_left_a_zombie(self, store):
        """A zombie answers `os.kill(pid, 0)`, so an unreaped child reads as alive.

        In a long-running server that also accumulates process table entries.

        The zombie is created deliberately and *then* `get()` is called, rather
        than polling with `settle()` first: every poll reaps, so a `settle()`
        loop may clear the condition before the assertion ever sees it -- and
        waiting on the handle would do the reaping itself, leaving the test
        passing whatever `get()` did. This way the condition is there when the
        call under test runs. The earlier shape failed about one run in fifty.
        """
        job = store.submit("simulation", SIMULATION, {"deck": "/nowhere/X.DATA"})
        pid = json.loads((store.root / job.id / "job.json").read_text())["pid"]

        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if self.process_state(pid).startswith("Z"):
                break
            time.sleep(0.05)
        else:
            pytest.fail(f"process {pid} never became a zombie, so nothing was tested")

        store.get(job.id)  # the call that should reap it

        state = self.process_state(pid)
        # Either gone entirely (no output) or not a zombie ("Z...").
        assert not state.startswith("Z"), f"process {pid} was left a zombie ({state!r})"


class TestAStaleRecordCannotKillAStranger:
    """A `running` record left by an earlier server can name a **reused** pid.

    `cancel` read the pid from the record and signalled `os.getpgid(pid)` on
    whatever owns it now -- in the worst case the owner's own shell, since
    killing a *group* reaches everything in it. The record has to be shown to
    belong to this job before anything is signalled, and a pid that cannot be
    confirmed settles the job rather than being signalled on a guess.
    """

    @staticmethod
    def sleeper():
        """A harmless long-lived process in its own session, like a job's child."""
        import subprocess
        import sys

        return subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(120)"],
            start_new_session=True,
        )

    @staticmethod
    def earlier_servers_job(store, job_id, pid, identity):
        """A `running` record with no handle in this process: an orphan's."""
        record = {
            "id": job_id,
            "kind": "simulation",
            "state": "running",
            "created": "2026-11-13T00:00:00+00:00",
            "finished": None,
            "detail": "left over",
            "output_dir": None,
            "result": None,
            "pid": pid,
            "entrypoint": SIMULATION,
        }
        if identity is not None:
            record["process_identity"] = identity
        store._write(record)
        assert job_id not in store._processes  # the point: not our child
        return record

    @staticmethod
    def spy_on_signals(monkeypatch):
        from runsim.agent import jobs as jobs_module

        seen: list[tuple[int, int]] = []
        monkeypatch.setattr(
            jobs_module, "_signal_group", lambda pid, sig: seen.append((pid, sig)) or True
        )
        return seen

    def test_a_pid_that_cannot_be_confirmed_is_not_signalled(self, store, monkeypatch):
        seen = self.spy_on_signals(monkeypatch)
        stranger = self.sleeper()
        try:
            self.earlier_servers_job(store, "stale01", stranger.pid, "boot+999999999")

            job = store.cancel("stale01")

            assert seen == [], f"cancel signalled {seen} for a pid it could not confirm"
            assert stranger.poll() is None, "cancel killed a process that was not the job's"
            assert job.state == "cancelled"
            assert "could not be confirmed" in job.detail
        finally:
            stranger.kill()
            stranger.wait(timeout=10)

    def test_a_record_with_no_identity_at_all_is_not_signalled(self, store, monkeypatch):
        """Records written before the identity was kept are unprovable, so left alone."""
        seen = self.spy_on_signals(monkeypatch)
        stranger = self.sleeper()
        try:
            self.earlier_servers_job(store, "stale02", stranger.pid, None)

            job = store.cancel("stale02")

            assert seen == []
            assert stranger.poll() is None
            assert "could not be confirmed" in job.detail
        finally:
            stranger.kill()
            stranger.wait(timeout=10)

    def test_a_confirmed_orphan_is_still_killed(self, store):
        """The check must not cost us real cancellation of a job from an earlier run."""
        from runsim.agent.jobs import _process_identity

        orphan = self.sleeper()
        try:
            identity = _process_identity(orphan.pid)
            assert identity, "no process identity on this platform: the guard cannot work"
            self.earlier_servers_job(store, "orphan01", orphan.pid, identity)

            job = store.cancel("orphan01")

            assert job.state == "cancelled"
            assert "signalled" in job.detail
            orphan.wait(timeout=20)  # raises if it survived
        finally:
            if orphan.poll() is None:
                orphan.kill()
                orphan.wait(timeout=10)

    def test_an_unconfirmable_running_record_settles_instead_of_running_for_ever(self, store):
        """The read side of the same bug: an alive-but-foreign pid is not this job."""
        stranger = self.sleeper()
        try:
            self.earlier_servers_job(store, "stale03", stranger.pid, "boot+999999999")

            job = store.get("stale03")

            assert job.state == "failed", "a stale record read as running and never settled"
            assert stranger.poll() is None
        finally:
            stranger.kill()
            stranger.wait(timeout=10)

    def test_the_identity_is_a_start_time_and_not_a_constant(self):
        """Stable per process, different for a process started later, None if gone.

        An identity that was constant -- or always `None` treated as a match --
        would wave every stale record through, so this is the assertion that
        keeps the guard honest.

        `ps -o lstart` resolves to the second, so two processes started in the
        *same* second share an identity on macOS. That cannot fool the guard: an
        impostor can only take the pid after the original has exited, so it would
        have to start in the very second the original both ran and died, with the
        pid space wrapping in that same second.
        """
        import time as time_module

        from runsim.agent.jobs import _process_identity

        one = self.sleeper()
        time_module.sleep(1.1)  # past the one-second resolution of `ps -o lstart`
        two = self.sleeper()
        try:
            assert _process_identity(one.pid), "no identity on this platform: the guard is blind"
            assert _process_identity(one.pid) == _process_identity(one.pid)
            assert _process_identity(one.pid) != _process_identity(two.pid)
            assert _process_identity(2**22) is None
        finally:
            for process in (one, two):
                process.kill()
                process.wait(timeout=10)


class TestTheChildNeverLeavesHalfAFile:
    """`result.json` was written through a rename; `error.json` was not.

    The parent polls for whichever appears and parses it, so a truncated
    `error.json` raised a `JSONDecodeError` out of `JobStore.get` -- losing the
    failure the child had taken care to record, and in `list` losing the job.
    """

    def test_a_write_that_fails_leaves_no_destination_file(self, tmp_path, monkeypatch):
        from pathlib import Path

        from runsim.agent._child import _write_atomically

        def refuse(self, target):
            raise OSError("no rename today")

        monkeypatch.setattr(Path, "replace", refuse)
        with pytest.raises(OSError, match="no rename today"):
            _write_atomically(tmp_path / "error.json", {"detail": "boom"})

        assert not (tmp_path / "error.json").exists(), "a half-written file is visible"
        assert (tmp_path / "error.json.tmp").exists(), "not written through a temporary file"

    def test_a_failing_job_reports_its_error_and_leaves_no_temporary(self, store):
        job = store.submit("simulation", SIMULATION, {"deck": "/nowhere/X.DATA"})
        settle(store, job.id)
        folder = store.root / job.id

        assert json.loads((folder / "error.json").read_text())["detail"]
        assert not list(folder.glob("*.tmp")), "a temporary file was left behind"
