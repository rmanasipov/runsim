"""`BackendInfo`, `readiness()` and `simulator_info()`.

`is_available()` only ever asked whether a file exists. That is not the same
question as "can this run now": the `flow-docker` wrapper is written into the
venv once and stays there whether or not podman is running, so OPM Flow called
itself available and then answered `--version` with a complaint. `readiness()`
is the real question, and these pin it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from runsim.simulators import SIMULATORS, BackendInfo, make_simulator, simulator_info
from runsim.simulators.base import Simulator


class TestEveryBackendDeclaresItself:
    @pytest.mark.parametrize("name", SIMULATORS + ("dumux",))
    def test_it_has_an_id_a_licence_and_capabilities(self, name):
        backend = make_simulator(name)
        assert backend.id, f"{name} declares no id"
        assert backend.licence, f"{name} declares no licence"
        assert backend.capabilities, f"{name} declares no capabilities"
        assert backend.cost_class in ("cheap", "moderate", "expensive")

    @pytest.mark.parametrize("name", SIMULATORS + ("dumux",))
    def test_info_is_a_backend_info_and_round_trips_to_json(self, name):
        import json

        info = make_simulator(name).info(probe_version=False)
        assert isinstance(info, BackendInfo)
        json.dumps(info.as_row())  # must be plain JSON for an API or a tool

    @pytest.mark.parametrize("name", SIMULATORS + ("dumux",))
    def test_every_backend_can_be_cancelled_now(self, name):
        """Cancellation is a property of the job layer, not of the backend.

        A job is a child process in its own process group, so cancelling
        signals the group and stops whatever the child started. JutulDarcy
        declared `can_cancel = False` from the days when a job was a thread and
        nothing could interrupt a Julia call; the flag was then metadata that
        disagreed with the code.
        """
        assert make_simulator(name).can_cancel is True, (
            f"{name} says it cannot be cancelled, but a job can be killed"
        )

    def test_only_jutuldarcy_needs_the_main_thread(self):
        # If another in-process backend is added, this is the test that should
        # make whoever adds it think about the job layer.
        needing = {
            name for name in SIMULATORS + ("dumux",) if make_simulator(name).needs_main_thread
        }
        assert needing == {"jutuldarcy"}


class TestReadinessIsNotAFileTest:
    def test_an_unready_backend_gives_a_reason(self):
        for name, info in simulator_info(probe_version=False).items():
            assert info.available or info.reason, f"{name} is unavailable with no reason"

    def test_the_docker_mode_reason_says_what_to_do(self):
        flow = make_simulator("opm-flow", mode="docker")
        ready, reason = flow.readiness()
        if not ready:
            # Actionable, not just descriptive.
            assert any(
                word in reason
                for word in ("Run:", "Start", "not installed", "no container engine")
            ), reason

    def test_the_default_readiness_follows_is_available(self, tmp_path):
        class Fake(Simulator):
            id = "fake"
            licence = "MIT"
            capabilities = frozenset({"nothing"})

            def _find_executable(self):
                return tmp_path / "absent"

            def run(self, deck_file, output_dir, **kwargs):
                raise NotImplementedError

        backend = Fake("fake")
        assert backend.readiness() == (False, "not installed")

        (tmp_path / "absent").write_text("#!/bin/sh\n")
        assert Fake("fake").readiness()[0] is True


class TestProbingTheVersionIsOptional:
    def test_without_a_probe_the_version_is_empty_and_the_rest_is_right(self):
        info = make_simulator("jutuldarcy").info(probe_version=False)
        assert info.version == ""
        assert info.id == "jutuldarcy"
        assert info.needs_main_thread is True

    def test_asking_for_readiness_does_not_import_the_backend(self):
        """The bug this whole item exists for.

        `import jutuldarcy` boots Julia, which only initialises on the main
        thread; off it the import blocks for ever. So building a catalogue must
        not import a backend -- it may be called from any thread.
        """
        code = (
            "import sys; from runsim.simulators import simulator_info; "
            "info = simulator_info(probe_version=False); "
            "assert info, 'no simulators reported'; "
            "print('jutuldarcy' in sys.modules)"
        )
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=180
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == "False", "simulator_info imported a backend"

    def test_a_catalogue_can_be_built_from_a_worker_thread(self):
        import threading

        box: dict = {}

        def go():
            box["info"] = simulator_info(probe_version=False)

        thread = threading.Thread(target=go, daemon=True)
        thread.start()
        thread.join(120)
        assert "info" in box, "simulator_info hung in a worker thread"


class TestTheLegacyShapeStillWorks:
    def test_available_simulators_still_returns_one_string_each(self):
        from runsim.simulators import available_simulators

        report = available_simulators()
        assert set(report) == set(SIMULATORS)
        assert all(isinstance(v, str) and v for v in report.values())

    def test_a_backend_that_cannot_be_constructed_is_reported_not_raised(self, monkeypatch):
        def broken(name, **kwargs):
            raise RuntimeError("no such toolchain")

        monkeypatch.setattr("runsim.simulators.make_simulator", broken)
        info = simulator_info(("opm-flow",), probe_version=False)
        assert info["opm-flow"].available is False
        assert "no such toolchain" in info["opm-flow"].reason


class TestTheContainerEngineIsReallyChecked:
    """Pinned independent of this machine's podman state.

    Without these, a `readiness()` that skipped the engine check entirely passed
    the whole suite: the other tests only assert a reason *when* a backend is
    unready, which is vacuous on a machine where the engine happens to be up.
    """

    @pytest.fixture(autouse=True)
    def no_cached_verdict(self):
        """Each test asks the engine itself; verdicts are cached between calls."""
        from runsim.simulators.opm import clear_engine_cache

        clear_engine_cache()
        yield
        clear_engine_cache()

    @pytest.fixture
    def flow(self, tmp_path, monkeypatch):
        """OPM Flow in docker mode with a wrapper file that exists."""
        wrapper = tmp_path / "flow-docker"
        wrapper.write_text("#!/bin/sh\n")
        wrapper.chmod(0o755)
        return make_simulator("opm-flow", mode="docker", executable=str(wrapper))

    def test_a_stopped_engine_is_not_ready_and_says_how_to_start_it(self, flow, monkeypatch):
        monkeypatch.setattr(
            "shutil.which", lambda name: "/usr/bin/podman" if name == "podman" else None
        )
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **k: subprocess.CompletedProcess(
                args=a, returncode=125, stdout="", stderr="cannot connect"
            ),
        )
        ready, reason = flow.readiness()
        assert ready is False
        assert "podman machine start" in reason

    def test_a_running_engine_is_ready(self, flow, monkeypatch):
        monkeypatch.setattr(
            "shutil.which", lambda name: "/usr/bin/podman" if name == "podman" else None
        )
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **k: subprocess.CompletedProcess(
                args=a, returncode=0, stdout="ok", stderr=""
            ),
        )
        assert flow.readiness() == (True, "")

    def test_docker_is_tried_when_podman_is_absent(self, flow, monkeypatch):
        monkeypatch.setattr(
            "shutil.which", lambda name: "/usr/bin/docker" if name == "docker" else None
        )
        monkeypatch.setattr(
            "subprocess.run",
            lambda *a, **k: subprocess.CompletedProcess(
                args=a, returncode=1, stdout="", stderr=""
            ),
        )
        ready, reason = flow.readiness()
        assert ready is False
        # The advice follows the `docker context`, and this fake answers nothing
        # to `context show`, so it is the advice that is true for any context
        # rather than a guess at Docker Desktop.
        assert "docker" in reason
        assert "docker context" in reason, reason

    def test_no_engine_at_all_is_reported(self, flow, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda name: None)
        ready, reason = flow.readiness()
        assert ready is False
        assert "no container engine" in reason

    def test_an_engine_that_hangs_is_not_ready(self, flow, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")

        def times_out(*args, **kwargs):
            raise subprocess.TimeoutExpired(cmd="info", timeout=20)

        monkeypatch.setattr("subprocess.run", times_out)
        ready, reason = flow.readiness()
        # A hanging engine must not read as ready; the deadline is why it returns.
        assert ready is False
        assert "did not answer" in reason, reason
        assert "no container engine found" not in reason, (
            "an installed but wedged engine was reported as missing"
        )

    def test_the_engine_is_asked_once_and_the_verdict_remembered(self, flow, monkeypatch):
        """`readiness()` is called once per backend per catalogue, and before every job.

        Each miss is a round trip with a 20-second deadline, so the verdict is
        cached.
        """
        monkeypatch.setattr(
            "shutil.which", lambda name: "/usr/bin/podman" if name == "podman" else None
        )
        calls = []

        def info(*args, **kwargs):
            calls.append(args)
            return subprocess.CompletedProcess(args=args, returncode=0, stdout="ok", stderr="")

        monkeypatch.setattr("subprocess.run", info)

        assert flow.readiness() == (True, "")
        assert flow.readiness() == (True, "")
        assert len(calls) == 1, f"the engine was asked {len(calls)} times, not once"

    def test_the_verdict_expires_so_a_started_engine_is_noticed(self, flow, monkeypatch):
        """Cached for the life of the process, a stopped engine would never recover."""
        from runsim.simulators import opm as opm_module

        monkeypatch.setattr(
            "shutil.which", lambda name: "/usr/bin/podman" if name == "podman" else None
        )
        monkeypatch.setattr(opm_module, "ENGINE_CACHE_SECONDS", 0.0)
        codes = iter([125, 0])

        def info(*args, **kwargs):
            return subprocess.CompletedProcess(
                args=args, returncode=next(codes), stdout="", stderr=""
            )

        monkeypatch.setattr("subprocess.run", info)

        assert flow.readiness()[0] is False
        assert flow.readiness() == (True, ""), "the expired verdict was reused"

    def test_a_hang_is_not_cached_as_a_verdict(self, flow, monkeypatch):
        """A timeout is not an answer, so it must not be remembered as one."""
        monkeypatch.setattr(
            "shutil.which", lambda name: "/usr/bin/podman" if name == "podman" else None
        )
        attempts = []

        def first_hangs_then_answers(*args, **kwargs):
            attempts.append(args)
            if len(attempts) == 1:
                raise subprocess.TimeoutExpired(cmd="info", timeout=20)
            return subprocess.CompletedProcess(args=args, returncode=0, stdout="ok", stderr="")

        monkeypatch.setattr("subprocess.run", first_hangs_then_answers)

        assert flow.readiness()[0] is False
        assert flow.readiness() == (True, ""), "a hang was cached as a verdict"

    def test_native_mode_does_not_consult_an_engine(self, tmp_path, monkeypatch):
        binary = tmp_path / "flow"
        binary.write_text("#!/bin/sh\n")
        binary.chmod(0o755)
        called = []
        monkeypatch.setattr("subprocess.run", lambda *a, **k: called.append(1))
        native = make_simulator("opm-flow", mode="native", executable=str(binary))
        assert native.readiness() == (True, "")
        assert called == [], "native mode asked a container engine about itself"


class TestWhichContainerEngineRuns:
    """Docker first, Podman next, and never stop at an engine that is merely installed.

    OrbStack is the default on macOS, reached through the
    Docker CLI and whatever `docker context` is current -- so the engine behind
    the CLI is not runsim's business, and Podman has to keep working. Nothing
    here knows what OrbStack is except a sentence of advice.

    The bug this closes: the loop returned on the first engine that *answered*,
    so Podman installed-but-stopped ended the search and a machine with Docker
    running was told OPM Flow could not run.
    """

    @pytest.fixture(autouse=True)
    def no_cached_verdict(self, monkeypatch):
        from runsim.simulators.opm import ENGINE_VARIABLE, clear_engine_cache

        monkeypatch.delenv(ENGINE_VARIABLE, raising=False)
        clear_engine_cache()
        yield
        clear_engine_cache()

    @pytest.fixture
    def flow(self, tmp_path):
        wrapper = tmp_path / "flow-docker"
        wrapper.write_text("#!/bin/sh\n")
        wrapper.chmod(0o755)
        return make_simulator("opm-flow", mode="docker", executable=str(wrapper))

    def engines(
        self,
        monkeypatch,
        *,
        running: tuple[str, ...],
        installed: tuple[str, ...],
        context: str = "orbstack",
    ):
        """Fake a machine: which engines exist, which answer `info`, which context."""
        asked: list[str] = []

        monkeypatch.setattr(
            "shutil.which", lambda name: f"/usr/bin/{name}" if name in installed else None
        )

        def run(command, *args, **kwargs):
            engine = Path(command[0]).name
            if command[1:] == ["context", "show"]:
                return subprocess.CompletedProcess(command, 0, stdout=f"{context}\n", stderr="")
            asked.append(engine)
            code = 0 if engine in running else 1
            return subprocess.CompletedProcess(command, code, stdout="", stderr="")

        monkeypatch.setattr("subprocess.run", run)
        return asked

    def test_docker_is_preferred(self, flow, monkeypatch):
        asked = self.engines(
            monkeypatch, running=("docker", "podman"), installed=("docker", "podman")
        )
        assert flow.readiness() == (True, "")
        assert asked[0] == "docker", f"podman was asked first: {asked}"

    def test_a_stopped_podman_no_longer_hides_a_running_docker(self, flow, monkeypatch):
        """The defect: this machine's own state on 2026-11-13."""
        self.engines(monkeypatch, running=("docker",), installed=("docker", "podman"))
        assert flow.readiness() == (True, "")

    def test_a_stopped_docker_falls_back_to_podman(self, flow, monkeypatch):
        self.engines(monkeypatch, running=("podman",), installed=("docker", "podman"))
        assert flow.readiness() == (True, "")

    def test_with_both_stopped_the_reason_names_both_and_how_to_start_them(
        self, flow, monkeypatch
    ):
        self.engines(monkeypatch, running=(), installed=("docker", "podman"))
        ready, reason = flow.readiness()
        assert ready is False
        assert "docker" in reason and "podman" in reason, reason
        assert "orbctl start" in reason, reason
        assert "podman machine start" in reason, reason

    def test_the_reason_names_the_docker_context(self, flow, monkeypatch):
        self.engines(monkeypatch, running=(), installed=("docker",), context="colima")
        ready, reason = flow.readiness()
        assert ready is False
        assert "colima" in reason, reason

    def test_no_engine_at_all_says_what_it_looked_for(self, flow, monkeypatch):
        self.engines(monkeypatch, running=(), installed=())
        ready, reason = flow.readiness()
        assert ready is False
        assert "no container engine found" in reason
        assert "docker" in reason and "podman" in reason

    def test_a_forced_engine_is_the_only_one_tried(self, flow, monkeypatch):
        """An explicit choice that quietly fell back would be worse than a refusal."""
        from runsim.simulators.opm import ENGINE_VARIABLE

        monkeypatch.setenv(ENGINE_VARIABLE, "podman")
        asked = self.engines(monkeypatch, running=("docker",), installed=("docker", "podman"))

        ready, reason = flow.readiness()

        assert ready is False, "a forced podman fell back to docker"
        assert "docker" not in asked, f"docker was asked despite the override: {asked}"
        assert "podman machine start" in reason

    def test_the_forced_engine_is_the_one_the_wrapper_reads(self):
        """The gate and the run must agree, or readiness means nothing."""
        from runsim.simulators.opm import ENGINE_VARIABLE

        wrapper = Path(__file__).parent.parent / "simulators" / "opm" / "write-wrapper.sh"
        assert ENGINE_VARIABLE in wrapper.read_text()


class TestTheStartHintIsAdviceNotAnEngineChoice:
    """Only the *message* knows what OrbStack is; the code paths do not."""

    def test_each_context_gets_the_right_advice(self):
        from runsim.simulators.opm import start_hint

        assert start_hint("podman").startswith("Run: podman machine start.")
        assert start_hint("docker", "orbstack") == "Run: orbctl start"
        assert start_hint("docker", "desktop-linux") == "Start Docker Desktop"

    def test_the_podman_hint_says_what_to_check_when_starting_fails(self):
        """`podman machine start` can fail while the machine boots, and then `podman machine list`
        says it is running when nothing is: seen on one macOS (libkrun) setup. The hint has to
        leave that person something to try."""
        from runsim.simulators.opm import ENGINE_VARIABLE, start_hint

        hint = start_hint("podman")

        assert "podman machine list" in hint
        assert "podman machine stop" in hint
        assert f"{ENGINE_VARIABLE}=docker" in hint
        assert "\n" not in hint, "the reason is carried in one-line messages and in JSON"

    @pytest.mark.parametrize("script", ["simulators/common.sh", "simulators/opm/write-wrapper.sh"])
    def test_the_shell_scripts_give_the_same_podman_advice(self, script):
        """The installer and the wrapper print their own copy; a second wording would drift."""
        from runsim.simulators.opm import start_hint

        text = (Path(__file__).parent.parent / script).read_text()
        assert start_hint("podman") in text

    def test_the_docker_hints_do_not_mention_podman(self):
        from runsim.simulators.opm import start_hint

        assert "podman" not in start_hint("docker", "orbstack")
        assert "podman" not in start_hint("docker", "some-remote-context")

    def test_an_unknown_context_gets_advice_that_is_still_true(self):
        from runsim.simulators.opm import start_hint

        hint = start_hint("docker", "some-remote-context")
        assert "docker context" in hint, hint
        assert "OrbStack" not in hint and "Desktop" not in hint

    def test_the_context_is_only_asked_of_docker(self, monkeypatch):
        from runsim.simulators.opm import engine_context

        called = []
        monkeypatch.setattr(
            "subprocess.run",
            lambda command, *a, **k: (
                called.append(command)
                or subprocess.CompletedProcess(command, 0, stdout="orbstack\n", stderr="")
            ),
        )
        assert engine_context("podman", "/usr/bin/podman") == ""
        assert called == [], "podman was asked for a docker context"
        assert engine_context("docker", "/usr/bin/docker") == "orbstack"
