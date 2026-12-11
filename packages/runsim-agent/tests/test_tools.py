"""The tool layer, exercised without MCP or pydantic-ai."""

from __future__ import annotations

import pytest
from runsim_agent.schemas import Catalog, OptimizationRequest, SimulationRequest
from runsim_agent.tools import TOOLS, catalog, list_cases, list_optimizers, list_simulators
from runsim_agent.tools.optimize import start_optimization, validate_setup
from runsim_agent.tools.simulate import start_simulation


class TestCatalog:
    def test_catalog_answers_without_a_simulator_installed(self):
        # The point of the tool: it reports what is missing instead of failing.
        result = catalog()
        assert isinstance(result, Catalog)
        assert result.simulators and result.optimizers and result.cases

    def test_a_missing_simulator_is_reported_not_raised(self):
        for info in list_simulators():
            # Whatever the machine has, an unavailable simulator still says why.
            assert info.available or info.version

    def test_an_optimizer_that_needs_a_package_is_marked_unavailable_with_the_reason(self):
        by_name = {o.name: o for o in list_optimizers()}
        # ensemble needs numpy only, so it is always available.
        assert by_name["ensemble"].available
        for info in by_name.values():
            assert info.available or info.detail, f"{info.name} unavailable without a reason"

    def test_every_case_in_runsim_is_listed(self):
        from runsim.cases import CASES

        assert {c.name for c in list_cases()} == set(CASES)


class TestTheCaseListingSaysWhereACaseRuns:
    def test_spe11a_is_listed_for_opm_flow_only(self):
        listed = {case.name: case for case in list_cases()}

        assert listed["spe11a"].simulators == ["opm-flow"]

    def test_a_case_that_runs_anywhere_lists_no_restriction(self):
        listed = {case.name: case for case in list_cases()}

        assert listed["egg"].simulators is None


class TestValidateSetup:
    def test_a_malformed_setup_is_a_report_not_an_exception(self):
        report = validate_setup({"nonsense": True})
        assert not report.ok
        assert report.problems

    def test_an_empty_setup_names_what_is_missing(self):
        report = validate_setup({})
        assert not report.ok
        assert all(isinstance(p, str) and p for p in report.problems)

    def test_a_python_term_is_not_executed_from_a_setup(self):
        # allow_python=False: a code string arriving from an agent is data.
        setup = {
            "name": "x",
            "mode": "production",
            "simulator": "opm-flow",
            "deck": "X.DATA",
            "parameters": {"params": [], "total": None, "total_mode": "max"},
            "objective": {
                "name": "o",
                "unit": "",
                "terms": [[1.0, {"kind": "python", "id": "mine", "code": "1"}]],
            },
        }
        report = validate_setup(setup)
        assert not report.ok


def a_valid_setup(deck) -> dict:
    """The smallest setup that passes validate(), as a dict."""
    from runsim.optimize.parameters import ParameterSet, ParameterSpec
    from runsim.optimize.setup import OptimizationSetup
    from runsim.optimize.terms import NpvTerm, WeightedObjective

    return OptimizationSetup(
        name="job",
        mode="production",
        simulator="opm-flow",
        deck=str(deck),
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
        budget={"max_evaluations": 4},
    ).to_dict()


class TestValidateSetupOnTheHappyPath:
    """Every other validation test passes an *invalid* setup, so the success
    branch went unexercised -- and had a real bug in it: `ParameterSet.ids` is a
    property, and calling it raised TypeError for every valid setup."""

    def test_a_valid_setup_validates(self, tmp_path):
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        report = validate_setup(a_valid_setup(deck))
        assert report.ok, report.problems
        assert report.problems == []

    def test_it_reports_the_signature_and_the_parameter_count(self, tmp_path):
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        report = validate_setup(a_valid_setup(deck))
        assert report.n_parameters == 1
        assert report.signature

    def test_the_signature_is_stable_for_the_same_setup(self, tmp_path):
        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        setup = a_valid_setup(deck)
        assert validate_setup(setup).signature == validate_setup(setup).signature


class TestRefusalsHappenBeforeWork:
    def test_a_missing_deck_is_refused_immediately(self, tmp_path):
        request = SimulationRequest(deck=str(tmp_path / "nope.DATA"))
        with pytest.raises(FileNotFoundError):
            start_simulation(request, jobs=None)  # never reaches the store

    def test_an_unknown_case_is_refused_with_the_known_names(self, tmp_path):
        request = OptimizationRequest(case="atlantis", output_dir=str(tmp_path))
        with pytest.raises(KeyError, match="Known cases"):
            start_optimization(request, jobs=None)

    def test_a_case_on_a_simulator_it_does_not_support_is_refused(self, tmp_path):
        request = OptimizationRequest(
            case="spe11a", output_dir=str(tmp_path), simulator="jutuldarcy"
        )
        with pytest.raises(ValueError, match="OPM Flow"):
            start_optimization(request, jobs=None)  # never reaches the store

    def test_an_unknown_optimizer_is_refused(self, tmp_path):
        request = OptimizationRequest(case="egg", output_dir=str(tmp_path), backend="vibes")
        with pytest.raises(ValueError, match="unknown optimizer"):
            start_optimization(request, jobs=None)


class TestRegistry:
    def test_tool_names_are_unique(self):
        names = [t.name for t in TOOLS]
        assert len(names) == len(set(names))

    def test_only_the_simulating_tools_start_work(self):
        # Pinned deliberately: a host that gates on `starts_work` before spending
        # compute must be told when the set grows.
        starting = {t.name for t in TOOLS if t.starts_work}
        assert starting == {
            "start_simulation",
            "start_optimization",
            "start_setup_optimization",
        }

    def test_every_tool_that_starts_work_takes_the_job_store(self):
        for tool in TOOLS:
            assert tool.starts_work <= tool.needs_jobs

    def test_every_tool_has_a_docstring(self):
        # The docstring is the tool description an agent reads; an empty one is a bug.
        for tool in TOOLS:
            assert (tool.fn.__doc__ or "").strip(), f"{tool.name} has no docstring"


class TestAvailabilityIsTheBackendsOwnVerdict:
    """`available` means "can run now", and the backend decides, not a heuristic.

    This replaced a heuristic in the tool layer that read a version string and
    guessed: a string with no digit in it was treated as a complaint. The real
    question -- is the container engine running -- is now answered by
    `Simulator.readiness()`.
    """

    def test_an_unavailable_simulator_always_says_why(self):
        for info in list_simulators():
            assert info.available or info.reason, f"{info.name} unavailable with no reason"

    def test_a_stopped_container_engine_is_not_available(self):
        from runsim.simulators import make_simulator

        flow = make_simulator("opm-flow", mode="docker")
        ready, reason = flow.readiness()
        # Whatever this machine's state, the two must agree and a refusal must
        # name something actionable.
        if not ready:
            assert reason
            assert "podman" in reason or "docker" in reason or "not installed" in reason

    def test_readiness_never_imports_a_backend(self):
        import subprocess
        import sys

        # In a clean process: ask every simulator whether it is ready, then check
        # that jutuldarcy was never imported. If readiness imported it, Julia
        # would boot -- and off the main thread it would hang instead.
        code = (
            "import sys; from runsim.simulators import simulator_info; "
            "simulator_info(probe_version=False); "
            "print('jutuldarcy' in sys.modules)"
        )
        done = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=180
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip() == "False", "readiness imported the backend"


class TestJuliaCannotHangTheServer:
    """Regression tests for a bug that hung an MCP client for ever.

    `import jutuldarcy` boots Julia, and Julia cannot initialise off the main
    thread: the import blocks and never returns. fastmcp runs a synchronous tool
    in an anyio worker thread, so probing the simulators in process hung the
    whole server the first time any client called `catalog`.
    """

    def test_the_probe_runs_in_a_child_process(self):
        # The isolation is the fix. If this ever becomes an in-process import
        # again, the server hangs and no test would otherwise notice.
        import inspect

        from runsim_agent.tools import inventory

        source = inspect.getsource(inventory._probe_simulators)
        assert "subprocess.run" in source
        assert "timeout=" in source

    def test_the_catalog_answers_from_a_worker_thread(self):
        import threading

        from runsim_agent.tools import catalog

        box: dict = {}

        def go():
            box["catalog"] = catalog()

        thread = threading.Thread(target=go, daemon=True)
        thread.start()
        thread.join(240)
        assert "catalog" in box, "catalog() hung in a worker thread"
        assert box["catalog"].simulators

    def test_a_probe_that_times_out_still_answers(self, monkeypatch):
        import subprocess

        from runsim_agent.tools import inventory

        inventory._SIMULATOR_CACHE = None

        def timing_out(*args, **kwargs):
            raise subprocess.TimeoutExpired(cmd="probe", timeout=1)

        monkeypatch.setattr(subprocess, "run", timing_out)
        simulators = inventory.list_simulators(refresh=True)
        # Every simulator is reported, none available, each with the reason.
        assert simulators
        assert not any(s.available for s in simulators)
        assert all("did not finish" in s.reason for s in simulators)

    def test_a_probe_that_crashes_still_answers(self, monkeypatch):
        import subprocess

        from runsim_agent.tools import inventory

        inventory._SIMULATOR_CACHE = None
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **k: subprocess.CompletedProcess(
                args=a, returncode=1, stdout="", stderr="ImportError: boom"
            ),
        )
        simulators = inventory.list_simulators(refresh=True)
        assert all("the probe failed" in s.reason for s in simulators)


class TestJutulDarcyIsAcceptedAsAJobNow:
    """The refusal this class used to pin is gone, on purpose.

    Jobs ran in daemon threads, and `import jutuldarcy` boots Julia, which only
    initialises on the main thread -- so a JutulDarcy job would hang with no
    error. It was refused instead. Jobs now run in a child process, which has a
    main thread of its own, so the refusal was removed rather than kept.
    The behaviour is covered end to end in `test_jobs.py`.
    """

    def test_no_simulator_is_refused_for_needing_the_main_thread(self, tmp_path):
        from runsim_agent.jobs import JobStore
        from runsim_agent.schemas import SimulationRequest
        from runsim_agent.tools import start_simulation

        pytest.importorskip("jutuldarcy")
        from runsim_adapters import testcases

        deck = testcases.write(tmp_path / "base", name="WO")
        store = JobStore(tmp_path / "jobs")
        job = start_simulation(
            SimulationRequest(deck=str(deck), simulator="jutuldarcy"), jobs=store
        )
        assert job.state == "running"
        store.cancel(job.id)

    def test_the_main_thread_helper_is_gone_from_the_tool_layer(self):
        # It was a workaround for a thread-based job layer. If it comes back,
        # something has regressed to threads.
        from runsim_agent.tools import simulate

        assert not hasattr(simulate, "NEEDS_MAIN_THREAD")
        assert not hasattr(simulate, "needs_main_thread")


class TestAJobIsNotStartedIfItCannotSucceed:
    """The tools must gate on `readiness()`, not on `is_available()`.

    `is_available()` is a file test, and `.venv/bin/flow-docker` is a file
    whether or not podman is running. Gating on it started jobs that were
    certain to fail — which is the problem the readiness work existed to fix.
    """

    def test_start_simulation_refuses_an_unready_simulator_with_its_reason(
        self, tmp_path, monkeypatch
    ):
        from runsim.simulators.opm import OPMFlow

        from runsim_agent.schemas import SimulationRequest
        from runsim_agent.tools import start_simulation

        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        monkeypatch.setattr(
            OPMFlow, "readiness", lambda self: (False, "podman is installed but not running")
        )
        with pytest.raises(RuntimeError, match="podman is installed but not running"):
            start_simulation(SimulationRequest(deck=str(deck)), jobs=None)

    def test_start_optimization_refuses_an_unready_simulator(self, tmp_path, monkeypatch):
        from runsim.simulators.opm import OPMFlow

        from runsim_agent.schemas import OptimizationRequest
        from runsim_agent.tools import start_optimization

        monkeypatch.setattr(OPMFlow, "readiness", lambda self: (False, "engine is stopped"))
        with pytest.raises(RuntimeError, match="engine is stopped"):
            start_optimization(OptimizationRequest(case="egg", output_dir=str(tmp_path)), jobs=None)

    def test_a_ready_simulator_is_accepted(self, tmp_path, monkeypatch):
        from runsim.simulators.opm import OPMFlow

        from runsim_agent.jobs import JobStore
        from runsim_agent.schemas import SimulationRequest
        from runsim_agent.tools import start_simulation

        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        monkeypatch.setattr(OPMFlow, "readiness", lambda self: (True, ""))
        store = JobStore(tmp_path / "jobs")
        job = start_simulation(SimulationRequest(deck=str(deck)), jobs=store)
        assert job.state == "running"
        store.cancel(job.id)


class TestReadSummary:
    """`read_summary` had no test at all, and was broken for every call.

    It called `summary.well_names()`. That is a property, so every call raised
    `TypeError: 'list' object is not callable` -- the same mistake as
    `ParameterSet.ids()` in `validate_setup`, and for the same reason: the
    success path was never exercised by a test.
    """

    @pytest.fixture
    def run_base(self):
        from pathlib import Path

        base = (
            Path(__file__).parent.parent.parent / "runsim-adapters/tests/data/spe1_case1/SPE1CASE1"
        )
        if not base.with_suffix(".SMSPEC").is_file():
            pytest.skip("no SPE1 summary fixture")
        return base

    def test_it_reads_requested_vectors(self, run_base):
        from runsim_agent.schemas import SeriesRequest
        from runsim_agent.tools import read_summary

        report = read_summary(SeriesRequest(path=str(run_base), keywords=["FOPR", "FGPT"]))
        assert [s.keyword for s in report.series] == ["FOPR", "FGPT"]
        assert report.n_steps > 0
        assert all(len(s.days) == len(s.values) for s in report.series)

    def test_it_reports_the_runs_wells(self, run_base):
        from runsim_agent.schemas import SeriesRequest
        from runsim_agent.tools import read_summary

        report = read_summary(SeriesRequest(path=str(run_base), keywords=["FOPR"]))
        # Real wells only: block vectors used to be reported here as wells.
        assert report.wells == ["INJ", "PROD"]

    def test_a_keyword_the_run_does_not_have_is_reported_not_raised(self, run_base):
        from runsim_agent.schemas import SeriesRequest
        from runsim_agent.tools import read_summary

        report = read_summary(SeriesRequest(path=str(run_base), keywords=["FOPR", "NOTAKEYWORD"]))
        assert report.missing == ["NOTAKEYWORD"]
        assert [s.keyword for s in report.series] == ["FOPR"]

    def test_a_well_keyword_reads_for_a_named_well(self, run_base):
        from runsim_agent.schemas import SeriesRequest
        from runsim_agent.tools import read_summary

        report = read_summary(SeriesRequest(path=str(run_base), keywords=["WBHP"], well="PROD"))
        assert len(report.series) == 1
        assert report.series[0].well == "PROD"

    def test_a_long_run_is_thinned_so_it_cannot_flood_a_context(self, run_base):
        from runsim_agent.schemas import SeriesRequest
        from runsim_agent.tools import read_summary
        from runsim_agent.tools.results import MAX_POINTS

        report = read_summary(SeriesRequest(path=str(run_base), keywords=["FOPR"]))
        assert len(report.series[0].values) <= MAX_POINTS


class TestASetupJobIsNotStartedIfItsSimulatorCannotRun:
    """`start_setup_optimization` promised this, and the other two start tools did it; it did not."""

    def test_an_unready_simulator_is_refused_with_its_reason(self, tmp_path, monkeypatch):
        from runsim.simulators.opm import OPMFlow

        from runsim_agent.schemas import SetupRequest
        from runsim_agent.tools import start_setup_optimization

        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        monkeypatch.setattr(OPMFlow, "readiness", lambda self: (False, "engine is stopped"))
        request = SetupRequest(setup=a_valid_setup(deck), output_dir=str(tmp_path / "out"))
        with pytest.raises(RuntimeError, match="engine is stopped"):
            start_setup_optimization(request, jobs=None)

    def test_an_unknown_simulator_is_refused_by_name(self, tmp_path):
        from runsim_agent.schemas import SetupRequest
        from runsim_agent.tools import start_setup_optimization

        deck = tmp_path / "CASE.DATA"
        deck.write_text("RUNSPEC\n")
        setup = {**a_valid_setup(deck), "simulator": "no-such-simulator"}
        request = SetupRequest(setup=setup, output_dir=str(tmp_path / "out"))
        with pytest.raises((ValueError, KeyError), match="no-such-simulator"):
            start_setup_optimization(request, jobs=None)
