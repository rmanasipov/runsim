"""Findings from the pull request review of ``feat/optimization-v2``, each pinned by a test that
failed before its fix."""

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from runsim.optimize import (
    MisfitTerm,
    ObservedData,
    ObservedRow,
    WeightedObjective,
)
from runsim.optimize.base import OptimizationProblem
from tests.helpers_optimize import FunctionSimulator, VectorCase, box, summary_of

START = dt.date(2000, 1, 1)
DAYS = np.arange(0, 101, 10, dtype=float)


def observed(values, quantity="WOPR", well="P1"):
    return ObservedData.from_rows(
        [
            ObservedRow(START + dt.timedelta(days=int(d)), well, quantity, float(v), None)
            for d, v in zip(DAYS, values, strict=True)
        ]
    )


def run(values, quantity="WOPR", well="P1"):
    return summary_of(DAYS, wells={well: {quantity: np.asarray(values, dtype=float)}})


class _Const:
    name, unit = "const", ""

    def __call__(self, summary, **context):
        return 1.0


# 1. Options a case needs from a simulator reach the simulator inside an optimisation.


class _RecordingSimulator(FunctionSimulator):
    id = "opm-flow"

    def __init__(self, f):
        super().__init__(f)
        self.kwargs: list[dict] = []

    def simulate(self, deck_file, output_dir, case_name=None, **kwargs):
        self.kwargs.append(dict(kwargs))
        return super().simulate(deck_file, output_dir, case_name=case_name)


class _FlagCase(VectorCase):
    def simulator_options(self, simulator):
        return {"enable_flag": True} if simulator == "opm-flow" else {}


def test_a_cases_simulator_options_reach_simulate_in_an_optimisation(tmp_path):
    simulator = _RecordingSimulator(lambda x: run(np.full(11, float(x.sum()))))
    problem = OptimizationProblem(
        _FlagCase(box(2)),
        simulator,
        _Const(),
        output_dir=tmp_path,
        retries=0,
    )

    evaluation = problem.evaluate(np.array([0.2, 0.3]))

    assert evaluation.ok, evaluation.message
    assert simulator.kwargs == [{"enable_flag": True}]


def test_spe11a_options_follow_the_canonical_name_not_a_substring():
    from runsim.cases.spe11a import OPM_FLAGS, Spe11aCase

    case = Spe11aCase()
    assert case.simulator_options("flow") == OPM_FLAGS  # an alias of opm-flow
    assert case.simulator_options("OPM") == OPM_FLAGS
    assert case.simulator_options("jutuldarcy") == {}


# 2. A failed candidate does not leave its directory behind when runs are not kept.


class _BrokenWriter(VectorCase):
    def apply_controls(self, controls, *, output_dir, **options):
        raise RuntimeError("cannot write this deck")


def test_a_failed_evaluation_removes_its_directory_when_runs_are_not_kept(tmp_path):
    problem = OptimizationProblem(
        _BrokenWriter(box(1)),
        FunctionSimulator(lambda x: run(np.zeros(11))),
        _Const(),
        output_dir=tmp_path,
        retries=0,
        keep_runs=False,
    )

    evaluation = problem.evaluate(np.array([0.5]))

    assert not evaluation.ok
    assert [p for p in tmp_path.iterdir() if p.is_dir()] == []


def test_a_failed_evaluation_keeps_its_directory_when_runs_are_kept(tmp_path):
    problem = OptimizationProblem(
        _BrokenWriter(box(1)),
        FunctionSimulator(lambda x: run(np.zeros(11))),
        _Const(),
        output_dir=tmp_path,
        retries=0,
        keep_runs=True,
    )

    problem.evaluate(np.array([0.5]))

    assert len([p for p in tmp_path.iterdir() if p.is_dir()]) == 1


# 3. A term that carries no weight cannot fail the objective; a TypeError inside breakdown is
#    not retried as if it were a signature mismatch.


class _Boom:
    """A misfit-like term that always raises."""

    id = "boom"
    kind = "misfit"
    sense = "min"
    quantity = "WOPR"

    def value(self, summary, **context):
        raise ValueError("this term cannot be evaluated")

    def to_dict(self):
        return {"kind": "misfit", "id": "boom"}


def test_a_zero_weight_term_that_fails_does_not_fail_the_objective():
    live = MisfitTerm("m", "WOPR", observed(np.zeros(11)), well="P1")
    objective = WeightedObjective([(1.0, live), (0.0, _Boom())])
    summary = run(np.full(11, 2.0))

    value = objective(summary, start_date=START)
    breakdown = objective.breakdown(summary, start_date=START)

    assert np.isfinite(value)
    assert np.isnan(breakdown["boom"])
    assert np.isfinite(breakdown["m"])


def test_a_type_error_inside_breakdown_is_not_called_a_second_time(tmp_path):
    calls = []

    class Objective:
        name, unit = "o", ""

        def __call__(self, summary, **context):
            return 1.0

        def breakdown(self, summary, **context):
            calls.append(context)
            raise TypeError("a real bug inside breakdown")

    problem = OptimizationProblem(
        VectorCase(box(1)),
        FunctionSimulator(lambda x: run(np.zeros(11))),
        Objective(),
        output_dir=tmp_path,
        retries=0,
    )

    problem.evaluate(np.array([0.5]))

    assert len(calls) == 1


# 4. validate() says what is wrong with a budget of the wrong type, instead of raising.


@pytest.mark.parametrize("bad", ["100", [100], {"n": 1}])
def test_validate_reports_a_max_evaluations_of_the_wrong_type(bad):
    from tests.test_optimize_recovery import full_setup

    setup = full_setup()
    setup.budget = {"max_evaluations": bad}

    problems = setup.validate()

    assert any("max_evaluations" in p for p in problems)


def test_validate_reports_a_boolean_max_evaluations():
    from tests.test_optimize_recovery import full_setup

    setup = full_setup()
    setup.budget = {"max_evaluations": True}

    assert any("max_evaluations" in p for p in setup.validate())


# 5. The agent's job requests carry absolute paths: the job runs in its own folder.


class _Jobs:
    def submit(self, kind, entrypoint, payload, **kwargs):
        self.payload = payload
        self.kwargs = kwargs
        return "submitted"


def test_a_simulation_job_is_given_absolute_paths(tmp_path, monkeypatch):
    from runsim_agent.schemas import SimulationRequest
    from runsim_agent.tools import start_simulation

    from runsim.simulators.opm import OPMFlow

    (tmp_path / "CASE.DATA").write_text("RUNSPEC\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(OPMFlow, "readiness", lambda self: (True, ""))
    jobs = _Jobs()

    start_simulation(SimulationRequest(deck="CASE.DATA", output_dir="results"), jobs=jobs)

    assert jobs.payload["deck"] == str((tmp_path / "CASE.DATA").resolve())
    assert jobs.payload["output_dir"] == str((tmp_path / "results").resolve())


def test_a_simulation_job_without_an_output_dir_gets_one_beside_the_deck(tmp_path, monkeypatch):
    from runsim_agent.schemas import SimulationRequest
    from runsim_agent.tools import start_simulation

    from runsim.simulators.opm import OPMFlow

    (tmp_path / "CASE.DATA").write_text("RUNSPEC\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(OPMFlow, "readiness", lambda self: (True, ""))
    jobs = _Jobs()

    start_simulation(SimulationRequest(deck="CASE.DATA"), jobs=jobs)

    assert Path(jobs.payload["deck"]).is_absolute()
    assert Path(jobs.payload["output_dir"]).is_absolute()


def test_an_optimisation_job_is_given_absolute_paths(tmp_path, monkeypatch):
    from runsim_agent.schemas import OptimizationRequest
    from runsim_agent.tools import start_optimization

    from runsim.simulators.opm import OPMFlow

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(OPMFlow, "readiness", lambda self: (True, ""))
    jobs = _Jobs()

    start_optimization(
        OptimizationRequest(case="egg", output_dir="opt", store="runs", store_name="a"),
        jobs=jobs,
    )

    assert jobs.payload["output_dir"] == str((tmp_path / "opt").resolve())
    assert jobs.payload["store"] == str((tmp_path / "runs").resolve())


def test_a_setup_job_is_given_absolute_output_and_store_paths(tmp_path, monkeypatch):
    from runsim_agent.schemas import SetupRequest
    from runsim_agent.tools import start_setup_optimization

    from runsim.simulators.opm import OPMFlow
    from tests.test_optimize_recovery import full_setup

    (tmp_path / "FIELD.DATA").write_text("GRID\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(OPMFlow, "readiness", lambda self: (True, ""))
    jobs = _Jobs()

    start_setup_optimization(
        SetupRequest(
            setup=full_setup(deck="FIELD.DATA").to_dict(), output_dir="out", store="runs"
        ),
        jobs=jobs,
    )

    assert jobs.payload["output_dir"] == str((tmp_path / "out").resolve())
    assert jobs.payload["store"] == str((tmp_path / "runs").resolve())


# 6. A failed probe of the simulators is not remembered as "nothing is installed".


def test_a_failed_probe_is_not_cached(monkeypatch):
    from runsim_agent.tools import inventory

    monkeypatch.setattr(inventory, "_SIMULATOR_CACHE", None)
    answers = iter(
        [
            inventory._all_unavailable("the probe did not finish"),
            {"opm-flow": {"id": "opm-flow", "version": "2026.04", "available": True}},
        ]
    )
    monkeypatch.setattr(inventory, "_probe_simulators", lambda: next(answers))

    first = inventory.list_simulators()
    second = inventory.list_simulators()  # no refresh=True: the failure must not stick

    assert not any(info.available for info in first)
    assert [info.name for info in second if info.available] == ["opm-flow"]


def test_a_good_probe_is_still_cached(monkeypatch):
    from runsim_agent.tools import inventory

    monkeypatch.setattr(inventory, "_SIMULATOR_CACHE", None)
    calls = []

    def probe():
        calls.append(1)
        return {"opm-flow": {"id": "opm-flow", "version": "2026.04", "available": True}}

    monkeypatch.setattr(inventory, "_probe_simulators", probe)

    inventory.list_simulators()
    inventory.list_simulators()

    assert len(calls) == 1


# 7. cancel_job's descriptions say what cancel does.


def test_cancel_job_does_not_promise_a_running_simulator_is_left_to_finish():
    import inspect

    from runsim_agent import agent
    from runsim_agent.mcp import server

    text = inspect.getsource(agent) + inspect.getsource(server)
    assert "left to finish" not in text
    assert "is left to" not in text


# 8. A run name cannot leave the store.


@pytest.mark.parametrize("name", ["../escape", "a/../../escape", "/abs/path"])
def test_a_run_name_cannot_leave_the_store(tmp_path, name):
    from runsim.io.store import RunStore

    with pytest.raises(ValueError):
        RunStore(tmp_path).path(name)


def test_a_nested_run_name_is_still_allowed(tmp_path):
    from runsim.io.store import RunStore

    path = RunStore(tmp_path).path("opm/stage-1-0")

    assert tmp_path.resolve() in path.resolve().parents


# 9. A deck whose name has a dot in it still finds its summary.


@pytest.mark.parametrize(
    "given,looked_for",
    [
        ("run.v2", "run.v2"),
        ("run.v2.DATA", "run.v2"),
        ("run.v2.SMSPEC", "run.v2"),
        ("run.UNSMRY", "run"),
        ("run", "run"),
    ],
)
def test_from_eclipse_strips_only_an_eclipse_extension(tmp_path, monkeypatch, given, looked_for):
    resdata_summary = pytest.importorskip("resdata.summary")
    from runsim.io.summary import SummaryData

    seen = []

    def fake_summary(path):
        seen.append(path)
        raise FileNotFoundError(path)

    monkeypatch.setattr(resdata_summary, "Summary", fake_summary)

    with pytest.raises(FileNotFoundError):
        SummaryData.from_eclipse(tmp_path / given)

    assert seen == [str(tmp_path / looked_for)]


def test_opm_finds_the_output_of_a_deck_with_a_dot_in_its_name(tmp_path, monkeypatch):
    import subprocess

    from runsim.io.summary import SummaryData
    from runsim.simulators.opm import OPMFlow

    deck = tmp_path / "run.v2.DATA"
    deck.write_text("RUNSPEC\n")
    out = tmp_path / "out"
    out.mkdir()
    opm = OPMFlow(executable="/usr/bin/false")

    def fake_run(deck_file, output_dir, **kwargs):
        (Path(output_dir) / "run.v2.SMSPEC").write_text("")
        (Path(output_dir) / "run.v2.PRT").write_text("")
        return subprocess.CompletedProcess(["flow"], 0, stdout="", stderr="")

    opm.run = fake_run  # type: ignore[method-assign]
    seen = []
    monkeypatch.setattr(
        SummaryData, "from_eclipse", classmethod(lambda cls, base, **kw: seen.append(str(base)))
    )

    result = opm.simulate(deck, out)
    result.summary()

    assert seen == [str(out.resolve() / "run.v2")]
