"""`budget.max_minutes`: the soft stop inside the search, the hard stop in the store.

It used to validate and then be ignored, so a setup could ask for an hour and
run for a day. The rule is "soft deadline + backstop":

* the **soft** stop is inside `OptimizationProblem`. Once the wall clock is
  spent it stops *starting* evaluations and the search ends with the best of
  what ran. It is in the one place every backend goes through, so all eight get
  it rather than eight implementations;
* the **hard** stop is in the job store, which kills the process group at 1.2x
  the budget -- for the case the soft stop cannot reach: one simulation that
  hangs, a backend that never asks the problem again.

The 60-minute default is gone with it: a budget nobody asked for truncates a
sweep and then reports the best of the truncated run as though it were the whole
answer.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from runsim.optimize.base import OptimizationProblem
from tests.test_optimize_deckcase import DeckReadingSimulator, a_setup, rate_param  # noqa: F401


@pytest.fixture
def deck(tmp_path):
    from runsim_adapters import testcases

    return testcases.write(tmp_path / "base", name="WO")


def a_problem(deck, tmp_path, **options) -> OptimizationProblem:
    from runsim.optimize.deckcase import DeckCase
    from runsim.optimize.parameters import ParameterSet
    from runsim.optimize.terms import NpvTerm, WeightedObjective

    case = DeckCase(deck, ParameterSet([rate_param(initial=100.0, lower=50.0, upper=500.0)]))
    return OptimizationProblem(
        case,
        DeckReadingSimulator(),
        WeightedObjective([(1.0, NpvTerm(id="npv", oil_price=1.0))]),
        output_dir=tmp_path / "runs",
        spec=case.control_spec(),
        **options,
    )


class TestThereIsNoWallClockUnlessOneIsAskedFor:
    def test_the_sixty_minute_default_is_gone(self):
        from runsim.optimize import OptimizationSetup

        setup = OptimizationSetup(
            name="x",
            mode="production",
            simulator="opm-flow",
            deck="/nowhere/X.DATA",
            parameters=__import__(
                "runsim.optimize.parameters", fromlist=["ParameterSet"]
            ).ParameterSet([]),
            objective=__import__(
                "runsim.optimize.terms", fromlist=["WeightedObjective"]
            ).WeightedObjective([]),
        )
        assert "max_minutes" not in setup.budget

    def test_a_problem_without_one_never_runs_out(self, deck, tmp_path):
        problem = a_problem(deck, tmp_path)
        assert problem.out_of_time is False
        assert problem.seconds_left == float("inf")

    def test_a_nonsense_budget_is_refused_by_validate(self, deck):
        for value in (0, -5, "soon"):
            setup = a_setup(deck, budget={"max_evaluations": 10, "max_minutes": value})
            problems = setup.validate()
            assert any("max_minutes must be a positive number" in p for p in problems), value

    def test_a_sensible_budget_validates(self, deck):
        setup = a_setup(deck, budget={"max_evaluations": 10, "max_minutes": 0.5})
        assert setup.validate() == []


class TestTheSoftStop:
    def test_a_spent_budget_stops_evaluations_being_started(self, deck, tmp_path):
        problem = a_problem(deck, tmp_path, max_minutes=1.0)
        problem.baseline()  # the baseline always runs
        problem._deadline = 0.0  # as if the hour had passed

        before = len(problem.simulator.rates)
        evaluation = problem.evaluate(np.array([0.5]))

        assert evaluation.ok is False
        assert "budget" in evaluation.message
        assert len(problem.simulator.rates) == before, "a simulation was started anyway"
        assert problem.skipped == 1

    def test_the_baseline_always_runs(self, deck, tmp_path):
        """A result with no baseline is the -inf bug in a different hat."""
        problem = a_problem(deck, tmp_path, max_minutes=1.0)
        problem._deadline = 0.0

        evaluation = problem.baseline()

        assert evaluation.ok is True
        assert problem.skipped == 0

    def test_a_skipped_candidate_is_not_recorded_as_an_evaluation(self, deck, tmp_path):
        """`n_evaluations` stays the number of simulations run, and `best` theirs."""
        problem = a_problem(deck, tmp_path, max_minutes=1.0)
        problem.baseline()
        problem._deadline = 0.0
        for _ in range(5):
            problem.evaluate(np.array([0.5]))

        assert problem.n_evaluations == 1
        assert problem.skipped == 5
        assert problem.best() is not None and problem.best().ok

    def test_a_cached_candidate_is_still_served(self, deck, tmp_path):
        """Answering from the checkpoint is not starting an evaluation."""
        from runsim.optimize.checkpoint import EvaluationCache

        cache = EvaluationCache(tmp_path / "cache.jsonl", signature="budget-test")
        problem = a_problem(deck, tmp_path, max_minutes=1.0, cache=cache)
        first = problem.evaluate(np.array([0.5]))
        assert first.ok

        resumed = a_problem(deck, tmp_path, max_minutes=1.0, cache=cache)
        resumed.baseline()
        resumed._deadline = 0.0
        again = resumed.evaluate(np.array([0.5]))

        assert again.ok is True
        assert again.message == "from checkpoint"

    def test_the_clock_is_reported_and_never_negative(self, deck, tmp_path):
        problem = a_problem(deck, tmp_path, max_minutes=1.0)
        assert 0.0 < problem.seconds_left <= 60.0
        problem._deadline = 0.0
        assert problem.seconds_left == 0.0

    def test_a_search_with_a_spent_budget_returns_the_best_of_what_ran(self, deck, tmp_path):
        """End to end: the result is the baseline's, and it says why."""
        from runsim.optimize import run_setup

        setup = a_setup(
            deck,
            budget={"max_evaluations": 50, "max_minutes": 1e-9},  # about 60 nanoseconds
        )
        simulator = DeckReadingSimulator()
        result = run_setup(setup, output_dir=tmp_path / "out", simulator=simulator)

        assert np.isfinite(result.best_value), "a spent budget produced no answer at all"
        assert result.best_value == pytest.approx(result.baseline_value)
        assert "wall-clock budget" in result.message
        assert result.extra["skipped_evaluations"] > 0
        assert len(simulator.rates) == 1, "only the baseline should have run"

    def test_a_budget_that_is_not_spent_changes_nothing(self, deck, tmp_path):
        from runsim.optimize import run_setup

        setup = a_setup(deck, budget={"max_evaluations": 8, "max_minutes": 60})
        result = run_setup(setup, output_dir=tmp_path / "out", simulator=DeckReadingSimulator())
        assert "wall-clock budget" not in result.message
        assert "skipped_evaluations" not in result.extra
        assert result.n_evaluations > 1


class TestTheHardBackstop:
    @pytest.fixture
    def store(self, tmp_path):
        from runsim_agent.jobs import JobStore

        return JobStore(tmp_path / "jobs")

    @staticmethod
    def sleeper():
        import subprocess
        import sys

        return subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(120)"],
            start_new_session=True,
        )

    def running_job(self, store, job_id: str, *, hard_deadline: float | None):
        from runsim_agent.jobs import _process_identity

        process = self.sleeper()
        record = {
            "id": job_id,
            "kind": "optimization",
            "state": "running",
            "created": "2026-11-13T00:00:00+00:00",
            "finished": None,
            "detail": "a long search",
            "output_dir": None,
            "result": None,
            "pid": process.pid,
            "entrypoint": "runsim_agent.work:run_setup_optimization",
            "process_identity": _process_identity(process.pid),
            "hard_deadline": hard_deadline,
        }
        store._write(record)
        return process

    def test_the_deadline_is_the_budget_times_the_factor(self, store, monkeypatch):
        from runsim_agent import jobs as jobs_module

        monkeypatch.setattr(jobs_module.time, "time", lambda: 1000.0)
        job = store.submit(
            "optimization",
            "runsim_agent.work:run_simulation",
            {"deck": "/nowhere/X.DATA"},
            budget_minutes=10.0,
        )
        record = json.loads((store.root / job.id / "job.json").read_text())

        assert record["hard_deadline"] == pytest.approx(
            1000.0 + 10.0 * 60.0 * jobs_module.HARD_DEADLINE_FACTOR
        )
        assert jobs_module.HARD_DEADLINE_FACTOR > 1.0, "the backstop must not be the budget"

    def test_a_job_with_no_budget_is_never_killed(self, store):
        process = self.running_job(store, "nobudget", hard_deadline=None)
        try:
            assert store.get("nobudget").state == "running"
            assert process.poll() is None
        finally:
            process.kill()
            process.wait(timeout=10)

    def test_a_job_inside_its_deadline_is_left_alone(self, store):
        import time

        process = self.running_job(store, "inside", hard_deadline=time.time() + 600.0)
        try:
            assert store.get("inside").state == "running"
            assert process.poll() is None
        finally:
            process.kill()
            process.wait(timeout=10)

    def test_a_job_past_its_deadline_is_killed_and_says_so(self, store):
        import time

        process = self.running_job(store, "overrun", hard_deadline=time.time() - 1.0)
        try:
            job = store.get("overrun")

            assert job.state == "failed"
            assert "hard backstop" in job.detail
            assert "checkpoint" in job.detail, "the detail should say what survived"
            process.wait(timeout=20)  # raises if it survived
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=10)

    def test_the_deadline_never_reaches_the_caller(self, store):
        process = self.running_job(store, "private", hard_deadline=None)
        try:
            job = store.get("private")
            assert not hasattr(job, "hard_deadline")
        finally:
            process.kill()
            process.wait(timeout=10)

    def test_a_job_that_finished_is_not_failed_for_being_polled_late(self, store):
        """The record stays `running` until somebody asks, so a job that wrote its result inside
        its budget and is first polled past the backstop used to be killed after the fact."""
        import time

        process = self.running_job(store, "finished", hard_deadline=time.time() - 1.0)
        try:
            folder = store._dir("finished")
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "result.json").write_text(json.dumps({"best_value": 3.0}))

            job = store.get("finished")

            assert job.state == "succeeded", job.detail
            assert job.result == {"best_value": 3.0}
        finally:
            process.kill()
            process.wait(timeout=10)

    def test_a_job_that_reported_an_error_keeps_its_own_message(self, store):
        import time

        process = self.running_job(store, "errored", hard_deadline=time.time() - 1.0)
        try:
            folder = store._dir("errored")
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "error.json").write_text(json.dumps({"detail": "the deck was refused"}))

            job = store.get("errored")

            assert job.state == "failed"
            assert job.detail == "the deck was refused"
        finally:
            process.kill()
            process.wait(timeout=10)
