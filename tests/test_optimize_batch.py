"""Evaluating many candidates at once: a runner decides how, indices stay unique and in submission
order, failures stay local."""

import time

import numpy as np
import pytest

from runsim.optimize.base import OptimizationProblem, SerialRunner, ThreadRunner
from tests.helpers_optimize import FunctionSimulator, VectorCase, box, summary_of

DAYS = np.array([0.0, 10.0])


def summary(x):
    return summary_of(DAYS, field={"FOPT": [0.0, float(x[0])]})


class First:
    """Objective: the first control (maximised)."""

    name, unit = "first", ""

    def __call__(self, summary, **context):
        return float(summary.final("FOPT"))


def problem(tmp_path, simulator, runner=None, objective=None, spec=None, **kw):
    return OptimizationProblem(
        VectorCase(spec or box(1)),
        simulator,
        objective or First(),
        output_dir=tmp_path,
        runner=runner,
        **kw,
    )


def test_a_thread_runner_runs_rows_concurrently_and_never_exceeds_its_limit(tmp_path):
    sim = FunctionSimulator(summary, delay=0.05)
    p = problem(tmp_path, sim, runner=ThreadRunner(3))
    started = time.perf_counter()
    evals = p.evaluate_many(np.linspace(0.1, 0.9, 9).reshape(-1, 1))
    elapsed = time.perf_counter() - started
    assert sim.peak == 3
    assert elapsed < 9 * 0.05 * 0.7  # clearly faster than serial
    assert all(e.ok for e in evals)


def test_the_default_runner_is_serial(tmp_path):
    sim = FunctionSimulator(summary, delay=0.01)
    problem(tmp_path, sim).evaluate_many(np.linspace(0.1, 0.9, 4).reshape(-1, 1))
    assert sim.peak == 1
    assert isinstance(SerialRunner(), SerialRunner)


def test_history_indices_are_unique_and_follow_submission_order(tmp_path):
    rows = np.array([[0.1], [0.2], [0.3], [0.4], [0.5], [0.6]])
    sim = FunctionSimulator(summary, delay=lambda x: 0.12 - x[0] * 0.2)  # later rows finish first
    p = problem(tmp_path, sim, runner=ThreadRunner(6))
    evals = p.evaluate_many(rows)
    assert [e.index for e in evals] == list(range(6))
    assert [e.controls[0] for e in evals] == [r[0] for r in rows]
    assert [e.index for e in p.history] == list(range(6))
    again = p.evaluate_many(rows[:2])
    assert [e.index for e in again] == [6, 7]


def test_a_nan_value_becomes_a_failed_evaluation_with_the_failure_value(tmp_path):
    class Nan:
        name, unit = "nan", ""

        def __call__(self, summary, **context):
            return float("nan")

    p = problem(tmp_path, FunctionSimulator(summary), objective=Nan(), failure_value=-1e9)
    e = p.evaluate(np.array([0.5]))
    assert not e.ok and e.value == -1e9 and "NaN" in e.message


def test_one_failing_row_does_not_stop_the_batch(tmp_path):
    sim = FunctionSimulator(summary, fail_when=lambda x: x[0] > 0.5)
    p = problem(tmp_path, sim, runner=ThreadRunner(2), retries=0, failure_value=-1.0)
    evals = p.evaluate_many(np.array([[0.2], [0.7], [0.4]]))
    assert [e.ok for e in evals] == [True, False, True]
    assert evals[1].value == -1.0 and "simulated failure" in evals[1].message


def test_a_retry_is_not_part_of_the_record_and_reuses_the_index(tmp_path):
    attempts = {"n": 0}

    def flaky(x):
        attempts["n"] += 1
        return attempts["n"] == 1

    p = problem(tmp_path, FunctionSimulator(summary, fail_when=lambda x: flaky(x)), retries=1)
    e = p.evaluate(np.array([0.5]))
    assert e.ok and e.index == 0 and len(p.history) == 1


def test_the_serial_runner_matches_what_evaluate_many_always_did(tmp_path):
    p = problem(tmp_path, FunctionSimulator(summary), runner=SerialRunner())
    evals = p.evaluate_many(np.array([[0.1], [0.2]]))
    assert [e.value for e in evals] == [0.1, 0.2]


def test_pymoo_asks_for_whole_generations(tmp_path):
    pytest.importorskip("pymoo")
    from runsim.optimize.pymoo_opt import PymooOptimizer

    p = problem(tmp_path, FunctionSimulator(summary), spec=box(2))
    sizes, original = [], p.evaluate_many

    def counting(batch, *, prefix="batch"):
        sizes.append(len(np.atleast_2d(batch)))
        return original(batch, prefix=prefix)

    p.evaluate_many = counting
    PymooOptimizer("ga", population_size=8, max_evaluations=24, seed=1).solve(p)
    assert sizes[0] == 8 and len(sizes) >= 2 and max(sizes) <= 8
