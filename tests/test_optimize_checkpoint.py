"""Checkpoint and resume: every finished evaluation is appended to a file, and a restarted search
reuses them instead of simulating again."""

import json

import numpy as np
import pytest

from runsim.optimize import make_optimizer
from runsim.optimize.base import OptimizationProblem
from runsim.optimize.checkpoint import EvaluationCache, resume_x0, signature_of
from tests.helpers_optimize import FunctionSimulator, VectorCase, box, summary_of

TARGET = 0.3


class Value:
    name, unit = "value", ""

    def __call__(self, summary, **context):
        return float(summary.final("FOPT"))

    def to_dict(self):
        return {"name": self.name}


def quadratic(x):
    return summary_of([0.0, 1.0], field={"FOPT": [0.0, -float(np.sum((x - TARGET) ** 2))]})


def make_problem(tmp_path, cache, sim=None, n=3):
    sim = sim or FunctionSimulator(quadratic)
    spec = box(n, 0.0, 1.0, 0.5)
    return OptimizationProblem(
        VectorCase(spec), sim, Value(), output_dir=tmp_path / "runs", cache=cache
    ), sim


def signature(n=3):
    return signature_of(box(n, 0.0, 1.0, 0.5), Value().to_dict())


def test_evaluations_are_appended_and_survive_a_restart(tmp_path):
    path = tmp_path / "ckpt.jsonl"
    problem, _ = make_problem(tmp_path, EvaluationCache(path, signature=signature()))
    problem.evaluate(np.array([0.1, 0.2, 0.3]))
    problem.evaluate(np.array([0.4, 0.5, 0.6]))

    reopened = EvaluationCache(path, signature=signature())
    assert len(reopened) == 2
    first = reopened.records()[0]
    assert first["x"] == [0.1, 0.2, 0.3] and first["ok"] is True
    assert first["value"] == pytest.approx(-(0.04 + 0.01 + 0.0))
    assert set(first) >= {"x", "value", "values", "terms", "ok", "message", "wall_time"}
    assert reopened.lookup(np.array([0.4, 0.5, 0.6]))["value"] == pytest.approx(
        -(0.01 + 0.04 + 0.09)
    )


def test_a_cached_vector_is_not_simulated_again(tmp_path):
    cache = EvaluationCache(tmp_path / "ckpt.jsonl", signature=signature())
    problem, sim = make_problem(tmp_path, cache)
    first = problem.evaluate(np.array([0.1, 0.2, 0.3]))
    again = problem.evaluate(np.array([0.1, 0.2, 0.3]))
    assert sim.calls == 1
    assert again.message == "from checkpoint"
    assert again.ok and again.value == pytest.approx(first.value)
    assert [e.index for e in problem.history] == [
        0,
        1,
    ]  # a reuse still counts against the budget and keeps the record in order
    assert len(cache) == 1  # and is not written twice


def test_a_vector_that_differs_below_twelve_digits_is_the_same_vector(tmp_path):
    cache = EvaluationCache(tmp_path / "ckpt.jsonl", signature=signature())
    problem, sim = make_problem(tmp_path, cache)
    problem.evaluate(np.array([0.1, 0.2, 0.3]))
    problem.evaluate(np.array([0.1 + 1e-15, 0.2, 0.3]))
    assert sim.calls == 1


def test_a_failed_evaluation_is_recorded_but_tried_again_on_resume(tmp_path):
    path = tmp_path / "ckpt.jsonl"
    sim = FunctionSimulator(quadratic, fail_when=lambda x: x[0] > 0.9)
    problem, _ = make_problem(tmp_path, EvaluationCache(path, signature=signature()), sim)
    problem.retries = 0
    assert not problem.evaluate(np.array([0.95, 0.2, 0.3])).ok
    assert [r["ok"] for r in EvaluationCache(path, signature=signature()).records()] == [False]

    healed = FunctionSimulator(quadratic)
    problem2, _ = make_problem(
        tmp_path / "again", EvaluationCache(path, signature=signature()), healed
    )
    assert problem2.evaluate(np.array([0.95, 0.2, 0.3])).ok
    assert healed.calls == 1  # a flaky launch is not remembered as an answer


def test_a_different_signature_is_refused(tmp_path):
    path = tmp_path / "ckpt.jsonl"
    problem, _ = make_problem(tmp_path, EvaluationCache(path, signature=signature()))
    problem.evaluate(np.array([0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="the checkpoint belongs to a different setup"):
        EvaluationCache(path, signature=signature_of(box(3, 0.0, 2.0, 0.5), Value().to_dict()))
    with pytest.raises(ValueError, match="different setup"):
        EvaluationCache(
            path, signature=signature_of(box(3, 0.0, 1.0, 0.5), {"name": "another objective"})
        )


def test_the_signature_follows_names_bounds_and_objective():
    base = signature_of(box(3), {"a": 1})
    assert base == signature_of(box(3), {"a": 1})
    assert base != signature_of(box(4), {"a": 1})
    assert base != signature_of(box(3, 0.0, 2.0), {"a": 1})
    assert base != signature_of(box(3), {"a": 2})
    assert signature_of(box(3), {"a": 1, "b": 2}) == signature_of(box(3), {"b": 2, "a": 1})


def test_a_truncated_last_line_is_ignored_not_fatal(tmp_path):
    path = tmp_path / "ckpt.jsonl"
    problem, _ = make_problem(tmp_path, EvaluationCache(path, signature=signature()))
    problem.evaluate(np.array([0.1, 0.2, 0.3]))
    problem.evaluate(np.array([0.4, 0.5, 0.6]))
    path.write_text(path.read_text() + '{"x": [0.7, 0.8, ')  # the process died mid-write

    reopened = EvaluationCache(path, signature=signature())
    assert len(reopened) == 2
    problem2, sim2 = make_problem(tmp_path / "again", reopened)
    problem2.evaluate(np.array([0.7, 0.8, 0.9]))
    assert (
        len(EvaluationCache(path, signature=signature())) == 3
    )  # the next record starts on its own line
    lines = path.read_text().splitlines()
    assert all(json.loads(line) for line in lines)


def test_damage_before_the_last_line_is_an_error(tmp_path):
    path = tmp_path / "ckpt.jsonl"
    problem, _ = make_problem(tmp_path, EvaluationCache(path, signature=signature()))
    problem.evaluate(np.array([0.1, 0.2, 0.3]))
    problem.evaluate(np.array([0.4, 0.5, 0.6]))
    lines = path.read_text().splitlines()
    lines[1] = "not json"
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="line 2"):
        EvaluationCache(path, signature=signature())


def test_resume_x0_is_the_best_cached_vector(tmp_path):
    spec = box(3, 0.0, 1.0, 0.5)
    cache = EvaluationCache(tmp_path / "ckpt.jsonl", signature=signature())
    assert resume_x0(cache, spec) is None
    problem, _ = make_problem(tmp_path, cache)
    for x in ([0.9, 0.9, 0.9], [0.3, 0.31, 0.29], [0.0, 0.0, 0.0]):
        problem.evaluate(np.array(x))
    best = resume_x0(cache, spec)
    assert best == pytest.approx([0.3, 0.31, 0.29])


def test_resume_continues_the_search_to_the_same_optimum(tmp_path):
    path = tmp_path / "ckpt.jsonl"
    first_problem, first_sim = make_problem(
        tmp_path / "a", EvaluationCache(path, signature=signature())
    )
    make_optimizer("cma-es", max_evaluations=20, seed=4).solve(first_problem)  # interrupted here
    assert first_sim.calls == 20

    cache = EvaluationCache(path, signature=signature())
    assert len(cache) == 20
    second_problem, second_sim = make_problem(tmp_path / "b", cache)
    result = make_optimizer("cma-es", max_evaluations=80, seed=4).solve(second_problem)

    assert second_problem.n_evaluations == 80
    assert second_sim.calls == 60  # only the new ones were simulated
    assert result.best_value > -1e-2  # and the search got where an uninterrupted one does
