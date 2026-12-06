"""The derivative-free optimisers behind make_optimizer: CMA-ES, nevergrad and optuna, each asking
and telling in batches."""

import sys

import numpy as np
import pytest

from runsim.optimize import available_optimizers, make_optimizer
from runsim.optimize.base import OptimizationProblem, Optimizer, ThreadRunner
from tests.helpers_optimize import FunctionSimulator, VectorCase, box, summary_of

TARGET = 0.3
NAMES = {
    "cma-es": "cma",
    "nevergrad": "nevergrad",
    "optuna-tpe": "optuna",
    "optuna-cmaes": "cmaes",
}


class Value:
    name, unit = "value", ""

    def __call__(self, summary, **context):
        return float(summary.final("FOPT"))


def quadratic(x):
    return summary_of([0.0, 1.0], field={"FOPT": [0.0, -float(np.sum((x - TARGET) ** 2))]})


def problem(tmp_path, n=4, runner=None):
    return OptimizationProblem(
        VectorCase(box(n, 0.0, 1.0, 0.5)),
        FunctionSimulator(quadratic),
        Value(),
        output_dir=tmp_path,
        runner=runner,
    )


def test_names_are_registered_and_listed_with_availability():
    report = available_optimizers()
    for name in NAMES:
        assert name in report and isinstance(report[name], str)
    with pytest.raises(ValueError, match="Unknown optimizer"):
        make_optimizer("no-such-thing")


@pytest.mark.parametrize(
    "name,module",
    [
        ("cma-es", "cma"),
        ("nevergrad", "nevergrad"),
        ("optuna-tpe", "optuna"),
        ("optuna-cmaes", "optuna"),
    ],
)
def test_a_missing_library_names_its_extra(name, module, monkeypatch):
    monkeypatch.setitem(sys.modules, module, None)
    extra = {
        "cma-es": "cma",
        "nevergrad": "nevergrad",
        "optuna-tpe": "optuna",
        "optuna-cmaes": "optuna",
    }[name]
    with pytest.raises(ImportError, match=f"runsim\\[{extra}\\]"):
        make_optimizer(name, max_evaluations=10)


@pytest.mark.parametrize(
    "name,module,threshold",
    [
        ("cma-es", "cma", -1e-2),
        ("nevergrad", "nevergrad", -1e-2),
        ("optuna-tpe", "optuna", -0.08),
        ("optuna-cmaes", "cmaes", -1e-2),
    ],
)
class TestEachOptimiser:
    def test_finds_the_optimum_of_a_bounded_quadratic(self, name, module, threshold, tmp_path):
        pytest.importorskip(module)
        p = problem(tmp_path)
        result = make_optimizer(name, max_evaluations=150, seed=1).solve(p)
        assert isinstance(make_optimizer(name, max_evaluations=10), Optimizer)
        assert result.best_value > threshold
        assert result.baseline_value == pytest.approx(-4 * (0.5 - TARGET) ** 2)

    def test_respects_bounds(self, name, module, threshold, tmp_path):
        pytest.importorskip(module)
        p = problem(tmp_path)
        make_optimizer(name, max_evaluations=60, seed=2).solve(p)
        xs = np.array([e.controls for e in p.history])
        assert xs.min() >= -1e-9 and xs.max() <= 1.0 + 1e-9

    def test_stops_at_max_evaluations_and_asks_in_batches(self, name, module, threshold, tmp_path):
        pytest.importorskip(module)
        sizes = []
        p = problem(tmp_path, runner=ThreadRunner(4))
        original = p.evaluate_many
        p.evaluate_many = lambda batch, *, prefix="batch": (
            sizes.append(len(np.atleast_2d(batch))),
            original(batch, prefix=prefix),
        )[1]
        make_optimizer(name, max_evaluations=37, batch_size=6, seed=3).solve(p)
        assert p.n_evaluations <= 37
        assert max(sizes) > 1  # asked for more than one candidate at a time
        assert sum(sizes) + 1 == p.n_evaluations  # the baseline plus every batch

    def test_calls_the_callback_when_it_improves(self, name, module, threshold, tmp_path):
        pytest.importorskip(module)
        seen = []
        make_optimizer(name, max_evaluations=40, seed=4).solve(
            problem(tmp_path), callback=lambda i, v, x: seen.append(v)
        )
        assert seen and seen == sorted(seen)  # each reported value is better than the last


def test_a_failed_baseline_returns_without_searching(tmp_path):
    pytest.importorskip("cma")
    sim = FunctionSimulator(quadratic, fail_when=lambda x: True)
    p = OptimizationProblem(VectorCase(box(2)), sim, Value(), output_dir=tmp_path, retries=0)
    result = make_optimizer("cma-es", max_evaluations=20).solve(p)
    assert "baseline" in result.message and p.n_evaluations == 1


def test_nevergrad_leaves_no_helper_threads_behind(tmp_path):
    """NGOpt may pick a method that runs in a helper thread waiting for results; stopping on the
    budget must stop that thread too."""
    import threading
    import time

    pytest.importorskip("nevergrad")
    before = threading.active_count()
    make_optimizer("nevergrad", max_evaluations=37, batch_size=1, seed=3, optimizer="NGOpt").solve(
        problem(tmp_path)
    )
    deadline = time.time() + 5
    while threading.active_count() > before and time.time() < deadline:
        time.sleep(0.05)
    assert threading.active_count() <= before
