"""One loop for every library that works by asking for candidates and being told how they scored.

CMA-ES, nevergrad and optuna all have the same shape: ask for a few points, evaluate them, tell the
results. :class:`AskTellOptimizer` owns that loop (baseline first, batches through
:meth:`~runsim.optimize.base.OptimizationProblem.evaluate_many`, budget, callback, failures) and a
subclass only says how to build its *engine*. Engines search the unit box; the spec's bounds and
its total are applied on the way out, so a search never proposes a candidate outside them. A
candidate that failed is told as ``None`` and each engine decides what that means."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from runsim.optimize.base import OptimizationProblem, OptimizationResult, Optimizer

__all__ = ["AskTellEngine", "AskTellOptimizer"]


class AskTellEngine(Protocol):
    """A search in the unit box."""

    #: The most candidates it wants per round.
    batch: int

    def ask(self, n: int) -> list[np.ndarray]: ...

    def tell(self, xs: list[np.ndarray], scores: list[float | None]) -> None:
        """``scores`` are higher-is-better values; ``None`` marks a candidate whose simulation
        failed."""

    def close(self) -> None:
        """Release anything the search holds open (a helper thread, say). Optional: called once
        when the search ends, however it ends."""


class AskTellOptimizer(Optimizer):
    """Base for the ask/tell optimizers. Subclasses set ``name`` and implement :meth:`_engine`."""

    def __init__(self, *, max_evaluations: int = 60, batch_size: int = 1, seed: int | None = None):
        if max_evaluations < 2:
            raise ValueError("max_evaluations must be at least 2 (the baseline and one candidate)")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.max_evaluations = max_evaluations
        self.batch_size = batch_size
        self.seed = seed

    def _engine(self, dim: int, x0_unit: np.ndarray) -> AskTellEngine:
        raise NotImplementedError

    def solve(
        self,
        problem: OptimizationProblem,
        x0: np.ndarray | None = None,
        *,
        callback: Callable[[int, float, np.ndarray], None] | None = None,
    ) -> OptimizationResult:
        spec = problem.spec
        started = time.perf_counter()
        start = spec.enforce_total(spec.initial if x0 is None else np.asarray(x0, dtype=float))

        baseline = problem.evaluate(start, label="baseline")
        if not baseline.ok:
            return self._finish(
                problem,
                optimizer=self.name,
                baseline_value=float("-inf"),
                history=[],
                wall_time=time.perf_counter() - started,
                message=f"baseline simulation failed: {baseline.message}",
            )

        history: list[tuple[int, float]] = [(0, baseline.value)]
        best = baseline.value
        engine = self._engine(spec.size, np.clip(spec.scale(start), 0.0, 1.0))

        try:
            while problem.n_evaluations < self.max_evaluations:
                before = problem.n_evaluations
                n = min(engine.batch, self.max_evaluations - before)
                asked = engine.ask(n)
                batch = np.array(
                    [spec.enforce_total(spec.unscale(np.clip(u, 0.0, 1.0))) for u in asked]
                )
                evaluations = problem.evaluate_many(batch, prefix=self.name)
                for evaluation in evaluations:
                    if evaluation.ok and evaluation.value > best:
                        best = evaluation.value
                        history.append((len(history), best))
                        if callback:
                            callback(len(history) - 1, best, evaluation.controls)
                engine.tell(asked, [e.value if e.ok else None for e in evaluations])
                if problem.n_evaluations == before:
                    break  # nothing was evaluated: do not spin
        finally:
            close = getattr(engine, "close", None)
            if close is not None:
                close()

        return self._finish(
            problem,
            optimizer=self.name,
            baseline_value=baseline.value,
            history=history,
            wall_time=time.perf_counter() - started,
            converged=False,
            message=f"stopped at the {self.max_evaluations}-evaluation budget"
            if problem.n_evaluations >= self.max_evaluations
            else "",
            extra={"batch_size": self.batch_size, "seed": self.seed},
        )
