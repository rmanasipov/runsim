"""scipy.optimize as an optimization backend.

Derivative-free methods over the same problem the other backends see. Not the
fastest way to optimize a reservoir -- Nelder-Mead in particular needs many
simulations -- but valuable as an independent check: if the ensemble and PET
backends agree with a method that shares none of their machinery, the optimum
is real rather than an artefact of one search strategy.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from runsim.optimize.base import OptimizationProblem, OptimizationResult, Optimizer

__all__ = ["ScipyOptimizer"]


class ScipyOptimizer(Optimizer):
    """Wrap ``scipy.optimize.minimize`` on the negated objective.

    Args:
        method: Any ``scipy.optimize.minimize`` method. ``Powell`` is a good
            default here -- it respects bounds, needs no gradients and is far
            more frugal with function evaluations than Nelder-Mead.
        max_evaluations: Simulation budget. Enforced by scipy where the method
            supports it, and again by a hard stop in the objective wrapper.
        options: Extra options passed straight through to scipy.
    """

    def __init__(
        self,
        method: str = "Powell",
        *,
        max_evaluations: int = 60,
        options: dict[str, Any] | None = None,
    ):
        self.method = method
        self.max_evaluations = max_evaluations
        self.options = dict(options or {})
        self.name = f"scipy-{method.lower()}"

    def solve(
        self,
        problem: OptimizationProblem,
        x0: np.ndarray | None = None,
        *,
        callback: Callable[[int, float, np.ndarray], None] | None = None,
    ) -> OptimizationResult:
        from scipy.optimize import minimize  # lazily imported: optional dependency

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
        best = {"value": baseline.value}
        stopped = False

        def negated(u: np.ndarray) -> float:
            """scipy minimises; the problem maximises."""
            nonlocal stopped
            if problem.n_evaluations >= self.max_evaluations:
                stopped = True
                # Returning the running best keeps scipy from chasing the
                # budget cut-off as if it were real structure in the objective.
                return -best["value"]

            evaluation = problem.evaluate(spec.enforce_total(u))
            if evaluation.ok and evaluation.value > best["value"]:
                best["value"] = evaluation.value
                history.append((len(history), evaluation.value))
                if callback:
                    callback(len(history) - 1, evaluation.value, evaluation.controls)
            return -evaluation.value if np.isfinite(evaluation.value) else 1e30

        options = {"maxfev": self.max_evaluations, **self.options}
        if self.method.lower() in ("l-bfgs-b", "tnc", "slsqp"):
            options.pop("maxfev", None)
            options.setdefault("maxfun", self.max_evaluations)

        outcome = minimize(
            negated,
            start,  # scipy searches in physical units, bounded by spec.bounds
            method=self.method,
            bounds=spec.bounds,
            options=options,
        )

        message = str(getattr(outcome, "message", "")).strip()
        if stopped:
            message = f"stopped at the {self.max_evaluations}-evaluation budget; {message}"

        return self._finish(
            problem,
            optimizer=self.name,
            baseline_value=baseline.value,
            history=history,
            wall_time=time.perf_counter() - started,
            converged=bool(getattr(outcome, "success", False)) and not stopped,
            message=message,
            extra={"method": self.method, "scipy_nfev": int(getattr(outcome, "nfev", 0))},
        )
