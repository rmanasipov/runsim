"""runsim's own ensemble-gradient optimizer.

An EnOpt-style stochastic gradient ascent: perturb the current controls, run
the perturbations, and estimate a search direction from how the objective
correlates with the perturbation. That direction is not a true gradient, but it
needs no adjoints and no derivative information from the simulator -- so it
works identically for OPM Flow and JutulDarcy, and for Egg and Johansen.

Self-contained: numpy only, no PET and no Julia. It is the fallback when
neither of those is installed, and the reference the other backends are checked
against.

The gradient estimate, with ``N`` perturbations drawn around ``x``:

    g = (1/N) * sum_i (J_i - J_mean) * (x_i - x) / sigma^2

followed by a backtracking line search along ``g``, and a projection back onto
the control bounds (and onto the total-injection constraint, when set).
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

from runsim.optimize.base import OptimizationProblem, OptimizationResult, Optimizer

__all__ = ["EnsembleGradientAscent"]


class EnsembleGradientAscent(Optimizer):
    """Ensemble-gradient ascent with a backtracking line search.

    Args:
        max_iterations: Outer iterations.
        ensemble_size: Perturbations per gradient estimate. Each costs one
            simulation, so an iteration costs roughly ``ensemble_size + 2``.
        perturbation: Standard deviation of the perturbations, as a fraction of
            each control's range.
        step_size: Initial step, as a fraction of each control's range.
        step_growth: Multiplier applied to the step after a successful
            iteration, so the search accelerates on easy terrain.
        max_line_search: Step halvings tried before an iteration is declared
            failed.
        tolerance: Stop when the relative improvement over an iteration falls
            below this.
        seed: Seed for the perturbation draw, for reproducibility.
    """

    name = "ensemble-gradient"

    def __init__(
        self,
        *,
        max_iterations: int = 8,
        ensemble_size: int = 10,
        perturbation: float = 0.08,
        step_size: float = 0.15,
        step_growth: float = 1.3,
        max_line_search: int = 3,
        tolerance: float = 1e-4,
        seed: int = 0,
    ):
        self.max_iterations = max_iterations
        self.ensemble_size = ensemble_size
        self.perturbation = perturbation
        self.step_size = step_size
        self.step_growth = step_growth
        self.max_line_search = max_line_search
        self.tolerance = tolerance
        self.seed = seed

    def solve(
        self,
        problem: OptimizationProblem,
        x0: np.ndarray | None = None,
        *,
        callback: Callable[[int, float, np.ndarray], None] | None = None,
    ) -> OptimizationResult:
        spec = problem.spec
        rng = np.random.default_rng(self.seed)
        started = time.perf_counter()

        # Work in the unit box so one perturbation size suits every control.
        x = spec.scale(spec.enforce_total(spec.initial if x0 is None else np.asarray(x0, float)))

        baseline = problem.evaluate(self._physical(spec, x), label="baseline")
        if not baseline.ok:
            return self._finish(
                problem,
                optimizer=self.name,
                baseline_value=float("-inf"),
                history=[],
                wall_time=time.perf_counter() - started,
                message=f"baseline simulation failed: {baseline.message}",
            )

        best_value = baseline.value
        history = [(0, best_value)]
        step = self.step_size
        message = "reached the iteration limit"
        converged = False

        if callback:
            callback(0, best_value, self._physical(spec, x))

        usable_members = []
        for iteration in range(1, self.max_iterations + 1):
            gradient, n_usable = self._estimate_gradient(problem, x, rng)
            usable_members.append(n_usable)
            if gradient is None:
                message = "every perturbation failed; the model may be infeasible here"
                break

            norm = np.linalg.norm(gradient)
            if norm < 1e-12:
                message = "gradient estimate vanished"
                converged = True
                break
            direction = gradient / norm

            improved = False
            trial_step = step
            for _ in range(self.max_line_search):
                candidate = self._project(spec, x + trial_step * direction)
                trial = problem.evaluate(
                    self._physical(spec, candidate), label=f"it{iteration:02d}-step"
                )
                if trial.ok and trial.value > best_value:
                    relative = (trial.value - best_value) / max(abs(best_value), 1e-12)
                    x, best_value, improved = candidate, trial.value, True
                    step = trial_step * self.step_growth
                    if relative < self.tolerance:
                        message = f"relative improvement below {self.tolerance:g}"
                        converged = True
                    break
                trial_step *= 0.5

            history.append((iteration, best_value))
            if callback:
                callback(iteration, best_value, self._physical(spec, x))

            if not improved:
                message = "line search could not improve on the current point"
                converged = True
                break
            if converged:
                break

        return self._finish(
            problem,
            optimizer=self.name,
            baseline_value=baseline.value,
            history=history,
            wall_time=time.perf_counter() - started,
            converged=converged,
            message=message,
            extra={
                "ensemble_size": self.ensemble_size,
                "perturbation": self.perturbation,
                # Perturbations that actually simulated, per iteration. A run
                # that keeps losing members is estimating a noisy gradient.
                "usable_members_per_iteration": usable_members,
            },
        )

    # ── Internals ────────────────────────────────────────────────────────

    def _estimate_gradient(
        self, problem: OptimizationProblem, x: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray | None, int]:
        """Correlate objective changes with perturbations to get a direction."""
        spec = problem.spec
        perturbations, values = [], []

        for _ in range(self.ensemble_size):
            candidate = self._project(spec, x + rng.normal(0.0, self.perturbation, size=x.size))
            evaluation = problem.evaluate(self._physical(spec, candidate), label="ensemble")
            if evaluation.ok:
                perturbations.append(candidate - x)
                values.append(evaluation.value)

        if len(values) < 2:
            return None, len(values)

        perturbations = np.asarray(perturbations)
        values = np.asarray(values)
        centred = values - values.mean()
        gradient = (centred[:, None] * perturbations).mean(axis=0) / (self.perturbation**2)
        return gradient, len(values)

    @staticmethod
    def _project(spec, u: np.ndarray) -> np.ndarray:
        """Clip to the unit box, then re-apply the total constraint."""
        u = np.clip(u, 0.0, 1.0)
        if spec.total is None:
            return u
        return spec.scale(spec.enforce_total(spec.unscale(u)))

    @staticmethod
    def _physical(spec, u: np.ndarray) -> np.ndarray:
        return spec.enforce_total(spec.unscale(u))
