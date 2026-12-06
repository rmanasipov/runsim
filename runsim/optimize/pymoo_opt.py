"""pymoo as an optimization backend -- evolutionary and multi-objective search.

pymoo brings two things the other backends do not.

**Genetic algorithms.** A GA is a global search: it does not follow a gradient,
so it is not trapped by the local structure a gradient-based method starts in,
and it tolerates the noisy, occasionally discontinuous objectives a reservoir
simulator produces. A GA is also what PET's own example configs ask for with
``optimizer = 'GA'`` -- a scheme PET does not actually implement. This backend
supplies it.

**Multi-objective search.** Storage problems are rarely one number. "Store as
much CO2 as possible" and "keep the pressure well below the fracture limit" pull
against each other, and the useful answer is the trade-off curve rather than one
compromise point. Pass several objectives and NSGA-II returns a Pareto front.

The cost is evaluations: a population of 12 over 5 generations is 60
simulations. Sized accordingly, or given a cheap enough case, that buys global
coverage the gradient methods cannot offer.

Install with ``pip install pymoo`` (or ``pip install -e '.[pymoo]'``).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from runsim.optimize.base import (
    Objective,
    OptimizationProblem,
    OptimizationResult,
    Optimizer,
)

__all__ = ["PymooOptimizer", "PYMOO_ALGORITHMS", "pymoo_is_available"]

#: Single-objective algorithms, and whether they start from a population or a point.
_SINGLE_OBJECTIVE = {
    "ga": "population",
    "de": "population",
    "pso": "population",
    "cmaes": "point",
    "nelder-mead": "point",
    "pattern-search": "point",
}
#: Multi-objective algorithms. Selected automatically when several objectives are given.
_MULTI_OBJECTIVE = {"nsga2": "population", "nsga3": "population"}

PYMOO_ALGORITHMS = tuple(_SINGLE_OBJECTIVE) + tuple(_MULTI_OBJECTIVE)


def pymoo_is_available() -> bool:
    """True when pymoo can be imported."""
    try:
        import pymoo  # noqa: F401,PLC0415
    except Exception:  # noqa: BLE001 -- a broken install is 'unavailable'
        return False
    return True


def _build_algorithm(name: str, *, x0, sampling, pop_size: int, options: dict[str, Any]):
    """Instantiate a pymoo algorithm, wired to start from the base case."""
    if name == "ga":
        from pymoo.algorithms.soo.nonconvex.ga import GA  # noqa: PLC0415

        return GA(pop_size=pop_size, sampling=sampling, eliminate_duplicates=True, **options)
    if name == "de":
        from pymoo.algorithms.soo.nonconvex.de import DE  # noqa: PLC0415

        return DE(pop_size=pop_size, sampling=sampling, **options)
    if name == "pso":
        from pymoo.algorithms.soo.nonconvex.pso import PSO  # noqa: PLC0415

        return PSO(pop_size=pop_size, sampling=sampling, **options)
    if name == "cmaes":
        from pymoo.algorithms.soo.nonconvex.cmaes import CMAES  # noqa: PLC0415

        # sigma is in the normalised space; a quarter of the box is a sane start.
        options.setdefault("sigma", 0.25)
        return CMAES(x0=x0, **options)
    if name == "nelder-mead":
        from pymoo.algorithms.soo.nonconvex.nelder import NelderMead  # noqa: PLC0415

        return NelderMead(x0=x0, **options)
    if name == "pattern-search":
        from pymoo.algorithms.soo.nonconvex.pattern import PatternSearch  # noqa: PLC0415

        return PatternSearch(x0=x0, **options)
    if name == "nsga2":
        from pymoo.algorithms.moo.nsga2 import NSGA2  # noqa: PLC0415

        return NSGA2(pop_size=pop_size, sampling=sampling, eliminate_duplicates=True, **options)
    if name == "nsga3":
        from pymoo.algorithms.moo.nsga3 import NSGA3  # noqa: PLC0415
        from pymoo.util.ref_dirs import get_reference_directions  # noqa: PLC0415

        n_obj = options.pop("n_obj", 2)
        default_dirs = get_reference_directions("das-dennis", n_obj, n_partitions=max(pop_size, 4))
        directions = options.pop("ref_dirs", default_dirs)
        return NSGA3(ref_dirs=directions, pop_size=pop_size, sampling=sampling, **options)

    known = ", ".join(PYMOO_ALGORITHMS)
    raise ValueError(f"Unknown pymoo algorithm {name!r}. Choose from: {known}")


class PymooOptimizer(Optimizer):
    """Evolutionary and multi-objective search over a runsim problem.

    Args:
        algorithm: One of :data:`PYMOO_ALGORITHMS`. Ignored when ``objectives``
            names more than one goal, which forces a multi-objective algorithm.
        population_size: Individuals per generation. Defaults to
            ``max(8, 2 * n_controls)``, capped so the budget allows a few
            generations.
        max_evaluations: Hard simulation budget, enforced by pymoo's
            ``n_eval`` termination.
        objectives: Extra objectives to optimize *alongside* the problem's own.
            Given any, the search becomes multi-objective and the result carries
            a Pareto front in ``extra``.
        seed: Seed for pymoo, for reproducibility.
        verbose: Print pymoo's per-generation table.
        algorithm_options: Passed through to the pymoo algorithm constructor.

    Note:
        Objectives are maximised here and minimised by pymoo, so they are
        negated on the way in and negated back on the way out. Everything the
        result reports is in maximisation terms, like every other backend.
    """

    def __init__(
        self,
        algorithm: str = "ga",
        *,
        population_size: int | None = None,
        max_evaluations: int = 60,
        objectives: list[Objective] | None = None,
        seed: int = 1,
        verbose: bool = False,
        algorithm_options: dict[str, Any] | None = None,
    ):
        self.objectives = list(objectives or [])
        self.multi_objective = len(self.objectives) > 0

        if self.multi_objective and algorithm in _SINGLE_OBJECTIVE:
            algorithm = "nsga2"
        if algorithm not in PYMOO_ALGORITHMS:
            known = ", ".join(PYMOO_ALGORITHMS)
            raise ValueError(f"Unknown pymoo algorithm {algorithm!r}. Choose from: {known}")

        self.algorithm = algorithm
        self.population_size = population_size
        self.max_evaluations = max_evaluations
        self.seed = seed
        self.verbose = verbose
        self.algorithm_options = dict(algorithm_options or {})
        self.name = f"pymoo-{algorithm}"

    def solve(
        self,
        problem: OptimizationProblem,
        x0: np.ndarray | None = None,
        *,
        callback: Callable[[int, float, np.ndarray], None] | None = None,
    ) -> OptimizationResult:
        if not pymoo_is_available():
            raise ImportError("pymoo is not installed. Run: pip install pymoo")

        from pymoo.core.problem import Problem  # noqa: PLC0415
        from pymoo.optimize import minimize  # noqa: PLC0415

        spec = problem.spec
        started = time.perf_counter()

        # The extra objectives have to be recorded on every evaluation for the
        # multi-objective front to be assembled afterwards.
        for objective in self.objectives:
            if objective.name not in problem.objective_names:
                problem.extra_objectives.append(objective)
        objective_names = (
            problem.objective_names if self.multi_objective else [problem.objective.name]
        )
        n_obj = len(objective_names)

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
        best_so_far = {"value": baseline.value}
        outer = self

        class _RunsimProblem(Problem):
            """One pymoo generation is one batch of reservoir simulations."""

            def __init__(self):
                super().__init__(
                    n_var=spec.size,
                    n_obj=n_obj,
                    xl=np.asarray(spec.lower, dtype=float),
                    xu=np.asarray(spec.upper, dtype=float),
                )

            def _evaluate(self, X, out, *args, **kwargs):
                # Repair here as well as in the Repair operator: the point-start
                # algorithms (CMA-ES, Nelder-Mead, pattern search) do not take one.
                batch = np.array([spec.enforce_total(x) for x in np.atleast_2d(X)])
                evaluations = problem.evaluate_many(batch, prefix=outer.algorithm)

                scores = np.full((len(evaluations), n_obj), 1e30)
                for row, evaluation in enumerate(evaluations):
                    if not evaluation.ok:
                        # pymoo minimises; a large finite value is safer than inf,
                        # which some operators propagate into the whole population.
                        continue
                    scores[row] = -np.asarray(
                        [evaluation.values.get(name, np.nan) for name in objective_names],
                        dtype=float,
                    )
                    if evaluation.value > best_so_far["value"]:
                        best_so_far["value"] = evaluation.value
                        history.append((len(history), evaluation.value))
                        if callback:
                            callback(len(history) - 1, evaluation.value, evaluation.controls)
                out["F"] = scores

        pymoo_problem = _RunsimProblem()

        # Seed the population with the base case, so the search never reports
        # an "optimum" worse than the schedule it started from.
        population_size = self.population_size or max(8, min(2 * spec.size, 20))
        rng = np.random.default_rng(self.seed)
        sampling = np.vstack(
            [
                start,
                rng.uniform(spec.lower, spec.upper, size=(population_size - 1, spec.size)),
            ]
        )
        sampling = np.array([spec.enforce_total(row) for row in sampling])

        options = dict(self.algorithm_options)
        if self.algorithm == "nsga3":
            options.setdefault("n_obj", n_obj)
        # The point-start algorithms take no Repair operator; for them the
        # constraint is applied inside _evaluate instead.
        takes_repair = self.algorithm not in ("cmaes", "nelder-mead", "pattern-search")
        if spec.total is not None and takes_repair:
            options.setdefault("repair", _make_repair(spec))

        algorithm = _build_algorithm(
            self.algorithm,
            x0=start,
            sampling=sampling,
            pop_size=population_size,
            options=options,
        )

        outcome = minimize(
            pymoo_problem,
            algorithm,
            termination=("n_eval", self.max_evaluations),
            seed=self.seed,
            verbose=self.verbose,
        )

        extra: dict[str, Any] = {
            "algorithm": self.algorithm,
            "population_size": population_size,
            "objective_names": objective_names,
            # pymoo 0.6 keeps the generation counter on the algorithm, not the
            # result; `outcome.n_gen` exists but is always None.
            "generations": int(getattr(getattr(outcome, "algorithm", None), "n_gen", 0) or 0),
        }
        message = ""

        if self.multi_objective and outcome.F is not None:
            front = np.atleast_2d(outcome.F)
            extra["pareto_controls"] = np.atleast_2d(outcome.X)
            extra["pareto_objectives"] = -front  # back to maximisation
            message = (
                f"{len(front)} non-dominated point(s) on the Pareto front; "
                f"`best_controls` is the one best on {objective_names[0]}"
            )
            # A front of one usually means an objective did not vary: every
            # candidate ties on it, so nothing dominates anything. Worth saying,
            # because it looks like a converged answer and is not one.
            if len(front) == 1 and len(objective_names) > 1:
                spread = np.ptp(
                    [
                        [e.values.get(n, np.nan) for n in objective_names]
                        for e in problem.history
                        if e.ok
                    ],
                    axis=0,
                )
                flat = [n for n, s_ in zip(objective_names, spread, strict=True) if s_ == 0.0]
                if flat:
                    message += (
                        f". {', '.join(flat)} took the same value for every candidate, "
                        "so there was no trade-off to resolve"
                    )

        return self._finish(
            problem,
            optimizer=self.name,
            baseline_value=baseline.value,
            history=history,
            wall_time=time.perf_counter() - started,
            converged=bool(getattr(outcome, "success", False)),
            message=message,
            extra=extra,
        )


def _make_repair(spec):
    """A pymoo Repair that projects candidates onto the total-rate constraint."""
    from pymoo.core.repair import Repair  # noqa: PLC0415

    class _SpecRepair(Repair):
        def _do(self, problem, X, **kwargs):
            return np.array([spec.enforce_total(row) for row in np.atleast_2d(X)])

    return _SpecRepair()
