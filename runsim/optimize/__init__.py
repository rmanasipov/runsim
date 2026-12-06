"""Optimization -- *how* to search a control space.

The interface separates four concerns so any combination of them works: a case
turns controls into a deck, a simulator runs it, an objective scores it, and an
optimizer searches. Five backends implement the last part:

============================  ===========================  =======================
backend                       method                       works with
============================  ===========================  =======================
``ensemble``                  ensemble gradient + line      any case, any simulator
                              search (runsim's own)
``pet``                       PET ``popt`` EnOpt            any case, any simulator
``pymoo``                     evolutionary (GA, DE, PSO,    any case, any simulator
                              CMA-ES) and multi-objective
                              (NSGA-II/III)
``scipy``                     derivative-free scipy         any case, any simulator
``adjoint``                   JutulDarcy adjoint + BFGS     JutulDarcy, cases with
                                                            producers (Egg)
============================  ===========================  =======================

Typical use::

    from runsim.cases import get_case
    from runsim.optimize import OptimizationProblem, make_optimizer

    case = get_case("egg")
    problem = OptimizationProblem(
        case, "opm-flow", case.default_objective(),
        output_dir=".../opt", case_options={"days": 900},
    )
    result = make_optimizer("ensemble", max_iterations=6).solve(problem)
    print(result.summary_text())
"""

from __future__ import annotations

import importlib.util
from typing import Any

from runsim.optimize.base import (
    BatchRunner,
    CaseLike,
    ControlSpec,
    Evaluation,
    Objective,
    OptimizationProblem,
    OptimizationResult,
    Optimizer,
    SerialRunner,
    ThreadRunner,
)
from runsim.optimize.checkpoint import EvaluationCache, resume_x0, signature_of
from runsim.optimize.deckcase import DeckCase, run_setup
from runsim.optimize.objectives import (
    CASH_FLOW_CO2_SURFACE_DENSITY,
    CO2_SURFACE_DENSITY,
    CO2StorageNPV,
    CO2StoreCashFlow,
    CO2StoreRetention,
    NetStoredCO2,
    NPVOilWater,
    PeakPressureMargin,
    brine_total,
    discount_factors,
)
from runsim.optimize.observed import ObservedData, ObservedRow
from runsim.optimize.parameters import ParameterSet, ParameterSpec
from runsim.optimize.setup import OptimizationSetup
from runsim.optimize.terms import (
    FieldTerm,
    FormulaTerm,
    MisfitTerm,
    NpvTerm,
    PenaltyTerm,
    PythonTerm,
    WeightedObjective,
)

__all__ = [
    "ControlSpec",
    "Objective",
    "CaseLike",
    "Evaluation",
    "OptimizationProblem",
    "OptimizationResult",
    "Optimizer",
    "BatchRunner",
    "SerialRunner",
    "ThreadRunner",
    "ParameterSpec",
    "ParameterSet",
    "EvaluationCache",
    "resume_x0",
    "signature_of",
    "OptimizationSetup",
    "DeckCase",
    "run_setup",
    "ObservedData",
    "ObservedRow",
    "MisfitTerm",
    "PenaltyTerm",
    "FormulaTerm",
    "FieldTerm",
    "NpvTerm",
    "PythonTerm",
    "WeightedObjective",
    "NPVOilWater",
    "CO2StorageNPV",
    "NetStoredCO2",
    "PeakPressureMargin",
    "CO2StoreRetention",
    "CO2StoreCashFlow",
    "brine_total",
    "discount_factors",
    "CO2_SURFACE_DENSITY",
    "CASH_FLOW_CO2_SURFACE_DENSITY",
    "OPTIMIZERS",
    "make_optimizer",
    "available_optimizers",
    "optimize",
]

#: Backend names accepted by :func:`make_optimizer`.
OPTIMIZERS = (
    "ensemble",
    "pet",
    "pymoo",
    "scipy",
    "adjoint",
    "scipy-powell",
    "scipy-nelder-mead",
    "pymoo-ga",
    "pymoo-de",
    "pymoo-pso",
    "pymoo-cmaes",
    "pymoo-pattern",
    "pymoo-nsga2",
    "cma-es",
    "nevergrad",
    "optuna-tpe",
    "optuna-cmaes",
)


def make_optimizer(name: str, **kwargs: Any) -> Optimizer:
    """Build an optimizer backend by name.

    Args:
        name: One of :data:`OPTIMIZERS`.
        **kwargs: Backend-specific settings -- see each class's docstring.
    """
    key = name.lower()

    if key in ("ensemble", "enopt", "runsim"):
        from runsim.optimize.ensemble import EnsembleGradientAscent

        return EnsembleGradientAscent(**kwargs)

    if key == "pet":
        from runsim.optimize.pet import PETEnOpt

        return PETEnOpt(**kwargs)

    if key in ("pymoo", "ga", "nsga2"):
        from runsim.optimize.pymoo_opt import PymooOptimizer

        # `make_optimizer("ga")` is a convenient shorthand for the algorithm.
        if key in ("ga", "nsga2"):
            kwargs.setdefault("algorithm", key)
        return PymooOptimizer(**kwargs)

    if key == "scipy":
        from runsim.optimize.scipy_opt import ScipyOptimizer

        return ScipyOptimizer(**kwargs)

    if key in ("scipy-powell", "scipy-nelder-mead"):
        from runsim.optimize.scipy_opt import ScipyOptimizer

        return ScipyOptimizer(
            method=key.removeprefix("scipy-")
            .replace("nelder-mead", "Nelder-Mead")
            .replace("powell", "Powell"),
            **kwargs,
        )

    if key.startswith("pymoo-"):
        from runsim.optimize.pymoo_opt import PymooOptimizer

        algorithm = {"pattern": "pattern-search"}.get(
            key.removeprefix("pymoo-"), key.removeprefix("pymoo-")
        )
        return PymooOptimizer(algorithm=algorithm, **kwargs)

    if key in ("cma-es", "cma"):
        from runsim.optimize.cma_opt import CmaOptimizer

        return CmaOptimizer(**kwargs)

    if key == "nevergrad":
        from runsim.optimize.nevergrad_opt import NevergradOptimizer

        return NevergradOptimizer(**kwargs)

    if key in ("optuna-tpe", "optuna-cmaes", "optuna"):
        from runsim.optimize.optuna_opt import OptunaOptimizer

        return OptunaOptimizer(sampler="cmaes" if key == "optuna-cmaes" else "tpe", **kwargs)

    if key in ("adjoint", "jutuldarcy-adjoint"):
        from runsim.optimize.adjoint import JutulDarcyAdjoint

        return JutulDarcyAdjoint(**kwargs)

    raise ValueError(f"Unknown optimizer {name!r}. Choose from: {', '.join(OPTIMIZERS)}")


def available_optimizers() -> dict[str, str]:
    """Map each backend to whether its dependencies are installed."""
    report = {"ensemble": "available (numpy only)"}

    if importlib.util.find_spec("scipy") is not None:
        report["scipy"] = "available"
    else:
        report["scipy"] = "needs scipy"

    from runsim.optimize.pet import pet_is_available

    report["pet"] = (
        "available" if pet_is_available() else "needs PET (./simulators/pet/install.sh)"
    )

    if importlib.util.find_spec("pymoo") is not None:
        report["pymoo"] = "available (GA/DE/PSO/CMA-ES/NSGA-II)"
    else:
        report["pymoo"] = "needs pymoo (pip install pymoo)"

    # Deliberately a module *lookup* rather than an import: importing
    # jutuldarcy boots a Julia runtime, which costs 10-20 seconds and, once
    # live, makes fork-based multiprocessing unsafe for the rest of the
    # process. Neither belongs in an availability check.
    if importlib.util.find_spec("jutuldarcy") is not None:
        report["adjoint"] = "available (JutulDarcy only, needs a case with producers)"
    else:
        report["adjoint"] = "needs jutuldarcy"

    for name, module, extra in (
        ("cma-es", "cma", "cma"),
        ("nevergrad", "nevergrad", "nevergrad"),
        ("optuna-tpe", "optuna", "optuna"),
        ("optuna-cmaes", "optuna", "optuna"),
    ):
        report[name] = (
            "available"
            if importlib.util.find_spec(module) is not None
            else f"needs {module} (pip install runsim[{extra}])"
        )

    return report


def optimize(
    case: CaseLike,
    simulator: Any,
    *,
    output_dir: str,
    backend: str = "ensemble",
    objective: Objective | None = None,
    case_options: dict[str, Any] | None = None,
    spec_options: dict[str, Any] | None = None,
    backend_options: dict[str, Any] | None = None,
    keep_runs: bool = False,
) -> OptimizationResult:
    """Build the problem and solve it, in one call.

    A convenience over assembling :class:`OptimizationProblem` and an optimizer
    by hand. Reach for the explicit form when you want the problem afterwards
    -- its ``history`` holds every evaluation.

    Args:
        case: The case to optimize.
        simulator: A simulator instance or its name.
        output_dir: Root for per-evaluation decks and output.
        backend: One of :data:`OPTIMIZERS`.
        objective: Defaults to ``case.default_objective()``.
        case_options: Settings the case needs to build a deck.
        spec_options: Settings for ``case.control_spec`` -- periods, bounds.
        backend_options: Settings for the optimizer.
        keep_runs: Keep every evaluation's simulator output.
    """
    case_options = dict(case_options or {})
    spec_options = dict(spec_options or {})
    spec = case.control_spec(**{**case_options, **spec_options})
    # `apply_controls` lays the vector out with the same `periods` the spec was built with. The
    # other spec options (bounds, rate factors) are for the spec only: a deck writer need not
    # accept them.
    if "periods" in spec_options:
        case_options["periods"] = spec_options["periods"]

    problem = OptimizationProblem(
        case,
        simulator,
        objective or case.default_objective(),
        output_dir=output_dir,
        spec=spec,
        case_options=case_options,
        keep_runs=keep_runs,
    )
    return make_optimizer(backend, **(backend_options or {})).solve(problem)
