#!/usr/bin/env python
"""Optimize injection rates for any case, with any backend, on either simulator.

    ./examples/optimize.py egg                                  # defaults
    ./examples/optimize.py egg --backend ensemble --backend pet
    ./examples/optimize.py egg --simulator jutuldarcy --backend adjoint
    ./examples/optimize.py johansen-npd5 --periods 5 --injection-years 25
    ./examples/optimize.py brugge --backend pymoo --backend scipy
    ./examples/optimize.py norne --forecast-years 5 --backend ensemble

    ./examples/optimize.py johansen-npd5 --backend pymoo --algorithm ga
    ./examples/optimize.py johansen-npd5 --backend pymoo --multi-objective

The five backends solve the same problem by different means:

  ensemble   runsim's own ensemble-gradient ascent -- numpy only
  pet        PET's popt EnOpt, driven through a runsim adapter
  pymoo      evolutionary search (GA, DE, PSO, CMA-ES) and, with
             --multi-objective, an NSGA-II Pareto front
  scipy      derivative-free scipy, as an independent cross-check
  adjoint    JutulDarcy's adjoint gradients -- JutulDarcy only, and only for
             cases with producers, so Egg, Brugge and Norne but not Johansen

Every backend reports against the same baseline and the same objective, so the
numbers are directly comparable.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runsim.cases import CASES, get_case  # noqa: E402
from runsim.config import default_output_dir  # noqa: E402
from runsim.optimize import (  # noqa: E402
    OPTIMIZERS,
    OptimizationProblem,
    PeakPressureMargin,
    available_optimizers,
    make_optimizer,
)
from runsim.optimize.pymoo_opt import PYMOO_ALGORITHMS  # noqa: E402
from runsim.simulators import SIMULATORS  # noqa: E402
from runsim.viz.comparison import save_figure  # noqa: E402
from runsim.viz.optimization import (  # noqa: E402
    plot_control_allocation,
    plot_convergence,
    plot_pareto_front,
)

#: Per-backend settings sized for a demonstration rather than a production run.
BACKEND_DEFAULTS = {
    "ensemble": {"max_iterations": 5, "ensemble_size": 8},
    "pet": {"max_iterations": 4, "ensemble_size": 8, "parallel": 4},
    "pymoo": {"max_evaluations": 60, "population_size": 10},
    "scipy": {"method": "Powell", "max_evaluations": 50},
    "adjoint": {"max_iterations": 10, "coarsen": (20, 20, 3)},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", choices=list(CASES), help="Case to optimize.")
    parser.add_argument(
        "--backend",
        action="append",
        choices=list(OPTIMIZERS),
        help="Backend to run; repeat for several. Default: ensemble.",
    )
    parser.add_argument(
        "--simulator", choices=list(SIMULATORS), default="opm-flow", help="Simulator to run on."
    )
    parser.add_argument(
        "--algorithm",
        choices=list(PYMOO_ALGORITHMS),
        help="pymoo algorithm (pymoo backend only). Default: ga.",
    )
    parser.add_argument(
        "--multi-objective",
        action="store_true",
        help="pymoo backend: add a pressure-margin objective and return a Pareto "
        "front instead of a single answer.",
    )
    parser.add_argument(
        "--periods", type=int, default=None, help="Control periods (default: per case)."
    )
    parser.add_argument("--days", type=int, default=1800, help="Egg: horizon in days.")
    parser.add_argument("--injection-years", type=int, default=25, help="Johansen only.")
    parser.add_argument("--migration-years", type=int, default=25, help="Johansen only.")
    parser.add_argument(
        "--forecast-years",
        type=float,
        default=5.0,
        help="Norne: years of forecast appended after the history match.",
    )
    parser.add_argument(
        "--restart-output",
        action="store_true",
        help="Brugge: keep the deck's restart files. Off by default -- 65 MB per "
        "candidate adds up fast.",
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    backends = args.backend or ["ensemble"]
    case = get_case(args.case)

    # Each family takes different options; passing another family's would be
    # silently swallowed by the case's **_ and quietly do nothing.
    case_options = {
        "egg": {"days": args.days},
        "johansen": {
            "injection_years": args.injection_years,
            "migration_years": args.migration_years,
        },
        "brugge": {"restart_output": args.restart_output},
        "norne": {"forecast_years": args.forecast_years},
    }.get(case.family, {})

    spec_options = {} if args.periods is None else {"periods": args.periods}
    if args.periods and case.family in {"egg", "brugge", "norne"}:
        case_options["periods"] = args.periods

    objective = case.default_objective()
    output_root = Path(args.output_dir) if args.output_dir else default_output_dir()

    print("=" * 78)
    print(f"Optimizing {case.name} on {args.simulator}")
    print(f"  objective   {objective.name} [{objective.unit}]")
    print(f"  backends    {', '.join(backends)}")
    print(f"  case        {case_options}")
    print("=" * 78)
    for name, status in available_optimizers().items():
        if name in backends:
            print(f"  {name:10s} {status}")

    results = []
    for backend in backends:
        print(f"\n--- {backend} ---")
        problem = OptimizationProblem(
            case,
            args.simulator,
            objective,
            output_dir=output_root / "optimize" / case.name / backend,
            spec=case.control_spec(**{**case_options, **spec_options}),
            case_options=case_options,
        )
        options = dict(BACKEND_DEFAULTS[backend])
        if backend == "pymoo":
            if args.algorithm:
                options["algorithm"] = args.algorithm
            if args.multi_objective:
                # Store more CO2 vs stay further below the pressure limit.
                options["objectives"] = [PeakPressureMargin()]
        try:
            result = make_optimizer(backend, **options).solve(problem)
        except Exception as exc:  # noqa: BLE001 -- one backend failing is a report
            print(f"  {backend} failed: {type(exc).__name__}: {exc}")
            continue
        results.append(result)
        print()
        print(result.summary_text())

    if not results:
        return 1

    print("\n" + "=" * 78)
    print(f"{'BACKEND':<22} {'BASELINE':>12} {'BEST':>12} {'GAIN':>9} {'SIMS':>6} {'TIME':>8}")
    print("-" * 78)
    for result in results:
        print(
            f"{result.optimizer:<22} {result.baseline_value:>12.4f} {result.best_value:>12.4f} "
            f"{100 * result.improvement:>8.2f}% {result.n_evaluations:>6d} "
            f"{result.wall_time:>7.0f}s"
        )

    if not args.no_plots:
        figures = output_root / "figures" / f"optimize-{case.name}"
        save_figure(plot_convergence(results), figures / "convergence.png")
        save_figure(plot_control_allocation(results), figures / "controls.png")
        for result in results:
            if "pareto_objectives" in result.extra:
                save_figure(plot_pareto_front(result), figures / "pareto_front.png")
                front = result.extra["pareto_objectives"]
                names = result.extra["objective_names"]
                print(f"\nPareto front, {len(front)} non-dominated schedule(s):")
                print("  " + "  ".join(f"{n:>18}" for n in names))
                for row in front[front[:, 0].argsort()]:
                    print("  " + "  ".join(f"{v:>18.4f}" for v in row))
        print(f"\nFigures -> {figures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
