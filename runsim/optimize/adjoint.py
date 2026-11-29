"""JutulDarcy's adjoint gradients as an optimization backend.

JutulDarcy is a differentiable simulator: it can hand back the gradient of an
objective with respect to the well controls from a single forward-plus-backward
pass, rather than needing one simulation per perturbation. That is a different
order of cost from the derivative-free backends -- an optimization that takes a
hundred simulations by ensemble gradient takes a few tens here.

This wraps ``JutulDarcy.setup_rate_optimization_objective`` (the machinery
behind the ``rate_optimization`` example shipped with JutulDarcy) and drives it
with ``Jutul.unit_box_bfgs``.

Three limits are inherent, not incidental:

* **JutulDarcy only.** The adjoint lives in the simulator. OPM Flow runs the
  same case through the derivative-free backends instead.
* **The case needs producers.** ``setup_rate_optimization_objective`` errors out
  with "No producers found" otherwise, because its NPV weighs produced oil
  against produced and injected water. That covers Egg; a CO2 storage case with
  a single injector, such as Johansen, has to use another backend.
* **The injectors must be open at the first report step.** With ``steps=:first``
  JutulDarcy replaces every step's forces with the first step's, then looks for
  injectors in the result. A deck that brings its injectors on stream gradually
  has none there -- Brugge opens its ten one a month through 2001-2002 -- and the
  search would optimise a model whose whole schedule looks like its first month.
  :func:`_require_injectors_at_first_step` catches that up front rather than
  letting it fail obscurely inside Julia.

The objective is JutulDarcy's own NPV, configured through
:class:`AdjointNPVSettings` -- it is computed inside Julia, so the problem's
Python objective is used only to report the baseline and the optimum on the
same scale as the other backends.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from runsim.optimize.base import OptimizationProblem, OptimizationResult, Optimizer

__all__ = ["JutulDarcyAdjoint", "AdjointNPVSettings"]


@dataclass
class AdjointNPVSettings:
    """Economics handed to JutulDarcy's NPV objective.

    JutulDarcy's ``npv_objective`` divides every rate by ``liquid_unit``,
    which defaults to one stock-tank barrel -- so its prices are per barrel.
    Setting ``liquid_unit = 1.0`` puts it in cubic metres instead, which is what
    the Eclipse summaries and
    :class:`~runsim.optimize.objectives.NPVOilWater` use. Without that the two
    objectives differ by a factor of about 6.3 and the numbers cannot be
    compared.

    Attributes:
        oil_price: Revenue per sm3 of oil produced.
        water_price: Value per sm3 of water produced -- negative, it is a cost.
        water_cost: Cost per sm3 of water injected.
        discount_rate: Annual discount rate.
        max_rate_factor: Upper bound on each rate, as a multiple of the base
            rate. The optimizer searches the unit box scaled by this.
        liquid_unit: Volume unit the prices are quoted in, in m3. Leave at 1.0
            to price per sm3; ``0.158987`` prices per barrel.
        scale: Divides JutulDarcy's objective. ``1e6`` reports millions, which
            also keeps the adjoint gradients at a sane magnitude for BFGS.
    """

    oil_price: float = 283.05
    water_price: float = -37.74
    water_cost: float = 12.58
    discount_rate: float = 0.08
    max_rate_factor: float = 5.0
    liquid_unit: float = 1.0
    scale: float = 1.0e6
    extra: dict[str, Any] = field(default_factory=dict)


class JutulDarcyAdjoint(Optimizer):
    """Gradient-based rate optimization using JutulDarcy's adjoints.

    Args:
        settings: NPV economics and rate bounds.
        steps: ``"first"`` optimizes one set of rates for the whole schedule;
            ``"each"`` optimizes every report step separately, which is far
            more decision variables but can follow the moving flood front.
        max_iterations: Box-BFGS iterations.
        constrain_total: Keep total injection fixed and let the optimizer
            redistribute it, via JutulDarcy's ``:total_sum_injected``
            constraint. Matches ``fixed_total`` on the Egg control spec.
        coarsen: Optional ``(nx, ny, nz)`` to coarsen the model to before
            optimizing, as JutulDarcy's own example does. The optimum transfers
            back to the fine model; the gradients are much cheaper to get.
        max_steps: Truncate the schedule to this many report steps.
        bfgs_options: Extra keyword arguments for ``Jutul.unit_box_bfgs``,
            e.g. ``step_init``, ``grad_tol``, ``lbfgs_num``.
        quiet: Suppress JutulDarcy's per-simulation progress output.
    """

    name = "jutuldarcy-adjoint"

    def __init__(
        self,
        settings: AdjointNPVSettings | None = None,
        *,
        steps: str = "first",
        max_iterations: int = 15,
        constrain_total: bool = True,
        coarsen: tuple[int, int, int] | None = None,
        max_steps: int | None = None,
        bfgs_options: dict[str, Any] | None = None,
        quiet: bool = True,
    ):
        if steps not in ("first", "each"):
            raise ValueError("steps must be 'first' or 'each'")
        self.settings = settings or AdjointNPVSettings()
        self.steps = steps
        self.max_iterations = max_iterations
        self.constrain_total = constrain_total
        self.coarsen = coarsen
        self.max_steps = max_steps
        # The adjoint gradient can be many orders of magnitude larger than the
        # objective, and unit_box_bfgs's default first step then overshoots and
        # the line search stalls. Capping the initial update keeps it on track.
        self.bfgs_options = {"max_initial_update": 0.1, **(bfgs_options or {})}
        self.quiet = quiet

    def solve(
        self,
        problem: OptimizationProblem,
        x0: np.ndarray | None = None,
        *,
        callback: Callable[[int, float, np.ndarray], None] | None = None,
    ) -> OptimizationResult:
        simulator_name = getattr(problem.simulator, "name", "")
        if "jutul" not in simulator_name.lower():
            raise ValueError(
                f"The adjoint backend needs JutulDarcy, not {simulator_name!r}. "
                "Use a derivative-free backend for OPM Flow."
            )

        import jutuldarcy as jd  # noqa: PLC0415 -- boots Julia, import late

        from runsim.simulators.jutuldarcy import julia_module  # noqa: PLC0415

        # The optimization entry points are internal to JutulDarcy, so they are
        # invisible through PyJutulDarcy's sandbox module. Resolve the packages
        # themselves.
        JutulDarcy = julia_module("JutulDarcy")
        Jutul = julia_module("Jutul")
        if not hasattr(JutulDarcy, "setup_rate_optimization_objective"):
            raise RuntimeError(
                "This JutulDarcy build has no setup_rate_optimization_objective; "
                "upgrade JutulDarcy.jl, or use a derivative-free backend."
            )

        spec = problem.spec
        started = time.perf_counter()

        # Baseline through the ordinary path, so the number is comparable with
        # every other backend's baseline.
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

        deck = problem.case.apply_controls(
            start, output_dir=problem.output_dir / "adjoint", **problem.case_options
        )
        case = jd.setup_case_from_data_file(str(deck))
        if self.max_steps is not None:
            case = case[1 : self.max_steps]
        if self.coarsen is not None:
            case = JutulDarcy.coarsen_reservoir_case(
                case, tuple(self.coarsen), method=jd.jl.Symbol("ijk")
            )

        if self.steps == "first":
            _require_injectors_at_first_step(case, jd, JutulDarcy)

        base_rate = float(np.mean(start))
        settings = self.settings
        setup = JutulDarcy.setup_rate_optimization_objective(
            case,
            base_rate,
            max_rate_factor=settings.max_rate_factor,
            oil_price=settings.oil_price,
            water_price=settings.water_price,
            water_cost=settings.water_cost,
            discount_rate=settings.discount_rate,
            liquid_unit=settings.liquid_unit,
            scale=settings.scale,
            maximize=True,
            steps=jd.jl.Symbol(self.steps),
            verbose=not self.quiet,
            sim_arg=jd.jl.seval("(; info_level = -1)") if self.quiet else jd.jl.seval("(;)"),
            constraint=jd.jl.Symbol("total_sum_injected" if self.constrain_total else "none"),
            **settings.extra,
        )

        bfgs_kwargs: dict[str, Any] = {
            "maximize": True,
            "max_it": self.max_iterations,
            "print": 0 if self.quiet else 1,
            **self.bfgs_options,
        }
        if self.constrain_total:
            bfgs_kwargs["lin_eq"] = setup.lin_eq

        # Returns (objective, controls, history) with the controls in the unit box.
        best_value, x_best, hist = Jutul.unit_box_bfgs(setup.x0, setup.obj, **bfgs_kwargs)

        trajectory = np.asarray(getattr(hist, "val", [best_value]), dtype=float)
        history = [(i, float(v)) for i, v in enumerate(trajectory)]
        if callback:
            for i, value in history:
                callback(i, value, np.asarray(x_best, dtype=float))

        # Map the unit-box solution back to physical rates, then score it the
        # same way as every other backend so the numbers can be compared.
        max_rate = settings.max_rate_factor * base_rate
        solution = np.asarray(x_best, dtype=float).ravel()
        if solution.size != spec.size:
            raise ValueError(
                f"JutulDarcy returned {solution.size} controls for a spec of "
                f"{spec.size}. steps={self.steps!r} produces one rate per injector "
                "per report step; match it with a control_spec whose periods give "
                "the same count, or use steps='first'."
            )
        physical = spec.enforce_total(solution * max_rate)
        optimum = problem.evaluate(physical, label="adjoint-optimum")

        return self._finish(
            problem,
            optimizer=self.name,
            baseline_value=baseline.value,
            history=history,
            wall_time=time.perf_counter() - started,
            converged=True,
            message=(
                "objective values in `history` are JutulDarcy's internal NPV; "
                "`best_value` is the runsim objective, rescored on the fine model"
            ),
            best_controls=physical,
            best_value=optimum.value if optimum.ok else float("-inf"),
            extra={
                "julia_npv": float(best_value),
                "unit_box_solution": np.asarray(x_best, dtype=float),
                "steps": self.steps,
                "coarsened_to": self.coarsen,
            },
        )


def _require_injectors_at_first_step(case: Any, jd: Any, JutulDarcy: Any) -> None:
    """Refuse a schedule whose first report step has no injector on rate control.

    With ``steps=:first`` JutulDarcy collapses the whole schedule onto its first
    step's forces -- and then looks for injectors in what is left. A deck that
    brings its injectors on stream gradually has none at step 1, so the search
    would either fail deep inside Julia with "No injectors found" or, worse,
    optimise a model whose ten years all look like its first month.

    Brugge is the case in point: its injectors open one a month through 2001-2002,
    so at step 1 all ten are shut and only one producer is open.
    """
    count = jd.jl.seval("""
    function (c)
        wells = JutulDarcy.well_symbols(c.model)
        forces = c.forces isa Vector ? c.forces[1] : c.forces
        n = 0
        for w in wells
            if forces[:Facility][:control][w] isa JutulDarcy.InjectorControl
                n += 1
            end
        end
        return n
    end
    """)(case)
    if int(count) > 0:
        return
    raise ValueError(
        "No injector is on rate control at the first report step, so steps='first' "
        "has nothing to optimise: it replaces every step's forces with the first "
        "step's, and the injectors there are shut. This is what a staggered "
        "start-up looks like -- Brugge opens its ten injectors one a month over "
        "2001-2002. Use a derivative-free backend, or a deck whose injectors are "
        "open from the start."
    )
