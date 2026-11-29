"""PET (Python Ensemble Toolbox) as an optimization backend.

PET's ``popt`` package implements EnOpt with a choice of update schemes
(gradient descent, Adam, AdaMax). It expects a "simulator" object satisfying a
small contract; :class:`_PETSimulatorAdapter` implements that contract on top
of a :class:`~runsim.optimize.base.OptimizationProblem`.

The useful consequence is that PET ends up driving *either* simulator. PET's
own examples couple it to OPM Flow through SimulatorWrap's mako templates; here
the coupling is to the runsim problem, so the same optimizer runs through
JutulDarcy without PET knowing anything about Julia.

One limit: PET's parallel path maps ensemble members with ``p_map``, which
pickles the simulator object. JutulDarcy holds a live Julia interpreter and
cannot be pickled, so ``parallel`` is forced to 1 for it.

Install PET with ``./simulators/pet/install.sh``.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np

from runsim.optimize.base import OptimizationProblem, OptimizationResult, Optimizer

__all__ = ["PETEnOpt", "pet_is_available"]

#: PET's EnOpt update schemes. 'GA' appears in the PET Examples repo's configs
#: but is not implemented by PET itself -- see the note in the class docstring.
PET_OPTIMIZERS = ("GD", "Adam", "AdaMax")


def pet_is_available() -> bool:
    """True when PET's optimization package can be imported."""
    try:
        import popt.update_schemes.enopt  # noqa: F401,PLC0415
    except Exception:  # noqa: BLE001 -- a broken install is 'unavailable'
        return False
    return True


class _PETSimulatorAdapter:
    """Presents a runsim problem as the simulator PET's ensemble expects.

    PET calls ``setup_fwd_run()`` once per iteration and then ``run_fwd_sim``
    per ensemble member, expecting a list of per-report-point dicts. Since the
    objective is evaluated on the runsim side, the "prediction" handed back is
    a single scalar the paired cost function reads straight through -- PET's
    ensemble machinery does not care what is in it.
    """

    def __init__(self, problem: OptimizationProblem, state_name: str):
        self.problem = problem
        self.state_name = state_name
        self.redund_sim = None

        # PET reads these off the simulator when calling the cost function.
        self.input_dict: dict[str, Any] = {
            "parallel": 1,
            "datatype": ["value"],
            "reporttype": "days",
            "reportpoint": [0, 1],
        }
        self.true_order = ["days", [0, 1]]
        self.all_data_types = ["value"]

    def setup_fwd_run(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)

    def run_fwd_sim(self, state: dict[str, np.ndarray], member_index: int) -> list[dict]:
        """Simulate one ensemble member and return its objective value."""
        controls = np.asarray(state[self.state_name], dtype=float).ravel()
        controls = self.problem.spec.enforce_total(controls)
        evaluation = self.problem.evaluate(controls, label=f"pet{member_index:03d}")
        if not evaluation.ok:
            # PET only wants False, and with parallel > 1 the member runs in a
            # child process whose exception never reaches the parent. Print the
            # reason or the failure is invisible.
            print(
                f"[runsim/pet] member {member_index} failed: {evaluation.message[:200]}",
                flush=True,
            )
            return False  # PET's signal for a crashed member
        # Two report points; the cost function differences them, so put the
        # value in the second and zero in the first.
        return [{"value": np.array([[0.0]])}, {"value": np.array([[evaluation.value]])}]


@contextmanager
def _working_directory(path: Path):
    """Run inside ``path``.

    PET writes ``optim.log``, ``optimize_result_*.npz``, ``prior_ensemble.npz``
    and a restart dump relative to the current directory, with no way to
    redirect them. Without this they land wherever the caller happened to be --
    usually the repository root.
    """
    path.mkdir(parents=True, exist_ok=True)
    previous = os.getcwd()
    os.chdir(path)
    try:
        yield path
    finally:
        os.chdir(previous)


def _pet_objective(pred_data, **_: Any) -> np.ndarray:
    """Read back what the adapter stored, negated because PET minimises."""
    values = [np.squeeze(step["value"]) for step in pred_data]
    return -np.atleast_1d(values[-1] - values[0])


class PETEnOpt(Optimizer):
    """EnOpt from PET's ``popt``, driving a runsim problem.

    Args:
        ensemble_size: Perturbations per gradient estimate (PET's ``ne``).
        max_iterations: EnOpt iterations (PET's ``maxiter``).
        step_size: Initial step length (PET's ``alpha``).
        momentum: PET's ``beta``.
        update_scheme: One of :data:`PET_OPTIMIZERS`.
        variance: Prior variance of the perturbations, in scaled units.
        parallel: Ensemble members run at once. Forced to 1 for JutulDarcy,
            whose Julia state cannot be pickled for ``p_map``.
        tolerance: PET's convergence tolerance.
        seed: numpy seed, for reproducibility.

    Note:
        The flow-driven examples in the PET Examples repo request
        ``optimizer = 'GA'``, which neither the current PET release nor its
        main branch implements. Only the schemes in :data:`PET_OPTIMIZERS`
        work; this backend defaults to ``GD``.
    """

    name = "pet-enopt"

    def __init__(
        self,
        *,
        ensemble_size: int = 10,
        max_iterations: int = 6,
        step_size: float = 0.15,
        momentum: float = 0.0,
        update_scheme: str = "GD",
        variance: float = 0.02,
        parallel: int = 1,
        tolerance: float = 1e-6,
        seed: int = 101122,
    ):
        if update_scheme not in PET_OPTIMIZERS:
            raise ValueError(
                f"PET does not implement optimizer {update_scheme!r}. "
                f"Choose from: {', '.join(PET_OPTIMIZERS)}"
            )
        self.ensemble_size = ensemble_size
        self.max_iterations = max_iterations
        self.step_size = step_size
        self.momentum = momentum
        self.update_scheme = update_scheme
        self.variance = variance
        self.parallel = parallel
        self.tolerance = tolerance
        self.seed = seed

    def solve(
        self,
        problem: OptimizationProblem,
        x0: np.ndarray | None = None,
        *,
        callback: Callable[[int, float, np.ndarray], None] | None = None,
    ) -> OptimizationResult:
        if not pet_is_available():
            raise ImportError("PET is not installed. Run ./simulators/pet/install.sh, then retry.")

        from popt.loop.ensemble_gaussian import GaussianEnsemble  # noqa: PLC0415
        from popt.update_schemes.enopt import EnOpt  # noqa: PLC0415

        spec = problem.spec
        started = time.perf_counter()
        np.random.seed(self.seed)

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

        state_name = "controls"
        adapter = _PETSimulatorAdapter(problem, state_name)

        # PET's parallel path forks through `p_map`, which pickles the
        # simulator. JutulDarcy holds a live Julia interpreter and cannot be
        # pickled, so it has to run serially. (A Julia runtime merely *loaded*
        # in the process is fine -- that was measured, not assumed.)
        parallel = self.parallel
        if "jutul" in getattr(problem.simulator, "name", "").lower() and parallel != 1:
            print(
                "[runsim/pet] running serially: JutulDarcy cannot be pickled for child processes",
                flush=True,
            )
            parallel = 1
        adapter.input_dict["parallel"] = parallel

        ensemble_options = {
            "ne": self.ensemble_size,
            "state": [state_name],
            f"prior_{state_name}": [
                ["mean", list(map(float, start))],
                ["var", float(self.variance)],
                ["limits", float(spec.lower.min()), float(spec.upper.max())],
            ],
            "num_models": 1,
            "transform": True,
            "disable_tqdm": True,
        }
        optim_options = {
            "maxiter": self.max_iterations,
            "tol": self.tolerance,
            "alpha": self.step_size,
            "beta": self.momentum,
            "alpha_maxiter": 3,
            "resample": 0,
            "optimizer": self.update_scheme,
            "nesterov": False,
            "restartsave": False,
            "restart": False,
            "hessian": False,
            "savedata": ["obj_func_values"],
        }

        # GaussianEnsemble writes prior_ensemble.npz on construction, so it has
        # to be built inside the same directory as the run.
        with _working_directory(problem.output_dir / "pet"):
            ensemble = GaussianEnsemble(ensemble_options, adapter, _pet_objective)
        history: list[tuple[int, float]] = [(0, baseline.value)]

        # PET's EnOpt swallows an unknown `callback` into **options and never
        # calls it, so the trajectory is captured by wrapping the objective
        # instead. Only single-state calls are recorded -- the gradient passes
        # a whole ensemble matrix through the same function.
        evaluate_state = ensemble.function

        def tracked(x, *args: Any, **kwargs: Any):
            value = evaluate_state(x, *args, **kwargs)
            if np.ndim(x) == 1:
                scalar = -float(np.mean(value))
                history.append((len(history), scalar))
                if callback:
                    callback(len(history) - 1, scalar, np.asarray(x, dtype=float))
            return value

        try:
            with _working_directory(problem.output_dir / "pet"):
                enopt = EnOpt(
                    tracked,
                    ensemble.get_state(),
                    args=(ensemble.get_cov(),),
                    jac=ensemble.gradient,
                    hess=ensemble.hessian,
                    bounds=ensemble.get_bounds(),
                    **optim_options,
                )
        except TypeError as exc:
            # PET stores the mean-state objective only when it is finite; a
            # crashed evaluation leaves `stateF` as None and the next gradient
            # fails with an unhelpful "float - NoneType". Translate it.
            if "NoneType" not in str(exc):
                raise
            failures = [e for e in problem.history if not e.ok]
            detail = failures[-1].message[:200] if failures else "no reason recorded"
            return self._finish(
                problem,
                optimizer=self.name,
                baseline_value=baseline.value,
                history=history,
                wall_time=time.perf_counter() - started,
                message=(
                    "PET aborted: a simulation it drove failed, so it had no finite "
                    f"objective to build a gradient from. Last failure: {detail}"
                ),
                extra={"pet_error": str(exc), "failed_evaluations": len(failures)},
            )

        # EnOpt keeps its best point in `optimize_result.x`, in scaled units.
        scaled_best = getattr(getattr(enopt, "optimize_result", None), "x", None)
        best_x = (
            np.asarray(ensemble.invert_scale_state(scaled_best), dtype=float).ravel()
            if scaled_best is not None
            else start
        )

        # With parallel > 1 PET maps members through `p_map`, so those
        # evaluations happen in child processes and never reach this process's
        # history. Re-run the optimum here to score it on the same footing as
        # the baseline, and report the true simulation count separately.
        simulations = self.ensemble_size * self.max_iterations + problem.n_evaluations
        optimum = problem.evaluate(
            spec.enforce_total(np.resize(best_x, spec.size)), label="pet-optimum"
        )
        message = ""
        if parallel > 1:
            message = (
                f"{parallel} members ran in child processes; "
                f"`n_evaluations` counts only this process's runs"
            )

        return self._finish(
            problem,
            optimizer=self.name,
            baseline_value=baseline.value,
            history=history,
            wall_time=time.perf_counter() - started,
            message=message,
            best_controls=optimum.controls if optimum.ok else best_x,
            best_value=optimum.value if optimum.ok else float("-inf"),
            extra={
                "update_scheme": self.update_scheme,
                "ensemble_size": self.ensemble_size,
                "parallel": parallel,
                "simulations_including_children": simulations,
            },
        )
