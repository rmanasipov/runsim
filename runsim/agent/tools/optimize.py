"""Validate an optimisation, then run one.

Two shapes, because runsim has two:

* :func:`validate_setup` takes the **declarative** form -- a
  :class:`runsim.optimize.OptimizationSetup` as plain JSON -- and says what is
  wrong with it. It simulates nothing, so it is the cheapest useful tool here.
  :func:`start_setup_optimization` runs one against the deck it names, through
  :func:`runsim.optimize.run_setup` (a ``DeckCase`` built from the setup's
  ``ParameterSet`` plus deck edits).
* :func:`start_optimization` runs a **built-in case**, the path
  :func:`runsim.optimize.optimize` offers: a case supplies ``control_spec`` and
  ``apply_controls``, which is how controls reach a deck.
"""

from __future__ import annotations

from typing import Any

from runsim.agent.jobs import JobStore, absolute_path
from runsim.agent.schemas import (
    Job,
    OptimizationRequest,
    RunRecord,
    SetupRequest,
    ValidationReport,
)

__all__ = [
    "validate_setup",
    "start_optimization",
    "start_setup_optimization",
    "list_runs",
    "read_run",
]


def validate_setup(setup: dict[str, Any]) -> ValidationReport:
    """Everything wrong with a declarative setup, each as a sentence.

    ``allow_python`` stays false: a ``PythonTerm`` carries a code string, and a
    setup arriving from an agent or over HTTP is not a reason to execute it.
    """
    from runsim.optimize import OptimizationSetup

    try:
        built = OptimizationSetup.from_dict(setup, allow_python=False)
    except KeyError as exc:
        # from_dict indexes required fields, so a missing one arrives as a bare
        # KeyError. "KeyError: 'name'" is not something an agent can act on.
        field = exc.args[0] if exc.args else "?"
        return ValidationReport(
            ok=False, problems=[f"the setup has no {field!r} field, which is required"]
        )
    except Exception as exc:  # noqa: BLE001 -- a malformed setup is a report, not a crash
        return ValidationReport(ok=False, problems=[f"{type(exc).__name__}: {exc}"])

    problems = built.validate()
    if problems:
        return ValidationReport(ok=False, problems=problems)
    return ValidationReport(
        ok=True,
        signature=built.signature(),
        n_parameters=len(built.parameters.ids),
    )


def start_optimization(request: OptimizationRequest, *, jobs: JobStore) -> Job:
    """Start one optimisation over a built-in case and return the job.

    The case, simulator and backend are all resolved here, so a name that does
    not exist comes back now instead of as a failed job later.
    """
    from runsim.cases import get_case
    from runsim.optimize import OPTIMIZERS
    from runsim.simulators import make_simulator

    case = get_case(
        request.case
    )  # raises with the known names listed; the child looks it up again

    # A case says which simulators it cannot run on (SPE11-A: all but OPM Flow). list_cases()
    # shows the same, so an agent that read it first does not get here.
    refused = case.unsupported_reason(request.simulator)
    if refused:
        raise ValueError(refused)

    if request.backend not in OPTIMIZERS:
        raise ValueError(
            f"unknown optimizer {request.backend!r}; catalog() lists the installed ones"
        )

    # readiness(), not is_available(): see start_simulation.
    ready, reason = make_simulator(request.simulator).readiness()
    if not ready:
        raise RuntimeError(
            f"{request.simulator} cannot run here: {reason}. catalog() lists what can."
        )

    payload = _with_absolute_paths(request.model_dump())

    return jobs.submit(
        "optimization",
        "runsim.agent.work:run_optimization",
        payload,
        output_dir=payload["output_dir"],
        detail=f"{request.backend} on {request.case} with {request.simulator}",
    )


def start_setup_optimization(request: SetupRequest, *, jobs: JobStore) -> Job:
    """Start the optimisation a declarative setup describes, and return the job.

    The counterpart to :func:`validate_setup`: that one says whether a setup is
    runnable, this one runs it. Refused up front when it does not validate, and
    when the simulator it names cannot run as a job.
    """
    from runsim.optimize import OptimizationSetup

    report = validate_setup(request.setup)
    if not report.ok:
        raise ValueError("the setup does not validate: " + "; ".join(report.problems))

    built = OptimizationSetup.from_dict(request.setup, allow_python=False)

    # readiness(), not is_available(): see start_simulation. An unknown name raises here too.
    from runsim.simulators import make_simulator

    ready, reason = make_simulator(built.simulator).readiness()
    if not ready:
        raise RuntimeError(
            f"{built.simulator} cannot run here: {reason}. catalog() lists what can."
        )

    # The job runs in its own folder, so a relative deck path would mean another file there than
    # it did for validate_setup, and the signature the report gave would not be the job's.
    payload = _with_absolute_paths(request.model_dump())
    payload["setup"] = {**payload["setup"], "deck": absolute_path(built.deck)}

    return jobs.submit(
        "optimization",
        "runsim.agent.work:run_setup_optimization",
        payload,
        output_dir=payload["output_dir"],
        detail=f"{built.optimiser.get('name')} on {built.name}, "
        f"{report.n_parameters} parameters, deck {built.deck}",
        # The soft stop is inside the search; this is what lets the store kill a
        # job that outruns the budget anyway.
        budget_minutes=built.budget.get("max_minutes"),
    )


def _with_absolute_paths(payload: dict[str, Any]) -> dict[str, Any]:
    """The request's output directory and store, made absolute for the job."""
    for key in ("output_dir", "store"):
        if payload.get(key):
            payload[key] = absolute_path(payload[key])
    return payload


def list_runs(store: str) -> list[RunRecord]:
    """The optimisation runs already saved under a RunStore root."""
    from runsim.io.store import RunStore

    return [RunRecord(name=name) for name in RunStore(store).names()]


def read_run(store: str, name: str) -> RunRecord:
    """One stored run's headline numbers, without re-simulating anything."""
    from runsim.io.store import RunStore

    stored = RunStore(store).load(name)
    result = stored.result
    return RunRecord(
        name=name,
        best_objective=_as_float(result.best_value),
        baseline_objective=_as_float(result.baseline_value),
        n_evaluations=result.n_evaluations,
        objective_name=str(result.objective or ""),
        optimizer=str(result.optimizer or ""),
        converged=bool(result.converged),
        message=str(result.message or ""),
        wall_time=_as_float(result.wall_time),
    )


def _as_float(value: Any) -> float | None:
    return None if value is None else float(value)
