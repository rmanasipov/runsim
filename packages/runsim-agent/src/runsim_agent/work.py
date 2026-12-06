"""What a job actually does, as module-level functions a child process can import.

A job runs in a child process, not a thread (see :mod:`runsim_agent.jobs`), and a
child cannot be handed a closure: it has to import the work and be given its
arguments as plain data. So each entrypoint here takes one JSON-able ``payload``
-- the dump of the request model the tool was called with -- and returns one
JSON-able result.

The entrypoint is chosen by the tool layer and checked against
:data:`ENTRYPOINTS` before anything is spawned. It is never taken from a caller:
it names a module and a function to import, and a request is not allowed to pick
what code runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["ENTRYPOINTS", "run_simulation", "run_optimization", "run_setup_optimization"]


def run_simulation(payload: dict[str, Any]) -> dict[str, Any]:
    """One deck through one simulator. ``payload`` is a ``SimulationRequest`` dump."""
    from runsim.simulators import make_simulator

    deck = Path(payload["deck"]).expanduser()
    out = (
        Path(payload["output_dir"]).expanduser()
        if payload.get("output_dir")
        else deck.parent / "out"
    )
    simulator = make_simulator(payload.get("simulator") or "opm-flow")
    result = simulator.simulate(deck, out, case_name=payload.get("case_name"))

    # RunResult carries a failure rather than raising, so report it as data.
    return {
        "simulator": result.simulator,
        "case": result.case,
        "deck": str(result.deck),
        "output_dir": str(result.output_dir),
        "ok": bool(result.ok),
        "wall_time": float(result.wall_time),
        "solver_time": result.solver_time,
        "n_cells": result.n_cells,
        "message": result.message,
    }


def run_optimization(payload: dict[str, Any]) -> dict[str, Any]:
    """One optimisation over a built-in case. ``payload`` is an ``OptimizationRequest`` dump."""
    from runsim.cases import get_case
    from runsim.optimize import optimize

    case = get_case(payload["case"])
    result = optimize(
        case,
        payload.get("simulator") or "opm-flow",
        output_dir=payload["output_dir"],
        backend=payload.get("backend") or "ensemble",
        case_options=payload.get("case_options") or None,
        spec_options=payload.get("spec_options") or None,
        backend_options=payload.get("backend_options") or None,
    )
    record = result_record(result)
    _store(record, result, payload, default_name=f"{payload['case']}-{payload.get('backend')}")
    return record


def run_setup_optimization(payload: dict[str, Any]) -> dict[str, Any]:
    """One declarative setup, run against its deck. ``payload`` is a ``SetupRequest`` dump."""
    from pathlib import Path

    from runsim.optimize import OptimizationSetup, run_setup
    from runsim.optimize.checkpoint import EvaluationCache

    built = OptimizationSetup.from_dict(payload["setup"], allow_python=False)
    # What every evaluation has finished is written here as it completes, so a job killed at its
    # hard deadline and submitted again with the same output directory does not repeat them. A
    # directory that holds another setup's checkpoint is refused, not mixed.
    # Resolved the way the problem resolves it, so the checkpoint sits beside the runs.
    cache = EvaluationCache(
        Path(payload["output_dir"]).expanduser().resolve() / "checkpoint.jsonl",
        signature=built.signature(),
    )
    result = run_setup(
        built,
        output_dir=payload["output_dir"],
        keep_runs=bool(payload.get("keep_runs")),
        cache=cache,
    )
    record = result_record(result)
    record["signature"] = built.signature()
    _store(record, result, payload, default_name=built.name)
    return record


def _store(
    record: dict[str, Any], result: Any, payload: dict[str, Any], *, default_name: str
) -> None:
    """Save the run to a ``RunStore`` when the request asked for one."""
    if not payload.get("store"):
        return
    from runsim.io.store import RunStore

    store = RunStore(payload["store"])
    name = payload.get("store_name") or default_name
    store.save(name, result)
    record["stored"] = str(store.path(name))


def result_record(result: Any) -> dict[str, Any]:
    """An ``OptimizationResult`` as plain JSON. Field names are runsim's, not ours."""
    return {
        "optimizer": result.optimizer,
        "case": result.case,
        "simulator": result.simulator,
        "objective": result.objective,
        "best_value": _as_float(result.best_value),
        "baseline_value": _as_float(result.baseline_value),
        "improvement": _as_float(getattr(result, "improvement", None)),
        "best_controls": _plain(result.best_controls),
        "n_evaluations": result.n_evaluations,
        "wall_time": _as_float(result.wall_time),
        "simulation_time": _as_float(result.simulation_time),
        "converged": bool(result.converged),
        "message": result.message,
        "history": [[int(i), _as_float(v)] for i, v in (result.history or [])],
    }


def _as_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _plain(value: Any) -> Any:
    if value is None:
        return None
    return value.tolist() if hasattr(value, "tolist") else value


#: The only work a job may run. An entrypoint not named here is refused before a
#: child is spawned: the string names code to import, and a request does not get
#: to choose what code runs.
ENTRYPOINTS: dict[str, str] = {
    "runsim_agent.work:run_simulation": "simulation",
    "runsim_agent.work:run_optimization": "optimization",
    "runsim_agent.work:run_setup_optimization": "optimization",
}
