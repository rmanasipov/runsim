"""Prepare a deck and run it. Both go through a job: neither is quick."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from runsim.agent.jobs import JobStore, absolute_path
from runsim.agent.schemas import Job, SimulationRequest

__all__ = ["prepare_case_deck", "start_simulation"]


def prepare_case_deck(
    name: str,
    options: dict[str, Any] | None = None,
    datasets_dir: str | None = None,
    output_dir: str | None = None,
) -> str:
    """Write a runnable deck for a built-in case and return its path.

    Fast for every case that only copies and edits a deck. Use a name from
    ``catalog().cases``; an unknown name is refused with the known names listed.

    Args:
        name: A key of ``runsim.cases.CASES``, e.g. ``"egg"`` or ``"norne-co2"``.
        options: Case-specific settings -- ``days`` for Egg, ``forecast_years``
            for Norne, ``injection_years`` for Johansen. An explicit dict rather
            than ``**kwargs``: MCP passes tool arguments by name and cannot
            represent a variadic keyword parameter.
        datasets_dir: Root of the reservoir datasets.
        output_dir: Where the generated deck is written.
    """
    from runsim.cases import prepare_case

    return str(
        prepare_case(name, datasets_dir=datasets_dir, output_dir=output_dir, **(options or {}))
    )


def start_simulation(request: SimulationRequest, *, jobs: JobStore) -> Job:
    """Start one simulation and return the job.

    The deck and the simulator are both checked here, so an unreadable deck or a
    simulator that is not installed comes back as a refusal now rather than as a
    failed job in ten minutes.

    The work runs in a child process, so a backend that needs the main thread --
    JutulDarcy boots Julia -- is fine: the child has one of its own.
    """
    from runsim.simulators import make_simulator

    deck = Path(absolute_path(request.deck))
    if not deck.is_file():
        raise FileNotFoundError(f"no deck at {deck}")

    # readiness(), not is_available(): the latter is a file test, and the
    # flow-docker wrapper is a file whether or not an engine is running. Starting a
    # job that cannot possibly succeed is the thing this check exists to stop.
    ready, reason = make_simulator(request.simulator).readiness()
    if not ready:
        raise RuntimeError(
            f"{request.simulator} cannot run here: {reason}. catalog() lists what can."
        )

    out = Path(absolute_path(request.output_dir)) if request.output_dir else deck.parent / "out"

    payload = request.model_dump()
    payload["deck"] = str(deck)
    payload["output_dir"] = str(out)
    return jobs.submit(
        "simulation",
        "runsim.agent.work:run_simulation",
        payload,
        output_dir=str(out),
        detail=f"{request.simulator} on {deck.name}",
    )
