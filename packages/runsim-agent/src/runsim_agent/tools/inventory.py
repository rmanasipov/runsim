"""What this installation can do: simulators, optimisers, cases.

Cheap and read-only. An agent calls :func:`catalog` first so it never proposes a
simulator that is not installed -- the common failure when a model has read the
documentation but not the machine.
"""

from __future__ import annotations

import json
import subprocess
import sys

from runsim_agent.schemas import Catalog, CaseInfo, OptimizerInfo, SimulatorInfo

__all__ = ["catalog", "list_simulators", "list_optimizers", "list_cases"]

#: Probing a simulator is not free: asking JutulDarcy for its version imports
#: ``jutuldarcy``, which boots Julia and, the first time on a machine,
#: precompiles it -- minutes, not seconds. The answer does not change while the
#: process runs, so it is cached, and ``refresh=True`` re-probes for the one case
#: that matters: the user started a container engine, or installed something, and wants the
#: catalogue to notice.
_SIMULATOR_CACHE: list[SimulatorInfo] | None = None

#: Probing a backend's *version* is not free: asking JutulDarcy imports
#: ``jutuldarcy``, which boots Julia and, the first time on a machine,
#: precompiles it. The probe therefore runs in a child process, which is safe
#: from any thread and can be given a deadline. Availability itself no longer
#: needs the probe -- ``Simulator.readiness()`` answers it without importing
#: anything -- but the version still does, and the catalogue reports both.
PROBE_TIMEOUT_SECONDS = 180

_PROBE = (
    "import json; from runsim.simulators import simulator_info; "
    "print(json.dumps({k: v.as_row() for k, v in simulator_info().items()}))"
)


def _probe_simulators() -> dict[str, dict]:
    """``simulator_info()`` run in a child process, as plain rows.

    On a timeout or a crash every known simulator is reported unavailable with
    the reason instead, because a catalogue that fails to answer is worse than
    one that answers "I could not tell".
    """
    try:
        done = subprocess.run(
            [sys.executable, "-c", _PROBE],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return _all_unavailable(
            f"the probe did not finish in {PROBE_TIMEOUT_SECONDS}s; "
            "Julia may be precompiling -- try again"
        )
    except OSError as exc:
        return _all_unavailable(f"could not start the probe: {exc}")

    if done.returncode != 0:
        detail = (done.stderr or "").strip().splitlines()
        return _all_unavailable(f"the probe failed: {detail[-1] if detail else done.returncode}")
    try:
        return json.loads(done.stdout)
    except json.JSONDecodeError:
        return _all_unavailable("the probe printed something unreadable")


def _all_unavailable(reason: str) -> dict[str, dict]:
    from runsim.simulators import SIMULATORS

    return {
        name: {
            "id": name,
            "version": "",
            "available": False,
            "reason": reason,
            "probe_failed": True,
        }
        for name in SIMULATORS
    }


def list_simulators(refresh: bool = False) -> list[SimulatorInfo]:
    """Every simulator runsim knows, with its version or why it cannot run.

    The probe runs in a child process (see :data:`PROBE_TIMEOUT_SECONDS`) and the
    answer is cached for the life of this process.

    Args:
        refresh: Probe again instead of using the cached answer. Pass it after
            starting a container engine or installing a simulator.
    """
    global _SIMULATOR_CACHE
    if _SIMULATOR_CACHE is not None and not refresh:
        return list(_SIMULATOR_CACHE)

    out = []
    probe_failed = False
    for name, row in _probe_simulators().items():
        probe_failed = probe_failed or bool(row.get("probe_failed"))
        # `available` is the backend's own verdict now: Simulator.readiness()
        # checks that the container engine is actually running, rather than the
        # tool layer guessing from the shape of a version string.
        out.append(
            SimulatorInfo(
                name=name,
                available=bool(row.get("available")),
                version=str(row.get("version") or "") or str(row.get("reason") or "unknown"),
                reason=str(row.get("reason") or ""),
                licence=str(row.get("licence") or ""),
                capabilities=list(row.get("capabilities") or []),
                cost_class=str(row.get("cost_class") or ""),
                needs_main_thread=bool(row.get("needs_main_thread")),
            )
        )
    # A probe that timed out or crashed says nothing about the machine: caching its "nothing is
    # installed" would hold until the process ends, so the next call asks again.
    if not probe_failed:
        _SIMULATOR_CACHE = out
    return list(out)


def list_optimizers() -> list[OptimizerInfo]:
    """Every optimisation backend, with whether its dependencies are installed."""
    from runsim.optimize import available_optimizers

    out = []
    for name, status in available_optimizers().items():
        # The value is prose: "available", "available (numpy only)", "needs scipy",
        # "needs PET (./simulators/pet/install.sh)". Only the prefix is load-bearing.
        ok = status.startswith("available")
        out.append(OptimizerInfo(name=name, available=ok, detail="" if ok else status))
    return out


def list_cases() -> list[CaseInfo]:
    """The built-in benchmark cases (Egg, Brugge, Norne, Johansen, Sleipner, ...)."""
    from runsim.cases import CASES
    from runsim.simulators import SIMULATORS

    out = []
    for name, case in CASES.items():
        doc = (type(case).__doc__ or "").strip().split("\n")[0]
        # Only said when it is a restriction: None reads as "any of them".
        supported = [sim for sim in SIMULATORS if not case.unsupported_reason(sim)]
        out.append(
            CaseInfo(
                name=name,
                description=doc,
                simulators=None if len(supported) == len(SIMULATORS) else supported,
            )
        )
    return out


def catalog(refresh: bool = False) -> Catalog:
    """Simulators, optimisers and cases in one call. Call this first.

    Args:
        refresh: Probe the simulators again rather than using the cached answer.
    """
    import runsim

    return Catalog(
        simulators=list_simulators(refresh=refresh),
        optimizers=list_optimizers(),
        cases=list_cases(),
        runsim_version=getattr(runsim, "__version__", "unknown"),
    )
