"""Simulator wrappers -- *how* to run a deck, independent of *what* is in it.

Every wrapper exposes the same two calls:

* ``run(deck, output_dir, **flags)`` -- the raw, process-shaped call.
* ``simulate(deck, output_dir, case_name=...)`` -- returns a timed
  :class:`~runsim.io.results.RunResult` with the summary attached, whatever the
  simulator, with failures reported rather than raised.

:func:`make_simulator` resolves a name to an instance, so callers can iterate
over simulators without importing any of them.
"""

from __future__ import annotations

import os
from typing import Any

from runsim.simulators.base import BackendInfo, Simulator, find_in_paths, find_on_path

__all__ = [
    "Simulator",
    "BackendInfo",
    "simulator_info",
    "SIMULATORS",
    "DEFAULT_COMPARISON",
    "make_simulator",
    "available_simulators",
    "find_in_paths",
    "find_on_path",
]

#: Every simulator runsim can build, in the order a catalogue presents them.
#:
#: This is the registry, not the comparison default: adding a backend here makes
#: it visible to ``simulator_info``, to the agent catalogue and to the example
#: CLIs, without silently making every comparison run four simulators.
SIMULATORS = ("opm-flow", "jutuldarcy", "open-darts", "dumux")

#: What a cross-simulator comparison runs unless told otherwise.
#:
#: The two that read a full reservoir deck. open-darts and DuMux go through
#: ``runsim-adapters`` and support a water-oil / black-oil **subset**, so putting
#: them in a Norne comparison would report failures rather than a comparison.
#: Name them explicitly to include them.
DEFAULT_COMPARISON = ("opm-flow", "jutuldarcy")

_ALIASES = {
    "opm-flow": "opm-flow",
    "opm": "opm-flow",
    "flow": "opm-flow",
    "jutuldarcy": "jutuldarcy",
    "jutul": "jutuldarcy",
    "jd": "jutuldarcy",
    "dumux": "dumux",
    "open-darts": "open-darts",
    "opendarts": "open-darts",
    "darts": "open-darts",
}


def canonical_name(name: str) -> str:
    """Map an alias onto a canonical simulator name."""
    try:
        return _ALIASES[name.lower()]
    except KeyError:
        known = ", ".join(sorted(set(_ALIASES)))
        raise ValueError(f"Unknown simulator {name!r}. Known names: {known}") from None


def make_simulator(name: str, **kwargs: Any) -> Simulator:
    """Build a simulator by name.

    OPM Flow defaults to a native binary when one is installed and falls back to
    the container wrapper otherwise. Force it with ``mode="native"`` /
    ``mode="docker"``, or with ``RUNSIM_OPM_MODE``.
    """
    resolved = canonical_name(name)

    if resolved == "opm-flow":
        from runsim.simulators.opm import OPMFlow

        if "mode" not in kwargs:
            mode = os.environ.get("RUNSIM_OPM_MODE")
            if mode is None:
                mode = "native" if OPMFlow(mode="native").is_available() else "docker"
            kwargs["mode"] = mode
        return OPMFlow(**kwargs)

    if resolved == "jutuldarcy":
        from runsim.simulators.jutuldarcy import JutulDarcy

        return JutulDarcy(**kwargs)

    if resolved == "open-darts":
        from runsim.simulators.opendarts import OpenDarts

        return OpenDarts(**kwargs)

    from runsim.simulators.dumux import DuMux

    return DuMux(**kwargs)


def simulator_info(
    names: tuple[str, ...] = SIMULATORS, *, probe_version: bool = True
) -> dict[str, BackendInfo]:
    """Map each simulator name to its :class:`BackendInfo`.

    This is the catalogue call: it says what each backend is, whether it can run
    **now**, and why not when it cannot.

    Args:
        names: Which simulators to report on.
        probe_version: Ask each backend its version. That may run the executable
            or import a package -- importing ``jutuldarcy`` boots Julia, which
            only initialises on the main thread -- so pass ``False`` when
            building a catalogue off the main thread. Everything except
            ``version`` is still correct.

    A backend whose wrapper cannot even be constructed is reported as
    unavailable with the exception as the reason, rather than raising: a broken
    install is a report, not a crash.
    """
    report: dict[str, BackendInfo] = {}
    for name in names:
        try:
            simulator = make_simulator(name)
        except Exception as exc:  # noqa: BLE001 -- a broken install is a report, not a crash
            report[name] = BackendInfo(
                id=name,
                version="",
                available=False,
                reason=f"could not be set up ({type(exc).__name__}: {exc})",
            )
            continue
        report[name] = simulator.info(probe_version=probe_version)
    return report


def available_simulators(names: tuple[str, ...] = SIMULATORS) -> dict[str, str]:
    """Map each simulator name to its version, or to why it is unavailable.

    Kept for callers that want one line per simulator. :func:`simulator_info`
    gives the same answer with the reason separated from the version, which is
    what anything deciding whether to submit a run should use.
    """
    return {
        name: (info.version or "unknown") if info.available else info.reason
        for name, info in simulator_info(names).items()
    }
