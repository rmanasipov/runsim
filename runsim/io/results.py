"""One simulator run: how it went, how long it took, and what it produced."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from runsim.io.summary import SummaryData

__all__ = ["RunResult", "compare_series", "results_table"]


@dataclass
class RunResult:
    """One simulator run of one case.

    Both simulators produce this, so downstream code never branches on which
    one ran. Failures are carried here rather than raised, so a sweep over
    several cases finishes and reports rather than stopping at the first error.
    """

    case: str
    simulator: str
    ok: bool
    wall_time: float
    deck: Path
    output_dir: Path
    message: str = ""
    solver_time: float | None = None
    n_cells: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    _summary: SummaryData | None = field(default=None, repr=False)
    _loader: Any = field(default=None, repr=False)

    def summary(self) -> SummaryData:
        """Load (once) and return the run's summary data."""
        if self._summary is None:
            if self._loader is None:
                raise RuntimeError(f"{self.simulator}: no summary available for {self.case}")
            self._summary = self._loader()
        return self._summary

    @property
    def has_summary(self) -> bool:
        return self._summary is not None or self._loader is not None

    def as_row(self) -> dict[str, Any]:
        """Flat dict for tabular reporting."""
        return {
            "case": self.case,
            "simulator": self.simulator,
            "ok": self.ok,
            "wall_time_s": round(self.wall_time, 2),
            "solver_time_s": None if self.solver_time is None else round(self.solver_time, 2),
            "cells": self.n_cells,
            "message": self.message,
        }

    def __repr__(self) -> str:
        status = "ok" if self.ok else "FAILED"
        return f"RunResult({self.case}/{self.simulator}: {status} in {self.wall_time:.1f}s)"


def compare_series(
    results: list[RunResult],
    keyword: str,
    well: str | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Resample one keyword from several runs onto a shared time axis.

    Returns the common days vector and one series per simulator. Runs that
    failed, or that did not report the keyword, are skipped.
    """
    usable = [r for r in results if r.ok and r.has_summary]
    if not usable:
        return np.empty(0), {}

    end = min(float(r.summary().days[-1]) for r in usable)
    n = max(len(r.summary().days) for r in usable)
    times = np.linspace(0.0, end, max(n, 2))

    series: dict[str, np.ndarray] = {}
    for run in usable:
        try:
            series[run.simulator] = run.summary().at_days(keyword, times, well=well)
        except KeyError:
            continue
    return times, series


def results_table(results: list[RunResult]) -> str:
    """Render run timings as a fixed-width table."""
    rows = [r.as_row() for r in results]
    if not rows:
        return "(no runs)"

    header = (
        f"{'CASE':<24} {'SIMULATOR':<12} {'STATUS':<8} "
        f"{'WALL (s)':>10} {'SOLVER (s)':>11} {'CELLS':>9}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        solver = "-" if row["solver_time_s"] is None else f"{row['solver_time_s']:.2f}"
        cells = "-" if row["cells"] is None else f"{row['cells']:,}"
        lines.append(
            f"{row['case']:<24} {row['simulator']:<12} "
            f"{'ok' if row['ok'] else 'FAILED':<8} "
            f"{row['wall_time_s']:>10.2f} {solver:>11} {cells:>9}"
        )

    # Per-case speed ratio, when both simulators produced a usable time.
    by_case: dict[str, dict[str, float]] = {}
    for row in rows:
        if row["ok"]:
            by_case.setdefault(row["case"], {})[row["simulator"]] = row["wall_time_s"]
    ratios = [
        f"{case}: {min(times, key=times.get)} faster by "
        f"{max(times.values()) / max(min(times.values()), 1e-9):.2f}x"
        for case, times in by_case.items()
        if len(times) > 1 and not math.isclose(min(times.values()), 0.0)
    ]
    if ratios:
        lines += ["", "Relative wall-clock:"] + [f"  {r}" for r in ratios]
    return "\n".join(lines)
