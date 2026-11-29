"""Stand-ins for the optimization tests: a simulator that evaluates a Python function instead of
running a program, and a case that passes the control vector to it through a small JSON file (the
way a real case would write a deck)."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from runsim.io.results import RunResult
from runsim.io.summary import SummaryData
from runsim.optimize.base import ControlSpec


def summary_of(
    days, field: dict[str, Any] | None = None, wells: dict[str, dict[str, Any]] | None = None
) -> SummaryData:
    return SummaryData(np.asarray(days, dtype=float), field or {}, wells or {}, source="function")


class FunctionSimulator:
    """``simulate(deck, out)`` reads ``{"x": [...]}`` from the deck and returns ``f(x)`` as the
    run's summary.

    ``delay`` is seconds (or a function of ``x``) to sleep, ``fail_when`` makes some candidates
    fail; ``calls`` counts simulations and ``peak`` is the most that ran at the same time."""

    name = "function"

    def __init__(
        self,
        f: Callable[[np.ndarray], SummaryData],
        delay: float | Callable[[np.ndarray], float] = 0.0,
        fail_when: Callable[[np.ndarray], bool] | None = None,
    ):
        self.f = f
        self.delay = delay
        self.fail_when = fail_when
        self.calls = 0
        self.peak = 0
        self._running = 0
        self._lock = threading.Lock()

    def simulate(self, deck_file, output_dir, case_name: str | None = None, **kwargs) -> RunResult:
        x = np.array(json.loads(Path(deck_file).read_text())["x"], dtype=float)
        with self._lock:
            self.calls += 1
            self._running += 1
            self.peak = max(self.peak, self._running)
        try:
            seconds = self.delay(x) if callable(self.delay) else self.delay
            if seconds:
                time.sleep(seconds)
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            if self.fail_when is not None and self.fail_when(x):
                return RunResult(
                    case=case_name or "case",
                    simulator=self.name,
                    ok=False,
                    wall_time=seconds,
                    deck=Path(deck_file),
                    output_dir=out,
                    message="simulated failure",
                )
            return RunResult(
                case=case_name or "case",
                simulator=self.name,
                ok=True,
                wall_time=seconds,
                deck=Path(deck_file),
                output_dir=out,
                _summary=self.f(x),
            )
        finally:
            with self._lock:
                self._running -= 1


class VectorCase:
    """A case whose 'deck' is the control vector as JSON."""

    def __init__(self, spec: ControlSpec, name: str = "vector"):
        self.name = name
        self._spec = spec

    def control_spec(self, **options) -> ControlSpec:
        return self._spec

    def apply_controls(self, controls: np.ndarray, *, output_dir: Path, **options) -> Path:
        path = Path(output_dir) / "case.json"
        path.write_text(json.dumps({"x": [float(v) for v in np.asarray(controls)]}))
        return path


def box(
    n: int, lower: float = 0.0, upper: float = 1.0, initial: float | None = None, **extra
) -> ControlSpec:
    return ControlSpec(
        names=[f"x{i}" for i in range(n)],
        initial=np.full(n, (lower + upper) / 2 if initial is None else initial),
        lower=np.full(n, lower),
        upper=np.full(n, upper),
        **extra,
    )
