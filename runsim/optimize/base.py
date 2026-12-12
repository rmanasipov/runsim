"""The pieces every optimization backend shares.

The design keeps four things apart, so any combination of them works:

* a **case** knows how to turn a control vector into a runnable deck,
* a **simulator** knows how to run a deck,
* an **objective** scores the resulting summary,
* an **optimizer** searches the control space.

:class:`OptimizationProblem` binds the first three into a single
``evaluate(x) -> value`` callable. Optimizers see only that, which is why the
same backend drives Egg or Johansen through OPM Flow or JutulDarcy.

Objectives are always **maximised**; backends that minimise negate internally.
"""

from __future__ import annotations

import inspect
import math
import shutil
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

from runsim.io.results import RunResult
from runsim.io.summary import SummaryData

__all__ = [
    "ControlSpec",
    "Objective",
    "CaseLike",
    "Evaluation",
    "OptimizationProblem",
    "OptimizationResult",
    "Optimizer",
    "BatchRunner",
    "SerialRunner",
    "ThreadRunner",
]


# ── What may be varied ───────────────────────────────────────────────────


@dataclass(frozen=True)
class ControlSpec:
    """The decision variables of an optimization, in physical units.

    Attributes:
        names: One label per variable, e.g. ``"INJECT1"`` or ``"INJ@period2"``.
        initial: The base case -- the reference every result is compared against.
        lower, upper: Box bounds.
        unit: Physical unit of the variables, for labelling only.
        total: Optional equality constraint on the sum. Set it to keep total
            injection fixed while letting the optimizer redistribute it, which
            is how rate-allocation problems are usually posed.
        groups: Optional index groups the ``total`` applies to separately (one
            per control period). ``None`` means the constraint spans everything.
        total_mode: ``"equal"`` (the default) holds each group's sum at
            ``total``; ``"max"`` only caps it: a group at or under ``total`` is
            left alone and a group over it is scaled down (then shifted if a
            floor binds). A cap suits "inject at most this much", where an
            equality would force the optimizer to use all of it.
    """

    names: list[str]
    initial: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    unit: str = "sm3/day"
    total: float | None = None
    groups: list[list[int]] | None = None
    total_mode: str = "equal"

    def __post_init__(self):
        n = len(self.names)
        arrays = (("initial", self.initial), ("lower", self.lower), ("upper", self.upper))
        for name, array in arrays:
            if len(array) != n:
                raise ValueError(f"ControlSpec.{name} has {len(array)} entries, expected {n}")
        if np.any(self.lower > self.upper):
            raise ValueError("ControlSpec.lower exceeds upper for at least one variable")
        if self.total_mode not in ("equal", "max"):
            raise ValueError(
                f"ControlSpec.total_mode must be 'equal' or 'max', not {self.total_mode!r}"
            )
        if self.total is not None and self.total_mode == "max":
            for index in self.groups or [list(range(n))]:
                floor = float(np.asarray(self.lower)[index].sum())
                if floor > self.total + 1e-9:
                    raise ValueError(
                        f"The cap of {self.total:,.6g} is below the lower bounds of its group, "
                        f"which sum to {floor:,.6g}."
                    )

    @property
    def size(self) -> int:
        return len(self.names)

    @property
    def bounds(self) -> list[tuple[float, float]]:
        """``[(lo, hi), ...]``, the form scipy.optimize expects."""
        return list(zip(map(float, self.lower), map(float, self.upper), strict=True))

    def clip(self, x: np.ndarray) -> np.ndarray:
        """Project onto the box."""
        return np.clip(np.asarray(x, dtype=float), self.lower, self.upper)

    def scale(self, x: np.ndarray) -> np.ndarray:
        """Physical units -> the unit box [0, 1]."""
        span = np.where(self.upper > self.lower, self.upper - self.lower, 1.0)
        return (np.asarray(x, dtype=float) - self.lower) / span

    def unscale(self, u: np.ndarray) -> np.ndarray:
        """Unit box [0, 1] -> physical units."""
        return self.lower + np.asarray(u, dtype=float) * (self.upper - self.lower)

    def enforce_total(self, x: np.ndarray) -> np.ndarray:
        """Project onto ``sum == total`` (or, for ``total_mode="max"``, only when over it) within
        the bounds, group by group.

        Two mechanisms, in order:

        **Scale.** Multiplying a group by ``total / sum`` preserves the ratios
        between wells, which is what an allocation means, and lands exactly on
        the total whenever no bound gets in the way.

        **Shift.** Once a bound binds -- a floor is the usual culprit, since
        scaling down pushes wells under it and clipping lifts them back, leaving
        the sum too high -- scaling cannot satisfy both at once. Adding a common
        offset and clipping can: ``sum(clip(x + k, lower, upper))`` increases
        monotonically with ``k``, so bisection finds the ``k`` that hits the
        total exactly.

        Scaling is tried first so that specs without an active floor keep the
        ratio-preserving behaviour they have always had.
        """
        if self.total is None:
            return self.clip(x)

        x = self.clip(x)
        groups = self.groups or [list(range(self.size))]
        for index in groups:
            if self.total_mode == "max" and x[index].sum() <= float(self.total) + 1e-9 * max(
                abs(float(self.total)), 1.0
            ):
                continue  # under the cap: nothing to do
            x[index] = self._project_group(x[index], self.lower[index], self.upper[index])
        return x

    def _project_group(self, x: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        """One group projected onto the fixed total inside its bounds."""
        total = float(self.total)
        if total < lower.sum() - 1e-6 or total > upper.sum() + 1e-6:
            raise ValueError(
                f"A total of {total:,.6g} cannot be met within bounds summing to "
                f"[{lower.sum():,.6g}, {upper.sum():,.6g}]."
            )

        scaled = x
        for _ in range(4):
            current = scaled.sum()
            if abs(current - total) <= 1e-9 * max(abs(total), 1.0):
                return scaled
            if current <= 0:
                break
            scaled = np.clip(scaled * (total / current), lower, upper)
        if abs(scaled.sum() - total) <= 1e-9 * max(abs(total), 1.0):
            return scaled

        # Scaling stalled against a bound; shift instead.
        low, high = float((lower - x).min()) - 1.0, float((upper - x).max()) + 1.0
        for _ in range(200):
            middle = 0.5 * (low + high)
            if np.clip(x + middle, lower, upper).sum() < total:
                low = middle
            else:
                high = middle
        return np.clip(x + 0.5 * (low + high), lower, upper)

    def describe(self, x: np.ndarray | None = None) -> str:
        """Tabulate the bounds, and a candidate against the base case."""
        x = self.initial if x is None else np.asarray(x, dtype=float)
        lines = [f"{'CONTROL':<20} {'VALUE':>10} {'BASE':>10} {'LOWER':>10} {'UPPER':>10}"]
        lines.append("-" * len(lines[0]))
        for i, name in enumerate(self.names):
            lines.append(
                f"{name:<20} {x[i]:>10.3f} {self.initial[i]:>10.3f} "
                f"{self.lower[i]:>10.3f} {self.upper[i]:>10.3f}"
            )
        lines.append(f"{'TOTAL':<20} {x.sum():>10.3f} {self.initial.sum():>10.3f}")
        lines.append(f"[{self.unit}]")
        return "\n".join(lines)


# ── What is being scored, and by what ────────────────────────────────────


@runtime_checkable
class Objective(Protocol):
    """Scores a finished simulation. Higher is better."""

    name: str
    unit: str

    def __call__(self, summary: SummaryData, **context: Any) -> float: ...


@runtime_checkable
class CaseLike(Protocol):
    """The slice of a case an optimizer needs.

    Declared structurally so :mod:`runsim.optimize` never imports
    :mod:`runsim.cases`, keeping the dependency one-way.
    """

    name: str

    def control_spec(self, **options: Any) -> ControlSpec: ...

    def apply_controls(
        self, controls: np.ndarray, *, output_dir: Path, **options: Any
    ) -> Path: ...


# ── Running one candidate ────────────────────────────────────────────────


def _accepts_context(function: Callable[..., Any]) -> bool:
    """Whether ``function`` takes the run context as keyword arguments (``**context``)."""
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)


#: Reason codes a simulator gives for a failure that the same controls will always repeat
#: (``RunResult.extra["failure"]``). An evaluation that fails with one is not retried.
#: ``"newton-divergence"`` is OPM Flow aborting on a non-finite state.
DETERMINISTIC_FAILURES = frozenset({"newton-divergence"})


@dataclass
class Evaluation:
    """One control vector, simulated and scored.

    ``value`` is the problem's primary objective. ``values`` holds it plus any
    secondary objectives the problem was asked to record -- useful for tracking
    a metric you are not optimizing, and required for multi-objective search.
    """

    index: int
    controls: np.ndarray
    value: float
    ok: bool
    wall_time: float
    run: RunResult | None = None
    message: str = ""
    values: dict[str, float] = field(default_factory=dict)
    #: The run's time series, kept even when the output directory is discarded.
    #: Scoring already loaded it, so holding on costs memory but no extra work,
    #: and it is what lets a finished search be saved and replotted later.
    summary: SummaryData | None = None
    #: Each objective term's own value, when the objective can break itself down.
    terms: dict[str, float] = field(default_factory=dict)
    #: The simulator's own reason code for a failed run, when it gave one
    #: (``RunResult.extra["failure"]``); empty otherwise.
    failure: str = ""

    def __repr__(self) -> str:
        status = f"{self.value:.6g}" if self.ok else f"FAILED ({self.message[:60]})"
        return f"Evaluation(#{self.index}: {status} in {self.wall_time:.1f}s)"


# ── How a batch of candidates is run ─────────────────────────────────────


@runtime_checkable
class BatchRunner(Protocol):
    """Runs ``fn`` over ``items`` and returns the results in the order of ``items``.

    :class:`OptimizationProblem` hands it one ``(index, controls)`` pair per candidate, so a runner
    may start them in any order and at any concurrency without disturbing the numbering of the
    history."""

    def map(self, fn: Callable[[Any], Any], items: list[Any]) -> list[Any]: ...


class SerialRunner:
    """One candidate after another, in the calling thread (what a batch has always done)."""

    def map(self, fn: Callable[[Any], Any], items: list[Any]) -> list[Any]:
        return [fn(item) for item in items]


class ThreadRunner:
    """Up to ``max_workers`` candidates at a time, in threads (the simulations themselves run
    elsewhere: processes, containers, jobs)."""

    def __init__(self, max_workers: int):
        if max_workers < 1:
            raise ValueError("ThreadRunner needs at least one worker")
        self.max_workers = max_workers

    def map(self, fn: Callable[[Any], Any], items: list[Any]) -> list[Any]:
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            return list(pool.map(fn, items))


class OptimizationProblem:
    """Case + simulator + objective, bound into one scored function of ``x``.

    Args:
        case: Anything satisfying :class:`CaseLike`.
        simulator: A :class:`~runsim.simulators.base.Simulator`, or its name.
        objective: Scores a :class:`SummaryData`. Higher is better.
        output_dir: Root for the per-evaluation decks and simulator output.
        spec: Control spec. Defaults to ``case.control_spec(**case_options)``.
        case_options: Passed to ``control_spec`` and ``apply_controls`` -- the
            schedule length, the Johansen model name, and so on.
        retries: Extra attempts for a failed simulation, each in a fresh
            directory. Container starts are occasionally flaky under sustained
            load, and one bad launch should not end a search that has already
            spent an hour. A genuinely infeasible control vector just fails
            again, costing one extra run.
        extra_objectives: Further objectives scored on every evaluation and
            recorded in ``Evaluation.values``, without affecting the search.
            Multi-objective backends read these; single-objective runs can use
            them to watch a constraint or a secondary metric.
        failure_value: Returned when a simulation fails, so a search does not
            abort on one bad candidate. ``-inf`` steers every optimizer away.
        keep_runs: Keep each evaluation's output directory. Off by default:
            an ensemble search writes a lot of restart files.
        runner: How :meth:`evaluate_many` runs a batch: :class:`SerialRunner` (the default) or
        :class:`ThreadRunner`, or anything with a
            ``map(fn, items)`` that keeps the order of ``items``.
        objective_context: Keyword arguments passed to every objective call, for example
        ``start_date`` (the run's start date, which misfit
            terms need to place observed dates on the simulation's day axis).
        cache: An :class:`~runsim.optimize.checkpoint.EvaluationCache`. A control vector it already
        holds is answered from it without simulating
            (``message="from checkpoint"``), and every new evaluation is appended to it as it
            finishes, so a search can be stopped and resumed.
        max_minutes: A wall-clock budget for the whole search, in minutes. Once
            it is spent no further evaluation is **started** (except the first,
            which is the baseline the result is measured against): the backend keeps
            asking, each answer costs nothing, and the search ends with the best
            of what did run. ``None`` (the default) is no limit -- a budget
            nobody asked for truncates a sweep and then reports the best of the
            truncated run as though it were the answer. A cached control vector
            is still served after the deadline, because answering from the
            checkpoint is not starting an evaluation.
        keep_summaries: Hold each evaluation's time series in memory. On by
            default -- scoring has already loaded it, so this costs no extra
            work, and without it a finished search cannot be saved or replotted
            without re-simulating. Turn it off for a search long enough that
            the accumulated series matter (roughly a few hundred kB each).
    """

    def __init__(
        self,
        case: CaseLike,
        simulator: Any,
        objective: Objective,
        *,
        output_dir: str | Path,
        spec: ControlSpec | None = None,
        case_options: dict[str, Any] | None = None,
        extra_objectives: list[Objective] | None = None,
        retries: int = 1,
        failure_value: float = -np.inf,
        keep_runs: bool = False,
        keep_summaries: bool = True,
        objective_context: dict[str, Any] | None = None,
        runner: BatchRunner | None = None,
        cache: Any | None = None,
        max_minutes: float | None = None,
    ):
        self.max_minutes = None if max_minutes is None else float(max_minutes)
        #: When the wall-clock budget runs out, on the monotonic clock. The clock
        #: starts here rather than at the first evaluation: `run_setup` builds the
        #: problem and solves it immediately, and a budget that starts when the
        #: search does cannot be reasoned about from outside.
        self._deadline = (
            None if self.max_minutes is None else time.monotonic() + self.max_minutes * 60.0
        )
        #: How many evaluations were skipped because the budget was spent.
        self.skipped = 0
        #: Set once the budget stops the search, for the result's message.
        self.stopped_reason = ""

        # A case that cannot run on this simulator says so (SPE11-A's deck is OPM Flow's).
        # Asked before the simulator is built, and of its id before its name, as
        # `_simulator_options` asks.
        sim_name = (
            simulator
            if isinstance(simulator, str)
            else getattr(simulator, "id", "") or getattr(simulator, "name", "")
        )
        refuses = getattr(case, "unsupported_reason", None)
        refused = refuses(sim_name) if refuses is not None and sim_name else ""
        if refused:
            raise ValueError(refused)

        if isinstance(simulator, str):
            from runsim.simulators import make_simulator

            # An optimization runs the simulator hundreds of times; its progress
            # output would bury everything else.
            extra = {"quiet": True} if "jutul" in simulator.lower() else {}
            simulator = make_simulator(simulator, **extra)

        self.case = case
        self.simulator = simulator
        self.objective = objective
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.case_options = dict(case_options or {})
        self.spec = spec or case.control_spec(**self.case_options)
        self.extra_objectives = list(extra_objectives or [])
        self.retries = max(0, int(retries))
        self.failure_value = failure_value
        self.keep_runs = keep_runs
        self.keep_summaries = keep_summaries
        self.objective_context = dict(objective_context or {})
        self.runner: BatchRunner = runner or SerialRunner()
        self.cache = cache
        self._lock = threading.Lock()
        self._counter = 0

        self.history: list[Evaluation] = []
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ── Core ─────────────────────────────────────────────────────────────

    def _take_index(self) -> int:
        """The next evaluation number: unique even when candidates start at the same moment."""
        with self._lock:
            self._counter = max(self._counter, len(self.history))
            index = self._counter
            self._counter += 1
            return index

    def _context_for(self, run: Any) -> dict[str, Any]:
        """The keyword arguments every objective call receives for this run.

        ``objective_context`` as given, plus ``fields``: a
        :class:`~runsim.io.fields.FieldReader` for this run's output, so a term
        that needs per-cell state can have it.

        A summary says what the wells did. Some measures need what every cell
        did -- where a CO2 plume is, how much of it is mobile or dissolved. SPE11
        is the sharp case: only its observation-point pressure is a summary
        vector. ``Term.value`` already takes ``**context``, so this needs no
        change to the term interface, and a term that does not want it ignores it.

        Constructing the reader touches no files; it holds paths. A run with no
        restart file (``RPTRST`` is off by default, because a search would
        multiply it by every candidate) therefore costs nothing here and raises
        only if a term actually asks for a field.
        """
        context = dict(self.objective_context)
        if "fields" not in context:
            from runsim.io.fields import FieldReader

            try:
                context["fields"] = FieldReader(run.output_dir, run.deck.stem)
            except (OSError, AttributeError):
                context["fields"] = None
        return context

    def evaluate(self, controls: np.ndarray, *, label: str | None = None) -> Evaluation:
        """Build the deck for ``controls``, run it, and score the result.

        Retries a failed simulation up to :attr:`retries` times before giving
        up; only the final attempt is recorded in :attr:`history`.
        """
        return self._evaluate_indexed(controls, label, self._take_index())

    def _evaluate_indexed(self, controls: np.ndarray, label: str | None, index: int) -> Evaluation:
        cached = self.cache.lookup(controls) if self.cache is not None else None
        if cached is not None:
            evaluation = Evaluation(
                index=index,
                controls=np.asarray(controls, dtype=float),
                value=cached["value"],
                ok=True,
                wall_time=0.0,
                message="from checkpoint",
                values=dict(cached.get("values", {})),
                terms=dict(cached.get("terms", {})),
            )
            with self._lock:
                self.history.append(evaluation)
                self.history.sort(key=lambda e: e.index)
            return evaluation
        # The baseline always runs, whatever the clock says: it is what the
        # result is measured against, and a search that reported -inf because
        # its budget was spent before it started would be the -inf bug
        # again, in a different hat.
        if self.out_of_time and self.n_evaluations >= 1:
            return self._not_started(controls, index)
        for attempt in range(self.retries + 1):
            evaluation = self._evaluate_once(controls, label=label, attempt=attempt, index=index)
            if evaluation.ok or attempt == self.retries:
                break
            if evaluation.failure in DETERMINISTIC_FAILURES:
                # The same controls fail the same way: another run only costs time.
                break
            print(
                f"[runsim] retrying evaluation after: {evaluation.message[:160]}",
                flush=True,
            )
        if self.cache is not None:
            self.cache.add(evaluation)
        with self._lock:
            self.history.append(evaluation)
            self.history.sort(
                key=lambda e: e.index
            )  # candidates may finish out of order; the record stays in submission order
        return evaluation

    def _evaluate_once(
        self, controls: np.ndarray, *, label: str | None, index: int, attempt: int = 0
    ) -> Evaluation:
        """One attempt: write the deck, run it, score it. The caller records it."""
        controls = np.asarray(controls, dtype=float)
        # No evaluation may ever reuse a directory. Deleting and recreating one
        # leaves podman's virtiofs view stale and the next container fails to
        # start with "statfs ...: no such file or directory". The counter alone
        # is not enough: PET runs ensemble members in forked child processes,
        # which all inherit the same history length and would collide. The
        # random token makes the name unique regardless of process.
        token = uuid.uuid4().hex[:6]
        suffix = f"-retry{attempt}" if attempt else ""
        label = (
            f"{index:04d}-{label}-{token}{suffix}" if label else f"eval{index:04d}-{token}{suffix}"
        )
        run_dir = self.output_dir / label
        run_dir.mkdir(parents=True, exist_ok=True)

        start = time.perf_counter()
        try:
            deck = self.case.apply_controls(controls, output_dir=run_dir, **self.case_options)
            run = self.simulator.simulate(
                deck,
                run_dir / "out",
                case_name=f"{self.case.name}:{label}",
                **self._simulator_options(),
            )
        except Exception as exc:  # noqa: BLE001 -- a bad candidate is data, not a crash
            evaluation = Evaluation(
                index=index,
                controls=controls,
                value=self.failure_value,
                ok=False,
                wall_time=time.perf_counter() - start,
                message=f"{type(exc).__name__}: {exc}",
            )
            if not self.keep_runs:
                shutil.rmtree(run_dir, ignore_errors=True)
            return evaluation

        values: dict[str, float] = {}
        terms: dict[str, float] = {}
        summary: SummaryData | None = None
        if run.ok:
            try:
                summary = run.summary()
                context = self._context_for(run)
                value = float(self.objective(summary, **context))
                values[self.objective.name] = value
                for extra in self.extra_objectives:
                    values[extra.name] = float(extra(summary, **context))
                breakdown = getattr(self.objective, "breakdown", None)
                if breakdown is not None:
                    # An older objective's breakdown takes no context: tell that from a TypeError
                    # raised inside one that does, which must not be called a second time.
                    takes_context = _accepts_context(breakdown)
                    terms = dict(
                        breakdown(summary, **context) if takes_context else breakdown(summary)
                    )
                if not math.isfinite(value):
                    bad_terms = [k for k, v in terms.items() if not math.isfinite(v)]
                    reason = "NaN" if math.isnan(value) else "not finite"
                    value, ok = self.failure_value, False
                    message = f"objective is {reason}" + (
                        f" ({', '.join(bad_terms)})" if bad_terms else ""
                    )
                else:
                    ok = True
                    notes = getattr(self.objective, "notes", None)
                    message = "; ".join(notes(summary, **context)) if notes is not None else ""
            except Exception as exc:  # noqa: BLE001
                value, ok, message = self.failure_value, False, f"objective: {exc}"
        else:
            value, ok, message = self.failure_value, False, run.message

        evaluation = Evaluation(
            failure="" if run.ok else str((run.extra or {}).get("failure", "")),
            index=index,
            controls=controls,
            value=value,
            ok=ok,
            wall_time=time.perf_counter() - start,
            run=run if self.keep_runs else None,
            message=message,
            values=values,
            summary=summary if self.keep_summaries else None,
            terms=terms,
        )

        if not self.keep_runs:
            shutil.rmtree(run_dir, ignore_errors=True)
        return evaluation

    def _simulator_options(self) -> dict[str, Any]:
        """What the case needs from this simulator, as ``simulate`` keywords: the benchmark flags
        a case such as SPE11-A cannot converge without (see ``Case.simulator_options``)."""
        options = getattr(self.case, "simulator_options", None)
        if options is None:
            return {}
        name = getattr(self.simulator, "id", "") or getattr(self.simulator, "name", "")
        return dict(options(str(name)))

    def evaluate_value(self, controls: np.ndarray) -> float:
        """:meth:`evaluate` reduced to its objective value."""
        return self.evaluate(controls).value

    def evaluate_many(self, batch: np.ndarray, *, prefix: str = "batch") -> list[Evaluation]:
        """Score a batch of candidates, one row per candidate, through the problem's runner.

        The numbers are taken in row order before anything starts, so the history is numbered by
        submission whatever order the runner finishes in."""
        items = [
            (self._take_index(), np.asarray(row, dtype=float)) for row in np.atleast_2d(batch)
        ]
        return self.runner.map(
            lambda item: self._evaluate_indexed(item[1], prefix, item[0]), items
        )

    # ── Reporting ────────────────────────────────────────────────────────

    @property
    def objective_names(self) -> list[str]:
        """Primary objective first, then any secondary ones."""
        return [self.objective.name] + [o.name for o in self.extra_objectives]

    @property
    def n_evaluations(self) -> int:
        return len(self.history)

    @property
    def simulation_time(self) -> float:
        """Total wall-clock spent inside simulations."""
        return sum(e.wall_time for e in self.history)

    @property
    def out_of_time(self) -> bool:
        """Whether the wall-clock budget is spent. Always False without one."""
        return self._deadline is not None and time.monotonic() >= self._deadline

    @property
    def seconds_left(self) -> float:
        """Wall clock left in the budget; ``inf`` without one, never negative."""
        if self._deadline is None:
            return float("inf")
        return max(0.0, self._deadline - time.monotonic())

    def _not_started(self, controls: np.ndarray, index: int) -> Evaluation:
        """The answer for a candidate the budget will not pay for.

        Not recorded in :attr:`history`, because nothing was evaluated:
        ``n_evaluations`` stays the number of simulations run, and
        :meth:`best` stays the best of them. The count and the reason are kept
        instead, and :meth:`Optimizer._finish` puts the reason on the result.
        """
        with self._lock:
            self.skipped += 1
            if not self.stopped_reason:
                self.stopped_reason = (
                    f"the wall-clock budget of {self.max_minutes:g} minutes was spent; "
                    "no further evaluation was started"
                )
        return Evaluation(
            index=index,
            controls=np.asarray(controls, dtype=float),
            value=self.failure_value,
            ok=False,
            wall_time=0.0,
            message="not started: the wall-clock budget was spent",
        )

    def best(self) -> Evaluation | None:
        """The highest-scoring successful evaluation so far."""
        successful = [e for e in self.history if e.ok]
        return max(successful, key=lambda e: e.value) if successful else None

    def baseline(self) -> Evaluation:
        """Score the base case from the control spec."""
        return self.evaluate(self.spec.initial, label="baseline")

    def __repr__(self) -> str:
        return (
            f"OptimizationProblem(case={self.case.name!r}, "
            f"simulator={getattr(self.simulator, 'name', self.simulator)!r}, "
            f"objective={self.objective.name!r}, controls={self.spec.size})"
        )


# ── What comes back ──────────────────────────────────────────────────────


@dataclass
class OptimizationResult:
    """The outcome of a search."""

    optimizer: str
    case: str
    simulator: str
    objective: str
    best_controls: np.ndarray
    best_value: float
    baseline_value: float
    n_evaluations: int
    wall_time: float
    simulation_time: float
    history: list[tuple[int, float]] = field(default_factory=list)
    converged: bool = False
    message: str = ""
    spec: ControlSpec | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def improvement(self) -> float:
        """Gain over the base case, as a fraction."""
        if not np.isfinite(self.baseline_value) or self.baseline_value == 0:
            return float("nan")
        return (self.best_value - self.baseline_value) / abs(self.baseline_value)

    def summary_text(self) -> str:
        lines = [
            f"{self.optimizer} / {self.case} / {self.simulator}",
            f"  objective        {self.objective}",
            f"  baseline         {self.baseline_value:.6g}",
            f"  best             {self.best_value:.6g}",
            f"  improvement      {100 * self.improvement:+.2f}%",
            f"  evaluations      {self.n_evaluations}",
            f"  wall-clock       {self.wall_time:.1f}s "
            f"({self.simulation_time:.1f}s in simulation)",
        ]
        if self.message:
            lines.append(f"  note             {self.message}")
        if self.spec is not None:
            lines += ["", self.spec.describe(self.best_controls)]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"OptimizationResult({self.optimizer}: {self.baseline_value:.4g} -> "
            f"{self.best_value:.4g}, {100 * self.improvement:+.1f}%, "
            f"{self.n_evaluations} evals)"
        )


class Optimizer(ABC):
    """Searches a :class:`OptimizationProblem`'s control space.

    Subclasses implement :meth:`solve`. They are handed a problem and return an
    :class:`OptimizationResult`; how they get there -- ensemble gradients,
    adjoints, a genetic algorithm -- is entirely theirs.
    """

    #: Name reported in results.
    name: str = "optimizer"

    @abstractmethod
    def solve(
        self,
        problem: OptimizationProblem,
        x0: np.ndarray | None = None,
        *,
        callback: Callable[[int, float, np.ndarray], None] | None = None,
    ) -> OptimizationResult: ...

    # ── Helpers for subclasses ───────────────────────────────────────────

    @staticmethod
    def _finish(
        problem: OptimizationProblem,
        *,
        optimizer: str,
        baseline_value: float,
        history: list[tuple[int, float]],
        wall_time: float,
        converged: bool = False,
        message: str = "",
        extra: dict[str, Any] | None = None,
        best_controls: np.ndarray | None = None,
        best_value: float | None = None,
    ) -> OptimizationResult:
        """Assemble a result from the problem's own evaluation history."""
        best = problem.best()
        if problem.stopped_reason:
            # Every backend goes through here, so the stop is reported once and
            # for all of them rather than in eight places.
            message = f"{message}; {problem.stopped_reason}" if message else problem.stopped_reason
            extra = {**(extra or {}), "skipped_evaluations": problem.skipped}
        if best_controls is None:
            best_controls = best.controls if best else problem.spec.initial
        if best_value is None:
            best_value = best.value if best else float("-inf")

        return OptimizationResult(
            optimizer=optimizer,
            case=problem.case.name,
            simulator=getattr(problem.simulator, "name", str(problem.simulator)),
            objective=problem.objective.name,
            best_controls=np.asarray(best_controls, dtype=float),
            best_value=float(best_value),
            baseline_value=float(baseline_value),
            n_evaluations=problem.n_evaluations,
            wall_time=wall_time,
            simulation_time=problem.simulation_time,
            history=history,
            converged=converged,
            message=message,
            spec=problem.spec,
            extra=extra or {},
        )
