"""Run a declarative :class:`~runsim.optimize.setup.OptimizationSetup`.

:class:`OptimizationSetup` describes a whole job as plain data -- which deck,
what to vary, how to score it, which search -- and ``validate()`` says what is
missing. What it could not do was *run*: :func:`runsim.optimize.optimize` needs a
``CaseLike``, an object with ``control_spec`` and ``apply_controls``, and the
built-in cases are Python classes. A setup names a **deck**, so a web form or an
agent had nothing to hand it.

:class:`DeckCase` is that missing object. It turns a
:class:`~runsim.optimize.parameters.ParameterSet` into a ``ControlSpec`` (which
``ParameterSet`` already knew how to do) and writes each candidate's deck by
editing the text of the original (which ``runsim_adapters.optimize_edit``
already knew how to do). :func:`run_setup` then assembles the problem and solves
it, so a setup that arrives as JSON can be run.

The deck editing lives in ``runsim-adapters``, a separate distribution, and is
imported only when a deck is actually written: ``runsim.optimize`` keeps working
without it, and asking for one raises with the install line.
"""

from __future__ import annotations

import datetime
import threading
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from runsim.optimize.base import ControlSpec, OptimizationResult
from runsim.optimize.parameters import ParameterSet

if TYPE_CHECKING:  # pragma: no cover
    from runsim.optimize.setup import OptimizationSetup

__all__ = ["DeckCase", "run_setup"]

#: Sentinel: ``None`` is a real answer ("the deck's START could not be read"),
#: so it cannot double as "not looked yet".
_UNREAD = object()


def _editor():
    """``runsim_adapters.optimize_edit``, or a refusal naming the install line."""
    try:
        from runsim_adapters import optimize_edit
    except ImportError:
        raise ImportError(
            "editing a deck needs runsim-adapters: pip install 'runsim[adapters]'"
        ) from None
    return optimize_edit


class DeckCase:
    """A :class:`~runsim.optimize.base.CaseLike` over a deck and a parameter set.

    Satisfies the protocol structurally -- ``name``, ``control_spec`` and
    ``apply_controls`` -- so every optimiser and :class:`OptimizationProblem`
    take it with no change.

    Args:
        deck: The base deck the parameters act on. Never modified.
        parameters: What to vary. ``rate`` parameters need
            ``target = {"well": ..., "period": n}``; ``multiplier`` parameters
            need ``target = {"prop": ..., "mode": ...}`` with either
            ``region_keyword``/``region_id`` or ``k_range``.
        name: A label, used in results and output paths.
        can_read: Passed to the editor, to decide which INCLUDEs to follow.

    Raises:
        FileNotFoundError: If ``deck`` does not exist -- checked now rather than
            once per candidate.
        ValueError: If a parameter's ``target`` does not name what its kind needs.
    """

    def __init__(
        self,
        deck: str | Path,
        parameters: ParameterSet,
        *,
        name: str = "deck",
        can_read: Any = None,
    ):
        self.deck = Path(deck).expanduser()
        if not self.deck.is_file():
            raise FileNotFoundError(f"no deck at {self.deck}")
        self.parameters = parameters
        self.name = name
        self.can_read = can_read
        self._periods: list[Any] | None = None
        self._start_date: Any = _UNREAD
        self._regions: Any = None
        # Per-candidate, so per *thread*: `apply_controls` runs once per candidate
        # and a ThreadRunner with concurrency > 1 runs several at once on this one
        # shared case. Plain attributes meant the notes a caller read could belong
        # to another candidate's deck. Thread-local keeps each thread's own.
        self._local = threading.local()
        #: Why :meth:`start_date` is ``None``, when it is. Empty while it has not
        #: been asked for, or when the deck's START was read.
        self.start_date_problem = ""

        for parameter in parameters.params:
            _check_target(parameter)

    @property
    def notes(self) -> list[str]:
        """What the editor said about the candidate **this thread** last wrote.

        Empty in a thread that has written none. Empty rather than another
        candidate's notes: a plain attribute is shared, and at
        ``concurrency > 1`` that is what it returned.

        This is only right while every reader reads on the thread that wrote.
        Nothing outside this module reads it today (the tests aside), and a
        reader that wanted the notes of a candidate *another* thread wrote would
        need them keyed by the deck that was written, not kept here.
        """
        return getattr(self._local, "notes", [])

    @notes.setter
    def notes(self, value: list[str]) -> None:
        self._local.notes = list(value)

    @property
    def inline_notes(self) -> list[str]:
        """What inlining the schedule said, for the candidate this thread wrote."""
        return getattr(self._local, "inline_notes", [])

    @inline_notes.setter
    def inline_notes(self, value: list[str]) -> None:
        self._local.inline_notes = list(value)

    # ── the CaseLike protocol ────────────────────────────────────────────────

    def control_spec(self, **_options: Any) -> ControlSpec:
        """The box the optimisers search, from the parameter set."""
        return self.parameters.to_control_spec()

    def apply_controls(
        self, controls: np.ndarray, *, output_dir: str | Path, **_options: Any
    ) -> Path:
        """Write a deck for one candidate into ``output_dir`` and return its path.

        The original is read, edited as text and written out under the same file
        name. Its ``INCLUDE`` names are rewritten to absolute paths first: the
        copy lives in a different directory and could not otherwise resolve a
        relative one.
        """
        editor = _editor()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        values = self.parameters.physical(np.asarray(controls, dtype=float))
        text = self._base_text(editor)
        notes: list[str] = []

        rates = {
            (p.target["well"], int(p.target.get("period", 0))): values[p.id]
            for p in self.parameters.params
            if p.kind == "rate"
        }
        if rates:
            n_periods = 1 + max(period for _, period in rates)
            text, said = editor.apply_rates(text, self._period_list(editor, n_periods), rates)
            notes += said

        edits = [
            editor.MultiplierEdit(
                prop=p.target["prop"],
                region_keyword=p.target.get("region_keyword"),
                region_id=p.target.get("region_id"),
                k_range=tuple(p.target["k_range"]) if p.target.get("k_range") else None,
                mode=p.target.get("mode", "multiply"),
                value=values[p.id],
            )
            for p in self.parameters.params
            if p.kind == "multiplier"
        ]
        if edits:
            text, said = editor.apply_multipliers(
                text, edits, region_arrays=self._region_arrays(editor, edits)
            )
            notes += said

        self.notes = notes
        path = out / self.deck.name
        path.write_text(text)
        return path

    # ── read once, reuse for every candidate ─────────────────────────────────

    def _base_text(self, editor: Any) -> str:  # noqa: D401
        """The original deck's text, ready to be edited and written elsewhere.

        The schedule is inlined when any rate is varied: ``apply_rates`` edits
        only the main file, so a ``WCONINJE`` sitting in an INCLUDE would
        otherwise be left untouched and the candidate would silently be the
        base case.
        """
        from runsim.io.grdecl import absolutise_includes

        if any(p.kind == "rate" for p in self.parameters.params):
            text, said = editor.inline_schedule_includes(self.deck, can_read=self.can_read)
            # An INCLUDE that could not be read is reported, not swallowed: it may
            # be the one holding the WCONINJE this candidate was meant to change.
            self.inline_notes = said
        else:
            text = self.deck.read_text(errors="replace")
            self.inline_notes = []
        return absolutise_includes(text, self.deck.parent)

    def _period_list(self, editor: Any, n: int) -> list[Any]:
        if self._periods is None or len(self._periods) < n:
            self._periods = editor.periods(self.deck, n, can_read=self.can_read)
        return self._periods

    def _region_arrays(self, editor: Any, edits: list[Any]) -> Any:
        if not any(e.region_keyword for e in edits):
            return None
        if self._regions is None:
            self._regions = editor.read_region_arrays(self.deck, can_read=self.can_read)
        return self._regions

    def start_date(self) -> datetime.date | None:
        """The deck's ``START`` date, or ``None`` when it cannot be read.

        A misfit term needs this: observed data is dated, and mapping a date onto
        a day of the run is impossible without it. The first call reads the deck and
        its INCLUDE files from disk; the answer is cached, since it is the same for
        every candidate. When it is ``None``, ``start_date_problem`` says why.
        """
        if self._start_date is _UNREAD:
            self._start_date = self._read_start_date()
        return self._start_date

    def _read_start_date(self) -> datetime.date | None:
        """The deck's ``START`` as a date, or ``None`` with the reason recorded.

        Only the failures that are really the *deck's* are tolerated: a file or
        include that cannot be read, a deck the parser refuses (the adapter's
        ``DeckError`` is a ``ValueError``), and a ``START`` that is absent or not
        a date. A bare ``except Exception`` also swallowed an ``ImportError`` from
        the editor and any bug in this file, reporting both as "this deck has no
        START" -- and a missing start date is what made a history match return
        ``-inf``, so that is the last thing to hide.
        """
        editor = _editor()  # an editor that cannot be imported is a packaging bug
        try:
            info = editor.deck_info(self.deck, can_read=self.can_read)
        except (OSError, ValueError) as exc:
            # OSError: the file or an include could not be read. ValueError
            # covers the adapter's own `DeckError`, which subclasses it: a deck
            # with no schedule, no START, or one this parser will not accept.
            self.start_date_problem = f"the deck's START could not be read: {exc}"
            return None

        raw = getattr(info, "start_date", None)
        if not raw:
            self.start_date_problem = "the deck declares no START"
            return None
        try:
            return datetime.date.fromisoformat(str(raw))
        except (TypeError, ValueError) as exc:
            self.start_date_problem = f"START is not a date this can read ({raw!r}): {exc}"
            return None

    def __repr__(self) -> str:
        return (
            f"DeckCase(name={self.name!r}, deck={self.deck.name!r}, "
            f"n={len(self.parameters.params)})"
        )


def _check_target(parameter: Any) -> None:
    """Refuse a target that cannot be acted on, naming the parameter and the field."""
    target = parameter.target
    if parameter.kind == "rate":
        if not target.get("well"):
            raise ValueError(f"{parameter.id}: a rate parameter needs target['well']")
    elif parameter.kind == "multiplier":
        if not target.get("prop"):
            raise ValueError(f"{parameter.id}: a multiplier parameter needs target['prop']")
        if not target.get("k_range") and target.get("region_keyword") is None:
            raise ValueError(
                f"{parameter.id}: a multiplier needs either target['k_range'] or "
                "target['region_keyword'] with target['region_id']"
            )


def run_setup(
    setup: OptimizationSetup,
    *,
    output_dir: str | Path,
    simulator: Any = None,
    keep_runs: bool = False,
    cache: Any = None,
    objective_context: dict[str, Any] | None = None,
) -> OptimizationResult:
    """Build and solve the job a setup describes.

    Args:
        setup: A validated :class:`OptimizationSetup`. ``validate()`` is called
            here too: an invalid setup is refused rather than run and failed.
        output_dir: Root for per-candidate decks and simulator output.
        simulator: Anything with ``simulate(deck, out) -> RunResult``, used
            instead of the name in ``setup.simulator``. This is the seam for a
            host that runs simulations elsewhere (an HTTP job, say), so a setup
            written by a web form can be solved by a simulator runsim knows
            nothing about.
        keep_runs: Keep every candidate's simulator output.
        cache: An :class:`~runsim.optimize.checkpoint.EvaluationCache`, to resume.
        objective_context: Extra context passed to every objective term.

    Returns:
        The optimiser's :class:`OptimizationResult`.

    Raises:
        ValueError: If the setup does not validate; the message lists every problem.
    """
    from runsim.optimize import make_optimizer
    from runsim.optimize.base import OptimizationProblem, SerialRunner, ThreadRunner

    problems = setup.validate()
    if problems:
        raise ValueError("the setup does not validate: " + "; ".join(problems))

    case = DeckCase(setup.deck, setup.parameters, name=setup.name)

    context = dict(objective_context or {})
    # A misfit term cannot map a dated observation onto a day of the run without
    # the deck's START. Nothing was supplying it, so a history match validated,
    # ran, and reported -inf: every evaluation failed on a missing context key and
    # the failure never reached the caller.
    if "start_date" not in context and case.start_date() is not None:
        context["start_date"] = case.start_date()

    runner = SerialRunner() if setup.concurrency <= 1 else ThreadRunner(setup.concurrency)
    problem = OptimizationProblem(
        case,
        setup.simulator if simulator is None else simulator,
        setup.objective,
        output_dir=output_dir,
        spec=case.control_spec(),
        keep_runs=keep_runs,
        objective_context=context,
        runner=runner,
        cache=cache,
        # The setup's wall clock, if it set one. There is no default: see
        # `OptimizationSetup.budget`.
        max_minutes=setup.budget.get("max_minutes"),
    )

    name = str(setup.optimiser.get("name") or "ensemble")
    options = dict(setup.optimiser.get("options") or {})
    # Which names *this* function supplied: only those may be dropped silently
    # further down, and only those are the setup's budget rather than the
    # caller's explicit request.
    added: set[str] = set()
    if "max_evaluations" not in options:
        options["max_evaluations"] = int(setup.budget.get("max_evaluations", 100))
        added.add("max_evaluations")
    if setup.seed is not None and "seed" not in options:
        options["seed"] = setup.seed
        added.add("seed")

    accepted, dropped = _accepted(name, options, added=added)
    if dropped:
        # Said out loud, because both of these change what the run means: an
        # unenforced budget is not the budget that was asked for, and an unseeded
        # search is not reproducible.
        consequences = {
            "max_evaluations": "its evaluation budget is not enforced by the backend",
            "seed": "the search is not seeded and the run is not reproducible",
        }
        why = "; ".join(
            consequences[dropped_name] for dropped_name in dropped if dropped_name in consequences
        )
        warnings.warn(
            f"the {name!r} optimiser does not take "
            + ", ".join(dropped)
            + (f", so {why}" if why else ""),
            stacklevel=2,
        )

    result = make_optimizer(name, **accepted).solve(problem)
    if dropped:
        # On the result as well as in the warning: a caller reading the record
        # afterwards should see that the budget it set was not honoured.
        result.extra.setdefault("dropped_options", dropped)

    # An optimisation in which every single evaluation failed is not an answer.
    # It used to be returned as one, with best_value = -inf: the search "finished"
    # and the reason sat only in the per-evaluation messages.
    if problem.history and not any(evaluation.ok for evaluation in problem.history):
        reasons = {e.message for e in problem.history if e.message}
        raise RuntimeError(
            f"every one of the {len(problem.history)} evaluations failed, so there is no "
            "result: " + ("; ".join(sorted(reasons)[:3]) or "no reason was recorded")
        )
    return result


def _accepted(
    backend: str, options: dict[str, Any], *, added: set[str] | None = None
) -> tuple[dict[str, Any], list[str]]:
    """``options`` the backend's constructor can take, and the names dropped to get there.

    The backends do not share a constructor: ``scipy`` takes ``max_evaluations``
    but not ``seed``, ``ensemble`` the other way round, ``pet`` neither, and the
    ask/tell backends take both -- inherited from ``AskTellOptimizer``, so the
    subclass's own signature does not show it. A budget the backend cannot take
    should not fail a run that never asked for it, so such a name is dropped --
    and **returned**, because dropping it silently hid that the budget was
    ignored. The docstring used to claim it was reported; nothing reported it.

    Only names in ``added`` -- the ones :func:`run_setup` supplied itself -- are
    ever dropped. One the caller set explicitly is kept and its ``TypeError``
    raised: an option asked for by name and quietly discarded is worse than a
    refusal.
    """
    from runsim.optimize import make_optimizer

    droppable = set(added or ())
    kept = dict(options)
    dropped: list[str] = []
    for _ in range(len(droppable) + 1):
        try:
            make_optimizer(backend, **kept)
        except TypeError as exc:
            culprit = next((name for name in droppable if name in kept and name in str(exc)), None)
            if culprit is None:
                raise
            kept.pop(culprit)
            dropped.append(culprit)
        else:
            break
    return kept, sorted(dropped)
