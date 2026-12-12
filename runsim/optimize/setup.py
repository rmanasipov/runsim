"""One optimization or history-matching job, written down as plain data.

An :class:`OptimizationSetup` holds everything a client (a web form, an assistant, a script)
decides: which deck and simulator, what to vary, how to score a run, which search to use and for
how long. It reads and writes plain JSON, so it can be stored, sent over HTTP and rebuilt, and
:meth:`~OptimizationSetup.validate` says in words what is missing before anything is simulated.

The fields, the objective terms, the searches and the checkpoint are described for a reader in
``docs/optimization-setup.md`` of the repository."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from runsim.optimize.observed import ObservedData
from runsim.optimize.parameters import ParameterSet
from runsim.optimize.terms import WeightedObjective

__all__ = ["OptimizationSetup"]

MODES = ("production", "history_match")


#: A file larger than this is hashed whole but not read again for nested ``INCLUDE`` records: the
#: bulk-data includes of a real field run to hundreds of MB and hold arrays, not further includes.
_SCAN_LIMIT_BYTES = 8 * 1024 * 1024

#: ``(path, size, mtime_ns) -> (sha256, nested includes)``: a file that has not changed is not read
#: again, however many times a setup's signature is asked for.
_FILE_CACHE: dict[tuple[str, int, int], tuple[str, tuple[Any, ...]]] = {}


def _resolved(deck: str) -> Any:
    from pathlib import Path

    return Path(deck).expanduser().resolve()


def _file_entry(path: Any) -> tuple[str, tuple[Any, ...]] | None:
    """The SHA-256 of a file and the includes it names, or ``None`` when it cannot be read."""
    import hashlib

    from runsim.io.grdecl import include_files

    try:
        info = path.stat()
        key = (str(path), info.st_size, info.st_mtime_ns)
        if key in _FILE_CACHE:
            return _FILE_CACHE[key]
        digest = hashlib.sha256()
        with path.open("rb") as handle:  # in chunks: an include can be hundreds of MB
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        nested = tuple(include_files(path)) if info.st_size <= _SCAN_LIMIT_BYTES else ()
    except OSError:
        return None
    _FILE_CACHE[key] = (digest.hexdigest(), nested)
    return _FILE_CACHE[key]


def _deck_digest(deck: str) -> str | None:
    """A hash of the deck's text and of every INCLUDE file it pulls in, followed through nested
    includes (not into a file over ``_SCAN_LIMIT_BYTES``, which is hashed but not scanned).
    ``None`` when the deck is not a readable file (a setup is validated, and its signature asked
    for, before the deck always exists); an include that cannot be read counts as its own value,
    so a file that appears later changes the digest. A relative path means the one it resolves to
    from the current directory."""
    import hashlib

    start = _resolved(deck)
    if not start.is_file():
        return None
    digest = hashlib.sha256()
    seen: set[Any] = set()
    pending = [start]
    while pending:
        path = pending.pop(0)
        if path in seen:
            continue
        seen.add(path)
        entry = _file_entry(path)
        digest.update(path.name.encode())
        if entry is None:
            digest.update(b"<unreadable>")
            continue
        digest.update(entry[0].encode())
        pending.extend(entry[1])
    return digest.hexdigest()[:16]


@dataclass
class OptimizationSetup:
    """What to vary, how to score it, and how to search.

    Attributes:
        name: A label for the job. mode: ``"production"`` (maximise value, usually NPV, by changing
        rates) or ``"history_match"`` (minimise the misfit to observed data by
            changing multipliers).
        simulator: Simulator name, as ``make_simulator`` takes it. deck: The base deck the
        parameters act on. parameters, objective, observed: See :class:`ParameterSet`,
        :class:`WeightedObjective` and :class:`ObservedData`. optimiser: ``{"name": <registry
        name>, "options": {...}}``. budget: ``{"max_evaluations": n}``, optionally with
        ``"max_minutes": m``
            -- a wall-clock budget. There is **no default** wall clock: a search
            given 60 minutes it never asked for is a search that stops in the
            middle of a sweep and reports the best of a truncated run as though
            it were the answer. ``max_minutes`` is honoured by
            :class:`~runsim.optimize.base.OptimizationProblem` for every
            backend, and backstopped by the job store.
        seed: For repeatable searches.
        concurrency: How many simulations run at once.
    """

    name: str
    mode: str
    simulator: str
    deck: str
    parameters: ParameterSet
    objective: WeightedObjective
    observed: ObservedData | None = None
    optimiser: dict[str, Any] = field(default_factory=lambda: {"name": "cma-es", "options": {}})
    budget: dict[str, float] = field(default_factory=lambda: {"max_evaluations": 100})
    seed: int | None = None
    concurrency: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "mode": self.mode,
            "simulator": self.simulator,
            "deck": self.deck,
            "parameters": self.parameters.to_dict(),
            "objective": self.objective.to_dict(),
            "observed": self.observed.to_dict() if self.observed is not None else None,
            "optimiser": {
                "name": self.optimiser.get("name"),
                "options": dict(self.optimiser.get("options") or {}),
            },
            "budget": dict(self.budget),
            "seed": self.seed,
            "concurrency": self.concurrency,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], allow_python: bool = False) -> OptimizationSetup:
        """Rebuild from :meth:`to_dict`. A setup with a Python term raises ``PermissionError``
        unless ``allow_python`` is set."""
        observed = ObservedData.from_dict(d["observed"]) if d.get("observed") is not None else None
        return cls(
            name=str(d["name"]),
            mode=str(d["mode"]),
            simulator=str(d["simulator"]),
            deck=str(d["deck"]),
            parameters=ParameterSet.from_dict(d.get("parameters") or {}),
            objective=WeightedObjective.from_dict(
                d.get("objective") or {}, observed=observed, allow_python=allow_python
            ),
            observed=observed,
            optimiser=dict(d.get("optimiser") or {"name": "cma-es", "options": {}}),
            budget=dict(d.get("budget") or {}),
            seed=d.get("seed"),
            concurrency=int(d.get("concurrency", 1)),
        )

    def signature(self) -> str:
        """The checkpoint signature of this setup: parameters and bounds, the objective with its
        observed data, the deck (its name and a digest of its text and INCLUDE files, so an
        edited deck does not reuse the old numbers), simulator and mode. The budget, seed and
        concurrency are left out, so a resume may change them."""
        from runsim.optimize.checkpoint import signature_of

        return signature_of(
            self.parameters.to_control_spec(),
            self.objective.to_dict(),
            deck=str(_resolved(self.deck)),
            deck_contents=_deck_digest(self.deck),
            simulator=self.simulator,
            mode=self.mode,
            parameters=self.parameters.to_dict(),
            observed=self.observed.to_dict() if self.observed is not None else None,
        )

    def validate(self) -> list[str]:
        """Everything wrong with the setup, each as a sentence a person can act on. Empty when it
        is ready to run."""
        from runsim.optimize import OPTIMIZERS

        problems: list[str] = []
        kinds = {term.kind for _, term in self.objective.terms if hasattr(term, "kind")}
        if self.mode not in MODES:
            problems.append(
                f"The mode must be 'production' or 'history_match', not {self.mode!r}."
            )
        if not self.parameters.params:
            problems.append("There are no parameters to vary; add at least one.")
        if self.mode == "history_match":
            if self.observed is None or not self.observed.rows:
                problems.append(
                    "A history match needs observed data to match; upload a table of observed "
                    "values."
                )
            else:
                known = set(self.observed.quantities)
                for _, term in self.objective.terms:
                    quantity = getattr(term, "quantity", None)
                    if term.kind == "misfit" and quantity and quantity.upper() not in known:
                        problems.append(
                            f"The term {term.id!r} compares {quantity}, but the observed data has "
                            f"no {quantity} "
                            f"(it has {', '.join(sorted(known)) or 'nothing'})."
                        )
            if "misfit" not in kinds:
                problems.append(
                    "A history match needs at least one misfit term, to say what is compared with "
                    "the observed data."
                )
        # What a production run needs is a *direction*, not a particular term. The rule
        # used to demand `kind == "npv"`, which refused every objective that says "more of
        # this is better" some other way -- and that includes runsim's own SPE11-A case,
        # whose `default_objective()` is a single region term with `sense="max"` and no NPV
        # anywhere. A rule the repository's own benchmark cannot satisfy is the rule that
        # is wrong. `score()` has always been sense-driven (`value if sense == "max" else
        # -value`), so reading the sense here is what the rest of the code already does.
        if self.mode == "production" and not any(
            getattr(term, "sense", None) == "max" for _, term in self.objective.terms
        ):
            problems.append(
                "A production optimisation needs at least one term that is maximised -- an "
                "NPV term, or any term whose sense is 'max', such as a formula where a "
                "higher value is better -- to say what the search is for."
            )
        name = self.optimiser.get("name")
        if name not in OPTIMIZERS:
            problems.append(
                f"The optimiser {name!r} is not one of the available ones: "
                f"{', '.join(OPTIMIZERS)}."
            )
        evaluations = self.budget.get("max_evaluations")
        if (
            isinstance(evaluations, bool)
            or not isinstance(evaluations, int | float)
            or evaluations < 2
        ):
            problems.append(
                "max_evaluations must be at least 2 (the baseline and one candidate), not "
                f"{evaluations!r}."
            )
        minutes = self.budget.get("max_minutes")
        if minutes is not None and (not isinstance(minutes, int | float) or minutes <= 0):
            problems.append(
                f"max_minutes must be a positive number of minutes, not {minutes!r}. "
                "Leave it out for no wall-clock limit."
            )
        if self.concurrency < 1:
            problems.append("concurrency must be at least 1.")
        return problems
