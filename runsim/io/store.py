"""Persisting optimization runs, so a notebook can load instead of re-simulate.

A single Norne CO2 optimization stage is an hour of simulation. Re-running it
because a sentence in a markdown cell changed is the wrong trade, so results are
written once and read back afterwards.

What is kept per run:

``result.json``
    The :class:`~runsim.optimize.base.OptimizationResult` -- controls, objective
    values, convergence history, timings, and the control spec.
``evaluations.csv``
    One row per candidate the search tried: its controls, every objective it was
    scored on, whether it succeeded, and how long it took.
``summaries/NNNN.npz``
    Every time series of each evaluation -- field, wells, groups, regions, blocks
    and the rest -- so response curves can be replotted, and a run scored again,
    without the simulator.

Typical use::

    store = RunStore(default_output_dir() / "runs-co2")
    if store.has("opm/stage-2-1"):
        result, history = store.load("opm/stage-2-1")
    else:
        result = make_optimizer("pymoo").solve(problem)
        store.save("opm/stage-2-1", result, problem)

Everything is plain JSON, CSV and npz -- readable without runsim, and diffable
enough to see what changed between two runs.
"""

from __future__ import annotations

import csv
import json
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from runsim.io.provenance import capture, compare_fingerprints, deck_fingerprint
from runsim.io.summary import SummaryData

if TYPE_CHECKING:  # pragma: no cover
    from runsim.optimize.base import OptimizationProblem, OptimizationResult

__all__ = ["RunStore", "StoredRun"]

#: Bumped when the layout changes, so an old directory is refused rather than
#: half-read into something that looks plausible.
FORMAT_VERSION = 1


class StoredRun:
    """A run read back from disk.

    Attributes:
        result: The optimization result, with its spec restored.
        evaluations: One dict per candidate, as written to ``evaluations.csv``.
        meta: When it was written, by what, and against which case.
    """

    def __init__(
        self, result: Any, evaluations: list[dict[str, Any]], meta: dict[str, Any], root: Path
    ):
        self.result = result
        self.evaluations = evaluations
        self.meta = meta
        self.root = root

    def summary(self, index: int) -> SummaryData:
        """The stored time series for one evaluation."""
        path = self.root / "summaries" / f"{index:04d}.npz"
        if not path.is_file():
            stored = sorted(p.stem for p in (self.root / "summaries").glob("*.npz"))
            raise FileNotFoundError(
                f"No stored summary for evaluation {index}. Saved: {stored[:8]}"
            )
        return _load_summary(path)

    def provenance(self) -> dict[str, Any]:
        """Code, environment and inputs that produced this run. Reads ``provenance.json``."""
        path = self.root / "provenance.json"
        return json.loads(path.read_text()) if path.is_file() else {}

    def deck(self) -> dict[str, Any]:
        """The stored deck text and the hashes of everything it included. Reads ``deck.json``."""
        path = self.root / "deck.json"
        return json.loads(path.read_text()) if path.is_file() else {}

    def reproduce(self, case: Any, controls: Any = None, *, output_dir: Any) -> list[str]:
        """Rebuild this run's deck and report how it differs from the stored one.

        This is what makes "reproducible" checkable rather than asserted. The
        case options and controls come from the store, so the only thing that
        can have moved is the code -- and if it has, the differences are listed
        instead of quietly producing another answer.

        Args:
            case: The case to rebuild with, e.g. ``get_case("norne-co2")``.
            controls: Which control vector. Defaults to the run's best.
            output_dir: Where to write the rebuilt deck.

        Returns:
            One line per difference; empty when the rebuild is identical.

        Raises:
            ValueError: When no deck was stored, so there is nothing to compare.
        """
        stored = self.deck()
        if not stored:
            raise ValueError(
                f"{self.meta.get('name')!r} has no stored deck to compare against. "
                "Runs saved before deck capture cannot be verified this way."
            )
        if controls is None:
            controls = self.result.best_controls
        options = dict(self.meta.get("case_options") or {})
        rebuilt = case.apply_controls(controls, output_dir=output_dir, **options)
        return compare_fingerprints(stored, deck_fingerprint(rebuilt))

    def summary_for(self, controls: Any) -> SummaryData:
        """The stored series for whichever evaluation used these controls.

        Matching on the vector rather than an index means a base case can be
        recovered without knowing where in the search it happened to land --
        an optimiser evaluates it first, last or not at all depending on the
        backend.

        Raises:
            ValueError: When nothing was evaluated close to ``controls``.
        """
        rows = [row for row in self.evaluations if row.get("ok")]
        spec = self.result.spec
        if not rows or spec is None:
            raise ValueError("This run stored no successful evaluations to match against.")

        wanted = np.asarray(controls, dtype=float).ravel()
        scale = max(float(np.max(np.abs(wanted))), 1.0)

        def distance(row: dict[str, Any]) -> float:
            stored = np.array([row.get(f"x::{name}", np.nan) for name in spec.names], dtype=float)
            return float(np.max(np.abs(stored - wanted)))

        closest = min(rows, key=distance)
        if distance(closest) > 1e-6 * scale:
            raise ValueError(
                f"No stored evaluation matches those controls "
                f"(closest differs by {distance(closest):.6g})."
            )
        return self.summary(int(closest["index"]))

    def best_summary(self) -> SummaryData:
        """The time series of the best evaluation. Loads it from disk and raises when no
        evaluation succeeded."""
        successful = [e for e in self.evaluations if e["ok"]]
        if not successful:
            raise ValueError("This run has no successful evaluations.")
        best = max(successful, key=lambda e: e["value"])
        return self.summary(int(best["index"]))

    def __repr__(self) -> str:
        return (
            f"StoredRun({self.meta.get('name')!r}: {len(self.evaluations)} evaluations, "
            f"best {self.result.best_value:.6g})"
        )


class RunStore:
    """A directory of saved optimization runs, addressed by name."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()

    def path(self, name: str) -> Path:
        """Where a run by this name lives. Names may contain ``/`` (``opm/stage-1``) but may not
        lead out of the store: a name that resolves outside the root raises ``ValueError``."""
        path = (self.root / name).resolve()
        if path == self.root or self.root not in path.parents:
            raise ValueError(f"run name {name!r} is not inside the store at {self.root}")
        return path

    def has(self, name: str) -> bool:
        """True when a complete run is stored under ``name``."""
        return (self.path(name) / "result.json").is_file()

    def names(self) -> list[str]:
        """Every stored run, as slash-separated names."""
        return sorted(str(p.parent.relative_to(self.root)) for p in self.root.rglob("result.json"))

    # ── Writing ──────────────────────────────────────────────────────────

    def save(
        self,
        name: str,
        result: OptimizationResult,
        problem: OptimizationProblem | None = None,
        *,
        summaries: bool = True,
        extra: dict[str, Any] | None = None,
        deck: str | Path | None = None,
    ) -> Path:
        """Write a finished run.

        Args:
            name: Where to file it, e.g. ``"opm/stage-2-1"``.
            result: What the optimizer returned.
            problem: The problem it solved. Supplies the per-evaluation history
                and the stored time series; without it only the result is kept.
            summaries: Store each evaluation's time series. These dominate the
                on-disk size, so a large sweep may want them off.
            extra: Anything else worth recording -- case options, budgets, the
                simulator build.
            deck: A representative generated deck. Its text and the hashes of
                its includes are stored, which is what lets
                :meth:`StoredRun.reproduce` verify a rebuild rather than
                assume it.
        """
        root = self.path(name)
        root.mkdir(parents=True, exist_ok=True)

        meta = {
            "format": FORMAT_VERSION,
            "name": name,
            "written": datetime.now(UTC).isoformat(timespec="seconds"),
            "case": result.case,
            "simulator": result.simulator,
            "objective": result.objective,
            "optimizer": result.optimizer,
        }
        if problem is not None:
            meta["case_options"] = _plain(problem.case_options)
        if extra:
            meta["extra"] = _plain(extra)
        (root / "meta.json").write_text(json.dumps(meta, indent=2))
        (root / "result.json").write_text(json.dumps(_result_to_dict(result), indent=2))

        simulator = getattr(problem, "simulator", None) if problem is not None else None
        (root / "provenance.json").write_text(json.dumps(capture(simulator), indent=2))
        if deck is not None and Path(deck).is_file():
            (root / "deck.json").write_text(json.dumps(deck_fingerprint(deck), indent=2))

        if problem is None:
            return root

        rows = _evaluation_rows(problem)
        if rows:
            with (root / "evaluations.csv").open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

        if summaries:
            folder = root / "summaries"
            folder.mkdir(exist_ok=True)
            for evaluation in problem.history:
                if not evaluation.ok:
                    continue
                # The attached series is there even when the output directory
                # was discarded, which is the usual case during a search.
                series = getattr(evaluation, "summary", None)
                if series is None and evaluation.run is not None:
                    series = evaluation.run.summary()
                if series is None:
                    continue
                try:
                    _save_summary(folder / f"{evaluation.index:04d}.npz", series)
                except Exception as exc:  # noqa: BLE001 -- a missing series is not fatal
                    print(f"[runsim] could not store summary {evaluation.index}: {exc}")
        return root

    def save_summary(
        self,
        name: str,
        summary: SummaryData,
        *,
        label: str = "summary",
        meta: dict[str, Any] | None = None,
    ) -> Path:
        """Store one standalone time series -- a base case or a sensitivity point.

        Not every simulation belongs to a search. A rate scan, a completion
        study, a base case: each is one run worth keeping, and keeping it with
        the settings that produced it is what makes it re-plottable later
        instead of a number in a terminal that scrolled away.

        Args:
            name: Where to file it, e.g. ``"rate-scan"``.
            summary: The run's time series.
            label: Distinguishes runs filed under the same name.
            meta: The settings that produced it -- rates, years, options.
        """
        root = self.path(name)
        root.mkdir(parents=True, exist_ok=True)
        path = root / f"{label}.npz"
        _save_summary(path, summary)
        if meta is not None:
            index_path = root / "index.json"
            index = json.loads(index_path.read_text()) if index_path.is_file() else {}
            index[label] = _plain(meta) | {
                "written": datetime.now(UTC).isoformat(timespec="seconds")
            }
            index_path.write_text(json.dumps(index, indent=2, sort_keys=True))
        return path

    def summaries(self, name: str) -> dict[str, dict[str, Any]]:
        """Every standalone run filed under ``name``, with its settings.

        Returns:
            ``{label: meta}``, so a scan can be reloaded and replotted without
            remembering what was run.
        """
        index_path = self.path(name) / "index.json"
        stored = json.loads(index_path.read_text()) if index_path.is_file() else {}
        for path in sorted(self.path(name).glob("*.npz")):
            stored.setdefault(path.stem, {})
        return stored

    def load_summary(self, name: str, *, label: str = "summary") -> SummaryData:
        """Read back a standalone time series."""
        path = self.path(name) / f"{label}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"No stored summary at {path}")
        return _load_summary(path)

    def has_summary(self, name: str, *, label: str = "summary") -> bool:
        return (self.path(name) / f"{label}.npz").is_file()

    # ── Reading ──────────────────────────────────────────────────────────

    def load(self, name: str) -> StoredRun:
        """Read a stored run back."""
        root = self.path(name)
        result_path = root / "result.json"
        if not result_path.is_file():
            known = ", ".join(self.names()[:10]) or "(nothing stored yet)"
            raise FileNotFoundError(f"No run stored as {name!r} under {self.root}. Have: {known}")

        meta = (
            json.loads((root / "meta.json").read_text()) if (root / "meta.json").is_file() else {}
        )
        stored_format = meta.get("format", FORMAT_VERSION)
        if stored_format != FORMAT_VERSION:
            raise ValueError(
                f"{name!r} was written in format {stored_format}, this runsim reads "
                f"{FORMAT_VERSION}. Re-run it rather than trusting a partial read."
            )

        evaluations: list[dict[str, Any]] = []
        csv_path = root / "evaluations.csv"
        if csv_path.is_file():
            with csv_path.open(newline="") as handle:
                evaluations = [_coerce(row) for row in csv.DictReader(handle)]

        return StoredRun(
            _result_from_dict(json.loads(result_path.read_text())), evaluations, meta, root
        )


# ── Serialisation ────────────────────────────────────────────────────────


def _plain(value: Any) -> Any:
    """Whatever JSON can take, recursively."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer | np.floating):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return repr(value)


def _result_to_dict(result: OptimizationResult) -> dict[str, Any]:
    """An OptimizationResult as JSON, spec included."""
    out = {f.name: _plain(getattr(result, f.name)) for f in fields(result) if f.name != "spec"}
    spec = result.spec
    if spec is not None:
        out["spec"] = {
            "names": list(spec.names),
            "initial": spec.initial.tolist(),
            "lower": spec.lower.tolist(),
            "upper": spec.upper.tolist(),
            "unit": spec.unit,
            "total": spec.total,
            "groups": spec.groups,
            "total_mode": spec.total_mode,
        }
    return out


def _result_from_dict(data: dict[str, Any]) -> OptimizationResult:
    from runsim.optimize.base import ControlSpec, OptimizationResult  # noqa: PLC0415

    spec_data = data.pop("spec", None)
    spec = None
    if spec_data:
        spec = ControlSpec(
            names=list(spec_data["names"]),
            initial=np.asarray(spec_data["initial"], dtype=float),
            lower=np.asarray(spec_data["lower"], dtype=float),
            upper=np.asarray(spec_data["upper"], dtype=float),
            unit=spec_data.get("unit", "sm3/day"),
            total=spec_data.get("total"),
            groups=spec_data.get("groups"),
            total_mode=spec_data.get("total_mode", "equal"),
        )
    data["best_controls"] = np.asarray(data.get("best_controls", []), dtype=float)
    data["history"] = [tuple(row) for row in data.get("history", [])]
    return OptimizationResult(spec=spec, **data)


def _evaluation_rows(problem: OptimizationProblem) -> list[dict[str, Any]]:
    """One flat row per candidate, controls and objectives spread into columns."""
    names = list(problem.spec.names)
    objectives = problem.objective_names
    rows = []
    for evaluation in problem.history:
        row: dict[str, Any] = {
            "index": evaluation.index,
            "ok": int(evaluation.ok),
            "value": evaluation.value,
            "wall_time": round(evaluation.wall_time, 3),
            "message": evaluation.message[:200],
        }
        for objective in objectives:
            row[f"obj::{objective}"] = evaluation.values.get(objective, "")
        for name, control in zip(names, np.atleast_1d(evaluation.controls), strict=False):
            row[f"x::{name}"] = control
        rows.append(row)
    return rows


def _coerce(row: dict[str, str]) -> dict[str, Any]:
    """CSV strings back to numbers where they clearly are numbers."""
    out: dict[str, Any] = {}
    for key, value in row.items():
        if key == "message":
            out[key] = value
            continue
        if value == "":
            out[key] = None
            continue
        try:
            out[key] = int(value) if key in ("index", "ok") else float(value)
        except ValueError:
            out[key] = value
    return out


#: The npz prefix of each kind of named series, and the SummaryData attribute it belongs to.
_NAMED_SERIES = {"w": "wells", "g": "groups", "r": "regions", "b": "blocks", "o": "other"}


def _save_summary(path: Path, summary: SummaryData) -> None:
    """A SummaryData as one npz: field series are ``f::<key>``, a well's ``w::<well>::<key>``.

    The other kinds follow the well's form under their own prefix, see ``_NAMED_SERIES``.
    """
    arrays: dict[str, np.ndarray] = {"__days__": summary.days}
    for key, values in summary.field.items():
        arrays[f"f::{key}"] = values
    for prefix, kind in _NAMED_SERIES.items():
        for name, series in getattr(summary, kind).items():
            for key, values in series.items():
                arrays[f"{prefix}::{name}::{key}"] = values
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, __source__=np.array([summary.source or ""]), **arrays)


def _load_summary(path: Path) -> SummaryData:
    """What :func:`_save_summary` wrote. Earlier files hold field and well series only."""
    with np.load(path, allow_pickle=False) as handle:
        days = handle["__days__"]
        source = str(handle["__source__"][0]) if "__source__" in handle else ""
        field: dict[str, np.ndarray] = {}
        named: dict[str, dict[str, dict[str, np.ndarray]]] = {
            kind: {} for kind in _NAMED_SERIES.values()
        }
        for entry in handle.files:
            prefix, _, rest = entry.partition("::")
            if prefix == "f":
                field[rest] = handle[entry]
            elif prefix in _NAMED_SERIES:
                # From the right: a keyword holds no "::", a name might.
                name, _, key = rest.rpartition("::")
                named[_NAMED_SERIES[prefix]].setdefault(name, {})[key] = handle[entry]
    return SummaryData(days, field, source=source, **named)
