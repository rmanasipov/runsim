"""The pieces an objective is built from, and the weighted sum that turns them into one number to
maximise.

A **term** scores a finished run and says in which direction it improves: ``sense="min"`` for a
misfit or a penalty, ``"max"`` for a revenue. :class:`WeightedObjective` combines terms with
weights into the maximised value the optimizers expect (a ``min`` term counts negative), and keeps
each term's own value in :meth:`~WeightedObjective.breakdown` so a result can be explained. Terms
and the objective are plain data (``to_dict`` / ``from_dict``), so a setup can be stored and
rebuilt.

Misfit terms compare a simulated series with :class:`~runsim.optimize.observed.ObservedData`, which
is not part of the term's own dictionary: it is handed back to :meth:`WeightedObjective.from_dict`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np

from runsim.io.summary import SummaryData
from runsim.optimize.formula import FormulaError, SafeExpression
from runsim.optimize.objectives import NPVOilWater, _increments, discount_factors
from runsim.optimize.observed import ObservedData

#: With a relative error scale, the smallest scale used, as a fraction of the series' mean observed
#: magnitude.
_RELATIVE_FLOOR = 0.1

__all__ = [
    "Term",
    "MisfitTerm",
    "PenaltyTerm",
    "FormulaTerm",
    "NpvTerm",
    "PythonTerm",
    "FieldTerm",
    "WeightedObjective",
    "TERM_KINDS",
    "FormulaError",
]


@runtime_checkable
class Term(Protocol):
    """One scored aspect of a run."""

    id: str
    sense: str  # "min" or "max"

    def value(self, summary: SummaryData, **context: Any) -> float: ...


def _series(summary: SummaryData, quantity: str, well: str | None) -> np.ndarray | None:
    return summary.get(quantity, well)


@dataclass
class MisfitTerm:
    """Mean squared, error-scaled difference between a simulated and an observed series.

    The simulated series is interpolated onto the observed days that fall inside the run (and the
    optional ``window``, in days since the start). The error scale of each point is the row's own
    sigma, else ``sigma``, else ``relative`` times the observed magnitude, else 1. No overlapping
    point, or no simulated series for the quantity, gives NaN."""

    id: str
    quantity: str
    observed: ObservedData
    well: str | None = None
    sigma: float | None = None
    relative: float | None = None
    window: tuple[float, float] | None = None

    kind: ClassVar[str] = "misfit"
    sense: ClassVar[str] = "min"

    def __post_init__(self):
        for name in ("sigma", "relative"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value > 0):
                raise ValueError(
                    f"misfit term {self.id!r}: {name} must be a positive number, not {value!r}"
                )

    def _points(
        self, summary: SummaryData, **context: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int]:
        """The observed days inside the run (and the window), their values and row sigmas, and how
        many observed points there were in all."""
        start = context.get("start_date")
        if start is None:
            raise ValueError(
                f"misfit term {self.id!r} needs context['start_date'] (the run's start date)"
            )
        days, obs, row_sigma = self.observed.series(self.quantity, self.well or "FIELD", start)
        total = len(days)
        if (
            total == 0
            or _series(summary, self.quantity, self.well) is None
            or len(summary.days) == 0
        ):
            return days[:0], obs[:0], None, total
        keep = (days >= summary.days[0]) & (days <= summary.days[-1])
        if self.window is not None:
            keep &= (days >= self.window[0]) & (days <= self.window[1])
        return days[keep], obs[keep], None if row_sigma is None else row_sigma[keep], total

    def coverage(self, summary: SummaryData, **context: Any) -> tuple[int, int]:
        """``(used, total)``: how many of the observed points for this quantity and well the run
        could be compared at."""
        days, _, _, total = self._points(summary, **context)
        return len(days), total

    def value(self, summary: SummaryData, **context: Any) -> float:
        days, obs, row_sigma, _ = self._points(summary, **context)
        if len(days) == 0:
            return float("nan")
        scale = np.full(len(days), 1.0)
        if self.relative is not None:
            # Where the observed value is zero (or tiny) the error scale would vanish and one point
            # would swamp the sum, so it is floored at a tenth of the series' mean magnitude.
            mean_size = float(np.mean(np.abs(obs)))
            floor = _RELATIVE_FLOOR * mean_size if mean_size > 0 else 1.0
            scale = self.relative * np.maximum(np.abs(obs), floor)
        if self.sigma is not None:
            scale = np.full(len(days), float(self.sigma))
        if row_sigma is not None:
            usable = np.isfinite(row_sigma) & (
                row_sigma > 0
            )  # a row whose own sigma is zero or missing falls back to the term's scale
            scale = np.where(usable, row_sigma, scale)
        sim = summary.at_days(self.quantity, days, self.well)
        return float(np.mean(((sim - obs) / scale) ** 2))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "id": self.id,
            "quantity": self.quantity,
            "well": self.well,
            "sigma": self.sigma,
            "relative": self.relative,
            "window": list(self.window) if self.window else None,
            # not read back (the observed data travels beside the objective); it makes a different
            # table a different objective
            "observed_digest": hashlib.sha256(
                json.dumps(self.observed.to_dict(), sort_keys=True, default=str).encode()
            ).hexdigest()[:16],
        }

    @classmethod
    def from_dict(
        cls, d: dict[str, Any], *, observed: ObservedData | None, allow_python: bool = False
    ) -> MisfitTerm:
        if observed is None:
            raise ValueError(
                f"misfit term {d.get('id')!r} needs observed data, and none was given"
            )
        window = d.get("window")
        return cls(
            id=str(d["id"]),
            quantity=str(d["quantity"]),
            observed=observed,
            well=d.get("well"),
            sigma=d.get("sigma"),
            relative=d.get("relative"),
            window=tuple(window) if window else None,
        )


@dataclass
class PenaltyTerm:
    """A soft constraint: the mean squared, scaled exceedance of a series over a limit (``upper``)
    or shortfall under it (``lower``)."""

    id: str
    quantity: str
    limit: float
    kind_of_limit: str = "upper"
    scale: float = 1.0
    well: str | None = None

    kind: ClassVar[str] = "penalty"
    sense: ClassVar[str] = "min"

    def __init__(
        self,
        id: str,
        quantity: str,
        limit: float,
        kind: str = "upper",
        scale: float = 1.0,
        well: str | None = None,
    ):
        if kind not in ("upper", "lower"):
            raise ValueError(f"penalty term {id!r}: kind must be 'upper' or 'lower', not {kind!r}")
        if scale <= 0:
            raise ValueError(f"penalty term {id!r}: scale must be positive")
        self.id, self.quantity, self.limit, self.kind_of_limit, self.scale, self.well = (
            id,
            quantity,
            float(limit),
            kind,
            float(scale),
            well,
        )

    def value(self, summary: SummaryData, **context: Any) -> float:
        series = _series(summary, self.quantity, self.well)
        if series is None or len(series) == 0:
            return float("nan")
        excess = series - self.limit if self.kind_of_limit == "upper" else self.limit - series
        return float(np.mean((np.maximum(excess, 0.0) / self.scale) ** 2))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "id": self.id,
            "quantity": self.quantity,
            "limit": self.limit,
            "kind_of_limit": self.kind_of_limit,
            "scale": self.scale,
            "well": self.well,
        }

    @classmethod
    def from_dict(
        cls, d: dict[str, Any], *, observed: ObservedData | None = None, allow_python: bool = False
    ) -> PenaltyTerm:
        return cls(
            id=str(d["id"]),
            quantity=str(d["quantity"]),
            limit=float(d["limit"]),
            kind=str(d.get("kind_of_limit", "upper")),
            scale=float(d.get("scale", 1.0)),
            well=d.get("well"),
        )


def _reduce(values: np.ndarray, how: str) -> float:
    """Reduce a series to one number, ignoring points where it is undefined (NaN); all undefined
    gives NaN."""
    finite = np.atleast_1d(np.asarray(values, dtype=float))
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return float("nan")
    return float(
        {"mean": finite.mean, "sum": finite.sum, "max": finite.max}[how]()
        if how != "final"
        else finite[-1]
    )


@dataclass
class FormulaTerm:
    """A term built from a formula over named series (see :mod:`runsim.optimize.formula`), reduced
    to one number.

    ``series`` maps each name in the formula to ``(quantity, well)`` (``well`` ``None`` for a field
    quantity); ``reduce`` is ``mean``, ``sum``, ``final`` or ``max`` over the formula's values;
    ``sense`` says whether lower (``"min"``) or higher (``"max"``) is better."""

    id: str
    expression: str
    series: dict[str, tuple[str, str | None]]
    reduce: str = "mean"
    sense: str = "min"

    kind: ClassVar[str] = "formula"

    def __post_init__(self):
        if self.reduce not in ("mean", "sum", "final", "max"):
            raise ValueError(
                f"formula term {self.id!r}: reduce must be mean, sum, final or max, not "
                f"{self.reduce!r}"
            )
        if self.sense not in ("min", "max"):
            raise ValueError(
                f"formula term {self.id!r}: sense must be 'min' or 'max', not {self.sense!r}"
            )
        self._compiled = SafeExpression(self.expression, self.series.keys())

    def value(self, summary: SummaryData, **context: Any) -> float:
        values = {}
        for name, (quantity, well) in self.series.items():
            series = _series(summary, quantity, well)
            if series is None:
                return float("nan")
            values[name] = series
        return _reduce(self._compiled.evaluate(values), self.reduce)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "id": self.id,
            "expression": self.expression,
            "series": {k: [q, w] for k, (q, w) in self.series.items()},
            "reduce": self.reduce,
            "sense": self.sense,
        }

    @classmethod
    def from_dict(
        cls, d: dict[str, Any], *, observed: ObservedData | None = None, allow_python: bool = False
    ) -> FormulaTerm:
        return cls(
            id=str(d["id"]),
            expression=str(d["expression"]),
            series={k: (str(v[0]), v[1]) for k, v in d.get("series", {}).items()},
            reduce=str(d.get("reduce", "mean")),
            sense=str(d.get("sense", "min")),
        )


@dataclass
class NpvTerm:
    """Discounted net present value: oil and gas revenue less the cost of produced and injected
    water (all per sm3, in the units of the prices).

    The oil and water terms are :class:`~runsim.optimize.objectives.NPVOilWater` (undivided:
    ``scale=1``); the gas revenue uses the same per-step discounting from ``start_day``. A higher
    value is better."""

    id: str
    oil_price: float
    gas_price: float = 0.0
    water_production_cost: float = 0.0
    water_injection_cost: float = 0.0
    discount_rate: float = 0.0
    start_day: float = 0.0

    kind: ClassVar[str] = "npv"
    sense: ClassVar[str] = "max"

    def value(self, summary: SummaryData, **context: Any) -> float:
        base = NPVOilWater(
            oil_price=self.oil_price,
            water_production_cost=self.water_production_cost,
            water_injection_cost=self.water_injection_cost,
            discount_rate=self.discount_rate,
            scale=1.0,
            start_day=self.start_day,
        )(summary)
        if not self.gas_price:
            return float(base)
        window = summary.days > self.start_day
        discount = discount_factors(summary.days - self.start_day, self.discount_rate)
        return float(
            base + self.gas_price * np.sum(_increments(summary, "FGPT") * discount * window)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "id": self.id,
            "oil_price": self.oil_price,
            "gas_price": self.gas_price,
            "water_production_cost": self.water_production_cost,
            "water_injection_cost": self.water_injection_cost,
            "discount_rate": self.discount_rate,
            "start_day": self.start_day,
        }

    @classmethod
    def from_dict(
        cls, d: dict[str, Any], *, observed: ObservedData | None = None, allow_python: bool = False
    ) -> NpvTerm:
        return cls(
            id=str(d["id"]),
            oil_price=float(d["oil_price"]),
            gas_price=float(d.get("gas_price", 0.0)),
            water_production_cost=float(d.get("water_production_cost", 0.0)),
            water_injection_cost=float(d.get("water_injection_cost", 0.0)),
            discount_rate=float(d.get("discount_rate", 0.0)),
            start_day=float(d.get("start_day", 0.0)),
        )


@dataclass
class PythonTerm:
    """A term written as Python: ``source`` defines ``term(summary, **context) -> float``.

    This runs arbitrary code, so it refuses to run unless ``allow_python`` is set when it is built,
    and an objective containing one refuses to load unless the caller says it is allowed. Nothing
    here makes it safe; whoever switches it on is trusting the author of the source."""

    id: str
    source: str
    sense: str = "max"
    allow_python: bool = False

    kind: ClassVar[str] = "python"

    def value(self, summary: SummaryData, **context: Any) -> float:
        if not self.allow_python:
            raise PermissionError("Python terms are switched off on this server")
        namespace: dict[str, Any] = {"np": np}
        exec(compile(self.source, f"<term {self.id}>", "exec"), namespace)  # noqa: S102 -- gated by allow_python, see the class docstring
        fn = namespace.get("term")
        if not callable(fn):
            raise ValueError(
                f"Python term {self.id!r} must define a function named term(summary, **context)"
            )
        return float(fn(summary, **context))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "id": self.id, "source": self.source, "sense": self.sense}

    @classmethod
    def from_dict(
        cls, d: dict[str, Any], *, observed: ObservedData | None = None, allow_python: bool = False
    ) -> PythonTerm:
        if not allow_python:
            raise PermissionError("Python terms are switched off on this server")
        return cls(
            id=str(d["id"]),
            source=str(d["source"]),
            sense=str(d.get("sense", "max")),
            allow_python=True,
        )


#: ``kind`` -> the class that builds a term of that kind from its dictionary (more are registered
#: by the modules that define them).
@dataclass
class FieldTerm:
    """A term computed from **per-cell** state, not from the summary.

    A summary says what the wells did. Some measures need what every cell did:
    how much CO2 is mobile as against dissolved, how far a plume reached, how
    much sits in a given facies. SPE11 is the sharp case -- only its
    observation-point pressure is a summary vector.

    The cell state arrives through the ``fields`` entry of ``**context``, which
    :class:`~runsim.optimize.base.OptimizationProblem` puts there: a
    :class:`~runsim.io.fields.FieldReader` for the run being scored. Building one
    touches no files -- it holds paths -- so a run that wrote **no restart file**
    still has a reader, and it is the reader that refuses when a field is asked
    for. ``fields`` is ``None`` only when no reader could be built for the run at
    all (no output directory, say), and then this term refuses itself. Either way
    a missing ``RPTRST`` is reported: a silent zero would read as a bad candidate
    rather than as missing output.

    Attributes:
        id: Label, as for every term.
        quantity: Restart keyword, e.g. ``"SGAS"``.
        reduce: ``"sum"``, ``"mean"``, ``"max"``, ``"min"``, or
            ``"pore_volume"`` -- the last weights each cell by its ``PORV``,
            which is what turns a saturation into a volume.
        step: Report step; ``-1`` is the last.
        threshold: When set, only cells at or above it are counted. A plume
            footprint is ``SGAS`` above a small threshold. It combines with
            ``reduce="pore_volume"``: the cells below it are masked out of both
            the values and their ``PORV``, which is how a plume *volume* is
            measured.
        sense: ``"min"`` or ``"max"``.
    """

    id: str
    quantity: str
    reduce: str = "sum"
    step: int = -1
    threshold: float | None = None
    sense: str = "max"

    kind: ClassVar[str] = "field"

    _REDUCERS: ClassVar[tuple[str, ...]] = ("sum", "mean", "max", "min", "pore_volume")

    def __post_init__(self):
        if self.reduce not in self._REDUCERS:
            raise ValueError(
                f"field term {self.id!r}: reduce must be one of {self._REDUCERS}, not "
                f"{self.reduce!r}"
            )
        if self.sense not in ("min", "max"):
            raise ValueError(
                f"field term {self.id!r}: sense must be 'min' or 'max', not {self.sense!r}"
            )

    def value(self, summary: SummaryData, **context: Any) -> float:
        reader = context.get("fields")
        if reader is None:
            raise ValueError(
                f"field term {self.id!r} needs per-cell state, and this run has none. "
                "Enable restart output (RPTRST) for the case being scored."
            )
        values = np.asarray(reader.field(self.quantity, self.step), dtype=float)

        # A mask, not a filter. Compacting the array first made the cells no
        # longer line up with PORV, so a pore-volume weighting could not be
        # combined with a threshold at all -- which is exactly how a plume
        # volume is measured. The size check below is against the full array,
        # which is the one PORV is indexed by.
        selected = (
            np.ones(values.shape, dtype=bool)
            if self.threshold is None
            else values >= self.threshold
        )

        if self.reduce == "pore_volume":
            porv = np.asarray(reader.porv(), dtype=float)
            if porv.size != values.size:
                raise ValueError(
                    f"field term {self.id!r}: PORV has {porv.size:,} values for "
                    f"{values.size:,} {self.quantity} values"
                )
            if not selected.any():
                return 0.0
            return float(np.sum(values[selected] * porv[selected]))

        chosen = values[selected]
        if chosen.size == 0:
            # No cell met the threshold. Zero is the honest answer for a plume
            # that has not arrived; it is not standing in for missing data,
            # which is refused above.
            return 0.0
        return float(getattr(np, self.reduce)(chosen))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "id": self.id,
            "quantity": self.quantity,
            "reduce": self.reduce,
            "step": self.step,
            "threshold": self.threshold,
            "sense": self.sense,
        }

    @classmethod
    def from_dict(
        cls, d: dict[str, Any], *, observed: ObservedData | None = None, allow_python: bool = False
    ) -> FieldTerm:
        return cls(
            id=str(d["id"]),
            quantity=str(d["quantity"]),
            reduce=str(d.get("reduce", "sum")),
            step=int(d.get("step", -1)),
            threshold=None if d.get("threshold") is None else float(d["threshold"]),
            sense=str(d.get("sense", "max")),
        )


@dataclass
class RegionTerm:
    """A term summed over **FIPNUM regions** of the summary, not over the field.

    This is how a CO2 benchmark's box measures are scored on OPM Flow: the mass
    in a region of interest is a set of region summary vectors -- SPE11 reports
    mobile (``RGKMO``), trapped (``RGKTR``) and dissolved (``RGMDS``) CO2 per
    FIPNUM region -- and a box is their sum over the regions that make it up.
    Without this, a box could be read from a finished run (
    :meth:`~runsim.io.summary.SummaryData.region_total`) but not *optimised*
    against.

    Attributes:
        id: Label, as for every term.
        keywords: Summary keywords, **added together**. Three of them is the
            usual case: mobile plus trapped plus dissolved is "the CO2 in there".
        regions: FIPNUM regions, added together. A box that contains another
            box's regions must list those too -- SPE11's box C lies inside box
            A, so box A is regions 2, 5, 4 and 12.
        reduce: ``"final"`` (the default -- the state at the end of the run),
            ``"max"``, ``"mean"`` or ``"sum"`` over the time series.
        sense: ``"max"`` or ``"min"``.

    A region the run does not have is **skipped**: a FIPNUM with no cells is
    never written to the summary, and an SPE11-A grid really has none for box C
    inside the seal, so demanding every region would refuse a perfectly good
    run. A *keyword* that is nowhere is refused instead -- that means the deck's
    SUMMARY block never asked for it, and scoring zero would read as "no CO2
    arrived" when the truth is "nobody measured".
    """

    id: str
    keywords: tuple[str, ...]
    regions: tuple[int | str, ...]
    reduce: str = "final"
    sense: str = "max"

    kind: ClassVar[str] = "region"

    _REDUCERS: ClassVar[tuple[str, ...]] = ("final", "max", "mean", "sum")

    def __post_init__(self):
        if isinstance(self.keywords, str):
            self.keywords = (self.keywords,)
        self.keywords = tuple(str(k).upper() for k in self.keywords)
        # Region numbers become strings here, which is how a summary keys them
        # and what `region_total` takes -- and it is what makes a term survive a
        # JSON round trip equal to itself, since `to_dict` cannot write an int
        # and a str to the same thing.
        self.regions = tuple(str(r) for r in self.regions)
        if not self.keywords:
            raise ValueError(f"region term {self.id!r}: name at least one summary keyword")
        if not self.regions:
            raise ValueError(f"region term {self.id!r}: name at least one FIPNUM region")
        if self.reduce not in self._REDUCERS:
            raise ValueError(
                f"region term {self.id!r}: reduce must be one of {self._REDUCERS}, "
                f"not {self.reduce!r}"
            )
        if self.sense not in ("min", "max"):
            raise ValueError(
                f"region term {self.id!r}: sense must be 'min' or 'max', not {self.sense!r}"
            )

    def value(self, summary: SummaryData, **context: Any) -> float:
        total = None
        for keyword in self.keywords:
            present = [str(r) for r in self.regions if summary.region(keyword, r) is not None]
            if not present:
                raise ValueError(
                    f"region term {self.id!r}: this run has no {keyword} for any of regions "
                    f"{', '.join(str(r) for r in self.regions)}. The deck's SUMMARY block must "
                    f"ask for {keyword}; it has {', '.join(summary.region_names) or 'no regions'}."
                )
            series = np.asarray(summary.region_total(keyword, present), dtype=float)
            total = series if total is None else total + series
        return _reduce(total, "final" if self.reduce == "final" else self.reduce)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "id": self.id,
            "keywords": list(self.keywords),
            "regions": list(self.regions),
            "reduce": self.reduce,
            "sense": self.sense,
        }

    @classmethod
    def from_dict(
        cls,
        d: dict[str, Any],
        *,
        observed: ObservedData | None = None,
        allow_python: bool = False,
    ) -> RegionTerm:
        return cls(
            id=str(d["id"]),
            keywords=tuple(d.get("keywords") or ()),
            regions=tuple(d.get("regions") or ()),
            reduce=str(d.get("reduce", "final")),
            sense=str(d.get("sense", "max")),
        )


TERM_KINDS: dict[str, Callable[..., Any]] = {
    "misfit": MisfitTerm.from_dict,
    "penalty": PenaltyTerm.from_dict,
    "formula": FormulaTerm.from_dict,
    "npv": NpvTerm.from_dict,
    "python": PythonTerm.from_dict,
    "field": FieldTerm.from_dict,
    "region": RegionTerm.from_dict,
}


class WeightedObjective:
    """Weighted sum of terms, maximised: ``sum(weight * value)`` for ``max`` terms and ``-weight *
    value`` for ``min`` terms.

    Satisfies :class:`~runsim.optimize.base.Objective`. A term that returns NaN makes the whole
    value NaN (the problem then records a failed evaluation); a term with weight 0 is not
    evaluated."""

    def __init__(self, terms: list[tuple[float, Term]], name: str = "objective", unit: str = ""):
        ids = [t.id for _, t in terms]
        if len(set(ids)) != len(ids):
            raise ValueError(
                f"duplicate term ids: {', '.join(sorted({i for i in ids if ids.count(i) > 1}))}"
            )
        for weight, term in terms:
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(
                    f"term {term.id!r}: the weight must be a finite number, zero or more, not "
                    f"{weight!r}"
                )
        self.terms = list(terms)
        self.name = name
        self.unit = unit

    def __call__(self, summary: SummaryData, **context: Any) -> float:
        total = 0.0
        for weight, term in self.terms:
            if weight == 0:
                continue
            value = float(term.value(summary, **context))
            total += weight * (value if term.sense == "max" else -value)
        return total

    def notes(self, summary: SummaryData, **context: Any) -> list[str]:
        """Plain-words remarks on a run: for each misfit term that could compare only some of its
        observed points, how many."""
        out = []
        for weight, term in self.terms:
            coverage = getattr(term, "coverage", None)
            if weight == 0 or coverage is None:
                continue
            used, total = coverage(summary, **context)
            if 0 < used < total:
                out.append(f"{term.id}: {used} of {total} observed points used")
        return out

    def breakdown(self, summary: SummaryData, **context: Any) -> dict[str, float]:
        """Each term's own (unweighted) value. A term with weight 0 is not part of the objective,
        so one that cannot be evaluated is reported as NaN rather than failing the whole run."""
        out: dict[str, float] = {}
        for weight, term in self.terms:
            try:
                out[term.id] = float(term.value(summary, **context))
            except Exception:  # noqa: BLE001 -- only a term the objective does not use may fail
                if weight != 0:
                    raise
                out[term.id] = math.nan
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "unit": self.unit,
            "terms": [{"weight": w, **t.to_dict()} for w, t in self.terms],
        }

    @classmethod
    def from_dict(
        cls, d: dict[str, Any], observed: ObservedData | None = None, allow_python: bool = False
    ) -> WeightedObjective:
        terms = []
        for item in d.get("terms", []):
            kind = item.get("kind")
            if kind not in TERM_KINDS:
                raise ValueError(
                    f"unknown term kind {kind!r}; known kinds: {', '.join(sorted(TERM_KINDS))}"
                )
            terms.append(
                (
                    float(item["weight"]),
                    TERM_KINDS[kind](item, observed=observed, allow_python=allow_python),
                )
            )
        return cls(terms, name=str(d.get("name", "objective")), unit=str(d.get("unit", "")))
