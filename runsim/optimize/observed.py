"""Measured data a history match compares a simulation against.

Rows of ``(date, well, quantity, value[, sigma])``: ``quantity`` is a summary mnemonic (``WOPR``,
``WWPR``, ``WGPR``, ``WBHP``, a pressure...), ``well`` is a well name or ``FIELD``.
:meth:`ObservedData.from_csv` reads a long table (one row per measurement) or a wide one (one
column per quantity); ``.xlsx`` files are read through ``openpyxl`` when it is installed (``pip
install runsim[excel]``), as the values Excel last saved, never as formulas.
:meth:`ObservedData.series` hands one series back as days since the run's start date, sorted, with
repeated dates averaged."""

from __future__ import annotations

import csv
import datetime as dt
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["ObservedRow", "ObservedData"]

_DATE_FORMATS = ("%Y-%m-%d", "%d.%m.%Y", "%d-%b-%Y", "%d %b %Y", "%Y/%m/%d")


@dataclass(frozen=True)
class ObservedRow:
    date: dt.date
    well: str
    quantity: str
    value: float
    sigma: float | None = None


def _as_date(value: Any, where: str) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    text = str(value).strip()
    for fmt in _DATE_FORMATS:
        try:
            return dt.datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    try:
        return dt.datetime.fromisoformat(text).date()
    except ValueError:
        raise ValueError(f"{where}: cannot read {text!r} as a date (use YYYY-MM-DD)") from None


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class ObservedData:
    """A set of observed rows. ``dropped`` counts the rows that were left out because their value
    was empty or not a number."""

    def __init__(self, rows: list[ObservedRow], dropped: int = 0):
        self.rows = list(rows)
        self.dropped = dropped
        self._index: dict[tuple[str, str], list[ObservedRow]] = defaultdict(list)
        for r in self.rows:
            self._index[(r.quantity.upper(), r.well)].append(r)

    # ── Construction ─────────────────────────────────────────────────────

    @classmethod
    def from_rows(cls, rows: list[ObservedRow]) -> ObservedData:
        kept = [r for r in rows if r.value is not None and math.isfinite(r.value)]
        return cls(kept, dropped=len(rows) - len(kept))

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        mapping: dict[str, str] | None = None,
        *,
        quantity_columns: list[str] | None = None,
    ) -> ObservedData:
        """Read a table. ``mapping`` renames the file's headers to ``date``, ``well``,
        ``quantity``, ``value``, ``sigma`` (``{file header: name}``). With ``quantity_columns`` the
        table is wide: one row per date and well and one column per quantity."""
        path = Path(path)
        table = _read_table(path)
        if not table:
            return cls([])
        rename = mapping or {}
        header = [rename.get(str(h or "").strip(), str(h or "").strip()) for h in table[0]]
        records = [dict(zip(header, row, strict=False)) for row in table[1:]]
        rows: list[ObservedRow] = []
        dropped = 0
        for n, rec in enumerate(records, start=2):
            when = _as_date(rec.get("date"), f"row {n}")
            well = str(rec.get("well") or "FIELD").strip() or "FIELD"
            if quantity_columns:
                for q in quantity_columns:
                    v = _as_float(rec.get(q))
                    if v is None or not math.isfinite(v):
                        dropped += 1
                        continue
                    rows.append(
                        ObservedRow(when, well, q.upper(), v, _as_float(rec.get(f"{q}_sigma")))
                    )
            else:
                v = _as_float(rec.get("value"))
                if v is None or not math.isfinite(v):
                    dropped += 1
                    continue
                rows.append(
                    ObservedRow(
                        when,
                        well,
                        str(rec.get("quantity", "")).strip().upper(),
                        v,
                        _as_float(rec.get("sigma")),
                    )
                )
        return cls(rows, dropped)

    # ── Access ───────────────────────────────────────────────────────────

    @property
    def quantities(self) -> list[str]:
        """Every quantity the table holds, sorted.

        A property, by the naming rule in ``AGENTS.md``: it is a cheap derived
        value over data already in memory. It was a method while
        :attr:`ParameterSet.ids` and :attr:`SummaryData.well_names` were
        properties, and that mix produced four defects in one session -- a call
        with the wrong shape raises, so each one ended a run.
        """
        return sorted({q for q, _ in self._index})

    def wells(self, quantity: str) -> list[str]:
        return sorted({w for q, w in self._index if q == quantity.upper()})

    def series(
        self, quantity: str, well: str, start: dt.date
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Days since ``start``, values and per-row sigmas (``None`` when no row has one) for one
        quantity at one well."""
        rows = self._index.get((quantity.upper(), well), [])
        if not rows:
            return np.array([]), np.array([]), None
        by_day: dict[float, list[ObservedRow]] = defaultdict(list)
        for r in rows:
            by_day[float((r.date - start).days)].append(r)
        days = np.array(sorted(by_day))
        values = np.array([np.mean([r.value for r in by_day[d]]) for d in days])
        if not any(r.sigma is not None for r in rows):
            return days, values, None
        sig = []
        for d in days:
            s = [r.sigma for r in by_day[d] if r.sigma is not None]
            sig.append(float(np.mean(s)) if s else float("nan"))
        return days, values, np.array(sig)

    # ── Serialisation ────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "rows": [
                {
                    "date": r.date.isoformat(),
                    "well": r.well,
                    "quantity": r.quantity,
                    "value": r.value,
                    "sigma": r.sigma,
                }
                for r in self.rows
            ],
            "dropped": self.dropped,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ObservedData:
        rows = [
            ObservedRow(
                _as_date(r["date"], "observed data"),
                str(r["well"]),
                str(r["quantity"]).upper(),
                float(r["value"]),
                None if r.get("sigma") is None else float(r["sigma"]),
            )
            for r in d.get("rows", [])
        ]
        return cls(rows, int(d.get("dropped", 0)))


def _read_table(path: Path) -> list[list[Any]]:
    if path.suffix.lower() in (".xlsx", ".xlsm"):
        try:
            import openpyxl  # lazily imported: optional dependency
        except ImportError:
            raise ImportError(
                "reading Excel files needs openpyxl: pip install runsim[excel]"
            ) from None
        book = openpyxl.load_workbook(
            path, read_only=True, data_only=True
        )  # data_only: cached values, formulas are never evaluated
        try:
            sheet = book.worksheets[0]
            return [
                list(r) for r in sheet.iter_rows(values_only=True) if any(c is not None for c in r)
            ]
        finally:
            book.close()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return [row for row in csv.reader(handle) if any(c.strip() for c in row)]
