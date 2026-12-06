"""Simulator-independent access to summary time series.

OPM Flow writes Eclipse summary files; JutulDarcy hands back a Python dict.
:class:`SummaryData` normalises both into the same shape -- a days vector, a
field dictionary and a per-well dictionary -- so the same analysis and plotting
code works against either simulator.

Everything is in METRIC units: days, bar, sm3 and sm3/day.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["SummaryData"]


def _named(series: dict[str, dict[str, np.ndarray]]) -> dict[str, dict[str, np.ndarray]]:
    """Normalise a ``{name: {keyword: values}}`` mapping."""
    return {
        name: {k.upper(): np.asarray(v, dtype=float) for k, v in keywords.items()}
        for name, keywords in series.items()
    }


#: Cumulative summary keywords and the rate they integrate.
RATE_FOR_TOTAL = {
    "FGIT": "FGIR",
    "FWIT": "FWIR",
    "FOIT": "FOIR",
    "FLIT": "FLIR",
    "FGPT": "FGPR",
    "FWPT": "FWPR",
    "FOPT": "FOPR",
    "FLPT": "FLPR",
    "WGIT": "WGIR",
    "WWIT": "WWIR",
    "WOIT": "WOIR",
    "WLIT": "WLIR",
    "WGPT": "WGPR",
    "WWPT": "WWPR",
    "WOPT": "WOPR",
    "WLPT": "WLPR",
}


#: What a summary keyword's first letter says the vector is about. Anything else
#: -- and there are vendor extensions -- becomes "?", which is kept in `other`
#: rather than guessed at.
VECTOR_KINDS = {
    "W": "well",
    "G": "group",
    "R": "region",
    "B": "block",
    "C": "completion",
    "S": "segment",
    "A": "aquifer",
    "L": "local grid",
}


def _vector_kind(keyword: str) -> str:
    """The bucket letter for a summary keyword, or ``"?"`` if it is not a known kind."""
    letter = keyword[:1].upper()
    return letter if letter in VECTOR_KINDS else "?"


#: What a deck or an output file of an Eclipse-format run ends in. Only these are removed from a
#: base path: a deck called ``run.v2`` has the stem ``run.v2``, not ``run``.
_ECLIPSE_EXTENSIONS = frozenset(
    {".DATA", ".SMSPEC", ".UNSMRY", ".ESMRY", ".PRT", ".INIT", ".EGRID", ".UNRST", ".DBG", ".INFO"}
)


def eclipse_path(base: str | Path, extension: str) -> Path:
    """The file ``base`` + ``extension``, keeping any dot already in the base name
    (``Path.with_suffix`` would replace the ``.v2`` of ``run.v2``)."""
    base = Path(base)
    return base.parent / f"{base.name}{extension}"


def _strip_eclipse_extension(base: str | Path) -> Path:
    base = Path(base)
    if base.suffix.upper() in _ECLIPSE_EXTENSIONS:
        return base.with_suffix("")
    return base


class SummaryData:
    """Field and well time series from a finished simulation.

    Attributes:
        days: Report times in days since the start of the schedule.
        field: Field-level series keyed by summary keyword (``FOPR``, ``FPR``...).
        wells: Per-well series, ``wells[name][keyword]``.
        source: Which simulator the data came from.
    """

    def __init__(
        self,
        days: np.ndarray,
        field: dict[str, np.ndarray],
        wells: dict[str, dict[str, np.ndarray]],
        source: str = "",
        regions: dict[str, dict[str, np.ndarray]] | None = None,
        blocks: dict[str, dict[str, np.ndarray]] | None = None,
        groups: dict[str, dict[str, np.ndarray]] | None = None,
        other: dict[str, dict[str, np.ndarray]] | None = None,
    ):
        self.days = np.asarray(days, dtype=float)
        self.field = {k.upper(): np.asarray(v, dtype=float) for k, v in field.items()}
        self.wells = _named(wells)
        #: Region vectors, keyed by region number as a string. SPE11 reports CO2
        #: mass split into mobile (``RGKMO``), trapped (``RGKTR``) and dissolved
        #: (``RGMDS``) per FIPNUM region, which is how its box measurables are
        #: scored on OPM Flow -- so these are not a curiosity.
        self.regions = _named(regions or {})
        #: Block vectors, keyed by ``"i,j,k"``.
        self.blocks = _named(blocks or {})
        #: Group vectors, keyed by group name.
        self.groups = _named(groups or {})
        #: Everything else, keyed by whatever followed the colon: completion
        #: (``C``), segment (``S``), aquifer (``A``), local-grid (``L``) and any
        #: keyword whose first letter is none of the known ones. Kept rather
        #: than dropped -- they are real data -- but **out of** ``wells``, where
        #: they used to land: ``AAQR:1`` became a well called "1".
        self.other = _named(other or {})
        self.source = source

    # ── Construction ─────────────────────────────────────────────────────

    @classmethod
    def from_eclipse(cls, base_path: str | Path, source: str = "opm-flow") -> SummaryData:
        """Read an Eclipse summary written by OPM Flow (``.SMSPEC``/``.UNSMRY``)."""
        from resdata.summary import Summary  # imported lazily: optional dependency

        summary = Summary(str(_strip_eclipse_extension(base_path)))

        days = np.asarray(summary.days, dtype=float)
        field: dict[str, np.ndarray] = {}
        # One bucket per kind of summary vector. C, S, A and L are named
        # explicitly so that a reader can see they were considered, not missed.
        buckets: dict[str, dict[str, dict[str, np.ndarray]]] = {
            letter: {} for letter in (*VECTOR_KINDS, "?")
        }

        for key in summary.keys():
            values = np.asarray(summary.numpy_vector(key), dtype=float)
            if ":" not in key:
                field[key] = values
                continue
            keyword, _, name = key.partition(":")
            # Classify on the keyword, not on the name. A summary vector's first
            # letter says what it is about: W well, G group, R region, B block,
            # C completion, S segment, A aquifer, L local grid, F field. Filing
            # every "KEYWORD:NAME" as a well put region and block vectors under
            # invented well names -- SPE1's BGSAT:1,1,1 became a well called
            # "1,1,1" -- which made `well_names` wrong and region vectors
            # unreachable.
            buckets[_vector_kind(keyword)].setdefault(name, {})[keyword] = values

        # Anything that is not a well, group, region or block goes to `other`.
        # It used to be merged into `wells`, so a completion, segment or aquifer
        # vector arrived as a well -- an aquifer named "1" in `well_names`, and
        # any loop over wells asking for WOPR got nothing from it.
        other: dict[str, dict[str, np.ndarray]] = {}
        for letter in ("C", "S", "A", "L", "?"):
            for name, series in buckets[letter].items():
                other.setdefault(name, {}).update(series)

        return cls(
            days,
            field,
            buckets["W"],
            source=source,
            regions=buckets["R"],
            blocks=buckets["B"],
            groups=buckets["G"],
            other=other,
        )

    @classmethod
    def from_jutuldarcy(cls, result: dict[str, Any], source: str = "jutuldarcy") -> SummaryData:
        """Adapt the dict returned by ``jutuldarcy.simulate_data_file(convert=True)``.

        JutulDarcy 0.3.x builds its cumulative ``*T`` entries as
        ``cumsum(rate * dt)`` *after* the rates have been converted to per-day
        but while ``dt`` is still in seconds, which inflates every total by
        86400. Rather than depend on that quirk either way, the totals are
        recomputed here from the matching rate series.
        """
        days = np.asarray(result["DAYS"], dtype=float)
        field = {k: np.asarray(v, dtype=float) for k, v in result.get("FIELD", {}).items()}
        wells = {
            name: {k: np.asarray(v, dtype=float) for k, v in series.items()}
            for name, series in result.get("WELLS", {}).items()
        }

        recompute_totals(field, days)
        for series in wells.values():
            recompute_totals(series, days)
        return cls(days, field, wells, source=source)

    # ── Access ───────────────────────────────────────────────────────────

    def get(self, keyword: str, well: str | None = None) -> np.ndarray | None:
        """Return a series, or None when the simulator did not report it."""
        keyword = keyword.upper()
        if well is None:
            return self.field.get(keyword)
        return self.wells.get(well, {}).get(keyword)

    def require(self, keyword: str, well: str | None = None) -> np.ndarray:
        """Like :meth:`get`, but raise when the keyword is missing."""
        values = self.get(keyword, well)
        if values is None:
            where = f"well {well}" if well else "field"
            raise KeyError(f"{self.source}: no {keyword} series for {where}")
        return values

    def final(self, keyword: str, well: str | None = None, default: float = 0.0) -> float:
        """Last value of a series, or ``default`` when it was not reported."""
        values = self.get(keyword, well)
        return default if values is None or len(values) == 0 else float(values[-1])

    def at_days(self, keyword: str, times: np.ndarray, well: str | None = None) -> np.ndarray:
        """Resample a series onto an arbitrary time axis (linear interpolation).

        Needed because OPM Flow reports every adaptive sub-step while JutulDarcy
        reports only at the schedule's report steps.
        """
        values = self.require(keyword, well)
        return np.interp(np.asarray(times, dtype=float), self.days, values)

    def increments(self, keyword: str, well: str | None = None) -> np.ndarray:
        """Per-report-step increments of a cumulative series.

        The building block for discounted cash flows: pair these with
        :attr:`days` to weight each period by its own discount factor.
        """
        values = self.require(keyword, well)
        return np.diff(values, prepend=0.0)

    @property
    def well_names(self) -> list[str]:
        return sorted(self.wells)

    @property
    def region_names(self) -> list[str]:
        """Regions that have vectors, as strings, in numeric order where possible."""
        return sorted(
            self.regions,
            # Numerically, so region 10 follows region 2 rather than region 1.
            key=lambda name: (not name.isdigit(), int(name) if name.isdigit() else 0, name),
        )

    @property
    def other_names(self) -> list[str]:
        """Names of the vectors that are not wells, groups, regions or blocks.

        Completions, segments, aquifers, local grids. Here rather than in
        ``well_names``, which is what they polluted.
        """
        return sorted(self.other)

    @property
    def block_names(self) -> list[str]:
        """Blocks that have vectors, as ``"i,j,k"``."""
        return sorted(self.blocks)

    def region(self, keyword: str, region: int | str) -> np.ndarray | None:
        """One region vector, or ``None`` when the run does not have it.

        ``summary.region("RGKMO", 3)`` is SPE11's mobile CO2 mass in FIPNUM
        region 3.
        """
        return self.regions.get(str(region), {}).get(keyword.upper())

    def block(self, keyword: str, block: str) -> np.ndarray | None:
        """One block vector (``block`` as ``"i,j,k"``), or ``None``."""
        return self.blocks.get(block, {}).get(keyword.upper())

    def region_total(self, keyword: str, regions: list[int | str]) -> np.ndarray:
        """Sum of one region keyword over several regions.

        This is how SPE11's box measurables are assembled on OPM Flow: a box is
        a set of FIPNUM regions, and the measure is the sum over them.

        Raises:
            KeyError: If any region has no such vector, naming the ones missing
                -- a silently short sum would be a wrong number, not a gap.
        """
        found, missing = [], []
        for name in regions:
            values = self.region(keyword, name)
            if values is None:
                missing.append(str(name))
            else:
                found.append(values)
        if missing:
            raise KeyError(
                f"{keyword.upper()} is missing for region(s) {', '.join(missing)}; "
                f"the run has {', '.join(self.region_names) or 'no regions'}"
            )
        return np.sum(found, axis=0)

    def __repr__(self) -> str:
        return (
            f"SummaryData(source={self.source!r}, steps={len(self.days)}, "
            f"field_keys={len(self.field)}, wells={len(self.wells)}, "
            f"regions={len(self.regions)}, blocks={len(self.blocks)}, "
            f"other={len(self.other)})"
        )


def recompute_totals(series: dict[str, np.ndarray], days: np.ndarray) -> None:
    """Rebuild cumulative keys from their rate counterpart, in place."""
    if len(days) == 0:
        return
    dt = np.diff(days, prepend=0.0)
    for total_key, rate_key in RATE_FOR_TOTAL.items():
        if total_key in series and rate_key in series:
            series[total_key] = np.cumsum(np.abs(series[rate_key]) * dt)
