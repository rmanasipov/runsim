"""Read a finished run's summary vectors.

Cheap and read-only: this is how an agent inspects a result instead of guessing
at it, and the one tool it should reach for after a job succeeds.
"""

from __future__ import annotations

from pathlib import Path

from runsim_agent.schemas import Series, SeriesRequest, SummaryReport

__all__ = ["read_summary"]

#: A cap, so a long run cannot push a megabyte of numbers into a model's context.
MAX_POINTS = 2000


def _thin(values, limit: int = MAX_POINTS) -> list[float]:
    """Every value, or an evenly spaced subset when there are too many."""
    n = len(values)
    if n <= limit:
        return [float(v) for v in values]
    step = (n - 1) / (limit - 1)
    return [float(values[min(int(round(i * step)), n - 1)]) for i in range(limit)]


def read_summary(request: SeriesRequest) -> SummaryReport:
    """The requested summary vectors from a run that has already finished.

    ``path`` may be the deck base path (``CASE`` or ``CASE.DATA``) or the
    directory the simulator wrote into; the first matching base is used.
    """
    from runsim.io.summary import SummaryData

    base = _resolve(Path(request.path).expanduser())
    summary = SummaryData.from_eclipse(base, source=request.source)

    series: list[Series] = []
    missing: list[str] = []
    days = _thin(summary.days)
    for keyword in request.keywords:
        values = summary.get(keyword, request.well)
        if values is None:
            missing.append(keyword)
            continue
        series.append(
            Series(
                keyword=keyword,
                well=request.well,
                # SummaryData does not carry units; the keyword implies them.
                unit="",
                days=days,
                values=_thin(values),
            )
        )

    return SummaryReport(
        series=series,
        wells=summary.well_names,  # a property, not a method
        missing=missing,
        n_steps=len(summary.days),
    )


def _resolve(path: Path) -> Path:
    """Turn a deck path, a base path or an output directory into a base path."""
    if path.is_dir():
        for pattern in ("*.SMSPEC", "*.UNSMRY"):
            found = sorted(path.glob(pattern))
            if found:
                return found[0].with_suffix("")
        raise FileNotFoundError(f"no SMSPEC or UNSMRY under {path}")
    return path.with_suffix("") if path.suffix else path
