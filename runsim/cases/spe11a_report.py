"""SPE11-A dense reporting: a finished run resampled onto the benchmark's 1 cm grid.

The benchmark asks for a *spatial map* per hour -- 121 files, each
``spe11a_spatial_map_<h>h.csv``, each 280 x 120 = 33,600 rows of nine columns,
sorted by z then x. That grid is the benchmark's, not the simulation's: a run on
a coarser or finer grid still reports on 1 cm cells, so the fields have to be
resampled, and the resampling is where a reported number can quietly stop being
the simulated one.

Two kinds of quantity, handled differently because they have to be:

* **intensive** (pressure, saturation, mass fractions, densities) -- sampled from
  the simulation cell that covers the reporting cell's centre;
* **extensive** (the total CO2 mass) -- *distributed* by the overlapping area, so
  the mass on the reporting grid sums to the mass in the run. Sampling it like
  an intensive quantity would multiply or divide the field's CO2 by the
  refinement ratio, and nothing downstream would notice.

The conversions from restart arrays to the benchmark's columns follow
pyopmspe11's ``visualization/data.py`` (MIT; see ``THIRD_PARTY.md``), including
two details worth stating because they are not obvious:

* the reported pressure is the **water** phase pressure, ``PRESSURE - PCGW``,
  converted from bar to Pa;
* gas saturation, gas density and the vapour mass fraction are reported as zero
  below ``SGAS_THRESHOLD``, while the **mass** is computed from the unmasked
  values. The masked fields are what the benchmark compares; the mass is what
  has to balance.

The dense maps are tested against arrays a test supplies. The sparse series is
also checked, end to end, against the 21 published SPE11-A submissions
(``tests/test_spe11a_participants.py``); the published dense maps have not been
compared.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from runsim.cases.spe11a import DIMS, SCHEDULE

#: Seconds in a day: a METRIC summary reports time in days, the benchmark in seconds.
_SECONDS_PER_DAY = 86400.0

__all__ = [
    "DENSE_COLUMNS",
    "MASS_KEYWORDS",
    "SPARSE_COLUMNS",
    "SPARSE_REGIONS",
    "OVERLAP_TOLERANCE",
    "DENSE_TIMES_HOURS",
    "GAS_DENSITY_REFERENCE",
    "REPORTING_NX",
    "REPORTING_NZ",
    "SGAS_THRESHOLD",
    "WATER_DENSITY_REFERENCE",
    "dense_table",
    "overlap_fractions",
    "reporting_centres",
    "resample_sparse",
    "SPARSE_STEP_SECONDS",
    "restart_index_for_hour",
    "sparse_series",
    "write_dense",
    "write_sparse",
]

#: The benchmark's reporting grid for SPE11-A: 1 cm cells over 2.8 m x 1.2 m.
REPORTING_NX, REPORTING_NZ = 280, 120

#: One file per hour, 0 to 120 inclusive -- 121 of them, 33,600 rows each.
DENSE_TIMES_HOURS = tuple(range(0, 121))

#: The nine columns, in the order the benchmark's format checker expects.
DENSE_COLUMNS = (
    "x [m]",
    "z [m]",
    "pressure [Pa]",
    "gas saturation [-]",
    "mass fraction of CO2 in liquid [-]",
    "mass fraction of H2O in vapor [-]",
    "phase mass density gas [kg/m3]",
    "phase mass density water [kg/m3]",
    "total mass CO2 [kg]",
)

#: Reference densities [kg/m3] for turning OPM's dissolution ratios into mass
#: fractions. pyopmspe11's values, so the numbers are comparable with the
#: published OPM Flow results.
WATER_DENSITY_REFERENCE = 998.108
GAS_DENSITY_REFERENCE = 1.86843

#: Below this, gas saturation, gas density and the vapour mass fraction are
#: reported as zero. pyopmspe11's ``SGAS_THR``: it keeps numerical dust out of
#: the plume's reported edge. The **mass** is not masked.
SGAS_THRESHOLD = 0.097

#: An overlap smaller than this fraction of a source cell is treated as none.
#: Shared grid edges are not bit-identical between two ``linspace`` calls, and
#: the slivers that follow would put a trace of mass in cells that only touch.
OVERLAP_TOLERANCE = 1e-12

#: Decimals the x and z columns are rounded to, which is what the benchmark's
#: own checker rounds them to before it sorts the rows.
COORDINATE_DECIMALS = 5


class CellFields(Protocol):
    """What this module needs of a run: per-cell arrays and pore volumes.

    :class:`runsim.io.fields.FieldReader` satisfies it; so does a stand-in in a
    test, which is how this is tested while no simulator is available.
    """

    def field(self, quantity: str, step: int = -1) -> np.ndarray: ...

    def porv(self) -> np.ndarray: ...

    def keywords(self) -> list[str]: ...

    def scatter(self, values: np.ndarray, fill: float = ...) -> np.ndarray: ...


def reporting_centres() -> tuple[np.ndarray, np.ndarray]:
    """``(x, z)`` cell centres of the reporting grid, in metres.

    ``z`` is **height above the bottom**, the benchmark's frame -- not the depth
    a deck is indexed by.
    """
    x_edges = np.linspace(0.0, DIMS[0], REPORTING_NX + 1)
    z_edges = np.linspace(0.0, DIMS[2], REPORTING_NZ + 1)
    return 0.5 * (x_edges[:-1] + x_edges[1:]), 0.5 * (z_edges[:-1] + z_edges[1:])


def restart_index_for_hour(hour: float) -> int:
    """Which restart step holds the state at ``hour``, for a deck from this module.

    Step 0 is the initial state; the rest follow the benchmark's report times
    (every half hour for the first five, hourly after). Derived from
    :data:`~runsim.cases.spe11a.SCHEDULE` rather than hard-coded, so it stays
    true if the schedule is ever changed.

    Raises:
        ValueError: If no report time matches ``hour``.
    """
    elapsed, index = 0.0, 0
    times = {0.0: 0}
    for hours, report_every, *_ in SCHEDULE:
        steps = max(1, round(hours / report_every))
        for _ in range(steps):
            elapsed += report_every
            index += 1
            times[round(elapsed, 6)] = index
    try:
        return times[round(float(hour), 6)]
    except KeyError:
        raise ValueError(
            f"no report time at {hour} h; this deck reports at "
            f"{', '.join(str(t) for t in sorted(times)[:4])} ... {max(times)}"
        ) from None


def overlap_fractions(source_edges: np.ndarray, target_edges: np.ndarray) -> np.ndarray:
    """``(n_target, n_source)`` of the fraction of each source cell inside each target.

    One axis at a time, which is all a tensor-product grid needs. Columns sum to
    1 where the axes cover the same interval, which is what makes a mass
    distributed with this matrix add up to the mass it came from.

    Overlaps below ``OVERLAP_TOLERANCE`` of a source cell are dropped. Two grids
    that share an edge do not share it exactly in floating point -- 0.8 from
    ``linspace(0, 1.2, 13)`` is not 0.8 from ``linspace(0, 1.2, 121)`` -- so a
    cell merely *touching* another picks up an overlap of about 1e-16 and, with
    it, a trace of mass. The totals would not notice; a reader looking for where
    the plume is would see a halo of 1e-20 kg cells around it.
    """
    source_edges = np.asarray(source_edges, dtype=float)
    target_edges = np.asarray(target_edges, dtype=float)
    lower = np.maximum(target_edges[:-1, None], source_edges[None, :-1])
    upper = np.minimum(target_edges[1:, None], source_edges[None, 1:])
    overlap = np.clip(upper - lower, 0.0, None)
    widths = source_edges[1:] - source_edges[:-1]
    fractions = overlap / widths[None, :]
    fractions[fractions < OVERLAP_TOLERANCE] = 0.0
    return fractions


def _containing(source_edges: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Index of the source cell each centre falls in, clipped to the ends."""
    source_edges = np.asarray(source_edges, dtype=float)
    index = np.searchsorted(source_edges, centres, side="right") - 1
    return np.clip(index, 0, source_edges.size - 2)


def _on_the_grid(
    values: np.ndarray, fields: CellFields, nx: int, nz: int, *, fill: float
) -> np.ndarray:
    """An active-cell array placed into the full ``nx * nz`` grid.

    A restart array has one value per **active** cell, and SPE11-A's facies 7 has
    no pore volume, so OPM drops those cells: a 28x12 grid runs 312 cells, not
    336. Reshaping the array to the grid without placing it first is an error at
    best (it was: the first real run raised ``cannot reshape array of size 312``)
    and a silently rotated field at worst, on a grid where the active count
    happens to divide.

    ``fill`` is what an inactive cell gets: ``nan`` for an intensive quantity,
    which is how the benchmark says "not reported", and ``0.0`` for a mass,
    because a cell with no pore volume holds none.
    """
    flat = np.asarray(values, dtype=float)
    if flat.size == nx * nz:
        return flat  # every cell active, or already placed
    placed = fields.scatter(flat, fill=fill)
    if placed.size != nx * nz:
        raise ValueError(
            f"the run has {flat.size:,} active cells in a grid of "
            f"{placed.size:,}, which is not the {nx}x{nz} = {nx * nz:,} asked for"
        )
    return placed


def _intensive(values: np.ndarray, nx: int, nz: int) -> np.ndarray:
    """A field sampled onto the reporting grid, in ``(nz_rep, nx_rep)``."""
    x_centres, z_centres = reporting_centres()
    # The deck is indexed by depth; the reporting grid by height.
    depth_centres = DIMS[2] - z_centres
    i = _containing(np.linspace(0.0, DIMS[0], nx + 1), x_centres)
    k = _containing(np.linspace(0.0, DIMS[2], nz + 1), depth_centres)
    grid = np.asarray(values, dtype=float).reshape(nz, nx)
    return grid[np.ix_(k, i)]


def _extensive(values: np.ndarray, nx: int, nz: int) -> np.ndarray:
    """A per-cell *amount* distributed onto the reporting grid, conserving the total."""
    x_rep = np.linspace(0.0, DIMS[0], REPORTING_NX + 1)
    z_rep = np.linspace(0.0, DIMS[2], REPORTING_NZ + 1)
    weights_x = overlap_fractions(np.linspace(0.0, DIMS[0], nx + 1), x_rep)
    # Depth increases downward and height upward, so the reporting rows are the
    # depth rows reversed; building the weights on depth and flipping is clearer
    # than reasoning about a reversed axis inside the overlap.
    weights_z = overlap_fractions(np.linspace(0.0, DIMS[2], nz + 1), z_rep)
    grid = np.asarray(values, dtype=float).reshape(nz, nx)
    return np.flipud(weights_z @ grid @ weights_x.T)


def dense_table(fields: CellFields, *, step: int, nx: int, nz: int) -> np.ndarray:
    """The nine dense columns for one report step, as ``(33600, 9)``.

    Rows are ordered by z then x, which is the order the benchmark's checker
    sorts into before comparing.

    Args:
        fields: The run's per-cell arrays.
        step: Restart step; :func:`restart_index_for_hour` maps an hour to one.
        nx: Cells along x in the *simulation* grid.
        nz: Cells along z in the simulation grid.
    """
    pressure_bar = np.asarray(fields.field("PRESSURE", step), dtype=float)
    water_pressure = pressure_bar - np.asarray(fields.field("PCGW", step), dtype=float)
    sgas = np.abs(np.asarray(fields.field("SGAS", step), dtype=float))
    gas_density = np.asarray(fields.field("GAS_DEN", step), dtype=float)
    water_density = np.asarray(fields.field("WAT_DEN", step), dtype=float)
    pore_volume = np.asarray(fields.porv(), dtype=float)

    available = set(fields.keywords())
    dissolved = (
        np.asarray(fields.field("RSW", step), dtype=float)
        if "RSW" in available
        else np.zeros_like(sgas)
    )
    # RVW is absent from an immiscible run, and from a miscible one that did not
    # ask for it. Zero is the right reading -- no water in the gas -- and it is
    # what pyopmspe11 assumes.
    vaporised = (
        np.asarray(fields.field("RVW", step), dtype=float)
        if "RVW" in available
        else np.zeros_like(sgas)
    )

    x_co2 = dissolved / (dissolved + WATER_DENSITY_REFERENCE / GAS_DENSITY_REFERENCE)
    y_h2o = vaporised / (vaporised + GAS_DENSITY_REFERENCE / WATER_DENSITY_REFERENCE)

    # The mass uses the unmasked fields, deliberately: the reported plume edge is
    # cleaned up, the mass balance is not.
    mass = (1.0 - y_h2o) * sgas * gas_density * pore_volume + x_co2 * (
        1.0 - sgas
    ) * water_density * pore_volume

    has_gas = sgas > SGAS_THRESHOLD
    x_centres, z_centres = reporting_centres()
    x_grid, z_grid = np.meshgrid(x_centres, z_centres)

    def intensive(values: np.ndarray) -> np.ndarray:
        return _intensive(_on_the_grid(values, fields, nx, nz, fill=np.nan), nx, nz)

    columns = [
        np.round(x_grid, COORDINATE_DECIMALS),
        np.round(z_grid, COORDINATE_DECIMALS),
        intensive(1.0e5 * water_pressure),
        intensive(sgas * has_gas),
        intensive(x_co2),
        intensive(y_h2o * has_gas),
        intensive(gas_density * has_gas),
        intensive(water_density),
        _extensive(_on_the_grid(mass, fields, nx, nz, fill=0.0), nx, nz),
    ]
    return np.column_stack([column.ravel() for column in columns])


def write_dense(
    output_dir: str | Path,
    fields: CellFields,
    *,
    nx: int,
    nz: int,
    hours: tuple[int, ...] | None = None,
    header: bool = True,
) -> list[Path]:
    """Write one ``spe11a_spatial_map_<h>h.csv`` per hour; return the paths.

    Args:
        output_dir: Written here; created if missing.
        fields: The run's per-cell arrays.
        nx: Cells along x in the simulation grid.
        nz: Cells along z in the simulation grid.
        hours: Which hours to write. The default is all 121 the benchmark asks
            for, which is 4.07 million rows in all -- a few hundred megabytes, so
            a smaller selection is worth having while a case is being set up.
        header: Write the column names as a first line. The benchmark's reader
            accepts a file with or without one.
    """
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for hour in DENSE_TIMES_HOURS if hours is None else hours:
        table = dense_table(fields, step=restart_index_for_hour(hour), nx=nx, nz=nz)
        path = out / f"spe11a_spatial_map_{hour}h.csv"
        np.savetxt(
            path,
            table,
            delimiter=",",
            fmt="%.6e",
            header=", ".join(DENSE_COLUMNS) if header else "",
            comments="# " if header else "",
        )
        written.append(path)
    return written


# ── The sparse time series ──────────────────────────────────────────────────

#: The thirteen columns of ``spe11a_time_series.csv``, in the order the
#: benchmark's own checker counts and its assembler indexes.
SPARSE_COLUMNS = (
    "t [s]",
    "p1 [Pa]",
    "p2 [Pa]",
    "mobA [kg]",
    "immA [kg]",
    "dissA [kg]",
    "sealA [kg]",
    "mobB [kg]",
    "immB [kg]",
    "dissB [kg]",
    "sealB [kg]",
    "MC [m]",
    "sealTot [kg]",
)

#: Which ``FIPNUM`` regions make up each reported volume. Box C lies inside box
#: A's span, so its regions were taken out of A's and have to be added back --
#: pyopmspe11 adds region 4 for exactly this reason. ``seal`` is the facies-1
#: part, which is why FIPNUM splits facies 1 out of each box in the first place.
SPARSE_REGIONS = {
    "A": (2, 5, 4, 12),
    "seal_A": (5, 12),
    "B": (3, 6),
    "seal_B": (6,),
    "seal_outside": (7,),
}

#: The keywords that carry the CO2 mass split: mobile, trapped, dissolved.
MASS_KEYWORDS = {"mobile": "RGKMO", "trapped": "RGKTR", "dissolved": "RGMDS"}


def _summed(summary: Any, keyword: str, regions: tuple[int, ...]) -> np.ndarray | None:
    """``keyword`` summed over the regions the run actually has, or ``None``.

    A region with no cells is never written to the summary, and an SPE11-A grid
    really has none for region 12 (no facies-1 cell lies inside box C), so asking
    for every region on the list would refuse a perfectly good run.
    ``SummaryData.region_total`` refuses a missing region on purpose, so the list
    is filtered to what is there first -- and ``None`` comes back only when the
    keyword is absent altogether, which is a deck without the SUMMARY block.
    """
    present = [str(region) for region in regions if summary.region(keyword, region) is not None]
    if not present:
        return None
    return summary.region_total(keyword, present)


def sparse_series(
    summary: Any, model: Any, *, fields: Any | None = None
) -> tuple[np.ndarray, list[str]]:
    """The thirteen sparse columns, and a note for every column that is ``nan``.

    **Comparing with pyopmspe11's CSV:** p1 and p2 come from ``BWPR`` at the
    observation cells, as theirs do, but the box masses will differ a little.
    pyopmspe11 gives each observation point its own ``FIPNUM``, which takes that
    cell out of the box it sits in -- POP 1 is inside box A -- while here the
    regions stay about the boxes, so box A is complete. See the note beside
    :data:`~runsim.cases.spe11a.BOX_REGIONS`.

    Args:
        summary: A :class:`~runsim.io.summary.SummaryData` from a finished run.
        model: The :class:`~runsim.cases.spe11a.StaticModel` the deck was written
            from -- it holds the observation cells the pressures are read at.
        fields: The run's per-cell arrays, if the initial state is wanted. An
            OPM summary begins at the **end of the first report step**, not at
            zero -- a real run reports its first row at 1799.999 s -- and the
            benchmark's format check requires the first row at ``t = 0``. Given
            a reader, the row is prepended from restart step 0: the pressures as
            they were, and zero mass, because nothing has been injected yet.
            Without one the table starts where the summary does and a note says
            so, rather than a zero row being invented.

    Nothing is silently zero. A quantity the run does not carry becomes a ``nan``
    column, as the benchmark asks, and the reason is returned beside the table;
    the only quantity that is ``nan`` by design is ``MC``.
    """
    times = np.asarray(summary.days, dtype=float) * _SECONDS_PER_DAY
    columns: dict[str, np.ndarray] = {}
    notes: list[str] = []
    missing = np.full(times.shape, np.nan)

    for index, (i, k) in enumerate(model.observation_cells, start=1):
        block = f"{i + 1},1,{k + 1}"
        values = summary.block("BWPR", block)
        if values is None:
            columns[f"p{index}"] = missing.copy()
            notes.append(
                f"p{index} is nan: the run has no BWPR at block {block}. The deck's "
                "SUMMARY block must ask for it."
            )
        else:
            # METRIC summary pressures are bar; the benchmark wants Pa.
            columns[f"p{index}"] = np.asarray(values, dtype=float) * 1.0e5

    for box in ("A", "B"):
        for label, keyword in (
            ("mob", MASS_KEYWORDS["mobile"]),
            ("imm", MASS_KEYWORDS["trapped"]),
            ("diss", MASS_KEYWORDS["dissolved"]),
        ):
            total = _summed(summary, keyword, SPARSE_REGIONS[box])
            if total is None:
                columns[f"{label}{box}"] = missing.copy()
                notes.append(f"{label}{box} is nan: the run has no {keyword} regions.")
            else:
                columns[f"{label}{box}"] = total

        seal_parts = [
            _summed(summary, keyword, SPARSE_REGIONS[f"seal_{box}"])
            for keyword in MASS_KEYWORDS.values()
        ]
        if any(part is None for part in seal_parts):
            columns[f"seal{box}"] = missing.copy()
            notes.append(
                f"seal{box} is nan: the run is missing one of "
                f"{', '.join(MASS_KEYWORDS.values())} for the seal regions."
            )
        else:
            columns[f"seal{box}"] = sum(seal_parts)

    outside = [
        _summed(summary, keyword, SPARSE_REGIONS["seal_outside"])
        for keyword in MASS_KEYWORDS.values()
    ]
    if any(part is None for part in outside) or np.isnan(columns["sealA"]).any():
        columns["sealTot"] = missing.copy()
        notes.append("sealTot is nan: a part of the seal mass is missing (see above).")
    else:
        columns["sealTot"] = columns["sealA"] + columns["sealB"] + sum(outside)

    # P4. The convection measure is computed from the dense maps by the
    # benchmark's own `spe11x_calculate_convection.py`; JutulDarcy writes nan for
    # it too. A number here would be an invention.
    columns["MC"] = missing.copy()
    notes.append(
        "MC is nan by design: the convection measure over box C is post-processing "
        "from the dense maps for every participant, not a live measure."
    )

    table = np.column_stack(
        [
            times,
            columns["p1"],
            columns["p2"],
            columns["mobA"],
            columns["immA"],
            columns["dissA"],
            columns["sealA"],
            columns["mobB"],
            columns["immB"],
            columns["dissB"],
            columns["sealB"],
            columns["MC"],
            columns["sealTot"],
        ]
    )
    if times.size and times[0] > 0.0:
        initial = _initial_row(fields, model, table.shape[1])
        if initial is not None:
            table = np.vstack([initial, table])
        else:
            notes.append(
                f"the first reported time is {times[0]:.6g} s, not the 0 s the benchmark's "
                "format check requires: an OPM summary starts at the end of the first "
                "report step. Pass `fields=` to prepend the initial state."
            )
    return table, notes


def _initial_row(fields: Any, model: Any, width: int) -> np.ndarray | None:
    """The ``t = 0`` row from restart step 0, or ``None`` without a reader.

    Pressures as the run started, every mass zero: at time zero no CO2 has been
    injected, so a zero is a fact here rather than a stand-in for a number
    nobody computed.
    """
    if fields is None:
        return None
    try:
        pressure = np.asarray(fields.field("PRESSURE", 0), dtype=float)
        capillary = np.asarray(fields.field("PCGW", 0), dtype=float)
    except (KeyError, ValueError, OSError):
        return None

    water = 1.0e5 * (pressure - capillary)
    row = np.zeros(width)
    for index, (i, k) in enumerate(model.observation_cells, start=1):
        cell = i + k * model.nx
        row[index] = water[cell] if cell < water.size else np.nan
    row[0] = 0.0
    row[11] = np.nan  # MC, as everywhere else
    return row


#: The benchmark's sparse series has one row every ten minutes, 0 to 4.32e5 s: 721.
SPARSE_STEP_SECONDS = 600.0

#: A grid time this close to the run's first or last report counts as reached.
#: Summary times come through single precision, so a complete run can end at
#: 431999.96 s and a first report step of half an hour at 1799.999 s.
_TIME_TOLERANCE = 1.0


def resample_sparse(table: np.ndarray, step: float = SPARSE_STEP_SECONDS) -> np.ndarray:
    """A sparse table on the multiples of ``step``, linearly interpolated in time.

    Column 0 is time in seconds, increasing; the rest are interpolated against it,
    which is what pyopmspe11 does for the published OPM Flow results. The new times
    run from the first multiple of ``step`` the table reaches to the last, and
    **nothing is extrapolated**: a run that stopped early gives a shorter table. (The
    reference passes ``fill_value="extrapolate"``; this does not.) A column that is
    ``nan`` stays ``nan``.

    What interpolation cannot add is resolution the run did not have: where solver
    steps are further apart than ``step``, the rows between them are straight lines.
    The shipped flags cap a step at 0.02 day (1728 s), so that can happen after
    injection stops.

    Raises:
        ValueError: if ``step`` is not positive.
    """
    if not step > 0:
        raise ValueError(f"the time step must be positive, not {step!r}")
    table = np.asarray(table, dtype=float)
    times = table[:, 0]
    first = math.ceil((times[0] - _TIME_TOLERANCE) / step)
    last = math.floor((times[-1] + _TIME_TOLERANCE) / step)
    grid = np.arange(first, last + 1) * step
    columns = [np.interp(grid, times, table[:, j]) for j in range(1, table.shape[1])]
    return np.column_stack([grid, *columns])


def write_sparse(
    output_dir: str | Path,
    summary: Any,
    model: Any,
    *,
    fields: Any | None = None,
    header: bool = True,
    step: float | None = SPARSE_STEP_SECONDS,
) -> tuple[Path, list[str]]:
    """Write ``spe11a_time_series.csv``; return its path and the ``nan`` notes.

    The file is on the benchmark's own times, one row every ``step`` seconds (see
    :func:`resample_sparse`); ``step=None`` writes the rows as the run reported them,
    one per summary record. :func:`sparse_series` itself returns the latter.

    The benchmark's checker wants the first row at ``t = 0`` and the last at
    ``t = 4.32e5`` s. Both come from the run, so a run that stopped early
    produces a file the checker will reject -- which is the honest outcome, and
    this says so rather than padding the table to length.
    """
    table, notes = sparse_series(summary, model, fields=fields)
    reached = float(table[-1, 0]) if table.size else float("nan")
    if step is not None:
        table = resample_sparse(table, step)
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "spe11a_time_series.csv"
    np.savetxt(
        path,
        table,
        delimiter=",",
        fmt="%.6e",
        header=", ".join(SPARSE_COLUMNS) if header else "",
        comments="# " if header else "",
    )
    first = float(table[0, 0]) if table.size else float("nan")
    if first != 0.0:
        notes.append(
            f"the first reported time is {first:.6g} s, not 0 s: the benchmark's format "
            "check rejects that. Pass `fields=` so the initial state can be prepended."
        )
    final = float(table[-1, 0]) if table.size else float("nan")
    if not np.isclose(final, 4.32e5, rtol=1e-6):
        notes.append(
            f"the last row is at {final:.6g} s (the run reached {reached:.6g} s), not the "
            "4.32e5 s (120 h) the benchmark's format check requires"
        )
    return path, notes
