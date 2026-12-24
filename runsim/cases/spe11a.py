"""SPE11-A (CSP11A), the lab-scale CO2 case: its static model, from the benchmark geometry.

SPE11-A is the 2.8 m x 1.2 m x 1 cm flow rig of the 11th SPE Comparative Solution
Project: seven facies in a faulted, layered pattern, CO2 injected at two points
for five hours and watched for 120. This module builds what every SPE11-A deck
needs before any simulator is involved -- which cell is which facies, its
permeability and porosity, and which reporting region (``FIPNUM``) it belongs to.

**Where the geometry comes from.** The facies boundaries are the benchmark's own,
read from ``runsim/data/spe11/{points,facies_coordinates}.geo``: 294 points and
32 closed curves, vendored from `pyopmspe11
<https://github.com/OPM/pyopmspe11>`_ (MIT, NORCE and Dennis Glaeser / IWS
Stuttgart; ``LICENSE.pyopmspe11`` beside them, and a ``THIRD_PARTY.md`` entry).
Those files are themselves modified from the benchmark's ``spe11a.geo``. The
reading and the mapping below are a reimplementation rather than a copy, for one
practical reason: pyopmspe11 tests cell centres against the polygons with
``shapely``, and runsim is not taking a new dependency for a point-in-polygon
test (:func:`_inside` is ray casting over the polygon's edges, in numpy).

**Frames.** A ``.geo`` point is ``(x, height above the bottom)``. Cells, like
every Eclipse deck, are indexed by **depth below the top**, so the polygons are
converted once on reading (``depth = 1.2 - height``). The benchmark's reporting
boxes are quoted as heights, so :func:`fipnum_at` converts back. Getting this
backwards puts box A at the top of the rig instead of the bottom, which is why
it is stated here and asserted in the tests.

**What is deliberately not here.** The deck text, the saturation-function tables
and the dense reporting grid. This module is the static model only; it is what
the other three need, and it is the part that can be checked without a
simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from runsim.cases.base import Case
from runsim.optimize.base import ControlSpec

__all__ = [
    "BOXES",
    "OPM_FLAGS",
    "Spe11aCase",
    "DIMS",
    "FIPNUM_MEANING",
    "ROCK",
    "SATURATION",
    "SCHEDULE",
    "WELLS",
    "StaticModel",
    "facies_at",
    "facies_polygons",
    "fipnum_at",
    "static_model",
]

#: Where the vendored benchmark geometry lives.
GEOMETRY_DIR = Path(__file__).resolve().parent.parent / "data" / "spe11"

#: Length (x), width (y), height (z) of the rig in metres.
DIMS = (2.8, 0.01, 1.2)

#: Injection points, ``(x, y, height above the bottom)`` in metres: well 1 low on
#: the left, well 2 higher on the right.
WELLS = ((0.9, 0.005, 0.3), (1.7, 0.005, 0.7))

#: The reporting boxes as ``(xmin, xmax, zmin, zmax)``, z being **height above
#: the bottom** -- the benchmark's own frame. From ``specification.jl`` in
#: JutulDarcy and ``spe11a.toml`` in pyopmspe11, which agree.
BOXES = {
    "A": (1.1, 2.8, 0.0, 0.6),
    "B": (0.0, 1.1, 0.6, 1.2),
    "C": (1.1, 2.6, 0.1, 0.4),
}

#: Permeability [mD] and porosity [-] per facies, 1 to 7. Facies 7 is the
#: impermeable seal: no permeability and no pore volume, so those cells hold
#: nothing and transmit nothing.
ROCK = (
    (44529.9988, 0.44),
    (506624.985, 0.43),
    (1013249.97, 0.44),
    (2026499.95, 0.45),
    (4052999.88, 0.43),
    (10132499.7, 0.46),
    (0.0, 0.0),
)

#: Saturation-function properties per facies, 1 to 7:
#: ``(swi, sni, pen [Pa], penmax [Pa], npoints)``. The benchmark's own
#: ``r1_Cart_1cm`` values, which cap capillary pressure at 9.5e4 Pa.
SATURATION = (
    (0.32, 0.1, 1500.0, 9.5e4, 1000),
    (0.14, 0.1, 300.0, 9.5e4, 1000),
    (0.12, 0.1, 100.0, 9.5e4, 1000),
    (0.12, 0.1, 25.0, 9.5e4, 1000),
    (0.12, 0.1, 10.0, 9.5e4, 1000),
    (0.10, 0.1, 1.0, 9.5e4, 1000),
    (0.0, 0.0, 0.0, 9.5e4, 2),
)

#: The benchmark schedule: ``(hours, report every [hours], well 1 [kg/s], well 2
#: [kg/s])``. Well 1 alone for 2.5 h, both for 2.5 h, then 115 h of nothing --
#: the 120 hours the measurables are reported over.
SCHEDULE = (
    (2.5, 0.5, 1.7e-7, 0.0),
    (2.5, 0.5, 1.7e-7, 1.7e-7),
    (115.0, 1.0, 0.0, 0.0),
)

#: The two Pressure Observation Points, ``(x, height above the bottom)`` in
#: metres, from the benchmark description: the P1 sparse measurable is the
#: pressure at these points.
OBSERVATION_POINTS = ((1.5, 0.5), (1.7, 1.1))

#: Datum pressure [Pa] and the isothermal temperature [degC].
DATUM_PRESSURE = 1.1e5
TEMPERATURE = 20.0

#: Molecular diffusion [m2/s] in the liquid and in the gas, as the benchmark states
#: it. A METRIC deck reads these in **m2/day**, so they are converted where written.
#: OPM Flow 2026.04 then applies the liquid one several hundred times weaker than
#: written (see :func:`write_deck`); the deck states the benchmark's value and does
#: not compensate.
DIFFUSION_IN_LIQUID, DIFFUSION_IN_GAS = 1.0e-9, 1.6e-5

#: What each ``FIPNUM`` means. The boxes need their own regions because that is
#: how the sparse measurables are summed on OPM Flow (``RGKMO``/``RGKTR``/
#: ``RGMDS`` per region); facies 1 is split out of each box because the
#: benchmark reports box A and B separately from the facies-1 seal around them.
FIPNUM_MEANING = {
    1: "outside every box, not facies 1",
    2: "box A, not facies 1",
    3: "box B, not facies 1",
    4: "box C, not facies 1",
    5: "box A, facies 1",
    6: "box B, facies 1",
    7: "facies 1, outside every box",
    12: "box C, facies 1",
}

#: The regions making up each box, for :meth:`~runsim.io.summary.SummaryData.region_total`.
BOX_REGIONS = {"A": (2, 5), "B": (3, 6), "C": (4, 12)}

#: The default grid of :class:`Spe11aCase`: the benchmark's 1 cm.
REPORTING_NX_DEFAULT, REPORTING_NZ_DEFAULT = 280, 120

#: The three keywords that add up to "the CO2 in there", for the case objective.
MASS_KEYWORDS_FOR_CASE = ("RGKMO", "RGKTR", "RGMDS")

# One deliberate divergence from pyopmspe11, recorded here rather than buried:
# it gives each observation point its own FIPNUM (8 and 9), overwriting whatever
# region that cell had, and reads the P1 pressure from the region. POP 1 sits
# inside box A, so box A's reported mass is then short by that cell. Here the
# regions stay about the boxes and the observation pressure is read as a *block*
# vector at the cell (`BPR`), which `SummaryData.block()` exists for. The facies
# map is pyopmspe11's exactly; this is the one thing that is not.


@dataclass(frozen=True)
class StaticModel:
    """The cell-by-cell static model of an SPE11-A grid.

    Arrays are in Eclipse global order (i fastest, then k), which is what a
    ``GRID``/``REGIONS`` include file wants.

    Attributes:
        nx: Cells along x.
        nz: Cells along z (depth).
        x_vertices: ``nx + 1`` cell boundaries along x, in metres.
        z_vertices: ``nz + 1`` cell boundaries by depth below the top, in metres.
        facies: Facies 1 to 7 per cell.
        fipnum: Reporting region per cell; see :data:`FIPNUM_MEANING`.
        permx: Permeability [mD] per cell.
        poro: Porosity per cell.
        well_cells: ``(i, k)`` of the two injection cells, zero-based.
        observation_cells: ``(i, k)`` of the two Pressure Observation Points.
    """

    nx: int
    nz: int
    x_vertices: np.ndarray
    z_vertices: np.ndarray
    facies: np.ndarray
    fipnum: np.ndarray
    permx: np.ndarray
    poro: np.ndarray
    well_cells: tuple[tuple[int, int], tuple[int, int]]
    observation_cells: tuple[tuple[int, int], tuple[int, int]]

    @property
    def n_cells(self) -> int:
        return self.nx * self.nz

    def box_cells(self, box: str) -> np.ndarray:
        """A boolean mask of the cells in one reporting box."""
        regions = BOX_REGIONS[box.upper()]
        return np.isin(self.fipnum, regions)


def _parse_points(path: Path) -> np.ndarray:
    """``Point(n) = {x, height, 0, 0};`` rows, as ``(x, depth)`` in metres.

    The height is flipped to a depth below the top here, once, so everything
    downstream shares the deck's frame.
    """
    points: list[tuple[float, float]] = []
    for line in path.read_text(encoding="utf8").splitlines():
        if not line.startswith("Point("):
            continue
        inside = line[line.index("{") + 1 : line.rindex("}")]
        x_raw, height_raw = inside.split(",")[:2]
        points.append((float(x_raw), DIMS[2] - float(height_raw)))
    if not points:
        raise ValueError(f"no Point rows in {path}")
    return np.asarray(points, dtype=float)


def _parse_curves(path: Path) -> tuple[list[tuple[int, int]], list[tuple[int, list[int]]]]:
    """The ``Line`` rows and, per facies, the ``Curve Loop`` rows of a facies file.

    A ``// Facies n`` comment is what separates one facies' loops from the next,
    so the comments are structure, not decoration -- which is why this reads the
    file rather than hard-coding 32 loops.
    """
    lines: list[tuple[int, int]] = []
    loops: list[tuple[int, list[int]]] = []
    facies = 0
    for line in path.read_text(encoding="utf8").splitlines():
        if line.startswith("Line("):
            a, b = line[line.index("{") + 1 : line.rindex("}")].split(",")
            lines.append((int(a), int(b)))
        elif line.startswith("Curve Loop("):
            body = line[line.index("{") + 1 : line.rindex("}")]
            loops.append((facies, [int(token) for token in body.split(",")]))
        elif line.startswith("// Facies"):
            facies += 1
        # Everything else (the SPDX header, `Include`) carries no geometry.
    if not lines or not loops:
        raise ValueError(f"no Line or Curve Loop rows in {path}")
    return lines, loops


@lru_cache(maxsize=1)
def facies_polygons() -> tuple[tuple[int, np.ndarray], ...]:
    """The benchmark's facies boundaries as ``(facies, polygon)`` pairs.

    Each polygon is an ``(n, 2)`` array of ``(x, depth)`` vertices, closed (the
    last vertex repeats the first). A curve loop names its edges by signed line
    number: a negative number traverses that line backwards, which is how gmsh
    writes a loop that is not in drawing order.
    """
    points = _parse_points(GEOMETRY_DIR / "points.geo")
    lines, loops = _parse_curves(GEOMETRY_DIR / "facies_coordinates.geo")

    polygons: list[tuple[int, np.ndarray]] = []
    for facies, loop in loops:
        first = lines[abs(loop[0]) - 1]
        vertices = [points[first[0] - 1], points[first[1] - 1]]
        for signed in loop[1:]:
            start, end = lines[abs(signed) - 1]
            vertices.append(points[(start if signed < 0 else end) - 1])
        vertices.append(vertices[0])
        polygons.append((facies, np.asarray(vertices, dtype=float)))
    return tuple(polygons)


def _inside(polygon: np.ndarray, x: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """Which of the points are inside a closed polygon. Ray casting, vectorised.

    A horizontal ray is cast from each point and the crossings of the polygon's
    edges are counted: an odd count is inside. Points exactly on an edge are
    decided by floating-point luck, which is acceptable here and no worse than
    the ``shapely`` original -- the geometry is given to eight decimals and the
    cells are centimetres, so no cell centre lands on a boundary. A cell that
    ends up in no polygon at all is **refused** by :func:`facies_at` rather than
    defaulted, which is what keeps that assumption honest.
    """
    x_start, depth_start = polygon[:-1, 0], polygon[:-1, 1]
    x_end, depth_end = polygon[1:, 0], polygon[1:, 1]

    inside = np.zeros(x.shape, dtype=bool)
    for ax, az, bx, bz in zip(x_start, depth_start, x_end, depth_end, strict=True):
        if az == bz:
            continue  # a horizontal edge is parallel to the ray: no crossing
        straddles = (az > depth) != (bz > depth)
        crossing_x = ax + (depth - az) * (bx - ax) / (bz - az)
        inside ^= straddles & (x < crossing_x)
    return inside


def facies_at(x: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """The facies (1 to 7) of each point, given ``x`` and depth below the top.

    Raises:
        ValueError: If any point falls in no facies polygon. The benchmark's
            polygons tile the rig, so that means the point is outside the
            geometry or the geometry did not load -- either way a silent default
            would put rock where the benchmark has none.
    """
    x = np.asarray(x, dtype=float)
    depth = np.asarray(depth, dtype=float)
    facies = np.zeros(x.shape, dtype=np.uint8)
    for number, polygon in facies_polygons():
        unassigned = facies == 0
        if not unassigned.any():
            break
        hit = np.zeros(x.shape, dtype=bool)
        hit[unassigned] = _inside(polygon, x[unassigned], depth[unassigned])
        facies[hit] = number
    missing = int((facies == 0).sum())
    if missing:
        first = np.argmax(facies == 0)
        raise ValueError(
            f"{missing:,} of {facies.size:,} points fall in no SPE11-A facies, "
            f"the first at x={float(x.ravel()[first]):.4f} m, "
            f"depth={float(depth.ravel()[first]):.4f} m"
        )
    return facies


def fipnum_at(x: np.ndarray, depth: np.ndarray, facies: np.ndarray) -> np.ndarray:
    """The reporting region of each cell; see :data:`FIPNUM_MEANING`.

    The boxes are tested in the order B, C, A, which is the benchmark's: box C
    lies inside the span of box A, so a cell in both is reported as C.
    """
    height = DIMS[2] - np.asarray(depth, dtype=float)
    x = np.asarray(x, dtype=float)
    facies = np.asarray(facies)

    fipnum = np.where(facies == 1, 7, 1).astype(np.uint8)
    for box, (in_box, in_facies_1) in (
        ("B", (3, 6)),
        ("C", (4, 12)),
        ("A", (2, 5)),
    ):
        xmin, xmax, zmin, zmax = BOXES[box]
        mask = (x >= xmin) & (x <= xmax) & (height >= zmin) & (height <= zmax)
        # Later boxes must not overwrite an earlier one's cells.
        mask &= np.isin(fipnum, (1, 7))
        fipnum[mask & (facies == 1)] = in_facies_1
        fipnum[mask & (facies != 1)] = in_box
    return fipnum


def static_model(nx: int = 280, nz: int = 120) -> StaticModel:
    """The static model on a uniform grid; the default is the benchmark's 1 cm.

    Args:
        nx: Cells along the 2.8 m length.
        nz: Cells along the 1.2 m height.
    """
    if nx < 1 or nz < 1:
        raise ValueError(f"a grid needs at least one cell in each direction, got {nx}x{nz}")

    x_vertices = np.linspace(0.0, DIMS[0], nx + 1)
    z_vertices = np.linspace(0.0, DIMS[2], nz + 1)
    x_centres = 0.5 * (x_vertices[:-1] + x_vertices[1:])
    z_centres = 0.5 * (z_vertices[:-1] + z_vertices[1:])

    # Global order: i fastest, then k -- the order a GRID include file is read in.
    x_grid, z_grid = np.meshgrid(x_centres, z_centres)
    x_flat, z_flat = x_grid.ravel(), z_grid.ravel()

    facies = facies_at(x_flat, z_flat)
    fipnum = fipnum_at(x_flat, z_flat, facies)
    permx = np.asarray([ROCK[number - 1][0] for number in facies], dtype=float)
    poro = np.asarray([ROCK[number - 1][1] for number in facies], dtype=float)

    # The nearest cell centre, which is what pyopmspe11 does (`argmin` of the
    # distance) and what the published OPM Flow results were produced with. The
    # heights the benchmark quotes become depths first; forgetting that
    # conversion injects into the mirror image of the rig, and pyopmspe11 makes
    # it when it reads its own configuration.
    def nearest(position: float, centres: np.ndarray) -> int:
        return int(np.argmin(np.abs(centres - position)))

    well_cells = tuple(
        (nearest(well[0], x_centres), nearest(DIMS[2] - well[2], z_centres)) for well in WELLS
    )
    observation_cells = tuple(
        (nearest(point[0], x_centres), nearest(DIMS[2] - point[1], z_centres))
        for point in OBSERVATION_POINTS
    )

    return StaticModel(
        nx=nx,
        nz=nz,
        x_vertices=x_vertices,
        z_vertices=z_vertices,
        facies=facies,
        fipnum=fipnum,
        permx=permx,
        poro=poro,
        well_cells=(well_cells[0], well_cells[1]),
        observation_cells=(observation_cells[0], observation_cells[1]),
    )


# ── The deck ────────────────────────────────────────────────────────────────

#: Seconds in a day, for turning the schedule into ``TSTEP`` days.
_SECONDS_PER_DAY = 86400.0


def _krw(s_w: np.ndarray, swi: float) -> np.ndarray:
    """Brine relative permeability, the benchmark's own expression."""
    return np.maximum(0.0, (s_w - swi) / (1.0 - swi)) ** 2


def _krn(s_w: np.ndarray, sni: float) -> np.ndarray:
    """CO2 relative permeability, the benchmark's own expression."""
    return np.maximum(0.0, (1.0 - s_w - sni) / (1.0 - sni)) ** 2


def _pcap(s_w: np.ndarray, swi: float, pen: float, penmax: float) -> np.ndarray:
    """Capillary pressure [Pa], capped at ``penmax`` at and below ``swi``.

    The expression is the benchmark's: an error function of the normalised
    brine saturation to the power -1/2, which diverges as the saturation reaches
    ``swi`` -- hence the cap, which is also what makes the table finite.
    """
    from math import erf, pi, sqrt

    normalised = (s_w - swi) / (1.0 - swi)
    out = np.full(np.shape(s_w), penmax, dtype=float)
    above = normalised > 0.0
    for index in np.nonzero(above)[0]:
        argument = pen * normalised[index] ** (-0.5) * sqrt(pi) / (penmax * 2.0)
        out[index] = penmax * erf(argument)
    return out


def saturation_tables() -> str:
    """The ``SGWFN`` tables, one per facies: ``s_g  krg  krw  pcgw[bar]``.

    Evaluated from the benchmark's analytic expressions at the sample points it
    prescribes (``SATURATION``'s last column), the same way pyopmspe11's
    generated script does -- including the cap, which is why the table is finite
    at residual brine.
    """
    rows = [
        "-- SPE11-A saturation functions, one SGWFN table per facies (SATNUM = facies).",
        "-- Evaluated from the benchmark's own expressions; see runsim/cases/spe11a.py.",
        "SGWFN",
    ]
    for swi, sni, pen, penmax, npoints in SATURATION:
        s_w = np.flip(np.linspace(0.0, 1.0, int(npoints)))
        krn = _krn(s_w, sni)
        krw = _krw(s_w, swi)
        pcap = _pcap(s_w, swi, pen, penmax)
        for s_water, gas_perm, water_perm, pressure in zip(s_w, krn, krw, pcap, strict=True):
            rows.append(f"{1.0 - s_water:E} {gas_perm:E} {water_perm:E} {pressure / 1.0e5:E}")
        rows.append("/")
    return "\n".join(rows) + "\n"


def _keyword_include(name: str, values: np.ndarray, per_line: int = 20) -> str:
    """One integer array as an include file: ``NAME`` then the values then ``/``."""
    text = [f"-- SPE11-A {name}, written by runsim.cases.spe11a.", name]
    flat = np.asarray(values).ravel()
    for start in range(0, flat.size, per_line):
        text.append(" ".join(str(int(value)) for value in flat[start : start + per_line]))
    text.append("/")
    return "\n".join(text) + "\n"


#: Where :meth:`Spe11aCase.prepare` puts the deck, relative to the output
#: directory. **It must not equal the deck's base name** (``SPE11A``), even
#: ignoring case, and that is not a style preference: ``resdata`` scans the
#: directory of a summary case for sibling files, and a *non-empty* directory
#: whose name matches the base name case-insensitively makes it pass ``NULL`` to
#: ``strlen`` and die -- ``numeric_extension_predicate`` via
#: ``rd_select_filelist``, a hard ``SIGSEGV``, not an exception one can catch.
#: With the deck in ``<out>/spe11a/`` and results written next to it, every
#: ``SummaryData.from_eclipse`` on the run crashed the interpreter. Routing
#: through :func:`runsim.cases.run_case` hid it, because that writes results to
#: ``<out>/runs/spe11a/<simulator>/`` where no such sibling exists.
#: ``tests/test_spe11a_case.py`` pins the invariant.
DECK_SUBDIRECTORY = "deck"


def write_deck(
    output_dir: str | Path,
    *,
    nx: int = 280,
    nz: int = 120,
    rates: tuple[float, float] | None = None,
    case_name: str = "SPE11A",
) -> Path:
    """Write a runnable SPE11-A deck and its includes; return the ``.DATA`` path.

    Args:
        output_dir: Written here; created if missing.
        nx: Cells along the 2.8 m length. 280 is the benchmark's 1 cm.
        nz: Cells along the 1.2 m height.
        rates: CO2 mass rate per well [kg/s], overriding the benchmark's
            ``1.7e-7`` for both. The schedule's *shape* (well 1 alone, then
            both, then neither) is the benchmark's and is not an argument: it is
            the protocol, not a setting.
        case_name: Base name for the deck and its include files.

    The deck is ``CO2STORE`` with dissolution (``DISGASW``/``VAPWAT``),
    isothermal at 20 degC, a constant-pressure top boundary
    (``BCCON``/``BCPROP``, the same records pyopmspe11's template writes for its
    default ``spe11aBC = 0``, with the water pressure raised by facies 1's entry
    pressure), and a ``SUMMARY``
    block that asks for exactly what the sparse measurables need: ``RGKMO``,
    ``RGKTR`` and ``RGMDS`` per region (summed over a box's regions), and
    ``BWPR`` at the two observation points.

    **Checked against the 21 published submissions** (DaRUS,
    `doi:10.18419/DARUS-4750 <https://doi.org/10.18419/DARUS-4750>`_, CC BY 4.0), on
    OPM Flow. "Boxes A+B" is the mobile, immobile and dissolved CO2 in both boxes; the
    ``seal`` columns are subsets of those (the facies-1 part of each box) and are not
    added -- an earlier version of this comparison added them, double-counting that
    mass on both sides.

    **Diffusion was wrong until 2026-11-28.** The deck carried the benchmark's
    coefficients, stated per second, where a METRIC deck reads them per day, so OPM
    diffused 86400 times too slowly (see :data:`DIFFUSION_IN_LIQUID`). The coarse
    grids below were re-run with it fixed.

    **OPM's diffusion is weak even when written correctly.** On two water cells, OPM
    Flow 2026.04 applied ``DIFFAWAT`` as about D (1 + Rs) / 534, with Rs the
    dissolved gas ratio in sm3/sm3: D / 357 at Rs = 0.5, D / 529 near zero, the same
    at any porosity, pressure and temperature tried, and linear in D (measured
    2026-11-28 and again 2026-12-11; not confirmed with OPM's developers). So
    molecular diffusion hardly acts in this deck, and fixing
    the units changed little: on 280 x 120, up to 34 hours, the corrected and the
    defective deck differed by less than 0.5% in every mass column compared.

    ================  ========  ===================  =========  ===========
    grid              cells     boxes A+B at 120 h   x median   wall, 1 core
    ================  ========  ===================  =========  ===========
    28 x 12           312       2.43e-03 kg          1.12       4 s
    56 x 24           1,241     2.30e-03 kg          1.06       56 s
    84 x 36           2,789     2.28e-03 kg          1.05       145 s
    ================  ========  ===================  =========  ===========

    The participants span 2.06e-03 to 2.52e-03 kg (median 2.17e-03) and agree with
    each other to within a factor of 1.3; the total is inside that range on all
    three grids, and so is ``dissA``. ``tests/test_spe11a_participants.py`` checks
    that, and the mass balance and the convergence, against all 21 wherever OPM Flow
    can run.

    Only those two columns are claimed. At 120 h each of the three grids is outside
    the range in others (``mobA`` above it on all three). Numerical mixing on cells
    of 3 to 10 cm, and the weak diffusion above, are why these grids give almost
    the same answer with the diffusion units wrong, right or absent.

    **At the benchmark's own 280 x 120 grid it reproduces OPM's own submissions.**
    ``opm1`` and ``opm2`` have this problem size (62,070 unknowns, two per cell).
    The full 120 h ran on 2026-11-27 (14.6 hours of one core, 326,074 steps, every
    one converged; diffusion units still wrong, which at this strength matters
    little). At 5, 20, 60 and 120 h every mass column of at least 1e-5 kg was within
    3.3% of ``opm1``:

    =========  ========  ========  ========  =====================================
    at 120 h   runsim    opm1      opm2      all 21: min / median / max
    =========  ========  ========  ========  =====================================
    mobA       9.83e-04  9.68e-04  9.68e-04  0 / 6.35e-04 / 9.72e-04
    dissA      5.79e-04  5.99e-04  6.00e-04  5.82e-04 / 1.02e-03 / 2.02e-03
    =========  ========  ========  ========  =====================================

    So against all 21 it is **not** inside the range late on: ``mobA`` is above it
    from 30 h at the latest and ``dissA`` below it at 120 h, by 1.2% and 0.4% at
    120 h. The submissions themselves split there. ``opm1`` and ``opm2`` hold
    ``mobA`` almost constant after 8 h, as this run does; ``opm3`` (about 50,900
    cells) and ``opm4`` (3.1 million) dissolve most of it (1.4e-04 and 1.2e-04 kg
    left at 120 h). The late-time answer depends on the grid; which grid property
    matters has not been established here.

    **Box B is the grid, not the physics.** On the 2 to 10 cm grids it is empty or
    late: gas reaches it up a channel that is about 4 cm across at its narrowest
    (measured on the facies map; the same at 1 cm and at 0.5 cm cells), which the
    coarse grids cannot carry, and only 140 x 60 starts to. At 1 cm it fills on time
    and in the right amount (``mobB`` 1.6e-04 and ``dissB`` 6.9e-04 kg at 5 h, against
    medians of 1.3e-04 and 6.3e-04; a run with the diffusion units still wrong). Earlier
    text here blamed a missing process; that came from a snapshot at day 2.89, when
    coarse-grid numerical dissolution inflates ``dissB``, and is withdrawn. The
    benchmark's ``DISPERC`` changed nothing when tried, also before the diffusion fix.

    **What the pressures do not show.** ``p1`` and ``p2`` agree with the
    participants to 0.1%, at every grid, and say very little: in a 1 cm-thick rig
    injecting 1.7e-7 kg/s they are almost purely hydrostatic. They were once
    quoted as evidence that the flow solution was right, on a run that had
    simulated nothing.

    **Not run:** the full 120 h at 280 x 120 with the diffusion units fixed (stopped
    at 36 h, having shown no difference), and 140 x 60 with the current flags (with
    the earlier ones it aborted on day 2.9). The fine grids are expensive on one
    core -- see :data:`OPM_FLAGS`.
    """
    model = static_model(nx, nz)
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    well_rates = (SCHEDULE[0][2], SCHEDULE[1][3]) if rates is None else rates
    if any(rate < 0 for rate in well_rates):
        raise ValueError(f"an injection rate cannot be negative: {well_rates}")

    (out / f"{case_name}_FLUXNUM.INC").write_text(
        _keyword_include("FLUXNUM", model.facies), encoding="utf8"
    )
    (out / f"{case_name}_FIPNUM.INC").write_text(
        _keyword_include("FIPNUM", model.fipnum), encoding="utf8"
    )
    (out / f"{case_name}_TABLES.INC").write_text(saturation_tables(), encoding="utf8")

    deck = out / f"{case_name}.DATA"
    deck.write_text(_deck_text(model, case_name=case_name, rates=well_rates), encoding="utf8")
    return deck


def _schedule_text(model: StaticModel, rates: tuple[float, float]) -> str:
    """``SOURCE``/``TSTEP`` for the benchmark's three periods.

    **Injection is a mass source, not a well.** The benchmark's own 280 x 120
    configuration (pyopmspe11's ``r1_Cart_1cm``) sets ``radius = [0, 0]``, which
    is how it asks for ``SOURCE`` instead of ``WELSPECS``/``COMPDAT``/``WCONINJE``,
    and so does this. A well here is a bad idea, measured: at 1.7e-7 kg/s into one
    1 cm cell the well model does not converge (``Well INJ0 did not converge in 50
    inner iterations ... gets STOPPED``), and the only way to make OPM carry on was
    to enable tuning, which made it accept every time step *unconverged* -- so the
    run looked fine and had simulated nothing. ``SOURCE`` takes the mass rate
    directly, in kg/day, with no density conversion to get wrong.
    """
    blocks = []
    for hours, report_every, share_1, share_2 in SCHEDULE:
        # The schedule constant carries the benchmark's rates; a caller's
        # override scales each well's *on/off* pattern, so the protocol is kept.
        active = (
            rates[0] if share_1 > 0 else 0.0,
            rates[1] if share_2 > 0 else 0.0,
        )
        lines = ["SOURCE"]
        for (i, k), rate in zip(model.well_cells, active, strict=True):
            lines.append(f"{i + 1} 1 {k + 1} GAS {rate * _SECONDS_PER_DAY:E} /")
        lines.append("/")

        steps = max(1, round(hours / report_every))
        length = report_every * 3600.0 / _SECONDS_PER_DAY
        prefix = f"{steps}*" if steps > 1 else ""
        lines.append("")
        lines.append("TSTEP")
        lines.append(f"{prefix}{length:.9f} /")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _deck_text(model: StaticModel, *, case_name: str, rates: tuple[float, float]) -> str:
    """The ``.DATA`` deck, section by section."""
    nx, nz = model.nx, model.nz
    n_cells = nx * nz
    dx, dz = DIMS[0] / nx, DIMS[2] / nz
    boundary_pressure = (DATUM_PRESSURE + SATURATION[0][2]) / 1.0e5
    liquid_diffusion = f"{DIFFUSION_IN_LIQUID * _SECONDS_PER_DAY:.6g}"
    gas_diffusion = f"{DIFFUSION_IN_GAS * _SECONDS_PER_DAY:.6g}"

    observations = "\n".join(f"{i + 1} 1 {k + 1} /" for i, k in model.observation_cells)
    rock_regions = "\n".join(
        f"PORO    {porosity:E} {facies} F /\nPERMX   {permeability:E} {facies} F /\n"
        f"PERMY   {permeability:E} {facies} F /\nPERMZ   {permeability:E} {facies} F /"
        for facies, (permeability, porosity) in enumerate(ROCK, start=1)
    )

    return f"""\
-- SPE11-A (CSP11A) for OPM Flow, written by runsim.cases.spe11a. (JutulDarcy has not run it.)
-- Geometry: the benchmark's own facies boundaries (MIT; see THIRD_PARTY.md).
-- Protocol: the SPE11 description -- 1.7e-7 kg/s per well, well 1 for 5 h,
-- well 2 from 2.5 h, reported over 120 h.
-- Injection is a SOURCE (kg/day), as in the benchmark's own 280 x 120 setup.
----------------------------------------------------------------------------
RUNSPEC
----------------------------------------------------------------------------
DIMENS
{nx} 1 {nz} /

EQLDIMS
/

TABDIMS
7 /

WATER
GAS
CO2STORE
DISGASW
VAPWAT
DIFFUSE

METRIC

START
1 JAN 2025 /

UNIFOUT
----------------------------------------------------------------------------
GRID
----------------------------------------------------------------------------
INIT

DX
{n_cells}*{dx:.9f} /

DY
{n_cells}*{DIMS[1]} /

DZ
{n_cells}*{dz:.9f} /

TOPS
{nx}*0 /

INCLUDE
'{case_name}_FLUXNUM.INC' /

EQUALREG
{rock_regions}
/

BCCON
1 1 {nx} 1 1 1 1 Z- /
/
----------------------------------------------------------------------------
PROPS
----------------------------------------------------------------------------
INCLUDE
'{case_name}_TABLES.INC' /

DIFFAWAT
{liquid_diffusion} {liquid_diffusion} /

DIFFAGAS
{gas_diffusion} {gas_diffusion} /

THCO2MIX
NONE NONE NONE /
----------------------------------------------------------------------------
REGIONS
----------------------------------------------------------------------------
COPY
FLUXNUM SATNUM /
/

INCLUDE
'{case_name}_FIPNUM.INC' /
----------------------------------------------------------------------------
SOLUTION
----------------------------------------------------------------------------
EQUIL
0 {DATUM_PRESSURE / 1.0e5} 0 0 0 0 1 1 0 /

RPTRST
BASIC=2 DEN PCGW RSWSAT /

RTEMPVD
0 {TEMPERATURE}
{DIMS[2]} {TEMPERATURE} /
----------------------------------------------------------------------------
SUMMARY
----------------------------------------------------------------------------
PERFORMA

FGMIP

-- No FGIT/WGIT: injection is a SOURCE, not a well, so they would read zero and look
-- like a failure. The mass balance is FGMIP against the protocol's own total.

RGKTR
/

RGKMO
/

RGMDS
/

BWPR
{observations}
/
----------------------------------------------------------------------------
SCHEDULE
----------------------------------------------------------------------------
RPTRST
BASIC=2 DEN PCGW RESIDUAL RSWSAT /

BCPROP
1 DIRICHLET WATER 1* {boundary_pressure} /
/

{_schedule_text(model, rates)}
"""


# ── The case ────────────────────────────────────────────────────────────────

#: The flags OPM Flow needs for this deck: the ones in pyopmspe11's own 280 x 120
#: configuration (``benchmark/spe11a/r1_Cart_1cm.toml``), so a run here is
#: comparable with the published OPM Flow results. They are command-line options
#: rather than deck keywords, which is why the case has to carry them (see
#: :meth:`~runsim.cases.base.Case.simulator_options`).
#:
#: **``enable_tuning`` must not be here.** It used to be, copied from pyopmspe11's
#: *example* config, which also supplies a ``TUNING`` record that makes the flag
#: safe; the benchmark's own configuration does not enable it, and a deck without
#: ``TUNING`` falls back to OPM's default minimum time step of 0.1 day. This
#: benchmark reports every 15 to 60 minutes, so the solver could never cut a step
#: after a failure and accepted every one of them *unconverged* -- 126 of 126 on
#: the benchmark grid, and ``Solver failed to converge but timestep ... is smaller
#: or equal to 8640`` in the log each time. The run finished, in 17 seconds, with a
#: frozen solution. ``tests/test_spe11a_case.py`` pins its absence, and
#: :class:`~runsim.simulators.opm.OPMFlow` now reports unconverged steps.
#:
#: **``newton_max_iterations = 6`` cuts a diverging step early.** At OPM's default
#: of 20, a Newton iteration that is going wrong keeps going: the residual climbs
#: (CNV 7e-2, 1e2, 1e5, 4e6 over four iterations, measured) until a density is
#: not finite, and the container's OPM build *aborts the process* on
#: ``assert(isfinite(fluidState_.density(phaseIdx)))`` where a build without
#: assertions would cut the step. Capped at 6, the step is cut first. An earlier
#: set of flags aborted 56 x 24 after 6 s uncapped. The flags below do not: uncapped
#: they finish it with every step converged (4,329 steps, against 4,633 capped).
#: The cap stays for the finer grids, which have not been run without it.
#:
#: What is left out of the benchmark's list, on purpose: ``mpirun``, the metis
#: partitioning and the NLDD nonlinear solver (it aborted OPM on that same
#: assertion at 28 x 12), and the tightened CNV tolerances (they run, and change
#: nothing: 28 x 12 gives the same answer).
#:
#: **Cautious step growth is what lets the finer grids finish.** The Newton cap
#: alone survives 56 x 24 and dies at 84 x 36: OPM's default controller grows a
#: step 1.8x straight after chopping one (6.0e-04 to 1.08e-03 days), and that
#: step diverges. The benchmark's own controller -- aim for 2 Newton iterations,
#: grow by at most 1.15, shrink by 0.85 -- finishes 84 x 36 with every step
#: converged. The price is time: 145 seconds of one core for 2,789 cells, and the
#: benchmark's 280 x 120 grid is twelve times larger (it was run on 32 cores): its
#: 120 hours took 14.6 hours here, with the diffusion still wrong.
#:
#: **``use_update_stabilization`` is left at OPM's default, not set to 0 as the
#: benchmark's own configuration does.** With 0, the 280 x 120 grid aborted on the
#: assertion above at 3.47 h, on a step of 1.25 seconds; with the default it ran
#: to 20 h. (Setting 0 had been added because it was 15% faster at 84 x 36, which
#: the default also finishes. That was a saving bought with the finest grid.)
OPM_FLAGS = {
    "relaxed_max_pv_fraction": 0,
    "newton_min_iterations": 1,
    "newton_max_iterations": 6,
    "enable_opm_rst_file": "true",
    "linear_solver": "cpr_trueimpes",
    "solver_max_time_step_in_days": 0.02,
    "time_step_control": "newtoniterationcount",
    "time_step_control_target_newton_iterations": 2,
    "time_step_control_decay_rate": 0.85,
    "time_step_control_growth_rate": 1.15,
}


class Spe11aCase(Case):
    """SPE11-A as a runsim case: a deck, a run, and the benchmark's own reports.

    **The benchmark prescribes the injection.** 1.7e-7 kg/s per well, well 1 for
    five hours, well 2 from two and a half, reported over 120. There is nothing
    here that SPE11 asks to be optimised, and this class does not pretend
    otherwise: the controls exist so that the case can go through runsim's
    optimisation path at all -- `control_spec().initial` *is* the benchmark's
    schedule, so a run at the base case is the benchmark run.

    The objective is the CO2 in box A at the end, assembled from the region
    summary vectors the way the benchmark's own sparse measurables are
    (:class:`~runsim.optimize.terms.RegionTerm`). Maximising it asks "where
    should the CO2 go so that the most of it ends up in box A" -- a reasonable
    question, and ours, not the benchmark's.

    Usage::

        from runsim.cases import run_case
        results = run_case("spe11a", ("opm-flow",), nx=28, nz=12)
    """

    name = "spe11a"
    description = "SPE11-A (CSP11A): the 2.8 x 1.2 m CO2 flow rig, reported on a 1 cm grid"
    family = "spe11"

    #: Bounds as a multiple of the benchmark's rate. Mine, not the benchmark's,
    #: and recorded as such: half lets a well nearly idle, twice is as much as
    #: the rig's seal can be asked to hold before the answer is only about the
    #: open top boundary.
    RATE_BOUNDS = (0.5, 2.0)

    def __init__(self, nx: int = REPORTING_NX_DEFAULT, nz: int = REPORTING_NZ_DEFAULT):
        self.nx, self.nz = int(nx), int(nz)

    # ── Running ──────────────────────────────────────────────────────────

    def prepare(
        self,
        *,
        datasets_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        nx: int | None = None,
        nz: int | None = None,
        **_: Any,
    ) -> Path:
        """Write the benchmark deck. Nothing is downloaded: the geometry is vendored."""
        from runsim.config import default_output_dir

        out = Path(output_dir) if output_dir else Path(default_output_dir())
        return write_deck(
            out / DECK_SUBDIRECTORY,
            nx=self.nx if nx is None else int(nx),
            nz=self.nz if nz is None else int(nz),
        )

    def simulator_options(self, simulator: str) -> dict[str, Any]:
        """:data:`OPM_FLAGS` for OPM Flow, nothing for the others."""
        from runsim.simulators import canonical_name

        try:
            canonical = canonical_name(simulator)
        except ValueError:
            return {}
        return dict(OPM_FLAGS) if canonical == "opm-flow" else {}

    def unsupported_reason(self, simulator: str) -> str:
        """OPM Flow only: the deck is written for it and has not been run elsewhere."""
        from runsim.simulators import canonical_name

        try:
            canonical = canonical_name(simulator)
        except ValueError:
            return ""  # not a simulator runsim knows; whoever builds it says so
        if canonical == "opm-flow":
            return ""
        return (
            f"SPE11-A cannot run on {canonical}: its deck is written for OPM Flow (its "
            "keywords, the SOURCE injection and the benchmark's command-line flags) and has "
            "never been run on another simulator. Use opm-flow."
        )

    # ── Optimizing ───────────────────────────────────────────────────────

    def control_spec(
        self,
        *,
        min_rate_factor: float | None = None,
        max_rate_factor: float | None = None,
        **_: Any,
    ) -> ControlSpec:
        """The two injection rates, in kg/s, with the benchmark's as the base case."""
        low, high = self.RATE_BOUNDS
        low = low if min_rate_factor is None else float(min_rate_factor)
        high = high if max_rate_factor is None else float(max_rate_factor)
        base = np.array([SCHEDULE[0][2], SCHEDULE[1][3]], dtype=float)
        return ControlSpec(
            names=["INJ0", "INJ1"],
            initial=base,
            lower=base * low,
            upper=base * high,
            unit="kg/s",
        )

    def apply_controls(
        self,
        controls: np.ndarray,
        *,
        output_dir: str | Path,
        datasets_dir: str | Path | None = None,
        nx: int | None = None,
        nz: int | None = None,
        **_: Any,
    ) -> Path:
        """A deck with these two rates. The schedule's *shape* stays the benchmark's."""
        rates = np.asarray(controls, dtype=float)
        if rates.size != 2:
            raise ValueError(f"SPE11-A has two injection rates, not {rates.size}")
        return write_deck(
            output_dir,
            nx=self.nx if nx is None else int(nx),
            nz=self.nz if nz is None else int(nz),
            rates=(float(rates[0]), float(rates[1])),
        )

    def default_objective(self, box: str = "A", **_: Any) -> Any:
        """The CO2 in one box at the end of the run, from the region vectors.

        Mobile, trapped and dissolved added together -- "the CO2 in there" --
        over the regions that make the box up, box C's included where it lies
        inside box A. A region the run has no cells for is skipped; the keyword
        missing altogether is refused, because that is a deck without the
        SUMMARY block rather than a run with no CO2.
        """
        from runsim.optimize.terms import RegionTerm, WeightedObjective

        regions = BOX_REGIONS[box.upper()]
        if box.upper() == "A":
            # Box C lies inside box A, so its cells were taken out of A's
            # regions when FIPNUM was assigned and have to be added back.
            regions = regions + BOX_REGIONS["C"]
        term = RegionTerm(
            id=f"co2_box_{box.lower()}",
            keywords=tuple(MASS_KEYWORDS_FOR_CASE),
            regions=regions,
            reduce="final",
            sense="max",
        )
        return WeightedObjective([(1.0, term)], name=f"CO2 in box {box.upper()} at 120 h")
