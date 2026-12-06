"""Build runnable Eclipse decks for the Johansen CO2 storage benchmark.

The published Johansen dataset ships geometry, petrophysics and fluid tables as
loose text files -- there is no ``.DATA`` deck in the box. This module turns
those files into a complete deck that both OPM Flow and JutulDarcy accept, so
the same case can be run through either simulator.

Physics follows Eigestad et al. (2009), *Geological modeling and simulation of
CO2 injection in the Johansen formation*, Comput Geosci 13:435-450:

* immiscible water/CO2 at isothermal 94 degC (PVT tabulated from NIST),
* residual brine ``Srb = 0.1``, residual CO2 ``Src = 0.2``, no capillary pressure,
* a single injector through the full Johansen interval at 3.5 Mt CO2/year,
* no-flow lateral boundaries with boundary pore volumes multiplied by 1000.

CO2 is carried as the ``GAS`` phase and brine as ``WATER``. Two settings are
assumptions rather than published values, and both are exposed as arguments:
``kvkh`` (vertical/horizontal permeability ratio) and the schedule length.

Usage:
    from runsim.cases.johansen import JOHANSEN_MODELS, prepare_johansen

    deck = prepare_johansen("npd5", dataset_dir=..., work_dir=...)
"""

from __future__ import annotations

import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from runsim.cases.base import Case
from runsim.io.grdecl import format_array, read_keyword, slice_keywords
from runsim.optimize.base import ControlSpec
from runsim.optimize.objectives import CO2StorageNPV

__all__ = [
    "JohansenModel",
    "JOHANSEN_MODELS",
    "JohansenCase",
    "JOHANSEN_CASES",
    "prepare_johansen",
    "clean_johansen",
    "johansen_dataset_dir",
    "benchmark_rate",
]

# ── Physical constants and benchmark parameters ──────────────────────────
GRAVITY = 9.80665  # m/s^2
#: CO2 density at Eclipse METRIC surface conditions (1 atm, 15.56 degC), kg/sm3.
CO2_SURFACE_DENSITY = 1.87
#: Brine surface density, kg/sm3.
WATER_SURFACE_DENSITY = 1000.0
#: Benchmark injection rate, tonnes of CO2 per year.
INJECTION_MT_PER_YEAR = 3.5
DAYS_PER_YEAR = 365.25


def benchmark_rate(megatonnes_per_year: float = INJECTION_MT_PER_YEAR) -> float:
    """Surface volume rate (sm3/day) for a mass rate in Mt CO2/year."""
    return megatonnes_per_year * 1.0e9 / CO2_SURFACE_DENSITY / DAYS_PER_YEAR


@dataclass(frozen=True)
class JohansenModel:
    """One member of the Johansen model family.

    ``perf_k`` is the 1-based layer range the injector is completed in -- the
    full Johansen interval in every model, as in the benchmark.
    """

    name: str
    title: str
    archive: str  # zip path relative to the dataset directory
    grid_file: str  # member of the archive holding SPECGRID/COORD/ZCORN/ACTNUM
    dims: tuple[int, int, int]
    well_ij: tuple[int, int]  # 1-based (i, j) of the injector
    perf_k: tuple[int, int]  # 1-based inclusive layer range
    poro_file: str | None = None  # None => PORO lives in grid_file
    perm_file: str | None = None  # None => PERMX lives in grid_file
    fault_archive: str | None = None
    fault_file: str | None = None


_SECTOR_GEOMETRY = ("SPECGRID", "COORD", "ZCORN", "ACTNUM")

#: The Johansen models, keyed by the short name used on the command line.
#:
#: The sector models share a 100x100 lateral footprint over the south-western
#: part of the field and differ in how finely the Johansen formation is layered
#: (5, 10 and 15 layers). ``npd5`` has the same layering as ``sector5`` but
#: carries the heterogeneous geological permeability instead of a homogeneous
#: 1000 mD sand. ``fullfield`` is the entire 149x189x16 model; there the
#: Johansen formation is layers 9, 11 and 13, and the injector sits at (97, 137)
#: -- the full-field cell that the sector cell (48, 48) maps onto.
JOHANSEN_MODELS: dict[str, JohansenModel] = {
    "npd5": JohansenModel(
        name="npd5",
        title="JOHANSEN NPD5 SECTOR (HETEROGENEOUS, 5 JOHANSEN LAYERS)",
        archive="sector_model/data/npd5.zip",
        grid_file="NPD5.grdecl",
        dims=(100, 100, 11),
        well_ij=(48, 48),
        perf_k=(6, 10),
        poro_file="NPD5_Porosity.txt",
        perm_file="NPD5_Permeability.txt",
        fault_file="NPD5_Faults.txt",
    ),
    "sector5": JohansenModel(
        name="sector5",
        title="JOHANSEN SECTOR5 (HOMOGENEOUS, 5 JOHANSEN LAYERS)",
        archive="sector_model/data/sector5.zip",
        grid_file="Sector5.grdecl",
        dims=(100, 100, 11),
        well_ij=(48, 48),
        perf_k=(6, 10),
        poro_file="Sector5_Porosity.txt",
        perm_file="Sector5_Permeability.txt",
        fault_file="Sector5_Faults.txt",
    ),
    "sector10": JohansenModel(
        name="sector10",
        title="JOHANSEN SECTOR10 (HOMOGENEOUS, 10 JOHANSEN LAYERS)",
        archive="sector_model/data/sector10.zip",
        grid_file="Sector10.grdecl",
        dims=(100, 100, 16),
        well_ij=(48, 48),
        perf_k=(6, 15),
        poro_file="Sector10_Porosity.txt",
        perm_file="Sector10_Permeability.txt",
        fault_file="Sector10_Faults.txt",
    ),
    "sector15": JohansenModel(
        name="sector15",
        title="JOHANSEN SECTOR15 (HOMOGENEOUS, 15 JOHANSEN LAYERS)",
        archive="sector_model/data/sector15.zip",
        grid_file="Sector15.grdecl",
        dims=(100, 100, 21),
        well_ij=(48, 48),
        perf_k=(6, 20),
        poro_file="Sector15_Porosity.txt",
        perm_file="Sector15_Permeability.txt",
        fault_file="Sector15_Faults.txt",
    ),
    "fullfield": JohansenModel(
        name="fullfield",
        title="JOHANSEN FULL FIELD (149x189x16)",
        archive="fullfield_model/data/fullfield_eclipse.zip",
        grid_file="FULLFIELD_IMAXJMAX.GRDECL",
        dims=(149, 189, 16),
        well_ij=(97, 137),
        perf_k=(9, 13),
        poro_file=None,
        perm_file=None,
        fault_archive="fullfield_model/data/fullfield_eclipse.zip",
        fault_file="FULLFIELD_FAULTS_IMAXJMAX.INC",
    ),
}

_PVT_ARCHIVE = "pvt_relperm/data/pvt.zip"
_RELPERM_ARCHIVE = "pvt_relperm/data/relperm.zip"


def johansen_dataset_dir(dataset_dir: str | Path) -> Path:
    """Validate and return the Johansen dataset root."""
    path = Path(dataset_dir).expanduser().resolve()
    if not (path / "sector_model" / "data").is_dir():
        raise FileNotFoundError(
            f"{path} does not look like the Johansen dataset "
            "(expected a sector_model/data/ subdirectory)."
        )
    return path


# ── Raw data readers ─────────────────────────────────────────────────────


def _extract(dataset_dir: Path, archive: str, members: list[str], dest: Path) -> None:
    """Extract the named members of an archive into ``dest`` (idempotent)."""
    missing = [m for m in members if not (dest / m).exists()]
    if not missing:
        return
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dataset_dir / archive) as zf:
        for member in missing:
            zf.extract(member, dest)


def _read_column_file(path: Path) -> np.ndarray:
    """Read one of the dataset's ``% header`` + free-format number files."""
    numbers: list[float] = []
    for line in path.read_text().splitlines():
        line = line.split("%")[0].strip()
        if line:
            numbers.extend(float(token) for token in line.split())
    return np.asarray(numbers, dtype=float)


def _read_table(path: Path, columns: int) -> np.ndarray:
    """Read a ``% comment``-prefixed numeric table with a fixed column count."""
    values = _read_column_file(path)
    return values.reshape(-1, columns)


# ── Deck section builders ────────────────────────────────────────────────


def _cell_depths(grid_path: Path, dims: tuple[int, int, int]) -> np.ndarray:
    """Cell-centre depths from ZCORN, shaped (nz, ny, nx)."""
    nx, ny, nz = dims
    zcorn = read_keyword(grid_path, "ZCORN")
    if zcorn is None:
        raise ValueError(f"No ZCORN found in {grid_path}")
    zcorn = zcorn.reshape(2 * nz, 2 * ny, 2 * nx)
    # Average the four top corners and four bottom corners of every cell.
    top = zcorn[0::2].reshape(nz, ny, 2, nx, 2).mean(axis=(2, 4))
    bottom = zcorn[1::2].reshape(nz, ny, 2, nx, 2).mean(axis=(2, 4))
    return 0.5 * (top + bottom)


def _boundary_multpv(dims: tuple[int, int, int], factor: float) -> np.ndarray:
    """Pore-volume multipliers that fatten the outer ring of cells.

    The benchmark uses no-flow lateral boundaries but multiplies the boundary
    block volumes by 1000, so the sector behaves as if it drained into the
    surrounding aquifer instead of pressurising against a hard wall.
    """
    nx, ny, nz = dims
    multpv = np.ones((nz, ny, nx))
    multpv[:, 0, :] = factor
    multpv[:, -1, :] = factor
    multpv[:, :, 0] = factor
    multpv[:, :, -1] = factor
    return multpv.ravel()


def _faults_section(model: JohansenModel, raw: Path) -> str:
    """Normalise the dataset's fault definitions into a FAULTS keyword."""
    if model.fault_file is None:
        return ""
    source = (raw / model.fault_file).read_text()

    records: list[str] = []
    for line in source.splitlines():
        line = line.split("--")[0].split("%")[0].strip()
        if not line or line.upper().startswith("FAULTS"):
            continue
        records.append(line if line.endswith("/") else line + " /")
    if not records:
        return ""
    return "FAULTS\n" + "\n".join(records) + "\n/\n"


def _pvdg_table(pvt_co2: np.ndarray) -> str:
    """PVDG rows: pressure (bar), Bg = rho_surf / rho(p), viscosity (cP)."""
    pressure, density, viscosity = pvt_co2[:, 0], pvt_co2[:, 1], pvt_co2[:, 2]
    bg = CO2_SURFACE_DENSITY / density
    rows = [
        f"  {p:8.2f} {b:12.7f} {mu:10.6f}"
        for p, b, mu in zip(pressure, bg, viscosity, strict=True)
    ]
    return "PVDG\n" + "\n".join(rows) + " /\n"


def _pvtw_record(pvt_water: np.ndarray) -> str:
    """A single PVTW record fitted to the tabulated brine density/viscosity."""
    pressure, density, viscosity = pvt_water[:, 0], pvt_water[:, 1], pvt_water[:, 2]
    mid = len(pressure) // 2
    p_ref = pressure[mid]
    b_ref = WATER_SURFACE_DENSITY / density[mid]

    span = pressure[-1] - pressure[0]
    # Bw shrinks as pressure rises; compressibility is -(1/Bw) dBw/dp.
    compressibility = (density[-1] - density[0]) / density[mid] / span
    viscosibility = (viscosity[-1] - viscosity[0]) / viscosity[mid] / span

    return (
        "PVTW\n"
        f"  {p_ref:.2f} {b_ref:.6f} {compressibility:.4E} "
        f"{viscosity[mid]:.6f} {viscosibility:.4E} /\n"
    )


def _saturation_tables(krw: np.ndarray, krg: np.ndarray) -> str:
    """SWFN / SGFN for the immiscible brine-CO2 system (no capillary pressure).

    The published curves stop at the endpoints they were measured over: water
    at ``Sw = 1 - Src`` and CO2 at ``Sg = 0`` critical saturation. Eclipse wants
    SWFN to reach ``Sw = 1`` and SGFN to start at ``Sg = 0``, so both are closed
    off -- krw rises to 1 at 100% brine, krg stays 0 below ``Src``.
    """
    sw, krw_values = krw[:, 0], krw[:, 1]
    if sw[-1] < 1.0:
        sw = np.append(sw, 1.0)
        krw_values = np.append(krw_values, 1.0)
    swfn = "\n".join(f"  {s:6.4f} {k:10.6f} 0" for s, k in zip(sw, krw_values, strict=True))

    sg, krg_values = krg[:, 0], krg[:, 1]
    if sg[0] > 0.0:
        sg = np.insert(sg, 0, 0.0)
        krg_values = np.insert(krg_values, 0, 0.0)
    sgfn = "\n".join(f"  {s:6.4f} {k:10.6f} 0" for s, k in zip(sg, krg_values, strict=True))

    return f"SWFN\n{swfn} /\n\nSGFN\n{sgfn} /\n"


def _schedule_section(
    model: JohansenModel,
    *,
    rates: np.ndarray,
    bhp_limit: float,
    injection_years: int,
    migration_years: int,
    migration_step_years: int,
    well_radius: float,
) -> str:
    """Well definition plus the injection schedule.

    ``rates`` holds one target rate (sm3/day) per control period; the injection
    years are split evenly between them, with the last period absorbing any
    remainder. A single entry reproduces the benchmark's constant rate.
    """
    i, j = model.well_ij
    k1, k2 = model.perf_k

    rates = np.atleast_1d(np.asarray(rates, dtype=float))
    periods = len(rates)
    years_each = [injection_years // periods] * periods
    years_each[-1] += injection_years - sum(years_each)

    lines = [
        "WELSPECS",
        f"  'INJ' 'CO2' {i} {j} 1* 'GAS' /",
        "/",
        "",
        "COMPDAT",
        f"  'INJ' 2* {k1} {k2} 'OPEN' 2* {2 * well_radius:.4f} /",
        "/",
        "",
        f"-- Injection: {injection_years} years over {periods} control period(s), annual reports",
    ]

    for period, (rate, years) in enumerate(zip(rates, years_each, strict=True)):
        if years <= 0:
            continue
        megatonnes = rate * DAYS_PER_YEAR * CO2_SURFACE_DENSITY / 1.0e9
        lines += [
            "",
            f"-- period {period + 1}/{periods}: {megatonnes:.3f} Mt CO2/year for {years} yr",
            "WCONINJE",
            f"  'INJ' 'GAS' 'OPEN' 'RATE' {rate:.6E} 1* {bhp_limit:.1f} /",
            "/",
            "",
            "TSTEP",
            f"  {years}*{DAYS_PER_YEAR:.2f} /",
        ]
    lines.append("")

    if migration_years > 0:
        steps = max(1, round(migration_years / migration_step_years))
        step_days = migration_years * DAYS_PER_YEAR / steps
        lines += [
            f"-- Post-injection migration: {migration_years} years, well shut",
            "WELOPEN",
            "  'INJ' 'SHUT' /",
            "/",
            "",
            "TSTEP",
            f"  {steps}*{step_days:.2f} /",
            "",
        ]

    lines.append("END")
    return "\n".join(lines) + "\n"


# ── Public entry point ───────────────────────────────────────────────────


def prepare_johansen(
    model: str | JohansenModel,
    *,
    dataset_dir: str | Path,
    work_dir: str | Path,
    injection_years: int = 25,
    migration_years: int = 25,
    migration_step_years: int = 5,
    rates: np.ndarray | list[float] | None = None,
    deck_path: str | Path | None = None,
    kvkh: float = 0.1,
    boundary_pv_multiplier: float = 1000.0,
    min_permeability: float = 1.0e-4,
    well_radius: float = 0.15,
    bhp_limit: float = 500.0,
    include_faults: bool = True,
    force: bool = False,
) -> Path:
    """Write a runnable Johansen deck and return the path to the ``.DATA`` file.

    Args:
        model: Key into :data:`JOHANSEN_MODELS`, or a model itself.
        dataset_dir: Root of the published Johansen dataset (the directory
            holding ``sector_model/``, ``fullfield_model/``, ``pvt_relperm/``).
        work_dir: Where the deck and its include files are written. One
            subdirectory is created per model.
        injection_years: Years of CO2 injection, reported annually.
        migration_years: Years of post-injection migration with the well shut.
        migration_step_years: Report interval during migration.
        rates: Injection rate (sm3/day) per control period. ``None`` uses the
            benchmark's constant 3.5 Mt CO2/year. Several entries split the
            injection years evenly between them -- this is what an optimizer
            varies.
        deck_path: Write the ``.DATA`` here instead of alongside the include
            files. The includes stay in ``work_dir`` and are referenced by
            absolute path, so many decks can share one cached grid.
        kvkh: Vertical/horizontal permeability ratio. The dataset gives a
            single scalar permeability per cell; the benchmark paper does not
            state a ratio, so this is an explicit modelling assumption.
        boundary_pv_multiplier: Pore-volume multiplier on the outer ring of
            cells. Pass 1.0 to switch the treatment off.
        min_permeability: Floor applied to active cells with non-positive
            permeability in the source data (mD).
        well_radius: Injector wellbore radius in metres.
        bhp_limit: Upper BHP limit on the injector, bar.
        include_faults: Emit the dataset's FAULTS definitions.
        force: Rebuild include files even when they already exist.

    Returns:
        Path to the generated ``.DATA`` deck.
    """
    if isinstance(model, str):
        try:
            model = JOHANSEN_MODELS[model]
        except KeyError:
            known = ", ".join(JOHANSEN_MODELS)
            raise KeyError(f"Unknown Johansen model {model!r}. Known models: {known}") from None

    dataset_dir = johansen_dataset_dir(dataset_dir)
    case_dir = Path(work_dir).expanduser().resolve() / model.name
    raw_dir = case_dir / "raw"
    include_dir = case_dir / "include"
    include_dir.mkdir(parents=True, exist_ok=True)

    nx, ny, nz = model.dims
    ncells = nx * ny * nz

    # ── Unpack the pieces of the dataset this model needs ────────────────
    members = [model.grid_file]
    for name in (model.poro_file, model.perm_file):
        if name:
            members.append(name)
    if include_faults and model.fault_file and model.fault_archive is None:
        members.append(model.fault_file)
    _extract(dataset_dir, model.archive, members, raw_dir)

    if include_faults and model.fault_archive:
        _extract(dataset_dir, model.fault_archive, [model.fault_file], raw_dir)

    _extract(dataset_dir, _PVT_ARCHIVE, ["PVT_CO2.txt", "PVT_Water.txt"], raw_dir)
    _extract(
        dataset_dir,
        _RELPERM_ARCHIVE,
        ["Original_RelPermCO2.txt", "Original_RelPermWater.txt"],
        raw_dir,
    )

    grid_path = raw_dir / model.grid_file

    # ── Geometry: copied verbatim so ZCORN stays bit-identical ───────────
    geometry_inc = include_dir / "GEOMETRY.INC"
    if force or not geometry_inc.exists():
        geometry_inc.write_text(slice_keywords(grid_path, list(_SECTOR_GEOMETRY)))

    actnum = read_keyword(grid_path, "ACTNUM")
    if actnum is None:
        actnum = np.ones(ncells)
    active = actnum > 0

    # ── Petrophysics ─────────────────────────────────────────────────────
    props_inc = include_dir / "PROPS_GRID.INC"
    clamped = 0
    if force or not props_inc.exists():
        if model.poro_file:
            poro = _read_column_file(raw_dir / model.poro_file)
        else:
            poro = read_keyword(grid_path, "PORO")
        if model.perm_file:
            perm = _read_column_file(raw_dir / model.perm_file)
        else:
            perm = read_keyword(grid_path, "PERMX")

        for name, values in (("PORO", poro), ("PERM", perm)):
            if values is None or values.size != ncells:
                got = "missing" if values is None else values.size
                raise ValueError(f"{model.name}: expected {ncells} {name} values, got {got}")

        # A handful of active cells carry a zero permeability in the source
        # data; floor them so the linear solver stays well posed.
        bad = active & (perm <= 0.0)
        clamped = int(bad.sum())
        perm = perm.copy()
        perm[bad] = min_permeability
        poro = np.clip(poro, 0.0, None)

        sections = [
            f"PORO\n{format_array(poro)}\n/\n",
            f"PERMX\n{format_array(perm)}\n/\n",
            f"PERMY\n{format_array(perm)}\n/\n",
            f"PERMZ\n{format_array(perm * kvkh)}\n/\n",
        ]
        if boundary_pv_multiplier != 1.0:
            multpv = _boundary_multpv(model.dims, boundary_pv_multiplier)
            sections.append(f"MULTPV\n{format_array(multpv)}\n/\n")
        props_inc.write_text("\n".join(sections))

    # ── Faults ───────────────────────────────────────────────────────────
    faults_text = ""
    if include_faults:
        faults_inc = include_dir / "FAULTS.INC"
        if force or not faults_inc.exists():
            faults_inc.write_text(_faults_section(model, raw_dir))
        if faults_inc.stat().st_size:
            faults_text = f"INCLUDE\n  '{faults_inc}' /\n"

    # ── Initial state ────────────────────────────────────────────────────
    depths = _cell_depths(grid_path, model.dims)
    active_grid = active.reshape(model.dims[::-1])
    k1, k2 = model.perf_k
    perf_mask = active_grid[k1 - 1 : k2]
    datum_depth = float(depths[k1 - 1 : k2][perf_mask].mean())
    shallowest = float(depths[active_grid].min())
    # Hydrostatic brine column down to the datum.
    brine_density = _read_table(raw_dir / "PVT_Water.txt", 3)[:, 1].mean()
    datum_pressure = brine_density * GRAVITY * datum_depth / 1.0e5
    # The contact goes *above* the model so the whole pore space starts brine
    # filled: in an Eclipse gas/water run everything below the contact is water.
    contact_depth = shallowest - 100.0

    # ── Fluids ───────────────────────────────────────────────────────────
    pvt_co2 = _read_table(raw_dir / "PVT_CO2.txt", 3)
    pvt_water = _read_table(raw_dir / "PVT_Water.txt", 3)
    krg = _read_table(raw_dir / "Original_RelPermCO2.txt", 2)
    krw = _read_table(raw_dir / "Original_RelPermWater.txt", 2)

    if rates is None:
        rates = np.array([benchmark_rate()])
    else:
        rates = np.atleast_1d(np.asarray(rates, dtype=float))

    ntab = max(len(pvt_co2), len(krw) + 1, len(krg) + 1) + 5
    deck = f"""-- Johansen CO2 storage benchmark -- {model.title}
-- Generated by runsim.cases.johansen from the published Johansen dataset.
--
-- Immiscible water/CO2 at isothermal 94 degC, after Eigestad et al. (2009),
-- Comput Geosci 13:435-450. CO2 is carried as the GAS phase.
--
-- Assumptions not fixed by the dataset:
--   * kv/kh = {kvkh}
--   * boundary pore volume multiplier = {boundary_pv_multiplier:g}
--   * schedule = {injection_years} yr injection + {migration_years} yr migration
--   * CO2 surface density = {CO2_SURFACE_DENSITY} kg/sm3 (1 atm, 15.56 degC)
--   * injection = {len(rates)} control period(s), \
{", ".join(f"{r * DAYS_PER_YEAR * CO2_SURFACE_DENSITY / 1e9:.3f}" for r in rates)} Mt CO2/yr

RUNSPEC

TITLE
  {model.title}

DIMENS
  {nx} {ny} {nz} /

WATER
GAS

METRIC

TABDIMS
  1 1 {ntab} {ntab} /

EQLDIMS
  1 100 /

WELLDIMS
  1 {nz} 1 1 /

START
  1 JAN 2025 /

UNIFOUT

GRID

INIT

INCLUDE
  '{geometry_inc}' /

INCLUDE
  '{props_inc}' /

{faults_text}
PROPS

DENSITY
-- oil (unused) / water / gas
  1000 {WATER_SURFACE_DENSITY:.1f} {CO2_SURFACE_DENSITY} /

{_pvtw_record(pvt_water)}
{_pvdg_table(pvt_co2)}
{_saturation_tables(krw, krg)}
ROCK
-- Reference pressure with a typical sandstone compressibility (1/bar); the
-- dataset gives no rock compressibility.
  {datum_pressure:.2f} 4.5E-5 /

SOLUTION

EQUIL
-- datum depth / datum pressure / gas-water contact above the model (all brine)
  {datum_depth:.2f} {datum_pressure:.2f} {contact_depth:.2f} 0 {contact_depth:.2f} 0 1 1 0 /

RPTRST
  BASIC=2 /

SUMMARY

FPR
FGIP
FGIPG
FGIPL
FWIP
FGIR
FGIT
WBHP
  'INJ' /
WGIR
  'INJ' /
WGIT
  'INJ' /

SCHEDULE

{
        _schedule_section(
            model,
            rates=rates,
            bhp_limit=bhp_limit,
            injection_years=injection_years,
            migration_years=migration_years,
            migration_step_years=migration_step_years,
            well_radius=well_radius,
        )
    }"""

    if deck_path is None:
        deck_path = case_dir / f"JOHANSEN_{model.name.upper()}.DATA"
    else:
        deck_path = Path(deck_path).expanduser().resolve()
        deck_path.parent.mkdir(parents=True, exist_ok=True)
    deck_path.write_text(deck)

    if clamped:
        print(
            f"  note: floored {clamped} active cell(s) with non-positive "
            f"permeability to {min_permeability} mD"
        )
    return deck_path


def clean_johansen(work_dir: str | Path, model: str | None = None) -> None:
    """Remove generated Johansen decks (all models, or just one)."""
    work_dir = Path(work_dir).expanduser().resolve()
    targets = [work_dir / model] if model else [work_dir / m for m in JOHANSEN_MODELS]
    for target in targets:
        if target.is_dir():
            shutil.rmtree(target)


# ── Case interface ───────────────────────────────────────────────────────


class JohansenCase(Case):
    """One Johansen model, runnable and optimizable.

    The deck is assembled from the published dataset (see
    :func:`prepare_johansen`); the injector's rate schedule is what an
    optimizer varies.
    """

    family = "johansen"

    def __init__(self, model: str):
        self.model = JOHANSEN_MODELS[model]
        self.name = f"johansen-{model}"
        self.description = self.model.title.title()

    # ── Running ──────────────────────────────────────────────────────────

    def prepare(
        self,
        *,
        datasets_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        **options: Any,
    ) -> Path:
        datasets, output = self._paths(datasets_dir, output_dir)
        return prepare_johansen(
            self.model,
            dataset_dir=datasets / "Johansen",
            work_dir=Path(output) / "johansen",
            **options,
        )

    # ── Optimizing ───────────────────────────────────────────────────────

    def control_spec(
        self,
        *,
        periods: int = 5,
        min_rate_factor: float = 0.2,
        max_rate_factor: float = 2.0,
        megatonnes_per_year: float = INJECTION_MT_PER_YEAR,
        fixed_total: bool = False,
        **_: Any,
    ) -> ControlSpec:
        """The injector's rate schedule as decision variables.

        Args:
            periods: Control periods the injection years are split into. One
                rate per period; the benchmark's own schedule is ``periods=1``.
            min_rate_factor, max_rate_factor: Bounds as a multiple of the
                benchmark rate. The upper bound is what the well is *asked* for
                -- the BHP limit decides what it actually delivers, which is
                exactly the constraint that makes the schedule non-trivial.
            megatonnes_per_year: Base injection rate, Mt CO2/year.
            fixed_total: Hold the sum of the period rates at ``periods`` times
                the base rate, so the optimizer redistributes a fixed volume
                over time instead of injecting more of it. Off by default:
                with discounting *and* a free total, the interesting answer is
                how much to front-load.
        """
        base = benchmark_rate(megatonnes_per_year)
        names = [f"INJ@p{p}" for p in range(periods)]
        return ControlSpec(
            names=names,
            initial=np.full(periods, base),
            lower=np.full(periods, base * min_rate_factor),
            upper=np.full(periods, base * max_rate_factor),
            unit="sm3/day",
            total=base * periods if fixed_total else None,
        )

    def apply_controls(
        self,
        controls: np.ndarray,
        *,
        output_dir: str | Path,
        datasets_dir: str | Path | None = None,
        cache_dir: str | Path | None = None,
        **options: Any,
    ) -> Path:
        """Write a deck whose injector follows ``controls``.

        The grid and petrophysics include files are expensive to build (tens of
        MB for the full field) and do not depend on the controls, so they stay
        in ``cache_dir`` and are shared by every evaluation. Only the small
        ``.DATA`` is written per candidate.
        """
        datasets, output = self._paths(datasets_dir, None)
        cache = Path(cache_dir) if cache_dir else Path(output) / "johansen"
        options.pop("periods", None)  # implied by len(controls)

        return prepare_johansen(
            self.model,
            dataset_dir=datasets / "Johansen",
            work_dir=cache,
            rates=np.asarray(controls, dtype=float),
            deck_path=Path(output_dir) / f"JOHANSEN_{self.model.name.upper()}.DATA",
            **options,
        )

    def default_objective(self, **options: Any) -> CO2StorageNPV:
        """Discounted CO2 storage NPV."""
        return CO2StorageNPV(**options)


#: One case per Johansen model, keyed by the case name used on the CLI.
JOHANSEN_CASES = {f"johansen-{key}": JohansenCase(key) for key in JOHANSEN_MODELS}
