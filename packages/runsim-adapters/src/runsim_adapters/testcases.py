"""
Small water-oil decks for tests and feasibility runs. The same reservoir is written as a block grid
(DX/DY/DZ/TOPS) or as a corner-point grid (COORD/ZCORN), so a simulator can be compared with itself across the
two grid kinds, and with OPM Flow on either.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SWOF = """\
0.20 0.000 1.000 0.00
0.30 0.020 0.600 0.00
0.40 0.080 0.300 0.00
0.50 0.180 0.120 0.00
0.60 0.320 0.040 0.00
0.70 0.500 0.010 0.00
0.80 0.700 0.000 0.00
1.00 1.000 0.000 0.00
"""


def _wrap(values, per_line=10) -> str:
    vals = [f"{v:.10g}" for v in values]
    return "\n".join(" ".join(vals[i : i + per_line]) for i in range(0, len(vals), per_line))


def corner_point_arrays(nx, ny, nz, dx, dy, dz, top, fault_throw=0.0):
    """COORD and ZCORN of a regular grid; ``fault_throw`` drops the second half in x by that many metres."""
    coord = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            coord += [i * dx, j * dy, top, i * dx, j * dy, top + nz * dz]
    zcorn = np.empty((nz, 2, ny, 2, nx, 2))
    for k in range(nz):
        zcorn[k, 0] = top + k * dz
        zcorn[k, 1] = top + (k + 1) * dz
    if fault_throw:
        zcorn[:, :, :, :, nx // 2 :, :] += fault_throw
    return np.asarray(coord), zcorn.reshape(-1)


def water_oil(
    kind="block",
    n=(10, 10, 3),
    dx=50.0,
    dy=50.0,
    dz=10.0,
    top=2000.0,
    poro=0.2,
    perm=100.0,
    inj_rate=200.0,
    prod_bhp=250.0,
    p0=300.0,
    sw0=0.2,
    steps=10,
    step_days=100.0,
    fault_throw=0.0,
    prod_record=None,
    more_schedule="",
    units="metric",
) -> str:
    """The reference water-oil deck. ``units="field"`` writes the same reservoir in FIELD units (feet, psia, stb)."""
    from runsim_adapters import convert as cv

    field = units == "field"
    L = (lambda v: v / cv.FT) if field else (lambda v: v)  # metres -> deck length
    P = (lambda v: v / cv.PSI) if field else (lambda v: v)  # bar -> deck pressure
    C = (lambda v: v / cv.PER_PSI) if field else (lambda v: v)  # 1/bar -> deck compressibility
    Q = (lambda v: v / cv.STB) if field else (lambda v: v)  # sm3/day -> deck liquid rate
    D = (lambda v: v / cv.LB_FT3) if field else (lambda v: v)  # kg/m3 -> deck density
    nx, ny, nz = n
    cells = nx * ny * nz
    if kind == "block":
        grid = (
            f"DX\n{_wrap([L(dx)] * cells)} /\nDY\n{_wrap([L(dy)] * cells)} /\nDZ\n{_wrap([L(dz)] * cells)} /\n"
            f"TOPS\n{_wrap([L(top)] * (nx * ny))} /\n"
        )
    else:
        coord, zcorn = corner_point_arrays(nx, ny, nz, dx, dy, dz, top, fault_throw)
        grid = f"COORD\n{_wrap(L(coord), 6)} /\nZCORN\n{_wrap(L(zcorn), 8)} /\n"
    return f"""RUNSPEC
TITLE
 Two-phase test deck ({kind})
DIMENS
 {nx} {ny} {nz} /
OIL
WATER
{"FIELD" if field else "METRIC"}
TABDIMS
 1 1 20 20 /
WELLDIMS
 2 {nz} 1 2 /
START
 1 JAN 2020 /
UNIFOUT
GRID
INIT
{grid}PORO
{_wrap([poro] * cells)} /
PERMX
{_wrap([perm] * cells)} /
PERMY
{_wrap([perm] * cells)} /
PERMZ
{_wrap([perm * 0.1] * cells)} /
PROPS
SWOF
{SWOF}/
PVTW
 {P(300):.10g} 1.03 {C(4.5e-5):.10g} 0.4 0 /
PVCDO
 {P(300):.10g} 1.2 {C(1.0e-5):.10g} 1.5 0 /
DENSITY
 {D(850):.10g} {D(1000):.10g} {D(1):.10g} /
ROCK
 {P(300):.10g} {C(4.5e-5):.10g} /
SOLUTION
PRESSURE
{_wrap([P(p0)] * cells)} /
SWAT
{_wrap([sw0] * cells)} /
SUMMARY
FOPT
FWPT
FWIT
WBHP
 'INJ' 'PROD' /
SCHEDULE
WELSPECS
 'INJ' 'G' 1 1 1* 'WATER' /
 'PROD' 'G' {nx} {ny} 1* 'OIL' /
/
COMPDAT
 'INJ' 1 1 1 {nz} 'OPEN' 1* 1* {L(0.2):.10g} /
 'PROD' {nx} {ny} 1 {nz} 'OPEN' 1* 1* {L(0.2):.10g} /
/
WCONINJE
 'INJ' 'WATER' 'OPEN' 'RATE' {Q(inj_rate):.10g} 1* {P(400):.10g} /
/
WCONPROD
 {prod_record or f"'PROD' 'OPEN' 'BHP' 5* {P(prod_bhp):.10g} /"}
/
TSTEP
 {steps}*{step_days} /
{more_schedule}"""


def write_three_phase(directory: str | Path, name="G3", **kw) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.DATA"
    path.write_text(three_phase(**kw))
    return path


def write(directory: str | Path, name="WO", **kw) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.DATA"
    path.write_text(water_oil(**kw))
    return path


# ── three-phase (oil, water, gas with dissolved gas) ─────────────────────────


#: live oil, metric: (Rs sm3/sm3, bubble point bar, Bo rm3/sm3, viscosity cP); each record also gets an undersaturated row
def _pvto_records():
    """Live oil on a fine Rs grid, from smooth correlations: (Rs sm3/sm3, bubble point bar, Bo rm3/sm3, viscosity cP)."""
    rows = [(0.0, 1.01325, 1.000, 1.20)]
    for rs in range(5, 135, 5):
        rows.append(
            (
                float(rs),
                2.0 * rs,
                1.0 + 0.0038 * rs + 2.0e-6 * rs * rs,
                1.2 - 0.0050 * rs + 1.0e-5 * rs * rs,
            )
        )
    return rows


_PVTO = _pvto_records()
_PVDG_P = (
    [1.01325] + [float(p) for p in range(5, 100, 5)] + [float(p) for p in range(100, 401, 20)]
)  # fine enough that the interpolation scheme does not matter


def _sgof() -> list[tuple[float, float, float, float]]:
    rows = []
    for sg in (
        0.0,
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.79,
    ):  # 0.79 = 1 - connate water - residual oil to gas (0.01)
        krg = 0.0 if sg <= 0.05 else ((sg - 0.05) / 0.74) ** 1.5
        krog = (1.0 - sg / 0.79) ** 2
        rows.append((sg, krg, krog, 0.0))
    return rows


def three_phase(
    kind="block",
    n=(10, 10, 3),
    dx=50.0,
    dy=50.0,
    dz=10.0,
    top=2000.0,
    poro=0.2,
    perm=100.0,
    inj_phase="WATER",
    inj_rate=200.0,
    prod_bhp=100.0,
    p0=300.0,
    sw0=0.2,
    rs0=110.0,
    steps=10,
    step_days=100.0,
    prod_record=None,
    more_schedule="",
    units="metric",
    disgas=True,
    stone="",
    sg0=0.0,
) -> str:
    """
    A black-oil deck on the reference grid: live oil (or dead oil with ``disgas=False``), dry gas, water.
    The oil starts undersaturated (bubble point 220 bar at Rs = 110 sm3/sm3), so a producer below it
    evolves gas. ``inj_phase="GAS"`` injects gas at ``inj_rate`` sm3/day instead of water.
    """
    from runsim_adapters import convert as cv

    field = units == "field"
    L = (lambda v: v / cv.FT) if field else (lambda v: v)
    P = (lambda v: v / cv.PSI) if field else (lambda v: v)
    C = (lambda v: v / cv.PER_PSI) if field else (lambda v: v)
    Q = (lambda v: v / cv.STB) if field else (lambda v: v)
    G = (lambda v: v / cv.MSCF) if field else (lambda v: v)  # sm3/day gas -> Mscf/day
    D = (lambda v: v / cv.LB_FT3) if field else (lambda v: v)
    RSF = (lambda v: v / cv.RS) if field else (lambda v: v)  # sm3/sm3 -> Mscf/stb
    BGF = (lambda v: v / cv.BG) if field else (lambda v: v)  # rm3/sm3 -> rb/Mscf
    nx, ny, nz = n
    cells = nx * ny * nz
    if kind == "block":
        grid = (
            f"DX\n{_wrap([L(dx)] * cells)} /\nDY\n{_wrap([L(dy)] * cells)} /\nDZ\n{_wrap([L(dz)] * cells)} /\n"
            f"TOPS\n{_wrap([L(top)] * (nx * ny))} /\n"
        )
    else:
        coord, zcorn = corner_point_arrays(nx, ny, nz, dx, dy, dz, top, 0.0)
        grid = f"COORD\n{_wrap(L(coord), 6)} /\nZCORN\n{_wrap(L(zcorn), 8)} /\n"

    pvto = ""
    for rs, pb, bo, mu in _PVTO:
        p2 = 500.0
        bo2 = bo * (1.0 - 1.0e-4 * (p2 - pb))
        mu2 = mu * (1.0 + 2.0e-4 * (p2 - pb))
        pvto += f" {RSF(rs):.10g} {P(pb):.10g} {bo:.10g} {mu:.10g}\n   {P(p2):.10g} {bo2:.10g} {mu2:.10g} /\n"
    pvdg = "".join(
        f" {P(p):.10g} {BGF(1.05 / p):.10g} {0.012 + 0.00012 * p:.10g}\n" for p in _PVDG_P
    )
    sgof = "".join(f" {sg:.6g} {krg:.8g} {krog:.8g} {pc:.6g}\n" for sg, krg, krog, pc in _sgof())
    if disgas:
        oil_pvt = f"PVTO\n{pvto}/\n"
    else:  # dead oil: one oil, constant compressibility, no dissolved gas
        oil_pvt = f"PVCDO\n {P(300):.10g} 1.2 {C(1.0e-4):.10g} 1.5 0 /\n"
    inj = (
        ("'INJ' 'GAS' 'OPEN' 'RATE' " + f"{G(inj_rate):.10g} 1* {P(400):.10g} /")
        if inj_phase == "GAS"
        else ("'INJ' 'WATER' 'OPEN' 'RATE' " + f"{Q(inj_rate):.10g} 1* {P(400):.10g} /")
    )
    return f"""RUNSPEC
TITLE
 Three-phase test deck ({kind})
DIMENS
 {nx} {ny} {nz} /
OIL
WATER
GAS
{"DISGAS" if disgas else ""}
{"FIELD" if field else "METRIC"}
TABDIMS
 1 1 20 20 /
WELLDIMS
 2 {nz} 1 2 /
START
 1 JAN 2020 /
UNIFOUT
GRID
INIT
{grid}PORO
{_wrap([poro] * cells)} /
PERMX
{_wrap([perm] * cells)} /
PERMY
{_wrap([perm] * cells)} /
PERMZ
{_wrap([perm * 0.1] * cells)} /
PROPS
{stone}
SWOF
{SWOF}/
SGOF
{sgof}/
PVTW
 {P(300):.10g} 1.03 {C(4.5e-5):.10g} 0.4 0 /
{oil_pvt}PVDG
{pvdg}/
DENSITY
 {D(800):.10g} {D(1000):.10g} {D(0.9):.10g} /
ROCK
 {P(300):.10g} {C(4.5e-5):.10g} /
SOLUTION
PRESSURE
{_wrap([P(p0)] * cells)} /
SWAT
{_wrap([sw0] * cells)} /
SGAS
{_wrap([sg0] * cells)} /
{"RS" + chr(10) + _wrap([RSF(rs0)] * cells) + " /" + chr(10) if disgas else ""}SUMMARY
FOPT
FWPT
FGPT
FWIT
FGIT
FPR
WBHP
 'INJ' 'PROD' /
SCHEDULE
WELSPECS
 'INJ' 'G' 1 1 1* '{inj_phase}' /
 'PROD' 'G' {nx} {ny} 1* 'OIL' /
/
COMPDAT
 'INJ' 1 1 1 {nz} 'OPEN' 1* 1* {L(0.2):.10g} /
 'PROD' {nx} {ny} 1 {nz} 'OPEN' 1* 1* {L(0.2):.10g} /
/
WCONINJE
 {inj} 
/
WCONPROD
 {prod_record or f"'PROD' 'OPEN' 'BHP' 5* {P(prod_bhp):.10g} /"}
/
TSTEP
 {steps}*{step_days} /
{more_schedule}"""
