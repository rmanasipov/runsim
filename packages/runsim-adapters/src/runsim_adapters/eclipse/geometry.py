"""
Corner-point geometry (COORD / ZCORN / ACTNUM) for EGRID files.

Two deck forms are supported:
  * corner-point: COORD and ZCORN given in the deck, passed through in Eclipse layout;
  * block-centred: DX / DY / DZ / TOPS, turned into vertical pillars with flat cells.

Everything here works in SI metres; the writer converts to the deck's length unit afterwards.
Eclipse layouts:
  COORD  6 floats per pillar (x0, y0, z0, x1, y1, z1), (nx+1)*(ny+1) pillars, i fastest
  ZCORN  8 floats per cell, index (2k+dz)*4*nx*ny + (2j+dy)*2*nx + (2i+dx)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class UnsupportedGeometry(ValueError):
    """The deck's grid definition cannot be turned into an EGRID."""


@dataclass
class Pillars:
    coord: np.ndarray  # float64, (6*(nx+1)*(ny+1),)
    zcorn: np.ndarray  # float64, (8*nx*ny*nz,)
    notes: list[str] = field(default_factory=list)


def actnum_from_ijk(dims: tuple[int, int, int], ijk: np.ndarray) -> np.ndarray:
    """int32 ACTNUM (natural order, i fastest) with 1 at each active cell's 0-based (i, j, k)."""
    nx, ny, nz = dims
    act = np.zeros(nx * ny * nz, dtype=np.int32)
    if len(ijk):
        idx = ijk[:, 0] + nx * (ijk[:, 1] + ny * ijk[:, 2])
        act[idx] = 1
    return act


def corner_point(coord: np.ndarray, zcorn: np.ndarray, dims: tuple[int, int, int]) -> Pillars:
    nx, ny, nz = dims
    coord = np.asarray(coord, dtype=np.float64).ravel()
    zcorn = np.asarray(zcorn, dtype=np.float64).ravel()
    if coord.size != 6 * (nx + 1) * (ny + 1):
        raise UnsupportedGeometry(
            f"COORD has {coord.size} values, expected {6 * (nx + 1) * (ny + 1)}"
        )
    if zcorn.size != 8 * nx * ny * nz:
        raise UnsupportedGeometry(f"ZCORN has {zcorn.size} values, expected {8 * nx * ny * nz}")
    return Pillars(coord, zcorn)


def block_centred(
    dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, tops: np.ndarray, dims: tuple[int, int, int]
) -> Pillars:
    """
    Build pillars and ZCORN from per-cell DX/DY/DZ (each shaped (nx, ny, nz)) and TOPS, which is either
    the top of the first layer per column (nx*ny values) or the top of every cell (nx*ny*nz values).

    Pillar x/y come from the first layer: exact when DX depends only on i and DY only on j, which is
    the normal case. A note is returned when that does not hold.
    """
    nx, ny, nz = dims
    shape = (nx, ny, nz)
    dx, dy, dz = (np.asarray(a, dtype=np.float64) for a in (dx, dy, dz))
    for name, a in (("DX", dx), ("DY", dy), ("DZ", dz)):
        if a.shape != shape:
            raise UnsupportedGeometry(f"{name} has shape {a.shape}, expected {shape}")
    tops = np.asarray(tops, dtype=np.float64)
    notes: list[str] = []

    # x edges from DX along i at (j=0, k=0); y edges from DY along j at (i=0, k=0)
    xe = np.concatenate([[0.0], np.cumsum(dx[:, 0, 0])])
    ye = np.concatenate([[0.0], np.cumsum(dy[0, :, 0])])
    if not (np.allclose(dx, dx[:, :1, :1]) and np.allclose(dy, dy[:1, :, :1])):
        notes.append("DX/DY vary across rows or layers; pillar positions use the first row/layer")

    if tops.size == nx * ny:
        top2d = tops.reshape((nx, ny), order="F")
        ztop = np.empty(shape)
        ztop[:, :, 0] = top2d
        for k in range(1, nz):
            ztop[:, :, k] = ztop[:, :, k - 1] + dz[:, :, k - 1]
    elif tops.size == nx * ny * nz:
        ztop = tops.reshape(shape, order="F")
    elif tops.size == 1:
        ztop = np.empty(shape)
        ztop[:, :, 0] = float(tops.ravel()[0])
        for k in range(1, nz):
            ztop[:, :, k] = ztop[:, :, k - 1] + dz[:, :, k - 1]
    else:
        raise UnsupportedGeometry(
            f"TOPS has {tops.size} values, expected {nx * ny} or {nx * ny * nz}"
        )
    zbot = ztop + dz

    # pillars: vertical lines spanning the model
    zmin, zmax = float(ztop.min()), float(zbot.max())
    coord = np.empty((ny + 1, nx + 1, 6))
    coord[..., 0] = xe[None, :]
    coord[..., 1] = ye[:, None]
    coord[..., 2] = zmin
    coord[..., 3] = xe[None, :]
    coord[..., 4] = ye[:, None]
    coord[..., 5] = zmax

    # ZCORN: flat cells, all four top corners at ztop, all four bottom corners at zbot
    z = np.empty((2 * nz, 2 * ny, 2 * nx))
    for dzb, src in ((0, ztop), (1, zbot)):
        # src is (nx, ny, nz); layer index k -> 2k + dzb ; broadcast to the 2x2 corner block
        arr = np.transpose(src, (2, 1, 0))  # (nz, ny, nx)
        for dyb in (0, 1):
            for dxb in (0, 1):
                z[dzb::2, dyb::2, dxb::2] = arr
    return Pillars(coord.ravel(), z.ravel(), notes)
