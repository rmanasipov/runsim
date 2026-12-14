"""Cell geometry and well productivity from a deck's grid: sizes, centres, volumes, Peaceman well indices."""

from __future__ import annotations

import math

import numpy as np

from runsim.adapters.deck import DeckCase, DeckError, Grid

MD = 9.869233e-16  # 1 millidarcy in m2
DEFAULT_DIAMETER = 0.3048  # Eclipse default wellbore diameter: 1 ft, in metres
CF_TO_SI = 1e-3 / (
    1e5 * 86400.0
)  # cP*rm3/day/bar -> m3 (so that Q [m3/s] = WI/mu [1/(Pa s)] * dp [Pa])


def corner_points(grid: Grid) -> np.ndarray:
    """(n, 8, 3): the eight corners of every cell, in natural cell order. Eclipse corner order: z-min layer first."""
    nx, ny, nz = grid.dims
    n = grid.n
    if grid.kind == "block":
        dx, dy, dz, tops = (
            grid.arrays[k].reshape((nz, ny, nx)) for k in ("dx", "dy", "dz", "tops")
        )
        x0 = np.cumsum(dx, axis=2) - dx
        y0 = np.cumsum(dy, axis=1) - dy
        out = np.empty((n, 8, 3))
        for c, (ii, jj, ll) in enumerate(
            [
                (0, 0, 0),
                (1, 0, 0),
                (0, 1, 0),
                (1, 1, 0),
                (0, 0, 1),
                (1, 0, 1),
                (0, 1, 1),
                (1, 1, 1),
            ]
        ):
            out[:, c, 0] = (x0 + ii * dx).ravel()
            out[:, c, 1] = (y0 + jj * dy).ravel()
            out[:, c, 2] = (tops + ll * dz).ravel()
        return out
    coord = grid.arrays["coord"].reshape((ny + 1, nx + 1, 6))
    zcorn = grid.arrays["zcorn"].reshape((nz, 2, ny, 2, nx, 2))
    out = np.empty((nz, ny, nx, 8, 3))
    ii_, jj_ = np.meshgrid(np.arange(nx), np.arange(ny))
    for c, (ii, jj, ll) in enumerate(
        [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
    ):
        pil = coord[jj_ + jj, ii_ + ii]  # (ny, nx, 6)
        for k in range(nz):
            z = zcorn[k, ll, :, jj, :, ii]  # (ny, nx)
            ztop, zbot = pil[..., 2], pil[..., 5]
            span = np.where(zbot == ztop, 1.0, zbot - ztop)
            t = (z - ztop) / span
            out[k, :, :, c, 0] = pil[..., 0] + t * (pil[..., 3] - pil[..., 0])
            out[k, :, :, c, 1] = pil[..., 1] + t * (pil[..., 4] - pil[..., 1])
            out[k, :, :, c, 2] = z
    return out.reshape(n, 8, 3)


def cell_sizes(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean edge lengths along i, j and k of every cell."""

    def length(a, b):
        return np.linalg.norm(corners[:, a] - corners[:, b], axis=1)

    dx = (length(1, 0) + length(3, 2) + length(5, 4) + length(7, 6)) / 4
    dy = (length(2, 0) + length(3, 1) + length(6, 4) + length(7, 5)) / 4
    dz = (length(4, 0) + length(5, 1) + length(6, 2) + length(7, 3)) / 4
    return dx, dy, dz


def cell_volumes(corners: np.ndarray) -> np.ndarray:
    """Volume of every cell as the hexahedron split into six tetrahedra around the cell centre's diagonal."""
    p = corners

    def tet(a, b, c, d):
        return (
            np.abs(
                np.einsum(
                    "ij,ij->i", np.cross(p[:, b] - p[:, a], p[:, c] - p[:, a]), p[:, d] - p[:, a]
                )
            )
            / 6.0
        )

    # corners: 0..3 top layer (x-fast, then y), 4..7 bottom layer
    return (
        tet(0, 1, 3, 7)
        + tet(0, 3, 2, 7)
        + tet(0, 2, 6, 7)
        + tet(0, 6, 4, 7)
        + tet(0, 4, 5, 7)
        + tet(0, 5, 1, 7)
    )


def peaceman_wi(case: DeckCase, corners: np.ndarray) -> dict[str, np.ndarray]:
    """
    Well index of every connection, SI, such that  Q [m3/s] = WI * mobility [1/(Pa s)] * dp [Pa].
    Uses the connection's CF when the deck gives one, else Peaceman's formula for a vertical well.
    """
    if case.unit_system != "metric":
        raise DeckError(f"unit system {case.unit_system.upper()} is not supported yet; use METRIC")
    g = case.grid
    nx, ny, _ = g.dims
    dx, dy, dz = cell_sizes(corners)
    out: dict[str, np.ndarray] = {}
    for name, well in case.wells.items():
        wis = []
        for c in well.connections:
            idx = c.i + nx * (c.j + ny * c.k)
            if not g.actnum[idx]:
                raise DeckError(
                    f"well {name} is connected to inactive cell ({c.i + 1}, {c.j + 1}, {c.k + 1})"
                )
            if c.cf is not None:
                wis.append(c.cf * CF_TO_SI)
                continue
            kx, ky = g.permx[idx] * g.ntg[idx] * MD, g.permy[idx] * g.ntg[idx] * MD
            rw = (c.diameter if c.diameter is not None else DEFAULT_DIAMETER) / 2
            r0 = (
                0.28
                * math.sqrt(math.sqrt(ky / kx) * dx[idx] ** 2 + math.sqrt(kx / ky) * dy[idx] ** 2)
                / ((ky / kx) ** 0.25 + (kx / ky) ** 0.25)
            )
            if r0 <= rw:
                raise DeckError(f"well {name}: the cell is smaller than the wellbore")
            wis.append(2 * math.pi * math.sqrt(kx * ky) * dz[idx] / (math.log(r0 / rw) + c.skin))
        out[name] = np.asarray(wis)
    return out


def to_corner_point(grid: Grid) -> tuple[np.ndarray, np.ndarray]:
    """COORD and ZCORN of a grid. A block grid becomes vertical pillars with the cells' corner depths."""
    if grid.kind == "corner_point":
        return grid.arrays["coord"], grid.arrays["zcorn"]
    nx, ny, nz = grid.dims
    c = corner_points(grid).reshape((nz, ny, nx, 8, 3))
    coord = np.empty((ny + 1, nx + 1, 6))
    for j in range(ny + 1):
        for i in range(nx + 1):
            jj, ii = min(j, ny - 1), min(i, nx - 1)
            corner = (1 if j == ny else 0) * 2 + (
                1 if i == nx else 0
            )  # which corner of the edge cell this pillar is
            x, y = c[0, jj, ii, corner, 0], c[0, jj, ii, corner, 1]
            coord[j, i] = (x, y, c[0, jj, ii, corner, 2], x, y, c[-1, jj, ii, 4 + corner, 2])
    zcorn = np.empty((nz, 2, ny, 2, nx, 2))
    for k in range(nz):
        for layer in (0, 1):
            for jy in (0, 1):
                for ix in (0, 1):
                    zcorn[k, layer, :, jy, :, ix] = c[k, :, :, 4 * layer + 2 * jy + ix, 2]
    return coord.ravel(), zcorn.ravel()
