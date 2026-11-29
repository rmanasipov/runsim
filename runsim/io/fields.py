"""Per-cell reservoir state from a finished run: saturations, pressure, PORV.

A summary says what the wells did. Some questions need what every *cell* did --
where a CO2 plume is, how much of it is mobile, how much dissolved. The SPE11
benchmark is the sharp case: of its five measurables only the observation-point
pressure is a summary vector, and the rest are computed from cell state with a
box and a facies mask.

runsim could already read cell fields, but only inside :mod:`runsim.viz`, as
private helpers: nothing outside the plotting code could use them, so an
objective could not. This module is that reading, lifted, and :mod:`runsim.viz`
now calls it.

Everything is cached by path, because a footprint history reads every report step
and reopening a 55 MB unified restart per step turns a two-second loop into a
two-minute one.

``resdata`` is imported lazily, so importing :mod:`runsim.io` does not require it.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

__all__ = [
    "FieldReader",
    "grid",
    "restart",
    "active_index",
    "cell_field",
    "pore_volume",
    "n_report_steps",
    "available_keywords",
    "clear_cache",
]


@lru_cache(maxsize=8)
def grid(egrid: str | Path):
    """The grid, opened once. ``resdata.grid.Grid``."""
    from resdata.grid import Grid  # noqa: PLC0415 -- optional dependency

    return Grid(str(egrid))


@lru_cache(maxsize=8)
def restart(unrst: str | Path):
    """The unified restart file, opened once. ``resdata.resfile.ResdataFile``."""
    from resdata.resfile import ResdataFile  # noqa: PLC0415 -- optional dependency

    return ResdataFile(str(unrst))


@lru_cache(maxsize=8)
def _init(init: str | Path):
    from resdata.resfile import ResdataFile  # noqa: PLC0415 -- optional dependency

    return ResdataFile(str(init))


@lru_cache(maxsize=8)
def active_index(egrid: str | Path) -> np.ndarray:
    """Global cell index of every active cell, in active order.

    Not free to recompute: it is one call per active cell into the grid.
    """
    opened = grid(str(egrid))
    return np.asarray(
        [opened.get_global_index(active_index=a) for a in range(opened.get_num_active())]
    )


def cell_field(unrst: str | Path, quantity: str, step: int = -1) -> np.ndarray:
    """One per-active-cell array at one report step.

    Args:
        unrst: Path to the unified restart file.
        quantity: A restart keyword -- ``SGAS``, ``SWAT``, ``PRESSURE``, ``RS``...
        step: Report step; ``-1`` is the last.

    Raises:
        FileNotFoundError: If there is no restart file. A run without ``RPTRST``
            writes none, which is the usual reason, so the message says so.
        KeyError: If the run has no such keyword, listing what it does have.
    """
    path = Path(unrst)
    if not path.is_file():
        raise FileNotFoundError(
            f"no restart file at {path}; the run needs RPTRST enabled to write one"
        )
    opened = restart(str(path))
    if quantity.upper() not in opened:
        raise KeyError(
            f"{quantity!r} is not in {path.name}; it has: "
            f"{', '.join(available_keywords(path)[:20])}"
        )
    return np.asarray(opened[quantity.upper()][step], dtype=float)


def pore_volume(init: str | Path, *, n_cells: int | None = None) -> np.ndarray:
    """``PORV`` per active cell, in rm3.

    ``PORV`` is written for every cell of the grid, active or not, and the
    inactive ones are zero. When ``n_cells`` is given and does not match, the
    zeros are dropped so the result lines up with a restart array.
    """
    values = np.asarray(_init(str(init))["PORV"][0], dtype=float)
    if n_cells is not None and values.size != n_cells:
        values = values[values > 0]
        if values.size != n_cells:
            raise ValueError(f"PORV has {values.size:,} usable values for {n_cells:,} cells")
    return values


def n_report_steps(unrst: str | Path, quantity: str = "SGAS") -> int:
    """How many report steps the restart file holds."""
    return len(restart(str(unrst))[quantity.upper()])


def available_keywords(unrst: str | Path) -> list[str]:
    """Every distinct restart keyword in the file, sorted."""
    return sorted({keyword.name.strip() for keyword in restart(str(unrst))})


def clear_cache() -> None:
    """Forget every opened file. For tests, and after a run is overwritten."""
    for cached in (grid, restart, _init, active_index):
        cached.cache_clear()


class FieldReader:
    """Cell fields of one finished run, bound to its files.

    This is what reaches an objective: a `Term` gets it through the
    ``**context`` that ``Term.value`` already accepts, so a term that needs cell
    state can have it without changing the signature every other term uses.

    Args:
        output_dir: Where the simulator wrote.
        base: The case base name (``NORNE_CO2`` for ``NORNE_CO2.UNRST``).
            Inferred from the directory when not given.

    Raises:
        FileNotFoundError: If no restart file can be found.
    """

    def __init__(self, output_dir: str | Path, base: str | None = None):
        self.output_dir = Path(output_dir)
        self.base = base or self._infer_base()

    def _infer_base(self) -> str:
        found = sorted(self.output_dir.glob("*.UNRST"))
        if not found:
            raise FileNotFoundError(f"no .UNRST file under {self.output_dir}")
        return found[0].stem

    @property
    def unrst(self) -> Path:
        return self.output_dir / f"{self.base}.UNRST"

    @property
    def egrid(self) -> Path:
        return self.output_dir / f"{self.base}.EGRID"

    @property
    def init(self) -> Path:
        return self.output_dir / f"{self.base}.INIT"

    def field(self, quantity: str, step: int = -1) -> np.ndarray:
        """One per-active-cell array at one report step."""
        return cell_field(self.unrst, quantity, step)

    def porv(self) -> np.ndarray:
        """``PORV`` per active cell, lined up with a restart array."""
        return pore_volume(self.init, n_cells=self.field("PRESSURE").size)

    def steps(self, quantity: str = "SGAS") -> int:
        """How many report steps there are."""
        return n_report_steps(self.unrst, quantity)

    def keywords(self) -> list[str]:
        """Every restart keyword this run wrote."""
        return available_keywords(self.unrst)

    def dimensions(self) -> tuple[int, int, int]:
        """``(nx, ny, nz)`` of the grid."""
        opened = grid(self.egrid)
        return opened.get_nx(), opened.get_ny(), opened.get_nz()

    def active(self) -> np.ndarray:
        """Global index of each active cell, in active order."""
        return active_index(self.egrid)

    def scatter(self, values: np.ndarray, fill: float = np.nan) -> np.ndarray:
        """An active-cell array placed into the full ``nx*ny*nz`` grid."""
        nx, ny, nz = self.dimensions()
        full = np.full(nx * ny * nz, fill, dtype=float)
        full[self.active()] = values
        return full

    def __repr__(self) -> str:
        return f"FieldReader({str(self.output_dir)!r}, base={self.base!r})"
