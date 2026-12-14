"""
The neutral hand-over between a simulator process and the Eclipse writer.

A JutulDarcy run (which needs Julia) writes ``jutul_export.json`` + ``jutul_export.npz``; the web
service reads them here and converts them to Eclipse files. Keeping the hand-over in plain numpy
means the converter can be tested without any simulator.

All arrays are SI except the summary series, which are already in the deck's unit system.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

EXPORT_VERSION = 1
JSON_NAME = "jutul_export.json"
NPZ_NAME = "jutul_export.npz"

#: Row order of ``saturation`` follows this order, restricted to the phases present in the model.
PHASE_ORDER = ("water", "oil", "gas")


@dataclass
class WellInfo:
    """A well for the restart file's well arrays: ``kind`` is injector or producer, ``ijk`` its open completions (0-based)."""

    kind: str
    ijk: np.ndarray


@dataclass
class Export:
    case: str
    unit_system: str  # metric | field | lab
    start: datetime
    dims: tuple[int, int, int]
    phases: list[str]  # subset of PHASE_ORDER, rows of `saturation`
    days: np.ndarray  # (n,) report-step end times
    active_ijk: np.ndarray  # (N, 3) 0-based, in simulator cell order
    pressure: np.ndarray  # (n, N) Pa
    saturation: np.ndarray  # (n, nphase, N)
    rs: np.ndarray | None = None  # (n, N) sm3/sm3
    rv: np.ndarray | None = None  # (n, N) sm3/sm3
    poro: np.ndarray | None = None  # (N,)
    perm: np.ndarray | None = None  # (3, N) m2
    volume: np.ndarray | None = None  # (N,) bulk volume, m3
    depth: np.ndarray | None = None  # (N,) cell-centre depth, m
    geometry_kind: str = "none"  # corner_point | block_centred | none
    geometry: dict[str, np.ndarray] = field(default_factory=dict)  # coord/zcorn or dx/dy/dz/tops
    geometry_note: str = ""
    field_series: dict[str, np.ndarray] = field(default_factory=dict)
    well_series: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    # inter-block flows, for streamlines (optional): connections between cells (indices into `active_ijk`, 0-based) and the phase
    # volume flux at reservoir conditions through each, in m3/s, positive from cells[:, 0] to cells[:, 1]
    conn_cells: np.ndarray | None = None  # (nconn, 2)
    conn_flux: np.ndarray | None = None  # (n, nphase, nconn), phases in the order of `phases`
    wells: dict[str, WellInfo] = field(default_factory=dict)

    @property
    def n_steps(self) -> int:
        return len(self.days)

    @property
    def n_active(self) -> int:
        return len(self.active_ijk)


def depth_from_centroid_z(z: np.ndarray) -> np.ndarray:
    """
    Cell-centre depth (positive down) from mesh centroid z.

    JutulDarcy's ``z_is_depth`` flag does not reliably say which way z points (the Egg deck has
    positive depths with the flag false), so use the data: reservoirs are below the datum, so depth
    is the sign that makes the typical value positive.
    """
    z = np.asarray(z, dtype=np.float64)
    return -z if np.median(z) < 0 else z


def save(exp: Export, directory: Path) -> None:
    """Write an export (used by the simulator-side process and by tests)."""
    directory.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "days": exp.days,
        "active_ijk": exp.active_ijk,
        "pressure": exp.pressure,
        "saturation": exp.saturation,
    }
    for name in ("rs", "rv", "poro", "perm", "volume", "depth", "conn_cells", "conn_flux"):
        value = getattr(exp, name)
        if value is not None:
            arrays[name] = value
    for name, value in exp.geometry.items():
        arrays[f"geometry/{name}"] = value
    for key, value in exp.field_series.items():
        arrays[f"field/{key}"] = value
    for well, series in exp.well_series.items():
        for key, value in series.items():
            arrays[f"well/{well}/{key}"] = value
    np.savez(directory / NPZ_NAME, **arrays)
    meta = {
        "version": EXPORT_VERSION,
        "case": exp.case,
        "unit_system": exp.unit_system,
        "start": exp.start.isoformat(),
        "dims": list(exp.dims),
        "phases": exp.phases,
        "geometry_kind": exp.geometry_kind,
        "geometry_note": exp.geometry_note,
        "field": sorted(exp.field_series),
        "wells": {w: sorted(s) for w, s in exp.well_series.items()},
        "well_info": {
            w: {"kind": i.kind, "ijk": np.asarray(i.ijk).tolist()} for w, i in exp.wells.items()
        },
    }
    (directory / JSON_NAME).write_text(json.dumps(meta, indent=1))


def load(directory: Path) -> Export:
    meta_path, npz_path = directory / JSON_NAME, directory / NPZ_NAME
    if not meta_path.exists() or not npz_path.exists():
        raise FileNotFoundError(f"No simulator export in {directory}")
    meta = json.loads(meta_path.read_text())
    if meta.get("version") != EXPORT_VERSION:
        raise ValueError(f"Unsupported export version {meta.get('version')!r}")
    z = np.load(npz_path)

    def opt(k):
        return z[k] if k in z.files else None

    geometry = {k.split("/", 1)[1]: z[k] for k in z.files if k.startswith("geometry/")}
    return Export(
        case=meta["case"],
        unit_system=meta["unit_system"],
        start=datetime.fromisoformat(meta["start"]),
        dims=tuple(meta["dims"]),
        phases=list(meta["phases"]),
        days=z["days"],
        active_ijk=z["active_ijk"],
        pressure=z["pressure"],
        saturation=z["saturation"],
        rs=opt("rs"),
        rv=opt("rv"),
        poro=opt("poro"),
        perm=opt("perm"),
        volume=opt("volume"),
        depth=opt("depth"),
        geometry_kind=meta["geometry_kind"],
        geometry=geometry,
        geometry_note=meta.get("geometry_note", ""),
        conn_cells=opt("conn_cells"),
        conn_flux=opt("conn_flux"),
        wells={
            w: WellInfo(i["kind"], np.asarray(i["ijk"], dtype=np.int64).reshape(-1, 3))
            for w, i in meta.get("well_info", {}).items()
        },
        field_series={k: z[f"field/{k}"] for k in meta["field"]},
        well_series={
            w: {k: z[f"well/{w}/{k}"] for k in keys} for w, keys in meta["wells"].items()
        },
    )
