"""Where Norne's wells are, and how far apart.

Injection strategy needs a notion of which wells are exposed to which. A rule
like "throttle the injectors nearest a producer" is only worth building if the
geometry actually discriminates -- on a field whose injectors and producers are
interleaved, "nearest producer" may be the same answer for every well.

Distances come from the simulator's own cell centres (the ``.EGRID`` written by
any completed run), so they are true reservoir distances through the corner-point
geometry rather than index arithmetic on ``i, j, k``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

__all__ = ["well_centres", "injector_producer_distances", "nearest_producer"]


@lru_cache(maxsize=4)
def _grid(egrid: str):
    """The processed grid, cached -- reading Norne's is not free."""
    from resdata.grid import Grid  # noqa: PLC0415

    return Grid(egrid)


def well_centres(
    egrid: str | Path, wells: dict[str, list[tuple[int, int, int]]]
) -> dict[str, np.ndarray]:
    """The centroid of each well's perforated cells, in metres.

    Args:
        egrid: An ``.EGRID`` from a completed run of this model.
        wells: ``{well: [(i, j, k), ...]}`` with 1-based indices, as decks use.

    Returns:
        ``{well: (x, y, z)}``. A well whose completions all fall in inactive
        cells is omitted rather than given a meaningless centre.
    """
    grid = _grid(str(egrid))
    centres: dict[str, np.ndarray] = {}
    for well, cells in wells.items():
        points = []
        for i, j, k in cells:
            try:
                points.append(grid.get_xyz(ijk=(i - 1, j - 1, k - 1)))
            except (ValueError, IndexError):
                continue  # a completion the grid processor dropped
        if points:
            centres[well] = np.mean(np.asarray(points, dtype=float), axis=0)
    return centres


def injector_producer_distances(
    centres: dict[str, np.ndarray], injectors: list[str], producers: list[str]
) -> np.ndarray:
    """Lateral distance from every injector to every producer, in metres.

    Lateral rather than three-dimensional: CO2 rises to the top of the structure
    within a year or two, so the vertical offset between an injector's and a
    producer's perforations says little about whether one feeds the other.

    Returns:
        An ``(n_injectors, n_producers)`` array. Missing wells give ``inf`` so
        they never look like the nearest one.
    """
    out = np.full((len(injectors), len(producers)), np.inf)
    for a, injector in enumerate(injectors):
        if injector not in centres:
            continue
        for b, producer in enumerate(producers):
            if producer not in centres:
                continue
            out[a, b] = float(np.linalg.norm(centres[injector][:2] - centres[producer][:2]))
    return out


def nearest_producer(
    distances: np.ndarray, injectors: list[str], producers: list[str]
) -> dict[str, tuple[str, float]]:
    """Each injector's closest producer and how far away it is."""
    out: dict[str, tuple[str, float]] = {}
    for a, injector in enumerate(injectors):
        row = distances[a]
        if not np.isfinite(row).any():
            continue
        b = int(np.argmin(row))
        out[injector] = (producers[b], float(row[b]))
    return out
