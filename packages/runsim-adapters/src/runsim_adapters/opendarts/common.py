"""Shared by the two open-darts models (water-oil and black oil)."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from runsim_adapters.schedule import Control

FIRST_DT = 1e-3  # days, after the start and after a change of controls
MIN_DT = 1e-7
OBL_POINTS = 800  # operator table resolution per axis (two components)
OBL_POINTS_BLACKOIL = (
    250  # three components: the table is three-dimensional, so cost grows much faster
)


class OpenDartsError(RuntimeError):
    """The run failed; the message says why."""


def available() -> tuple[bool, str | None]:
    """Can open-darts be imported here? Looks for the package without importing it (importing is slow)."""
    if importlib.util.find_spec("darts") is None:
        return False, "the open-darts package is not installed in this Python environment"
    return True, None


@dataclass
class State:
    """The cells at a report, in the order of the active cells."""

    pressure_pa: np.ndarray  # oil-phase pressure
    sw: np.ndarray
    sg: np.ndarray | None = None
    rs: np.ndarray | None = None  # dissolved gas-oil ratio, sm3/sm3


@dataclass
class Bundle:
    """What differs between the physics: the model, how a control is set, how the state and the rates are read."""

    model_class: type
    corners: np.ndarray
    apply: Callable[[Any, Any, Control | None], None]  # (physics, well, control or None = shut)
    read_state: Callable[[Any], State]  # (model)
    well_rates: Callable[
        [dict, str, slice, np.ndarray, float], dict
    ]  # (data, well, rows, dts, span) -> bhp bar, qo, qw, qg sm3/day


GRAVITY = 9.80665


def phase_fluxes(model, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Phase volume flux between every pair of connected reservoir cells at the model's current state, in m3/s at reservoir
    conditions, positive from the first to the second cell of the returned pairs.

    open-darts keeps no interface fluxes, so they are rebuilt the way its scheme computes them: two-point flux with the
    mesh's transmissibility, each phase upwinded on its own potential, ``q = T * kr/mu(upstream) * (dp - rho g dz)`` with the
    phase pressure ``p - pc`` and the mean density of the two cells. Properties come from the model's own property container,
    so they are the ones the simulation used. ``depth`` is the cell-centre depth (m, positive down) of the reservoir cells.
    Returns (pairs (nconn, 2), flux (nphase, nconn), phase names of the container).
    """
    mesh = model.reservoir.mesh
    nres = int(mesh.n_res_blocks)
    nv = model.physics.n_vars
    x = np.array(model.physics.engine.X, copy=False)[: nres * nv].reshape(nres, nv)
    container = next(iter(model.physics.property_containers.values()))
    nph = len(container.phases_name)
    kr = np.zeros((nres, nph))
    mu = np.ones((nres, nph))
    rho = np.zeros((nres, nph))
    pc = np.zeros((nres, nph))
    for i in range(nres):
        container.evaluate(x[i])
        n = len(container.kr)
        kr[i, :n], mu[i, :n], pc[i, :n] = container.kr, container.mu, container.pc
        rho[i, :] = container.dens[:nph]
    m, p, tran = (
        np.asarray(mesh.block_m, dtype=np.int64),
        np.asarray(mesh.block_p, dtype=np.int64),
        np.asarray(mesh.tran, dtype=np.float64),
    )
    keep = (m < nres) & (p < nres) & (m < p)
    a, b, t = m[keep], p[keep], tran[keep]
    z = np.asarray(depth, dtype=np.float64)
    flux = np.zeros((nph, len(a)))
    for ph in range(nph):
        pp = x[:, 0] - pc[:, ph]  # bar: the phase pressure
        dphi = (pp[a] - pp[b]) - 0.5 * (rho[a, ph] + rho[b, ph]) * GRAVITY * (z[a] - z[b]) * 1e-5
        up = np.where(dphi >= 0, a, b)
        flux[ph] = (
            t * kr[up, ph] / mu[up, ph] * dphi / 86400.0
        )  # cP m3/day/bar * 1/cP * bar -> m3/day -> m3/s
    return np.stack([a, b], axis=1), flux, list(container.phases_name)
