"""
Unit conversion for the adapters.

The simulators run in metric (bar, m, sm3, days). A FIELD deck is converted once, on the way in
(:func:`to_metric`), and the summary series are converted back to the deck's own units on the way out
(:func:`series_to_deck_units`), so the result files carry the units the user wrote the deck in.
LAB decks are refused.
"""

from __future__ import annotations

import copy
import dataclasses

import numpy as np

from runsim_adapters.deck import DeckCase, DeckError

# exact definitions (the same as the Eclipse FIELD unit system)
FT = 0.3048  # m per ft
PSI = 0.06894757293168361  # bar per psi
STB = 0.158987294928  # sm3 per stb (and m3 per rb)
MSCF = 28.316846592  # sm3 per Mscf
LB_FT3 = 16.01846337396014  # kg/m3 per lb/ft3
PER_PSI = 1.0 / PSI  # (1/bar) per (1/psi)
RS = MSCF / STB  # (sm3/sm3) per (Mscf/stb)
BG = STB / MSCF  # (rm3/sm3) per (rb/Mscf)
CF = STB / PSI  # (cP rm3/day/bar) per (cP rb/day/psi)


def to_metric(case: DeckCase) -> DeckCase:
    """A copy of ``case`` in metric units. Metric decks come back unchanged (same object)."""
    if case.unit_system == "metric":
        return case
    if case.unit_system != "field":
        raise DeckError(
            f"unit system {case.unit_system.upper()} is not supported; use METRIC or FIELD"
        )
    c = copy.deepcopy(case)
    g = c.grid
    for key in g.arrays:
        g.arrays[key] = g.arrays[key] * FT  # every grid array is a length
    c.swof = c.swof.copy()
    c.swof[:, 3] *= PSI  # pcow, psi -> bar
    pref_w, bw, cw, muw, vw = c.pvtw
    c.pvtw = (pref_w * PSI, bw, cw * PER_PSI, muw, vw * PER_PSI)
    if c.pvcdo is not None:
        pref_o, bo, co, muo, vo = c.pvcdo
        c.pvcdo = (pref_o * PSI, bo, co * PER_PSI, muo, vo * PER_PSI)
    if c.pvdo is not None:  # p, Bo (rb/stb = rm3/sm3), viscosity
        c.pvdo = c.pvdo * np.array([PSI, 1.0, 1.0])
    if c.pvto is not None:  # Rs Mscf/stb -> sm3/sm3; rows p, Bo, viscosity
        c.pvto = [(rs * RS, rows * np.array([PSI, 1.0, 1.0])) for rs, rows in c.pvto]
    if c.pvdg is not None:  # p, Bg rb/Mscf -> rm3/sm3, viscosity
        c.pvdg = c.pvdg * np.array([PSI, BG, 1.0])
    if c.sgof is not None:
        c.sgof = c.sgof * np.array([1.0, 1.0, 1.0, PSI])
    if c.rs is not None:
        c.rs = c.rs * RS
    c.density = tuple(d * LB_FT3 for d in c.density)  # type: ignore[assignment]
    c.rock = (c.rock[0] * PSI, c.rock[1] * PER_PSI)
    c.pressure = c.pressure * PSI
    for w in c.wells.values():
        for conn in w.connections:
            conn.cf = None if conn.cf is None else conn.cf * CF
            conn.diameter = None if conn.diameter is None else conn.diameter * FT
    for ev in c.events:
        f = ev.fields
        for key in ("orat", "wrat", "lrat"):
            if f.get(key) is not None:
                f[key] = f[key] * STB
        if f.get("rate") is not None:  # an injector's rate is in its own phase's unit
            f["rate"] = f["rate"] * (MSCF if f.get("phase") == "GAS" else STB)
        if f.get("grat") is not None:
            f["grat"] = f["grat"] * MSCF
        if f.get("bhp") is not None:
            f["bhp"] = f["bhp"] * PSI
    c.unit_system = "metric"
    return c


#: summary keyword endings -> factor from metric to FIELD
_LIQUID = ("OPR", "WPR", "LPR", "OIR", "WIR", "LIR", "OPT", "WPT", "LPT", "OIT", "WIT", "LIT")
_GAS = ("GPR", "GIR", "GPT", "GIT")


def series_to_deck_units(series: dict[str, np.ndarray], system: str) -> dict[str, np.ndarray]:
    """Convert summary series from metric to the deck's unit system (``metric`` or ``field``)."""
    if system == "metric":
        return series
    if system != "field":
        raise DeckError(f"unit system {system.upper()} is not supported")
    out = {}
    for key, values in series.items():
        tail = key[1:]
        if tail in _LIQUID:
            out[key] = np.asarray(values) / STB
        elif tail in _GAS:
            out[key] = np.asarray(values) / MSCF
        elif tail == "BHP" or tail == "PR":
            out[key] = np.asarray(values) * PER_PSI
        elif tail == "GOR":
            out[key] = np.asarray(values) / RS  # sm3/sm3 -> Mscf/stb
        else:
            out[key] = values
    return out


def export_in_deck_units(exp, case_unit_system: str):
    """The same Export with its summary series (and unit system) in the deck's units."""
    if case_unit_system == "metric":
        return exp
    return dataclasses.replace(
        exp,
        unit_system=case_unit_system,
        field_series=series_to_deck_units(exp.field_series, case_unit_system),
        well_series={
            w: series_to_deck_units(s, case_unit_system) for w, s in exp.well_series.items()
        },
    )
