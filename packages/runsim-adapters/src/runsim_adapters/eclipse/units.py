"""
Eclipse unit systems and conversions from SI.

JutulDarcy's states and parsed deck data are SI; Eclipse files carry the deck's own unit system
(INTEHEAD(3): 1 = METRIC, 2 = FIELD, 3 = LAB). Factors here convert SI -> that system.

Time is written in days for every system. (Eclipse LAB time is hours; LAB decks are rare and the
UI treats the time axis as days.)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# exact definitions
_FT = 0.3048  # m per ft
_PSI = 6894.757293168361  # Pa per psi
_ATM = 101325.0  # Pa per atm
_BAR = 1.0e5  # Pa per bar
_BBL = 0.158987294928  # m3 per bbl
_MD = 9.869233e-16  # m2 per mD (Eclipse uses 9.869233e-16)


@dataclass(frozen=True)
class UnitSystem:
    name: str
    code: int  # INTEHEAD(3)
    grid_unit: str  # GRIDUNIT keyword value
    pressure: float  # Pa per unit
    pressure_label: str
    length: float  # m per unit
    volume: float  # m3 per reservoir volume unit
    rs: float  # (system Rs unit) per (sm3/sm3)
    rv: float  # (system Rv unit) per (sm3/sm3)

    def from_si_pressure(self, pa):
        return pa / self.pressure

    def from_si_length(self, m):
        return m / self.length

    def from_si_volume(self, m3):
        return m3 / self.volume

    @staticmethod
    def from_si_perm(m2):
        return m2 / _MD


# 1 Mscf = 28.316846592 m3 ; 1 STB = 0.158987294928 m3  ->  1 sm3/sm3 = 1000*0.158987... / 28.3168... Mscf/STB
_MSCF_PER_STB_PER_SM3 = _BBL / 28.316846592  # Mscf/STB per sm3/sm3  (= 0.0056146...)
_STB_PER_MSCF_PER_SM3 = 1.0 / _MSCF_PER_STB_PER_SM3  # STB/Mscf per sm3/sm3 (Rv)

METRIC = UnitSystem("metric", 1, "METRES", _BAR, "BARSA", 1.0, 1.0, 1.0, 1.0)
FIELD = UnitSystem(
    "field", 2, "FEET", _PSI, "PSIA", _FT, _BBL, _MSCF_PER_STB_PER_SM3, _STB_PER_MSCF_PER_SM3
)
LAB = UnitSystem("lab", 3, "CM", _ATM, "ATMA", 0.01, 1.0e-6, 1.0, 1.0)

SYSTEMS = {s.name: s for s in (METRIC, FIELD, LAB)}


def get(name: str) -> UnitSystem:
    try:
        return SYSTEMS[name.lower()]
    except KeyError:
        raise ValueError(
            f"Unknown unit system {name!r}; expected one of {sorted(SYSTEMS)}"
        ) from None


# ── summary keyword units ────────────────────────────────────────────────────

_LIQ_RATE = {"metric": "SM3/DAY", "field": "STB/DAY", "lab": "SCC/DAY"}
_GAS_RATE = {"metric": "SM3/DAY", "field": "MSCF/DAY", "lab": "SCC/DAY"}
_LIQ_VOL = {"metric": "SM3", "field": "STB", "lab": "SCC"}
_GAS_VOL = {"metric": "SM3", "field": "MSCF", "lab": "SCC"}
_RATIO_LIQ = {"metric": "SM3/SM3", "field": "STB/STB", "lab": "SCC/SCC"}  # water cut
_GOR = {"metric": "SM3/SM3", "field": "MSCF/STB", "lab": "SCC/SCC"}  # gas per liquid
_WGR = {"metric": "SM3/SM3", "field": "STB/MSCF", "lab": "SCC/SCC"}  # liquid per gas

_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^(BHP|PR|PRH|PRP|THP)$"), "pressure"),
    (re.compile(r"^[OWL](PR|IR)$"), "liq_rate"),
    (re.compile(r"^G(PR|IR)$"), "gas_rate"),
    (re.compile(r"^[OWL](PT|IT)$"), "liq_vol"),
    (re.compile(r"^G(PT|IT)$"), "gas_vol"),
    (re.compile(r"^[OWL]IP$"), "liq_vol"),
    (re.compile(r"^GIP$"), "gas_vol"),
    (re.compile(r"^[OWL]IPR$"), "liq_rate"),
    (re.compile(r"^GIPR$"), "gas_rate"),
    (re.compile(r"^WCT$"), "watercut"),
    (re.compile(r"^(GOR|GLR)$"), "gor"),
    (re.compile(r"^WGR$"), "wgr"),
]


def summary_unit(keyword: str, system: str) -> str:
    """Eclipse unit label of a summary vector (``FOPR``, ``WBHP``, ...) in the given unit system."""
    kw = keyword.upper()
    if kw == "TIME":
        return "DAYS"
    if kw == "YEARS":
        return "YEARS"
    if len(kw) < 2 or kw[0] not in "FWG":
        return ""
    body = kw[1:]
    for pattern, kind in _RULES:
        if pattern.match(body):
            break
    else:
        return ""
    table = {
        "liq_rate": _LIQ_RATE,
        "gas_rate": _GAS_RATE,
        "liq_vol": _LIQ_VOL,
        "gas_vol": _GAS_VOL,
        "watercut": _RATIO_LIQ,
        "gor": _GOR,
        "wgr": _WGR,
    }
    if kind == "pressure":
        return get(system).pressure_label
    return table[kind][system]
