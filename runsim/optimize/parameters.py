"""What an optimization may vary, as plain data.

A :class:`ParameterSpec` is one decision variable: an injection **rate** for an injector in a
period, or a **multiplier** on porosity or permeability over a region or a range of layers. A
:class:`ParameterSet` is the list of them, and turns itself into the
:class:`~runsim.optimize.base.ControlSpec` the optimizers search. Both round-trip through
dictionaries, so a setup can be stored, sent and rebuilt without code.

Parameters flagged ``transform="log"`` (permeability multipliers, usually) are searched in log
space; :meth:`ParameterSet.physical` undoes that."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from runsim.optimize.base import ControlSpec

__all__ = ["ParameterSpec", "ParameterSet"]

_KINDS = ("rate", "multiplier")
_TRANSFORMS = ("identity", "log")


@dataclass(frozen=True)
class ParameterSpec:
    """One decision variable.

    Attributes:
        id: Unique label, for example ``"INJ1@p0"`` or ``"PERMX@FIPNUM3"``. kind: ``"rate"`` or
        ``"multiplier"``. target: What it acts on. A rate: ``{"well": ..., "period": ...}``. A
        multiplier: ``{"prop": "PORO"|"PERMX"|"PERMY"|"PERMZ",
            "region_keyword": ..., "region_id": ...}`` or ``{"prop": ..., "k_range": [first,
            last]}``, with ``"mode": "multiply"|"add"``.
        lower, upper, initial: Bounds and starting value, in physical units. transform:
        ``"identity"`` or ``"log"`` (the search runs on the logarithm; needs ``lower > 0``). group:
        Parameters sharing a group share a total (one per control period for rates). unit: For
        labels only.
    """

    id: str
    kind: str
    target: dict[str, Any]
    lower: float
    upper: float
    initial: float
    transform: str = "identity"
    group: str | None = None
    unit: str = ""

    def __post_init__(self):
        if self.kind not in _KINDS:
            raise ValueError(f"{self.id}: kind must be one of {_KINDS}, not {self.kind!r}")
        if self.transform not in _TRANSFORMS:
            raise ValueError(
                f"{self.id}: transform must be one of {_TRANSFORMS}, not {self.transform!r}"
            )
        if self.lower > self.upper:
            raise ValueError(
                f"{self.id}: lower bound {self.lower} is above the upper bound {self.upper}"
            )
        if not (self.lower <= self.initial <= self.upper):
            raise ValueError(
                f"{self.id}: initial value {self.initial} is outside the bounds [{self.lower}, "
                f"{self.upper}]"
            )
        if self.transform == "log" and self.lower <= 0:
            raise ValueError(
                f"{self.id}: a log transform needs a positive lower bound, not {self.lower}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "target": dict(self.target),
            "lower": self.lower,
            "upper": self.upper,
            "initial": self.initial,
            "transform": self.transform,
            "group": self.group,
            "unit": self.unit,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ParameterSpec:
        return cls(
            id=str(d["id"]),
            kind=str(d["kind"]),
            target=dict(d.get("target") or {}),
            lower=float(d["lower"]),
            upper=float(d["upper"]),
            initial=float(d["initial"]),
            transform=str(d.get("transform", "identity")),
            group=d.get("group"),
            unit=str(d.get("unit", "")),
        )


class ParameterSet:
    """The parameters of a setup, in order, with an optional total (a cap by default) per group."""

    def __init__(
        self, params: list[ParameterSpec], *, total: float | None = None, total_mode: str = "max"
    ):
        ids = [p.id for p in params]
        if len(set(ids)) != len(ids):
            dup = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"duplicate parameter ids: {', '.join(dup)}")
        if total is not None:
            # A total is a limit on rates. Multipliers are never part of it.
            rates = [p for p in params if p.kind == "rate"]
            if not rates:
                raise ValueError("a total needs rate parameters to apply to, and there are none")
            if any(p.group is None for p in rates) and any(p.group is not None for p in rates):
                loose = ", ".join(p.id for p in rates if p.group is None)
                raise ValueError(
                    "a total applies to each group of rates, and these belong to no group: "
                    f"{loose}"
                )
            if any(p.transform == "log" for p in rates):
                raise ValueError("a total cannot apply to log-transformed parameters")
        self.params = list(params)
        self.total = total
        self.total_mode = total_mode

    @property
    def ids(self) -> list[str]:
        return [p.id for p in self.params]

    def _search(self, value: float, p: ParameterSpec) -> float:
        return float(np.log(value)) if p.transform == "log" else float(value)

    def to_control_spec(self) -> ControlSpec:
        """The box (and total) the optimizers search, in search space."""
        groups = None
        if (
            self.total is not None
        ):  # the rates, one group per name (or all of them together when none are named)
            rates = [i for i, p in enumerate(self.params) if p.kind == "rate"]
            order: list[str] = []
            for i in rates:
                if self.params[i].group not in order:
                    order.append(self.params[i].group)
            groups = [[i for i in rates if self.params[i].group == g] for g in order]
        units = {p.unit for p in self.params if p.unit}
        return ControlSpec(
            names=self.ids,
            initial=np.array([self._search(p.initial, p) for p in self.params]),
            lower=np.array([self._search(p.lower, p) for p in self.params]),
            upper=np.array([self._search(p.upper, p) for p in self.params]),
            unit=units.pop() if len(units) == 1 else "",
            total=self.total,
            groups=groups,
            total_mode=self.total_mode,
        )

    def physical(self, x: np.ndarray) -> dict[str, float]:
        """Search-space vector -> physical value per parameter id."""
        x = np.asarray(x, dtype=float)
        return {
            p.id: float(np.exp(x[i]) if p.transform == "log" else x[i])
            for i, p in enumerate(self.params)
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "params": [p.to_dict() for p in self.params],
            "total": self.total,
            "total_mode": self.total_mode,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ParameterSet:
        return cls(
            [ParameterSpec.from_dict(p) for p in d.get("params", [])],
            total=d.get("total"),
            total_mode=str(d.get("total_mode", "max")),
        )
