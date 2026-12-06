"""Objective functions, scored from a :class:`~runsim.io.summary.SummaryData`.

Because they read the normalised summary rather than a simulator's native
output, the same objective scores an OPM Flow run and a JutulDarcy run
identically -- which is what makes a cross-simulator optimization comparison
meaningful.

Every objective is **maximised** and returns a plain float.

Cash flows are discounted per report step rather than once at the end. The
increment over step *i* is discounted by its own elapsed time, so the timing of
production or injection -- not just its total -- affects the score. That is what
makes a *rate schedule* worth optimizing at all.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from runsim.io.summary import SummaryData

__all__ = [
    "CO2_SURFACE_DENSITY",
    "CASH_FLOW_CO2_SURFACE_DENSITY",
    "NPVOilWater",
    "CO2StorageNPV",
    "NetStoredCO2",
    "PeakPressureMargin",
    "CO2StoreRetention",
    "CO2StoreCashFlow",
    "brine_total",
    "discount_factors",
]

#: CO2 density at Eclipse METRIC surface conditions (1 atm, 15.56 degC), kg/sm3.
CO2_SURFACE_DENSITY = 1.87

#: CO2 surface density used by the cash-flow objective, kg/sm3.
#:
#: It is the density under which 50 EUR/tonne equals 2.61 EUR/Mscf (1 Mscf =
#: 28.3168 sm3 = 0.0522 t). The 1.5% gap against :data:`CO2_SURFACE_DENSITY`
#: carries straight into every money term.
CASH_FLOW_CO2_SURFACE_DENSITY = 1.8434
DAYS_PER_YEAR = 365.25


def discount_factors(days: np.ndarray, annual_rate: float) -> np.ndarray:
    """``(1 + r)^(-t/365.25)`` for each report time."""
    if annual_rate == 0.0:
        return np.ones_like(np.asarray(days, dtype=float))
    return (1.0 + annual_rate) ** (-np.asarray(days, dtype=float) / DAYS_PER_YEAR)


def _increments(summary: SummaryData, keyword: str) -> np.ndarray:
    """Per-step increments of a cumulative keyword; zeros when not reported."""
    values = summary.get(keyword)
    if values is None:
        return np.zeros_like(summary.days)
    return np.diff(np.asarray(values, dtype=float), prepend=0.0)


def brine_total(summary: SummaryData) -> np.ndarray:
    """Per-step increments of produced brine, whichever phase carries it.

    The two simulators disagree about which phase brine *is* in a CO2 store, and
    reading the wrong keyword returns a confident zero rather than an error:

    * OPM Flow in ``GASWATER`` mode has no oil phase, so brine is water and the
      total is ``FWPT``.
    * JutulDarcy converts ``CO2STORE`` into a two-phase compositional
      ``co2brine`` model whose phases are Liquid and Vapour. Brine is the
      liquid, so it lands in ``FLPT``/``FOPT`` while ``FWPT`` is reported and
      identically zero.

    So "first keyword present" is not enough -- ``FWPT`` is present in both.
    The rule is first keyword that is present *and* carries something, falling
    back to zero only when nothing does.
    """
    for keyword in ("FWPT", "FLPT", "FOPT"):
        values = summary.get(keyword)
        if values is not None and np.any(values):
            return _increments(summary, keyword)
    return np.zeros_like(summary.days)


def _require_any(summary: SummaryData, keywords: tuple[str, ...], objective: str) -> None:
    """Fail loudly when none of the keywords an objective needs was reported.

    Silently treating a missing keyword as zero is the dangerous case: the
    objective returns a finite, plausible-looking score, and an optimiser
    happily ranks it against real ones. Simulators genuinely differ in what
    they report -- JutulDarcy's CO2STORE-to-co2brine conversion emits no
    ``FGIP`` at all, for instance -- so this has to be checked, not assumed.
    """
    if any(summary.get(k) is not None for k in keywords):
        return
    available = ", ".join(sorted(summary.field)[:12]) or "(none)"
    raise KeyError(
        f"{objective}: {summary.source or 'this run'} reported none of "
        f"{', '.join(keywords)}. Field keys available: {available}"
    )


@dataclass(frozen=True)
class NPVOilWater:
    """Net present value of a two-phase oil/water waterflood.

    The standard waterflood objective: oil earns, produced water costs to
    handle, injected water costs to pump, and everything is discounted.

    Defaults follow the PET Examples' ``3Spot`` economics (USD per sm3), which
    are also close to the JutulDarcy ``rate_optimization`` example once its
    per-barrel prices are converted.

    Args:
        oil_price: Revenue per sm3 of oil produced.
        water_production_cost: Cost per sm3 of water produced.
        water_injection_cost: Cost per sm3 of water injected.
        discount_rate: Annual discount rate.
        scale: Divide the result by this. ``1e6`` reports millions.
        start_day: Ignore everything before this day, and discount from it
            rather than from the start of the schedule. A history-matched deck
            such as Norne is identical across candidates up to the point the
            forecast begins, so counting that history would add the same large
            constant to every score and shrink every reported improvement.
    """

    oil_price: float = 283.05
    water_production_cost: float = 37.74
    water_injection_cost: float = 12.58
    discount_rate: float = 0.08
    scale: float = 1.0e6
    start_day: float = 0.0

    name: str = "NPV (oil/water)"
    unit: str = "MUSD"

    def __call__(self, summary: SummaryData, **_: object) -> float:
        _require_any(summary, ("FOPT", "FWPT", "FWIT"), self.name)
        return sum(self._terms(summary).values())

    def breakdown(self, summary: SummaryData) -> dict[str, float]:
        """The same number, split into its discounted components."""
        out = self._terms(summary)
        out["NPV"] = sum(out.values())
        return out

    def _terms(self, summary: SummaryData) -> dict[str, float]:
        """Each discounted cash-flow term, in the objective's own units."""
        # Strictly after: the increment reported *at* start_day accrued before
        # it, so it belongs to the history rather than to the forecast.
        window = summary.days > self.start_day
        discount = discount_factors(summary.days - self.start_day, self.discount_rate)
        terms = {
            "oil revenue": self.oil_price * _increments(summary, "FOPT"),
            "water production cost": -self.water_production_cost * _increments(summary, "FWPT"),
            "water injection cost": -self.water_injection_cost * _increments(summary, "FWIT"),
        }
        return {k: float(np.sum(v * discount * window) / self.scale) for k, v in terms.items()}


@dataclass(frozen=True)
class CO2StorageNPV:
    """Discounted net present value of a CO2 storage project.

    Storage revenue less injection and recycling costs, with the terms expressed
    per tonne and discounted per report step. There is no brine term, because
    the Johansen model has no water producer.

    The trade-off this creates is the point of it: discounting rewards
    injecting early, while the well's bottom-hole pressure limit caps how fast
    CO2 can go in without the well simply failing to deliver its target. The
    optimum is a schedule, not a single rate.

    Args:
        carbon_price: Revenue per tonne of CO2 retained (a credit or tariff).
        injection_cost: Compression and injection cost per tonne injected.
        recycled_penalty: Cost per tonne of CO2 produced back. Zero-effect on a
            model with no producer, kept so the same objective transfers to one
            that has one.
        discount_rate: Annual discount rate.
        surface_density: kg per sm3 of gas, to convert summary volumes to mass.
        scale: Divide the result by this. ``1e6`` reports millions.
    """

    carbon_price: float = 60.0
    injection_cost: float = 15.0
    recycled_penalty: float = 30.0
    discount_rate: float = 0.08
    surface_density: float = CO2_SURFACE_DENSITY
    scale: float = 1.0e6

    name: str = "CO2 storage NPV"
    unit: str = "MEUR"

    def _tonnes(self, volumes: np.ndarray) -> np.ndarray:
        return volumes * self.surface_density / 1000.0

    def __call__(self, summary: SummaryData, **_: object) -> float:
        _require_any(summary, ("FGIT", "FGPT"), self.name)
        discount = discount_factors(summary.days, self.discount_rate)
        injected = self._tonnes(_increments(summary, "FGIT"))
        produced = self._tonnes(_increments(summary, "FGPT"))
        retained = injected - produced

        cash = (
            self.carbon_price * retained
            - self.injection_cost * injected
            - self.recycled_penalty * produced
        )
        return float(np.sum(cash * discount) / self.scale)

    def breakdown(self, summary: SummaryData) -> dict[str, float]:
        """The same number, split into its discounted components."""
        _require_any(summary, ("FGIT", "FGPT"), self.name)
        discount = discount_factors(summary.days, self.discount_rate)
        injected = self._tonnes(_increments(summary, "FGIT"))
        produced = self._tonnes(_increments(summary, "FGPT"))
        terms = {
            "storage revenue": self.carbon_price * (injected - produced),
            "injection cost": -self.injection_cost * injected,
            "recycling penalty": -self.recycled_penalty * produced,
        }
        out = {k: float(np.sum(v * discount) / self.scale) for k, v in terms.items()}
        out["NPV"] = sum(out.values())
        out["CO2 stored [Mt]"] = float(np.sum(injected - produced) / 1e6)
        return out


@dataclass(frozen=True)
class NetStoredCO2:
    """Net CO2 retained, penalising back-produced CO2.

    ``J = FGIT(t_end) - lambda_0 * FGPT(t_end)`` with ``lambda_0 = 2.5`` by
    default. Purely an engineering objective -- no economics, no discounting.

    On a model with no producer ``FGPT`` is identically zero, so this reduces
    to "inject as much as the pressure limit allows". Useful as a sanity
    reference against :class:`CO2StorageNPV`, whose discounting is what makes
    the schedule matter.
    """

    recycled_penalty: float = 2.5
    surface_density: float = CO2_SURFACE_DENSITY
    scale: float = 1.0e6  # tonnes -> Mt

    name: str = "net stored CO2"
    unit: str = "Mt"

    def __call__(self, summary: SummaryData, **_: object) -> float:
        _require_any(summary, ("FGIT", "FGPT"), self.name)
        injected = summary.final("FGIT")
        produced = summary.final("FGPT")
        tonnes = (injected - self.recycled_penalty * produced) * self.surface_density / 1000.0
        return float(tonnes / self.scale)


@dataclass(frozen=True)
class PeakPressureMargin:
    """How much headroom is left below a pressure limit, in bar.

    Written for multi-objective search: paired with :class:`CO2StorageNPV` it
    poses the real question a storage operator faces -- store more CO2, or keep
    further away from the pressure at which the caprock is at risk? The answer
    is a trade-off curve, not a single schedule.

    Maximised like every other objective, so a larger margin scores higher. The
    margin is measured against the *highest* pressure reached anywhere in the
    run, which is the one that matters for containment.

    Args:
        limit: The pressure not to approach, bar.
        keyword: Summary keyword to watch. ``WBHP`` on the injector is the
            local peak; ``FPR`` is the field average, which is much smoother.
        well: Well for a well keyword; None for a field keyword.
    """

    limit: float = 500.0
    keyword: str = "WBHP"
    well: str | None = "INJ"

    name: str = "pressure margin"
    unit: str = "bar"

    def __call__(self, summary: SummaryData, **_: object) -> float:
        values = summary.get(self.keyword, well=self.well)
        if values is None:
            # Not 0.0: a constant score looks like a plausible margin and flattens a trade-off
            # curve. The default watches well INJ, which most decks do not have.
            where = f" for well {self.well}" if self.well else ""
            wells = ", ".join(sorted(summary.wells)[:12]) or "(none)"
            raise ValueError(
                f"{self.name}: {summary.source or 'this run'} reported no {self.keyword}{where}. "
                f"Wells available: {wells}. Pass keyword= and well= for this deck."
            )
        if len(values) == 0:
            return 0.0
        # Shut-in periods report a zero BHP; those are not real pressures.
        active = values[values > 0.0]
        if len(active) == 0:
            return float(self.limit)
        return float(self.limit - active.max())


@dataclass(frozen=True)
class CO2StoreRetention:
    """Net CO2 retained, penalising what comes back.

    ``J = FGIT(t_end) - lambda * FGPT(t_end)``

    Both terms are volumes in the same unit, so ``lambda`` is dimensionless.
    Because it exceeds one, every unit of CO2 that breaks through to a producer
    and is re-produced costs more than the injection credit it earned, which is
    what pushes the optimiser towards schedules that keep CO2 in the formation.

    The default of 2.5 balances injected volume against recycling. A site with
    spare surface processing can afford less; an offshore platform with none
    needs more. There is no discounting: time value belongs to the cash-flow
    objective.

    Args:
        recycling_penalty: ``lambda``.
        scale: Divide the result by this. ``1e6`` reports millions of sm3.
    """

    recycling_penalty: float = 2.5
    scale: float = 1.0e6

    name: str = "net CO2 retained (recycling penalised)"
    unit: str = "Msm3"

    def __call__(self, summary: SummaryData, **_: object) -> float:
        _require_any(summary, ("FGIT", "FGPT"), self.name)
        injected = summary.final("FGIT")
        produced = summary.final("FGPT")
        return float(injected - self.recycling_penalty * produced) / self.scale

    def breakdown(self, summary: SummaryData) -> dict[str, float]:
        """The same number, split into its two terms."""
        injected = summary.final("FGIT") / self.scale
        produced = summary.final("FGPT") / self.scale
        terms = {
            "CO2 injected": injected,
            "recycling penalty": -self.recycling_penalty * produced,
        }
        terms["net"] = sum(terms.values())
        return terms


@dataclass(frozen=True)
class CO2StoreCashFlow:
    """Project cash flow from a CO2 store.

    ``J = l0*FGIP - l1*FGIT - l2*FGPT - l3*FWPT``

    A storage tariff is earned on the CO2 that stays down; injection, recycling
    and brine disposal are charged against it.

    **FGIP here is not the summary vector of that name.** It is the cumulative
    gas injected less the cumulative gas produced (``FGIT - FGPT``), so it is
    computed here rather than read. The Eclipse ``FGIP`` vector is an
    instantaneous volumetric inventory that accounts for dissolution and
    formation-volume-factor changes, and is a different number. Reading it by
    mistake would silently score every candidate against the wrong quantity --
    and JutulDarcy does not report it at all, so the computed form is also the
    only one that works on both simulators.

    Args:
        storage_tariff: ``l0``, EUR per tonne retained.
        injection_cost: ``l1``, EUR per tonne injected.
        recycling_cost: ``l2``, EUR per tonne produced back.
        brine_cost: ``l3``, EUR per m3 of brine produced.
        co2_surface_density: kg/sm3 used to turn volumes into tonnes.
        discount_rate: Annual discount rate. Zero by default: undiscounted
            cash flow.
        scale: Divide the result by this. ``1e6`` reports MEUR.
    """

    storage_tariff: float = 50.0
    injection_cost: float = 15.0
    recycling_cost: float = 40.0
    brine_cost: float = 5.0
    co2_surface_density: float = CASH_FLOW_CO2_SURFACE_DENSITY
    discount_rate: float = 0.0
    scale: float = 1.0e6

    name: str = "CO2 storage cash flow"
    unit: str = "MEUR"

    def tonnes(self, volume: float) -> float:
        """Surface volume in sm3 to mass in tonnes."""
        return volume * self.co2_surface_density / 1000.0

    def __call__(self, summary: SummaryData, **_: object) -> float:
        _require_any(summary, ("FGIT", "FGPT", "FWPT", "FLPT", "FOPT"), self.name)
        return sum(self._terms(summary).values())

    def breakdown(self, summary: SummaryData) -> dict[str, float]:
        """The same number, split into revenue and the three cost terms."""
        out = self._terms(summary)
        out["cash flow"] = sum(out.values())
        return out

    def _terms(self, summary: SummaryData) -> dict[str, float]:
        """Each cash-flow term, in the objective's own units."""
        discount = discount_factors(summary.days, self.discount_rate)
        injected = _increments(summary, "FGIT")
        produced = _increments(summary, "FGPT")
        brine = brine_total(summary)
        density = self.co2_surface_density / 1000.0

        cash = {
            "storage revenue": self.storage_tariff * density * (injected - produced),
            "injection cost": -self.injection_cost * density * injected,
            "recycling cost": -self.recycling_cost * density * produced,
            "brine disposal": -self.brine_cost * brine,
        }
        return {k: float(np.sum(v * discount) / self.scale) for k, v in cash.items()}
