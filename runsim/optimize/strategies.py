"""Injection strategies for the Norne CO2 case, as a ladder.

Five stages of increasing freedom, each a valid schedule on its own and a warm
start for the next, so the expensive fine-grained search begins from a good
point rather than from noise:

=====  ==========================  =========  ================================
stage  strategy                    variables  what it answers
=====  ==========================  =========  ================================
A      flat, even split                    0  the baseline every gain is quoted
                                              against
B      capacity-weighted                   0  does static well quality alone
                                              beat flat?
C      per-well constant                   9  the spatial question, with no
                                              temporal confound
D      shape-parameterised                18  one linear trend per well
E      period blocks                  up to N  refinement, coarse-to-fine
=====  ==========================  =========  ================================

A and E need nothing from this module -- A is ``case.prepare()`` and E is
``case.control_spec(periods=...)``. B and D are here, because both need
something the case does not provide: a prior computed from the grid, and a
reparameterisation of the decision vector.

Which producers stay open is set by the case itself: it takes a ``producers``
list, so a subset goes in through ``case_options``.

The case's constraints and objectives, and the ladder as a whole, are described
for a reader in ``docs/optimization-strategy.md`` of the repository.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["capacity_weights", "capacity_allocation", "ShapeCase", "shape_bounds"]


def _active_centres(egrid: str | Path) -> np.ndarray:
    """``(n_active, 3)`` cell centres, in the grid's own coordinates."""
    from resdata.grid import Grid  # noqa: PLC0415

    grid = Grid(str(egrid))
    return np.asarray(
        [grid.get_xyz(active_index=a) for a in range(grid.get_num_active())], dtype=float
    )


def capacity_weights(
    egrid: str | Path,
    porv: np.ndarray,
    centres: dict[str, np.ndarray],
    injectors: list[str],
    producers: list[str] | None = None,
    *,
    radius: float = 1500.0,
    distance_reference: float = 2000.0,
) -> np.ndarray:
    """A static, physics-based prior on where the CO2 should go.

    Two factors, both computable from the grid alone -- no simulation:

    **Drainage pore volume.** How much room there is within ``radius`` of the
    well. A well over more pore space can take more CO2 before pressure builds.

    **Distance to the nearest producer.** Recycled CO2 is charged at 40 against
    storage earning 50 (the defaults of
    :class:`~runsim.optimize.objectives.CO2StoreCashFlow`), so an injector that
    feeds a producer is expensive. The
    factor is ``min(1, d / distance_reference)``, which stops helping once a
    well is comfortably far away rather than rewarding distance without limit.

    Args:
        egrid: An ``.EGRID`` from a completed run.
        porv: Pore volume per active cell, from the ``.INIT``.
        centres: ``{well: (x, y, z)}``, from
            :func:`runsim.cases.norne_geometry.well_centres`.
        injectors: The wells being allocated to.
        producers: Wells to keep away from. ``None`` drops that factor.
        radius: Lateral drainage radius, metres.
        distance_reference: Distance beyond which the producer penalty stops
            biting, metres.

    Returns:
        Weights summing to 1, one per injector, in ``injectors`` order.

    Raises:
        ValueError: When ``porv`` does not have one value per active cell, or
            no injector has a usable centre -- either would otherwise produce a
            silently meaningless allocation.
    """
    cells = _active_centres(egrid)
    porv = np.asarray(porv, dtype=float).ravel()
    if porv.size != cells.shape[0]:
        raise ValueError(f"porv has {porv.size:,} values for {cells.shape[0]:,} active cells.")

    scores = np.zeros(len(injectors))
    for n, well in enumerate(injectors):
        if well not in centres:
            continue
        # Lateral only: the plume rises to the crest within a year or two, so
        # the vertical offset says little about what a well can reach.
        offset = cells[:, :2] - np.asarray(centres[well], dtype=float)[:2]
        within = (offset**2).sum(axis=1) <= radius**2
        scores[n] = porv[within].sum()

    if producers:
        far = np.ones(len(injectors))
        for n, well in enumerate(injectors):
            if well not in centres:
                continue
            distances = [
                float(np.linalg.norm(centres[well][:2] - centres[p][:2]))
                for p in producers
                if p in centres
            ]
            if distances:
                far[n] = min(1.0, min(distances) / distance_reference)
        scores = scores * far

    if not scores.sum() > 0:
        raise ValueError(
            "No injector has a usable centre and drainage volume; check that "
            "`centres` covers the injector list and `porv` matches the grid."
        )
    return scores / scores.sum()


def capacity_allocation(spec: Any, weights: np.ndarray) -> np.ndarray:
    """Turn weights into a feasible control vector.

    The weights are a prior, not a schedule: nothing about them respects the
    per-well floor, the ceiling, or the constant field total. Projecting through
    the spec is what makes the result comparable with every other stage, and it
    is why B can be reported as a strategy rather than as a sketch.

    Args:
        spec: A :class:`~runsim.optimize.base.ControlSpec` whose variables are
            per-well rates for a single period.
        weights: One weight per variable; rescaled internally, so any positive
            scaling does.

    Returns:
        A control vector satisfying the spec's bounds and total.

    Raises:
        ValueError: When ``weights`` is the wrong length for ``spec``.
    """
    weights = np.asarray(weights, dtype=float).ravel()
    if weights.size != spec.size:
        raise ValueError(
            f"{weights.size} weights for {spec.size} variables. Stage B allocates "
            "one rate per well for one period; use spec from control_spec(periods=1)."
        )
    total = spec.total if spec.total is not None else float(np.sum(spec.initial))
    return spec.enforce_total(weights / weights.sum() * total)


def shape_bounds(spec: Any, n_wells: int) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Box bounds and labels for the ``(a, b)`` shape parameters of stage D."""
    lower = np.concatenate([spec.lower[:n_wells], np.full(n_wells, -1.0)])
    upper = np.concatenate([spec.upper[:n_wells], np.full(n_wells, 1.0)])
    names = [f"a::{n}" for n in spec.names[:n_wells]] + [f"b::{n}" for n in spec.names[:n_wells]]
    return lower, upper, names


class ShapeCase:
    """Stage D: each well gets a level and a linear trend, not a rate per period.

    .. math:: q_i(t) = a_i \\left(1 + b_i \\left(\\frac{2t}{T} - 1\\right)\\right)

    with :math:`b_i \\in [-1, 1]`, so :math:`b_i < 0` is a well that backs off as
    its plume approaches a producer and :math:`b_i > 0` is one that ramps as
    pressure support arrives.

    Eighteen variables buy the single most valuable temporal degree of freedom --
    a monotone trend -- at a twentieth of the cost of full per-period control,
    and a schedule described by a per-well trend is one an operator can read.

    This wraps a case rather than extending it, so nothing in the optimizer
    changes: the search sees 18 variables, and the decode to rates happens on
    the way to the deck. Trends are sampled at period midpoints, so the minimum
    control duration holds by construction, and each period is projected onto
    the field total separately, so the constant-total constraint holds at every
    timestep despite the parameterisation being continuous in time.

    Args:
        case: The underlying case.
        rate_spec: A per-period spec from ``case.control_spec(periods=P)``,
            which supplies the bounds and the total the decode projects onto.
        n_wells: Injectors, i.e. half the number of shape variables.
        periods: Control periods the trend is sampled over.
    """

    def __init__(self, case: Any, rate_spec: Any, n_wells: int, periods: int):
        if rate_spec.size != n_wells * periods:
            raise ValueError(
                f"rate_spec has {rate_spec.size} variables for {n_wells} wells over "
                f"{periods} periods; expected {n_wells * periods}."
            )
        self.case = case
        self.rate_spec = rate_spec
        self.n_wells = n_wells
        self.periods = periods

    @property
    def name(self) -> str:
        return f"{self.case.name}-shape"

    def control_spec(self, **_: Any) -> Any:
        """The 18 shape parameters, initialised to the flat baseline."""
        from runsim.optimize.base import ControlSpec  # noqa: PLC0415

        lower, upper, names = shape_bounds(self.rate_spec, self.n_wells)
        level = np.asarray(self.rate_spec.initial[: self.n_wells], dtype=float)
        # b = 0 everywhere is a flat schedule, so stage D starts exactly where
        # stage A sits and can only be judged an improvement on its own terms.
        initial = np.concatenate([level, np.zeros(self.n_wells)])
        return ControlSpec(
            names=names,
            initial=initial,
            lower=lower,
            upper=upper,
            unit="sm3/day and dimensionless",
        )

    def decode(self, x: np.ndarray) -> np.ndarray:
        """Shape parameters -> a feasible per-period, per-well rate vector."""
        x = np.asarray(x, dtype=float).ravel()
        a = x[: self.n_wells]
        b = np.clip(x[self.n_wells :], -1.0, 1.0)

        # Period midpoints, so a trend is sampled where the period actually
        # sits rather than at its leading edge.
        centres = (np.arange(self.periods) + 0.5) / self.periods
        ramp = 2.0 * centres - 1.0  # -1 at the start of the horizon, +1 at the end

        rates = a[None, :] * (1.0 + b[None, :] * ramp[:, None])
        # Negative is meaningless and the projection would spread it across the
        # other wells; the floor is applied properly by enforce_total below.
        rates = np.clip(rates, 0.0, None)
        return self.rate_spec.enforce_total(rates.ravel())

    def apply_controls(self, controls: np.ndarray, **options: Any) -> Path:
        return self.case.apply_controls(self.decode(controls), **options)

    def prepare(self, **options: Any) -> Path:
        return self.case.prepare(**options)

    def grid(self, *args: Any, **kwargs: Any) -> Any:
        return self.case.grid(*args, **kwargs)
