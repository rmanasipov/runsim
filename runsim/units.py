"""Rate unit conversions for CO2 storage work.

Decks speak surface volume per day; operators, contracts and papers speak mass
per year. The conversion is a single multiplication, which is exactly why it is
worth having in one place: the factor depends on the surface density assumed for
CO2, and a study that quotes results in Mt/yr using one density while scoring
them with another is inconsistent in a way no test will catch.

Everything here uses the same density as the objective functions, so a rate
converted for display and a rate priced by the objective always agree.

**Only CO2 rates convert.** Produced brine is water: multiplying it by a CO2
density gives a number with the right units and no meaning. Keep brine in
sm3/day, or convert it with its own density if mass is genuinely wanted.
"""

from __future__ import annotations

import numpy as np

__all__ = ["DAYS_PER_YEAR", "mtpa_per_sm3_day", "to_mtpa", "from_mtpa", "tonnes_per_day"]

#: Days in a Julian year, as Eclipse-family simulators reckon it.
DAYS_PER_YEAR = 365.25


def mtpa_per_sm3_day(density: float) -> float:
    """Factor converting sm3/day to megatonnes per year at ``density`` kg/sm3."""
    return density * DAYS_PER_YEAR / 1e9


def to_mtpa(rate, density: float):
    """Surface rate in sm3/day to megatonnes of CO2 per year.

    Args:
        rate: Scalar or array, sm3/day.
        density: CO2 surface density, kg/sm3. Pass the same one the objective
            uses -- for the cash-flow objective that is
            :data:`~runsim.optimize.objectives.CASH_FLOW_CO2_SURFACE_DENSITY`.

    Returns:
        The same shape, in Mt/yr.
    """
    return np.asarray(rate, dtype=float) * mtpa_per_sm3_day(density)


def from_mtpa(rate, density: float):
    """Megatonnes of CO2 per year back to sm3/day."""
    return np.asarray(rate, dtype=float) / mtpa_per_sm3_day(density)


def tonnes_per_day(rate, density: float):
    """Surface rate in sm3/day to tonnes of CO2 per day.

    The unit a mechanical injection limit is stated in, so a bound
    written as 1,000 t/day can be checked against a schedule without a detour
    through megatonnes per year.
    """
    return np.asarray(rate, dtype=float) * density / 1e3
