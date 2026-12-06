"""Figures.

* :mod:`runsim.viz.comparison` -- one case, several simulators: field and well
  responses, layer maps, run times.
* :mod:`runsim.viz.optimization` -- one optimization: convergence, control
  allocation, base case against optimum.

matplotlib is imported lazily inside each function, so importing ``runsim``
does not require it.
"""

from runsim.viz.comparison import (
    SIMULATOR_STYLE,
    layer_grid,
    plot_field_comparison,
    plot_layer_map,
    plot_timings,
    plot_well_comparison,
    reservoir_field,
    save_figure,
)
from runsim.viz.optimization import (
    plot_control_allocation,
    plot_convergence,
    plot_objective_breakdown,
    plot_optimized_response,
    plot_pareto_front,
)

__all__ = [
    "SIMULATOR_STYLE",
    "plot_field_comparison",
    "plot_well_comparison",
    "plot_timings",
    "plot_layer_map",
    "reservoir_field",
    "layer_grid",
    "save_figure",
    "plot_convergence",
    "plot_control_allocation",
    "plot_optimized_response",
    "plot_objective_breakdown",
    "plot_pareto_front",
]
