"""The Pyomo adapter. Skipped: every Pyomo route to a bounded optimum of a black-box
function needs Ipopt or another gradient-based solver, so no adapter was written."""

import pytest

pytestmark = pytest.mark.skip(reason="no derivative-free Pyomo route without installing Ipopt")


def test_pyomo_solves_the_same_bounded_quadratic_as_a_registry_optimiser():
    """When an adapter exists: ``make_optimizer("pyomo")`` and ``make_optimizer("cma-es")`` agree
    on the optimum to within 1e-2."""


def test_pyomo_respects_bounds_and_the_evaluation_budget():
    """When an adapter exists: no candidate leaves the box and the run stops at
    ``max_evaluations``."""
