"""A cap on the total of a group of rates: below it nothing changes, above it the group is scaled
down (then shifted if a floor binds)."""

import numpy as np
import pytest

from runsim.optimize.base import ControlSpec


def spec(
    total,
    *,
    mode="max",
    lower=(0.0, 0.0, 0.0, 0.0),
    upper=(100.0, 100.0, 100.0, 100.0),
    groups=None,
):
    n = len(lower)
    return ControlSpec(
        names=[f"I{i}" for i in range(n)],
        initial=np.full(n, 10.0),
        lower=np.array(lower, dtype=float),
        upper=np.array(upper, dtype=float),
        total=total,
        total_mode=mode,
        groups=groups,
    )


def test_a_cap_leaves_a_feasible_vector_alone():
    s = spec(100.0)
    x = np.array([10.0, 20.0, 30.0, 5.0])
    assert np.allclose(s.enforce_total(x), x)


def test_a_cap_scales_an_excess_down_to_the_total():
    s = spec(100.0)
    x = np.array([40.0, 40.0, 40.0, 40.0])  # sum 160
    out = s.enforce_total(x)
    assert abs(out.sum() - 100.0) < 1e-9
    assert np.allclose(out / out.sum(), x / x.sum())  # ratios kept


def test_a_cap_respects_lower_bounds():
    s = spec(100.0, lower=(30.0, 30.0, 0.0, 0.0))
    x = np.array([50.0, 50.0, 50.0, 50.0])
    out = s.enforce_total(x)
    assert abs(out.sum() - 100.0) < 1e-9
    assert np.all(out >= s.lower - 1e-12) and np.all(out <= s.upper + 1e-12)


def test_a_cap_is_per_group():
    s = spec(50.0, groups=[[0, 1], [2, 3]])
    x = np.array([40.0, 40.0, 10.0, 10.0])  # group 1 sums 80 (over), group 2 sums 20 (under)
    out = s.enforce_total(x)
    assert abs(out[:2].sum() - 50.0) < 1e-9
    assert np.allclose(out[2:], [10.0, 10.0])


def test_impossible_caps_are_refused_at_creation():
    with pytest.raises(ValueError, match="cap"):
        spec(50.0, lower=(30.0, 30.0, 0.0, 0.0))  # floors already sum to 60


def test_the_default_is_still_equality():
    s = ControlSpec(
        names=["a", "b"],
        initial=np.array([1.0, 1.0]),
        lower=np.zeros(2),
        upper=np.full(2, 10.0),
        total=6.0,
    )
    assert s.total_mode == "equal"
    out = s.enforce_total(np.array([1.0, 1.0]))  # an equality scales UP to the total too
    assert abs(out.sum() - 6.0) < 1e-9
