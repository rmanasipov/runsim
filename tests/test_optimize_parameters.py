"""What may be varied: rates per injector and period, and PORO/PERM multipliers per region or
layer, as plain serialisable data."""

import numpy as np
import pytest

from runsim.optimize.parameters import ParameterSet, ParameterSpec


def rate(id, lower=0.0, upper=100.0, initial=50.0, group=None, **extra):
    return ParameterSpec(
        id=id,
        kind="rate",
        target={"well": id.split("@")[0], "period": 0},
        lower=lower,
        upper=upper,
        initial=initial,
        group=group,
        unit="sm3/day",
        **extra,
    )


def mult(id="PERMX@FIPNUM3", lower=0.1, upper=10.0, initial=1.0, **extra):
    return ParameterSpec(
        id=id,
        kind="multiplier",
        target={"prop": "PERMX", "region_keyword": "FIPNUM", "region_id": 3},
        lower=lower,
        upper=upper,
        initial=initial,
        **extra,
    )


def test_a_parameter_round_trips_through_a_dict():
    p = mult(transform="log", group="perm")
    assert ParameterSpec.from_dict(p.to_dict()) == p
    s = ParameterSet(
        [rate("INJ1@p0", group="p0"), rate("INJ2@p0", group="p0")], total=120.0, total_mode="max"
    )
    again = ParameterSet.from_dict(s.to_dict())
    assert again.to_dict() == s.to_dict() and again.ids == ["INJ1@p0", "INJ2@p0"]


def test_bounds_and_initial_are_checked():
    with pytest.raises(ValueError, match="lower"):
        rate("A@p0", lower=10.0, upper=5.0)
    with pytest.raises(ValueError, match="initial"):
        rate("A@p0", lower=0.0, upper=10.0, initial=11.0)
    with pytest.raises(ValueError, match="log"):
        mult(lower=0.0, transform="log")


def test_unknown_kind_or_transform_is_refused():
    with pytest.raises(ValueError, match="kind"):
        ParameterSpec(id="x", kind="banana", target={}, lower=0.0, upper=1.0, initial=0.5)
    with pytest.raises(ValueError, match="transform"):
        mult(transform="sqrt")


def test_a_log_parameter_is_searched_in_log_space_and_decoded_back():
    s = ParameterSet([mult(lower=0.1, upper=10.0, initial=2.0, transform="log")])
    spec = s.to_control_spec()
    assert np.isclose(spec.lower[0], np.log(0.1)) and np.isclose(spec.upper[0], np.log(10.0))
    assert np.isclose(s.physical(spec.initial)["PERMX@FIPNUM3"], 2.0)
    assert np.isclose(s.physical(np.array([np.log(0.5)]))["PERMX@FIPNUM3"], 0.5)


def test_duplicate_ids_are_refused():
    with pytest.raises(ValueError, match="duplicate"):
        ParameterSet([rate("A@p0"), rate("A@p0")])


def test_groups_follow_the_group_field():
    s = ParameterSet(
        [rate("I1@p0", group="p0"), rate("I2@p0", group="p0"), rate("I1@p1", group="p1")],
        total=80.0,
    )
    spec = s.to_control_spec()
    assert spec.groups == [[0, 1], [2]]
    assert spec.total == 80.0 and spec.total_mode == "max"
    assert ParameterSet([rate("I1@p0")]).to_control_spec().groups is None


def test_a_total_on_log_parameters_is_refused():
    with pytest.raises(ValueError, match="total"):
        ParameterSet([mult(group="g", transform="log")], total=5.0)


def test_the_control_spec_carries_ids_bounds_and_initial_in_order():
    s = ParameterSet([rate("A@p0", 1.0, 9.0, 4.0), rate("B@p0", 2.0, 8.0, 5.0)])
    spec = s.to_control_spec()
    assert spec.names == ["A@p0", "B@p0"]
    assert (
        list(spec.lower) == [1.0, 2.0]
        and list(spec.upper) == [9.0, 8.0]
        and list(spec.initial) == [4.0, 5.0]
    )
