from __future__ import annotations

import numpy as np
import pytest

from runsim.adapters import cells, convert, deck, testcases
from runsim.adapters.dumux import prepare
from runsim.adapters.schedule import resolve_controls


def both(tmp_path, **kw):
    metric = deck.parse(testcases.write(tmp_path / "m", units="metric", **kw))
    field = deck.parse(testcases.write(tmp_path / "f", units="field", **kw))
    return metric, field


@pytest.mark.parametrize("kind", ["block", "corner_point"])
def test_a_field_deck_converts_to_the_same_case_as_its_metric_twin(tmp_path, kind):
    metric, field = both(tmp_path, kind=kind, n=(4, 3, 2))
    assert field.unit_system == "field" and convert.to_metric(metric) is metric
    c = convert.to_metric(field)
    assert c.unit_system == "metric" and field.unit_system == "field"  # the input is left alone
    for key, value in metric.grid.arrays.items():
        assert np.allclose(c.grid.arrays[key], value, rtol=1e-9), key
    assert np.allclose(c.pressure, metric.pressure) and np.allclose(c.swof, metric.swof)
    assert c.pvtw == pytest.approx(metric.pvtw, rel=1e-9) and c.pvcdo == pytest.approx(
        metric.pvcdo, rel=1e-9
    )
    assert c.density == pytest.approx(metric.density, rel=1e-8) and c.rock == pytest.approx(
        metric.rock, rel=1e-9
    )
    assert [(x.i, x.j, x.k) for x in c.wells["PROD"].connections] == [
        (x.i, x.j, x.k) for x in metric.wells["PROD"].connections
    ]
    assert c.wells["INJ"].connections[0].diameter == pytest.approx(0.2)
    for a, b in zip(resolve_controls(c), resolve_controls(metric), strict=True):
        assert (a.well, a.mode, a.status) == (b.well, b.mode, b.status)
        assert a.target == pytest.approx(b.target, rel=1e-9) and a.limit == pytest.approx(
            b.limit, rel=1e-9
        )


def test_well_indices_agree_between_the_two_unit_systems(tmp_path):
    metric, field = both(tmp_path, n=(4, 3, 2))
    a = cells.peaceman_wi(metric, cells.corner_points(metric.grid))
    b = cells.peaceman_wi(
        convert.to_metric(field), cells.corner_points(convert.to_metric(field).grid)
    )
    for name in a:
        assert b[name] == pytest.approx(a[name], rel=1e-9)


def test_a_transmissibility_factor_is_converted_from_field_units(tmp_path):
    text = testcases.water_oil(n=(3, 3, 1), units="field").replace(
        "'OPEN' 1* 1* 0.656167979", "'OPEN' 1* 5.0"
    )
    p = tmp_path / "X.DATA"
    p.write_text(text)
    parsed = deck.parse(p)
    assert parsed.wells["INJ"].connections[0].cf == 5.0
    assert convert.to_metric(parsed).wells["INJ"].connections[0].cf == pytest.approx(
        5.0 * 0.158987294928 / 0.06894757293168361
    )


def test_lab_is_refused_by_name(tmp_path):
    text = testcases.water_oil(n=(3, 3, 1)).replace("METRIC", "LAB", 1)
    p = tmp_path / "X.DATA"
    p.write_text(text)
    with pytest.raises(
        deck.DeckError, match="unit system LAB is not supported; use METRIC or FIELD"
    ):
        convert.to_metric(deck.parse(p))


def test_series_come_back_in_field_units():
    series = {
        "WBHP": np.array([300.0]),
        "FOPR": np.array([159.0]),
        "FWIR": np.array([318.0]),
        "FGPR": np.array([283.0]),
        "FOPT": np.array([15.9]),
        "FPR": np.array([100.0]),
        "FGOR": np.array([178.1076]),
        "FWCT": np.array([0.4]),
    }
    out = convert.series_to_deck_units(series, "field")
    assert out["WBHP"][0] == pytest.approx(300.0 / 0.06894757293168361)  # bar -> psia
    assert out["FOPR"][0] == pytest.approx(159.0 / 0.158987294928) and out["FWIR"][
        0
    ] == pytest.approx(318.0 / 0.158987294928)
    assert out["FOPT"][0] == pytest.approx(15.9 / 0.158987294928)
    assert out["FGPR"][0] == pytest.approx(283.0 / 28.316846592)  # sm3 -> Mscf
    assert out["FGOR"][0] == pytest.approx(1.0, rel=1e-6)  # 178.1 sm3/sm3 is 1 Mscf/stb
    assert out["FWCT"][0] == 0.4  # a fraction is untouched
    assert convert.series_to_deck_units(series, "metric") is series


def test_prepared_runs_keep_the_decks_units(tmp_path):
    prepared = prepare(
        testcases.write(tmp_path / "in", units="field", n=(3, 3, 1)), tmp_path / "w"
    )
    assert prepared.unit_system == "field" and prepared.case.unit_system == "metric"


def test_gas_data_converts_from_field_units(tmp_path):
    metric = deck.parse(testcases.write_three_phase(tmp_path / "m", units="metric", n=(3, 3, 1)))
    field = deck.parse(testcases.write_three_phase(tmp_path / "f", units="field", n=(3, 3, 1)))
    c = convert.to_metric(field)
    assert c.phases == ("water", "oil", "gas") and c.disgas and field.unit_system == "field"
    assert [rs for rs, _ in c.pvto] == pytest.approx([rs for rs, _ in metric.pvto], rel=1e-9)
    for (_, a), (_, b) in zip(c.pvto, metric.pvto, strict=True):
        assert a == pytest.approx(b, rel=1e-8)
    assert c.pvdg == pytest.approx(metric.pvdg, rel=1e-8) and c.sgof == pytest.approx(
        metric.sgof, rel=1e-8
    )
    assert c.rs == pytest.approx(metric.rs, rel=1e-9) and c.pressure == pytest.approx(
        metric.pressure, rel=1e-9
    )
    assert c.density == pytest.approx(metric.density, rel=1e-8)


def test_gas_injection_rate_converts_with_the_gas_unit(tmp_path):
    field = deck.parse(
        testcases.write_three_phase(
            tmp_path / "f", units="field", n=(3, 3, 1), inj_phase="GAS", inj_rate=50000.0
        )
    )
    ctl = resolve_controls(convert.to_metric(field))[0]
    assert ctl.phase == "GAS" and ctl.target == pytest.approx(
        50000.0, rel=1e-9
    )  # Mscf/day -> sm3/day, back where it began
    water = deck.parse(testcases.write_three_phase(tmp_path / "w", units="field", n=(3, 3, 1)))
    assert resolve_controls(convert.to_metric(water))[0].target == pytest.approx(200.0, rel=1e-9)
