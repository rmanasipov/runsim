"""open-darts adapter without open-darts: availability, control mapping through a fake physics, refusals."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

from runsim.adapters import deck, schedule, testcases
from runsim.adapters.opendarts import runner, wateroil
from runsim.adapters.opendarts.runner import OpenDartsError


class FakePhysics:
    """Records the control factories the adapter calls, as (name, args)."""

    def __getattr__(self, name):
        if name.startswith("new_"):
            return lambda *args: (name, args)
        raise AttributeError(name)


class FakeWell:
    def __init__(self, name):
        self.name = name
        self.control = None
        self.constraint = None


def case_with(tmp_path, **kw):
    return deck.parse(testcases.write(tmp_path, n=(3, 3, 1), **kw))


def ctl(case, well):
    return next(c for c in schedule.resolve_controls(case) if c.well == well)


def test_availability_reflects_the_installed_package(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    assert runner.available() == (
        False,
        "the open-darts package is not installed in this Python environment",
    )
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert runner.available() == (True, None)


def test_run_without_the_package_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    path = testcases.write(tmp_path, n=(3, 3, 1))
    with pytest.raises(OpenDartsError, match="not installed"):
        runner.run(path, tmp_path / "w")


def test_a_water_injector_with_a_rate_is_a_molar_rate_with_a_pressure_limit(tmp_path):
    case = case_with(tmp_path, inj_rate=200.0)
    well = FakeWell("INJ")
    wateroil._apply(FakePhysics(), well, ctl(case, "INJ"), case)
    name, (rate, stream, phase) = well.control
    assert name == "new_rate_inj" and phase == 0
    assert rate == pytest.approx(
        200.0 * 1000.0 / wateroil.MW_W
    )  # surface sm3/d * kg/m3 / (kg/kmol)
    assert stream == [1.0 - wateroil.STREAM_EPS]  # interior of the composition axis
    assert well.constraint == ("new_bhp_inj", (400.0, [1.0 - wateroil.STREAM_EPS]))


def test_a_bhp_producer_has_no_constraint(tmp_path):
    case = case_with(tmp_path, prod_bhp=210.0)
    well = FakeWell("PROD")
    wateroil._apply(FakePhysics(), well, ctl(case, "PROD"), case)
    assert well.control == ("new_bhp_prod", (210.0,)) and well.constraint is None


def test_an_oil_rate_producer_is_a_molar_oil_rate_with_a_bhp_floor(tmp_path):
    case = case_with(tmp_path, prod_record="'PROD' 'OPEN' 'ORAT' 150 4* 100 /")
    well = FakeWell("PROD")
    wateroil._apply(FakePhysics(), well, ctl(case, "PROD"), case)
    name, (rate, phase) = well.control
    assert name == "new_rate_prod" and phase == 1  # the oil phase
    assert rate == pytest.approx(150.0 * 850.0 / wateroil.MW_O)
    assert well.constraint == ("new_bhp_prod", (100.0,))


def test_a_shut_or_unset_well_gets_a_zero_rate(tmp_path):
    case = case_with(tmp_path)
    for name, expected in (("INJ", "new_rate_inj"), ("PROD", "new_rate_prod")):
        well = FakeWell(name)
        wateroil._apply(FakePhysics(), well, None, case)
        assert well.control[0] == expected and well.control[1][0] == 0.0


def test_a_shut_control_shuts_the_well(tmp_path):
    case = case_with(tmp_path, more_schedule="WELOPEN\n 'PROD' 'SHUT' /\n/\nTSTEP\n 1*10 /\n")
    shut = schedule.resolve_controls(case)[-1]
    well = FakeWell("PROD")
    wateroil._apply(FakePhysics(), well, shut, case)
    assert well.control == ("new_rate_prod", (0.0, 1))


def test_liquid_rate_control_is_refused_before_anything_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "available", lambda: (True, None))
    path = testcases.write(
        tmp_path, n=(3, 3, 1), prod_record="'PROD' 'OPEN' 'LRAT' 3* 150 1* 100 /"
    )
    with pytest.raises(deck.DeckError, match="LRAT is not supported by the open-darts adapter"):
        runner.run(path, tmp_path / "w")


def test_viscosibility_is_refused(tmp_path, monkeypatch):
    path = testcases.write(tmp_path, n=(3, 3, 1))
    path.write_text(
        path.read_text().replace("300 1.03 4.5e-05 0.4 0", "300 1.03 4.5e-05 0.4 1e-5")
    )
    case = deck.parse(path)
    with pytest.raises(deck.DeckError, match="viscosibility"):
        wateroil.build(case, schedule.resolve_controls(case), tmp_path)


def test_a_unit_system_other_than_metric_is_refused(tmp_path):
    path = testcases.write(tmp_path, n=(3, 3, 1))
    path.write_text(path.read_text().replace("METRIC", "FIELD", 1))
    case = deck.parse(path)
    with pytest.raises(deck.DeckError, match="FIELD is not supported"):
        wateroil.build(case, schedule.resolve_controls(case), tmp_path)


# ── the real library, when it is installed ────────────────────────────────────


@pytest.mark.skipif(
    importlib.util.find_spec("darts") is None,
    reason="open-darts is not installed in this environment",
)
@pytest.mark.parametrize(
    "units, scale_oil, scale_bhp",
    [("metric", 1.0, 1.0), ("field", 1 / 0.158987294928, 1 / 0.06894757293168361)],
)
def test_real_run_matches_opm_flow_on_the_reference_deck(tmp_path, units, scale_oil, scale_bhp):
    """OPM Flow 2026.04 on this deck: FOPT 173357 sm3, FWIT 200000 sm3, injector BHP 296.9 bar after 1000 days."""
    from runsim.adapters.eclipse.writer import recompute_totals

    path = testcases.write(tmp_path / "in", kind="corner_point", n=(10, 10, 3), units=units)
    exp = runner.run(path, tmp_path / "work")
    days = exp.days
    fopt = recompute_totals(
        {"FOPR": exp.field_series["FOPR"], "FOPT": exp.field_series["FOPT"]}, days
    )["FOPT"][-1]
    fwit = recompute_totals(
        {"FWIR": exp.field_series["FWIR"], "FWIT": exp.field_series["FWIT"]}, days
    )["FWIT"][-1]
    assert fopt == pytest.approx(173357 * scale_oil, rel=0.005) and fwit == pytest.approx(
        200000 * scale_oil, rel=0.001
    )
    assert exp.well_series["INJ"]["WBHP"][-1] == pytest.approx(
        296.9 * scale_bhp, rel=0.02
    )  # DARTS refers BHP to another depth
    assert exp.well_series["PROD"]["WBHP"][-1] == pytest.approx(250.0 * scale_bhp)
    assert np.all((exp.saturation[:, 0] >= 0.19) & (exp.saturation[:, 0] <= 1.0))


# ── three-phase (black oil) ───────────────────────────────────────────────────


def test_the_pvt_file_has_the_tables_open_darts_reads(tmp_path):
    from runsim.adapters import convert
    from runsim.adapters.opendarts import blackoil

    case = convert.to_metric(
        deck.parse(testcases.write_three_phase(tmp_path / "in", units="field", n=(3, 3, 1)))
    )
    pvt = tmp_path / "case.pvt"
    blackoil.write_pvt(case, pvt)
    text = pvt.read_text()
    tables = {}
    current = None
    for line in text.splitlines():
        if line and not line.startswith(" "):
            current = tables.setdefault(line.strip(), [])
        else:
            current.append([float(v) for v in line.replace("/", " ").split()])
    assert set(tables) == {"DENSITY", "PVTW", "ROCK", "PVTO", "PVDG", "SWOF", "SGOF"}
    assert tables["DENSITY"][0] == pytest.approx(
        [800.0, 1000.0, 0.9], rel=1e-6
    )  # metric, though the deck was FIELD
    n_records = len(case.pvto)
    assert len(tables["PVTO"]) == n_records + 1  # saturated rows + the last record's tail
    assert tables["PVTO"][-1][0] == tables["PVTO"][-2][0] and tables["PVTO"][-1][
        1
    ] == pytest.approx(500.0, rel=1e-6)
    assert all(r[1] > 0 and r[2] >= 1.0 for r in tables["PVTO"])  # p [bar] and Bo [rm3/sm3]
    for name in ("PVTO", "PVDG", "SWOF", "SGOF", "DENSITY", "PVTW", "ROCK"):
        assert (
            text.split(name + "\n", 1)[1]
            .split("\n")[0 if name in ("DENSITY", "PVTW", "ROCK") else len(tables[name]) - 1]
            .rstrip()
            .endswith("/")
        ), name


def test_dead_oil_with_gas_is_refused_by_the_open_darts_adapter(tmp_path):
    from runsim.adapters.opendarts import blackoil

    case = deck.parse(testcases.write_three_phase(tmp_path, n=(3, 3, 1), disgas=False))
    with pytest.raises(
        deck.DeckError, match="without DISGAS are not supported by the open-darts adapter"
    ):
        blackoil.build(case, schedule.resolve_controls(case), tmp_path)


def test_rate_controlled_producers_are_refused_for_three_phase_decks(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "available", lambda: (True, None))
    path = testcases.write_three_phase(
        tmp_path, n=(3, 3, 1), prod_record="'PROD' 'OPEN' 'ORAT' 150 4* 100 /"
    )
    with pytest.raises(
        deck.DeckError,
        match="ORAT is not supported by the open-darts adapter for three-phase decks \\(BHP\\)",
    ):
        runner.run(path, tmp_path / "w")


def _has_black_oil() -> bool:
    try:
        return importlib.util.find_spec("darts.physics.blackoil") is not None
    except ModuleNotFoundError:
        return False


@pytest.mark.skipif(
    not _has_black_oil(),
    reason="needs open-darts 1.2.0 or later (the macOS-only 1.1.3 has no black-oil physics)",
)
def test_real_black_oil_run_is_close_to_opm_flow(tmp_path):
    """
    OPM Flow 2026.04 on the depletion deck (1000 days): FOPT 111240, FGPT 43.39e6, FWIT 200000, producer BHP 100.
    open-darts is not exact here: about +5 % oil, +2 % gas (see the design notes).
    """
    from runsim.adapters.eclipse.writer import recompute_totals

    path = testcases.write_three_phase(tmp_path / "in", kind="corner_point", n=(10, 10, 3))
    exp = runner.run(path, tmp_path / "work")
    fs, days = exp.field_series, exp.days
    total = lambda rate, tot: recompute_totals({rate: fs[rate], tot: fs[tot]}, days)[tot][-1]  # noqa: E731
    assert exp.phases == ["water", "oil", "gas"] and exp.saturation.shape[1] == 3
    assert np.allclose(exp.saturation.sum(axis=1), 1.0)
    assert total("FOPR", "FOPT") == pytest.approx(111240, rel=0.08)
    assert total("FGPR", "FGPT") == pytest.approx(43.39e6, rel=0.04)
    assert total("FWIR", "FWIT") == pytest.approx(200000, rel=0.001)
    assert exp.well_series["PROD"]["WBHP"][-1] == pytest.approx(100.0)
    assert (
        exp.rs is not None and exp.rs.min() >= 0.0 and exp.saturation[:, 2].max() > 0.0
    )  # gas came out of solution
