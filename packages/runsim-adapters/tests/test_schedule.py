from __future__ import annotations

import pytest

from runsim_adapters import deck, schedule, testcases


def controls(tmp_path, **kw):
    return schedule.resolve_controls(deck.parse(testcases.write(tmp_path, n=(3, 3, 1), **kw)))


def test_default_deck_controls(tmp_path):
    inj, prod = controls(tmp_path, inj_rate=150.0, prod_bhp=210.0)
    assert (inj.well, inj.injector, inj.status, inj.mode, inj.target, inj.limit) == (
        "INJ",
        True,
        "OPEN",
        "RATE",
        150.0,
        400.0,
    )
    assert (prod.well, prod.injector, prod.mode, prod.target, prod.limit) == (
        "PROD",
        False,
        "BHP",
        210.0,
        210.0,
    )


def test_oil_rate_control_keeps_the_pressure_limit(tmp_path):
    prod = controls(tmp_path, prod_record="'PROD' 'OPEN' 'ORAT' 150 4* 100 /")[1]
    assert (prod.mode, prod.target, prod.limit) == ("ORAT", 150.0, 100.0)


def test_welopen_keeps_the_previous_control(tmp_path):
    out = controls(tmp_path, more_schedule="WELOPEN\n 'PROD' 'SHUT' /\n/\nTSTEP\n 1*10 /\n")
    shut = out[-1]
    assert (shut.well, shut.status, shut.mode, shut.target, shut.time) == (
        "PROD",
        "SHUT",
        "BHP",
        250.0,
        1000.0,
    )
    assert shut.injector is False


@pytest.mark.parametrize(
    "record, message",
    [
        ("'PROD' 'OPEN' 'RESV' 5* 200 /", r"control mode RESV is not supported"),
        ("'PROD' 'OPEN' 'ORAT' 4* 100 /", r"ORAT control without a ORAT target"),
    ],
)
def test_unsupported_producer_controls_are_refused(tmp_path, record, message):
    with pytest.raises(deck.DeckError, match=message):
        controls(tmp_path, prod_record=record)


def test_oil_injection_is_refused(tmp_path):
    text = testcases.water_oil(n=(3, 3, 1)).replace("'INJ' 'WATER' 'OPEN'", "'INJ' 'OIL' 'OPEN'")
    p = tmp_path / "X.DATA"
    p.write_text(text)
    with pytest.raises(deck.DeckError, match="injection of OIL"):
        schedule.resolve_controls(deck.parse(p))


def test_welopen_before_a_control_is_refused(tmp_path):
    text = testcases.water_oil(n=(3, 3, 1)).replace(
        "WCONINJE\n", "WELOPEN\n 'INJ' 'SHUT' /\n/\nWCONINJE\n", 1
    )
    p = tmp_path / "X.DATA"
    p.write_text(text)
    with pytest.raises(deck.DeckError, match="before it has a control"):
        schedule.resolve_controls(deck.parse(p))
