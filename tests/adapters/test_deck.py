from __future__ import annotations

import numpy as np
import pytest

from runsim.adapters import deck, testcases


def case(tmp_path, **kw):
    return deck.parse(testcases.write(tmp_path, **kw))


def test_block_deck_is_read(tmp_path):
    c = case(tmp_path, n=(4, 3, 2))
    assert c.name == "WO" and c.unit_system == "metric" and c.phases == ("water", "oil")
    assert c.grid.dims == (4, 3, 2) and c.grid.kind == "block" and c.grid.n == 24
    assert set(c.grid.arrays) == {"dx", "dy", "dz", "tops"} and c.grid.arrays["tops"].size == 24
    assert (
        np.all(c.grid.poro == 0.2) and np.all(c.grid.permz == 10.0) and np.all(c.grid.actnum == 1)
    )
    assert (
        c.swof.shape == (8, 4)
        and c.swof[0, 0] == 0.2
        and c.swof[-1, 0] == 1.0
        and c.swof[-1, 1] == 1.0
    )
    assert (
        c.pvtw == (300, 1.03, 4.5e-5, 0.4, 0) and c.pvcdo[1] == 1.2 and c.density == (850, 1000, 1)
    )
    assert np.all(c.pressure == 300) and np.all(c.swat == 0.2)
    assert c.start.year == 2020 and c.report_times == [100.0 * i for i in range(1, 11)]


def test_corner_point_deck_is_read(tmp_path):
    c = case(tmp_path, kind="corner_point", n=(4, 3, 2))
    assert c.grid.kind == "corner_point" and c.grid.arrays["coord"].size == 6 * 5 * 4
    assert c.grid.arrays["zcorn"].size == 8 * 24


def test_wells_and_controls(tmp_path):
    c = case(tmp_path, n=(5, 4, 3), inj_rate=123.0, prod_bhp=210.0)
    assert set(c.wells) == {"INJ", "PROD"}
    assert (c.wells["INJ"].i, c.wells["INJ"].j) == (0, 0) and (
        c.wells["PROD"].i,
        c.wells["PROD"].j,
    ) == (4, 3)
    assert [(x.i, x.j, x.k) for x in c.wells["PROD"].connections] == [
        (4, 3, 0),
        (4, 3, 1),
        (4, 3, 2),
    ]
    assert (
        c.wells["PROD"].connections[0].diameter == 0.2
        and c.wells["PROD"].connections[0].cf is None
    )
    inj, prod = c.events
    assert (inj.keyword, inj.well, inj.time) == ("WCONINJE", "INJ", 0.0)
    assert (
        inj.fields["mode"] == "RATE" and inj.fields["rate"] == 123.0 and inj.fields["bhp"] == 400.0
    )
    assert (
        prod.fields["mode"] == "BHP"
        and prod.fields["bhp"] == 210.0
        and prod.fields["orat"] is None
    )


def _patched(tmp_path, old, new, **kw):
    text = testcases.water_oil(n=(3, 3, 1), **kw)
    assert old in text, old
    p = tmp_path / "X.DATA"
    p.write_text(text.replace(old, new, 1))
    return p


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("OIL\nWATER", "OIL\nWATER\nGAS", "the deck has no PVDG"),
        ("METRIC\n", "METRIC\nDISGAS\n", "DISGAS needs the GAS phase"),
        ("METRIC\n", "METRIC\nVAPOIL\n", "unsupported keyword VAPOIL"),
        (
            "SOLUTION\nPRESSURE",
            "SOLUTION\nEQUIL\n 2000 300 2100 0 /\nPRESSURE",
            "unsupported keyword EQUIL",
        ),
        ("SCHEDULE\n", "SCHEDULE\nWPIMULT\n 'INJ' 2 /\n/\n", "unsupported keyword WPIMULT"),
        (
            "PORO\n0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 0.2 /",
            "PORO\n1 2 3 /",
            "PORO has 3 values, the grid needs 9",
        ),
        (" 3 3 1 /", " 3 3 1 /\nNOSUCHKW\n 1 /", "unsupported keyword NOSUCHKW"),
    ],
)
def test_unsupported_things_are_refused_by_name(tmp_path, old, new, message):
    with pytest.raises(deck.DeckError, match=message):
        deck.parse(_patched(tmp_path, old, new))


def test_missing_pieces_are_named(tmp_path):
    p = _patched(tmp_path, "PVTW\n 300 1.03 4.5e-05 0.4 0 /\n", "")
    with pytest.raises(deck.DeckError, match="no PVTW"):
        deck.parse(p)


def test_include_comments_defaults_and_repeats(tmp_path):
    text = testcases.water_oil(n=(2, 2, 1)).replace(
        "PORO\n0.2 0.2 0.2 0.2 /", "INCLUDE  -- porosity lives in its own file\n 'poro.inc' /"
    )
    assert "poro.inc" in text
    (tmp_path / "poro.inc").write_text("PORO\n2*0.25 -- two cells\n 2*0.15 /\n")
    p = tmp_path / "X.DATA"
    p.write_text(text)
    c = deck.parse(p)
    assert list(c.grid.poro) == [0.25, 0.25, 0.15, 0.15]


def test_dates_advance_the_clock(tmp_path):
    p = _patched(tmp_path, "TSTEP\n 10*100.0 /\n", "DATES\n 1 FEB 2020 /\n 1 MAR 2020 /\n/\n")
    c = deck.parse(p)
    assert c.report_times == [31.0, 60.0]  # 2020 is a leap year


def test_well_name_patterns_and_unknown_wells(tmp_path):
    p = _patched(tmp_path, "WCONPROD\n", "WCONPROD\n 'P*' 'OPEN' 'BHP' 5* 200 /\n/\nWCONPROD\n")
    c = deck.parse(p)
    assert any(e.well == "PROD" and e.fields["bhp"] == 200.0 for e in c.events)
    p = _patched(tmp_path, "WCONPROD\n", "WCONPROD\n 'NOPE' 'OPEN' 'BHP' 5* 200 /\n/\nWCONPROD\n")
    with pytest.raises(deck.DeckError, match="unknown well NOPE"):
        deck.parse(p)


def test_shut_connections_are_refused(tmp_path):
    p = _patched(tmp_path, "'OPEN' 1* 1* 0.2", "'SHUT' 1* 1* 0.2")
    with pytest.raises(deck.DeckError, match="only OPEN connections"):
        deck.parse(p)


def test_include_loop_and_missing_file(tmp_path):
    (tmp_path / "a.inc").write_text("INCLUDE\n 'a.inc' /\n")
    p = tmp_path / "X.DATA"
    p.write_text("INCLUDE\n 'a.inc' /\n")
    with pytest.raises(deck.DeckError, match="INCLUDE loop"):
        deck.parse(p)
    p.write_text("INCLUDE\n 'nope.inc' /\n")
    with pytest.raises(deck.DeckError, match="cannot read"):
        deck.parse(p)


# ── three-phase decks ─────────────────────────────────────────────────────────


def three(tmp_path, **kw):
    return deck.parse(testcases.write_three_phase(tmp_path, n=kw.pop("n", (3, 3, 2)), **kw))


def test_a_black_oil_deck_is_read(tmp_path):
    c = three(tmp_path)
    assert (
        c.phases == ("water", "oil", "gas")
        and c.has_gas
        and c.disgas
        and c.pvcdo is None
        and c.pvdo is None
    )
    assert [rs for rs, _ in c.pvto] == [0.0] + [float(r) for r in range(5, 135, 5)]
    rs, rows = c.pvto[-1]
    assert (
        rows.shape == (2, 3)
        and rows[0, 0] == 260.0
        and rows[1, 0] == 500.0
        and rows[1, 1] < rows[0, 1]
    )  # undersaturated Bo falls
    assert (
        c.pvdg.shape == (len(testcases._PVDG_P), 3)
        and c.pvdg[0, 0] == pytest.approx(1.01325)
        and c.sgof.shape == (10, 4)
    )
    assert c.sgof[-1, 0] == 0.79 and c.sgof[-1, 2] == 0.0 and c.sgof[0, 2] == 1.0
    assert c.density == (800.0, 1000.0, 0.9) and np.all(c.rs == 110.0) and np.all(c.sgas == 0.0)


def test_gas_injection_and_the_phase_of_an_injector(tmp_path):
    c = three(tmp_path, inj_phase="GAS", inj_rate=50000.0)
    inj = c.events[0]
    assert (
        inj.fields["phase"] == "GAS"
        and inj.fields["rate"] == 50000.0
        and inj.fields["bhp"] == 400.0
    )


def test_dead_oil_with_free_gas(tmp_path):
    c = three(tmp_path, disgas=False)
    assert c.has_gas and not c.disgas and c.pvto is None and c.pvcdo is not None and c.rs is None


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("DISGAS\n", "", "PVTO without DISGAS"),
        ("PVDG\n", "XX\n", "unsupported keyword XX"),
        ("RS\n", "RSX\n", "unsupported keyword RSX"),
    ],
)
def test_three_phase_consistency_is_checked(tmp_path, old, new, message):
    text = testcases.three_phase(n=(3, 3, 1))
    assert old in text
    p = tmp_path / "X.DATA"
    p.write_text(text.replace(old, new, 1))
    with pytest.raises(deck.DeckError, match=message):
        deck.parse(p)


def test_the_oil_needs_exactly_one_pvt(tmp_path):
    text = testcases.three_phase(n=(3, 3, 1)).replace(
        "PVTW\n", "PVCDO\n 300 1.2 1e-5 1.5 0 /\nPVTW\n", 1
    )
    p = tmp_path / "X.DATA"
    p.write_text(text)
    with pytest.raises(deck.DeckError, match="exactly one of PVCDO, PVDO and PVTO"):
        deck.parse(p)


def test_live_oil_needs_increasing_rs(tmp_path):
    text = testcases.three_phase(n=(3, 3, 1))
    p = tmp_path / "X.DATA"
    p.write_text(text.replace(" 15 30 ", " 0 30 ", 1))
    with pytest.raises(deck.DeckError, match="Rs values must increase"):
        deck.parse(p)
