"""Deck edits for an optimisation: the injectors, periods and regions of a deck, and text-level edits that set injection rates per period
and multiply (or add to) porosity and permeability by layer or region."""

from __future__ import annotations

import copy
import difflib

import pytest

from runsim.adapters import optimize_edit as oe
from runsim.adapters.deck import DeckError
from runsim.adapters.optimize_edit import Injector, MultiplierEdit, Period

# A deck that deck.parse() refuses (GRIDOPTS, EQUALS, GRUPTREE, TUNING), with regions in GRID and REGIONS.
HEAD = """\
RUNSPEC
TITLE
 Optimisation edits SCHEDULE test
DIMENS
 3 2 2 /
OIL
WATER
GAS
METRIC
GRIDOPTS
 'YES' 0 /
START
 1 JAN 2020 /
GRID
DX
 12*10 /
DY
 12*10 /
DZ
 12*5 /
TOPS
 6*2000 /
ACTNUM
 12*1 /
PORO
 12*0.2 /
PERMX
 12*100 /
MULTNUM
 6*1 6*2 /
EDIT
PROPS
REGIONS
FIPNUM
 1 1 2 2 3 3
 1 1 2 2 3 3 /
SATNUM
 12*1 /
EQUALS
 'EQLNUM' 1 /
 'EQLNUM' 2 1 3 1 2 2 2 /   lower layer (text after a slash is a comment)
/
SOLUTION
SUMMARY
FOPT
"""

SCHEDULE = """\
SCHEDULE
GRUPTREE
 'G' 'FIELD' /
/
TUNING
/
/
/
WELSPECS
 'I1' 'G' 1 1 1* 'WATER' /
 'I2' 'G' 3 2 1* 'GAS' /
 'P1' 'G' 2 1 1* 'OIL' /
/
COMPDAT
 'I1' 1 1 1 2 'OPEN' /
 'I2' 3 2 1 2 'OPEN' /
 'P1' 2 1 1 2 'OPEN' /
/
WCONINJE
 'I1' 'WATER' 'OPEN' 'RATE' 500 1* 300 /
 'I2' 'GAS' 'OPEN' 'BHP' 1* 1* 250 /
/
WCONPROD
 'P1' 'OPEN' 'BHP' 5* 100 /
/
DATES
 1 FEB 2020 /
 1 MAR 2020 /
/
WCONINJE
 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /
/
DATES
 1 APR 2020 /
 1 MAY 2020 /
/
END
"""

DECK = HEAD + SCHEDULE

TSTEP_DECK = (
    HEAD
    + """\
SCHEDULE
WELSPECS
 'I1' 'G' 1 1 1* 'WATER' /
 'P1' 'G' 2 1 1* 'OIL' /
/
COMPDAT
 'I1' 1 1 1 2 'OPEN' /
 'P1' 2 1 1 2 'OPEN' /
/
WCONINJE
 'I1' 'WATER' 'OPEN' 'RATE' 500 1* 300 /
/
WCONPROD
 'P1' 'OPEN' 'BHP' 5* 100 /
/
TSTEP
 4*30 /
"""
)


def write(tmp_path, text=DECK, name="CASE.DATA"):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_the_test_deck_is_one_that_deck_parse_refuses(tmp_path):
    from runsim.adapters import deck

    with pytest.raises(DeckError):
        deck.parse(write(tmp_path))


# ── reading ───────────────────────────────────────────────────────────────────


def test_injectors_report_fluid_rate_and_control(tmp_path):
    other = DECK.replace(
        "'I2' 'GAS' 'OPEN' 'BHP' 1* 1* 250 /",
        "'I2' 'GAS' 'OPEN' 'GRUP' 1* 1* 250 /\n 'I3' 'OIL' 'OPEN' 'RATE' 10 /",
    )
    assert oe.injectors(write(tmp_path)) == [
        Injector("I1", "WATER", 500.0, "rate"),
        Injector("I2", "GAS", None, "bhp"),
    ]
    assert oe.injectors(write(tmp_path, other, "OTHER.DATA")) == [
        Injector("I1", "WATER", 500.0, "rate"),
        Injector("I2", "GAS", None, "other"),  # an oil injector (I3) is not offered
    ]


def test_injectors_follow_includes_and_wildcards(tmp_path):
    (tmp_path / "inj.inc").write_text("WCONINJE\n 'I*' 'WATER' 'OPEN' 'RATE' 50 1* 200 /\n/\n")
    text = DECK.replace(
        "WCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 500 1* 300 /\n 'I2' 'GAS' 'OPEN' 'BHP' 1* 1* 250 /\n/\n",
        "INCLUDE\n 'inj.inc' /\n",
    )
    got = oe.injectors(write(tmp_path, text))
    assert got == [Injector("I1", "WATER", 50.0, "rate"), Injector("I2", "WATER", 50.0, "rate")]


def test_equal_periods_cover_the_schedule_exactly(tmp_path):
    path = write(tmp_path)
    two = oe.periods(path, 2)
    assert two == [
        Period(0, "2020-01-01", "2020-03-02", 0.0, 61.0),
        Period(1, "2020-03-02", "2020-05-01", 61.0, 121.0),
    ]
    three = oe.periods(path, 3)
    assert [p.index for p in three] == [0, 1, 2]
    assert three[0].start_date == "2020-01-01" and three[-1].end_date == "2020-05-01"
    assert all(
        a.end_date == b.start_date and a.end_day == b.start_day for a, b in zip(three, three[1:])
    )
    assert [p.end_day for p in three] == [40.0, 81.0, 121.0]
    with pytest.raises(ValueError):
        oe.periods(path, 0)
    with pytest.raises(ValueError):
        oe.periods(path, 500)  # more periods than days


def test_explicit_period_ends_override_the_slices(tmp_path):
    path = write(tmp_path)
    got = oe.periods(path, 2, ends=["2020-02-15", "2020-05-01"])
    assert got == [
        Period(0, "2020-01-01", "2020-02-15", 0.0, 45.0),
        Period(1, "2020-02-15", "2020-05-01", 45.0, 121.0),
    ]
    for bad in (
        ["2020-02-15"],
        ["2020-03-01", "2020-02-01"],
        ["2020-02-15", "2020-06-01"],
        ["2019-12-01", "2020-05-01"],
        ["x", "2020-05-01"],
    ):
        with pytest.raises(ValueError):
            oe.periods(path, 2, ends=bad)


def test_a_tstep_only_schedule_gets_dates(tmp_path):
    got = oe.periods(write(tmp_path, TSTEP_DECK), 2)
    assert got == [
        Period(0, "2020-01-01", "2020-03-01", 0.0, 60.0),
        Period(1, "2020-03-01", "2020-04-30", 60.0, 120.0),
    ]


def test_a_deck_that_advances_no_time_has_no_periods(tmp_path):
    with pytest.raises(DeckError):
        oe.periods(
            write(tmp_path, HEAD + "SCHEDULE\nWELSPECS\n 'I1' 'G' 1 1 1* 'WATER' /\n/\n"), 2
        )


def test_regions_lists_ids_per_keyword(tmp_path):
    (tmp_path / "pvt.inc").write_text("PVTNUM\n 6*1 6*4 /\n")
    text = DECK.replace("SATNUM\n", "INCLUDE\n 'pvt.inc' /\nSATNUM\n")
    assert oe.regions(write(tmp_path, text)) == {
        "EQLNUM": [1, 2],
        "FIPNUM": [1, 2, 3],
        "MULTNUM": [1, 2],
        "PVTNUM": [1, 4],
        "SATNUM": [1],
    }


# ── rates ─────────────────────────────────────────────────────────────────────

RATES = {("I1", 0): 100.0, ("I2", 0): 2000.0, ("I1", 1): 150.0, ("I2", 1): 2500.0}
TWO = [
    Period(0, "2020-01-01", "2020-03-02", 0.0, 61.0),
    Period(1, "2020-03-02", "2020-05-01", 61.0, 121.0),
]

EXPECTED_SCHEDULE = """\
SCHEDULE
GRUPTREE
 'G' 'FIELD' /
/
TUNING
/
/
/
WELSPECS
 'I1' 'G' 1 1 1* 'WATER' /
 'I2' 'G' 3 2 1* 'GAS' /
 'P1' 'G' 2 1 1* 'OIL' /
/
COMPDAT
 'I1' 1 1 1 2 'OPEN' /
 'I2' 3 2 1 2 'OPEN' /
 'P1' 2 1 1 2 'OPEN' /
/
WCONPROD
 'P1' 'OPEN' 'BHP' 5* 100 /
/
WCONINJE
 'I1' 'WATER' 'OPEN' 'RATE' 100 1* 300 /
 'I2' 'GAS' 'OPEN' 'RATE' 2000 1* 250 /
/
DATES
 1 FEB 2020 /
 1 MAR 2020 /
/
DATES
 2 MAR 2020 /
/
WCONINJE
 'I1' 'WATER' 'OPEN' 'RATE' 150 1* 300 /
 'I2' 'GAS' 'OPEN' 'RATE' 2500 1* 250 /
/
DATES
 1 APR 2020 /
 1 MAY 2020 /
/
END
"""


def test_apply_rates_inserts_dates_and_wconinje_per_period(tmp_path):
    assert oe.periods(write(tmp_path), 2) == TWO
    text, notes = oe.apply_rates(DECK, TWO, RATES)
    assert text == HEAD + EXPECTED_SCHEDULE
    assert notes


def test_apply_rates_overrides_a_bhp_injector_and_says_so():
    _, notes = oe.apply_rates(DECK, TWO, RATES)
    said = " ".join(notes)
    assert "I2" in said and "BHP" in said
    assert not any(
        "I1" in n and "BHP" in n for n in notes
    )  # I1 was rate-controlled: nothing to say about BHP


def test_apply_rates_leaves_other_wells_and_keywords_alone():
    text = DECK.replace(
        " 'I2' 'GAS' 'OPEN' 'BHP' 1* 1* 250 /\n",
        " 'I2' 'GAS' 'OPEN' 'BHP' 1* 1* 250 /   -- kept\n",
    )
    out, _ = oe.apply_rates(text, TWO, {("I1", 0): 100.0, ("I1", 1): 150.0})
    a, b = text.splitlines(), out.splitlines()
    removed = [
        a[i]
        for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
        if tag in ("delete", "replace")
        for i in range(i1, i2)
    ]
    i1 = {" 'I1' 'WATER' 'OPEN' 'RATE' 500 1* 300 /", " 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /"}
    assert i1 <= set(removed) and set(removed) <= i1 | {
        "WCONINJE",
        "/",
    }  # only I1's records, and the keyword lines of a list left empty
    assert len(removed) <= 4
    assert " 'I2' 'GAS' 'OPEN' 'BHP' 1* 1* 250 /   -- kept" in b
    assert "'I2' 'GAS' 'OPEN' 'RATE'" not in out


def test_apply_rates_splits_a_tstep_at_period_starts():
    three = [
        Period(0, "2020-01-01", "2020-02-10", 0.0, 40.0),
        Period(1, "2020-02-10", "2020-03-21", 40.0, 80.0),
        Period(2, "2020-03-21", "2020-04-30", 80.0, 120.0),
    ]
    out, _ = oe.apply_rates(TSTEP_DECK, three, {("I1", 0): 1.0, ("I1", 1): 2.0, ("I1", 2): 3.5})
    assert (
        out.split("WCONPROD\n 'P1' 'OPEN' 'BHP' 5* 100 /\n/\n")[1]
        == """\
WCONINJE
 'I1' 'WATER' 'OPEN' 'RATE' 1 1* 300 /
/
TSTEP
 30 /
DATES
 10 FEB 2020 /
/
WCONINJE
 'I1' 'WATER' 'OPEN' 'RATE' 2 1* 300 /
/
TSTEP
 20 /
DATES
 21 MAR 2020 /
/
WCONINJE
 'I1' 'WATER' 'OPEN' 'RATE' 3.5 1* 300 /
/
TSTEP
 10 30 /
"""
    )
    # a period start on a step's end splits the repeat without a new date
    out, _ = oe.apply_rates(
        TSTEP_DECK,
        [
            Period(0, "2020-01-01", "2020-03-01", 0, 60),
            Period(1, "2020-03-01", "2020-04-30", 60, 120),
        ],
        {("I1", 0): 1.0, ("I1", 1): 2.0},
    )
    assert out.endswith(
        "TSTEP\n 2*30 /\nWCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 2 1* 300 /\n/\nTSTEP\n 2*30 /\n"
    )


def test_apply_rates_restates_the_rates_after_a_schedule_include():
    text = DECK.replace(
        "/\nEND\n", "/\nINCLUDE\n 'controls.inc' /\nEND\n"
    )  # after every place a period's record goes
    out, notes = oe.apply_rates(text, TWO, RATES)
    tail = out.split("INCLUDE\n 'controls.inc' /\n")[1]
    assert tail.startswith(
        "WCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 150 1* 300 /\n 'I2' 'GAS' 'OPEN' 'RATE' 2500 1* 250 /\n/\n"
    )
    assert any("controls.inc" in n for n in notes)


def test_apply_rates_refuses_to_place_periods_after_a_schedule_include_it_cannot_see_into():
    early = DECK.replace("WCONPROD\n", "INCLUDE\n 'controls.inc' /\nWCONPROD\n", 1)
    with pytest.raises(DeckError, match="inline_schedule_includes"):
        oe.apply_rates(early, TWO, RATES)
    hidden = DECK.replace(
        "WCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 500 1* 300 /\n 'I2' 'GAS' 'OPEN' 'BHP' 1* 1* 250 /\n/\n",
        "INCLUDE\n 'c.inc' /\n",
    )
    with pytest.raises(
        DeckError, match="inline_schedule_includes"
    ):  # I2's only record is in the include
        oe.apply_rates(
            hidden.replace(" 'I2' 'G' 3 2 1* 'GAS' /", " 'I2' 'G' 3 2 1* 'OIL' /"), TWO, RATES
        )


SPLIT_HEAD = TSTEP_DECK.split("TSTEP\n")[0]


def test_a_schedule_include_with_steps_is_refused_and_works_once_inlined(tmp_path):
    (tmp_path / "s.inc").write_text("TSTEP\n 10*30 /\n")
    path = write(tmp_path, SPLIT_HEAD + "TSTEP\n 30 /\nINCLUDE\n 's.inc' /\n")
    three = oe.periods(path, 3)
    assert [p.start_day for p in three] == [0.0, 110.0, 220.0]
    rates = {("I1", 0): 1.0, ("I1", 1): 2.0, ("I1", 2): 3.0}
    with pytest.raises(DeckError, match="inline_schedule_includes"):
        oe.apply_rates(path.read_text(), three, rates)
    inlined, _ = oe.inline_schedule_includes(path)
    out, _ = oe.apply_rates(inlined, three, rates)
    a, b = out.index("DATES\n 20 APR 2020 /"), out.index("DATES\n 8 AUG 2020 /")
    assert a < b and out.count("DATES\n") == 2
    assert (
        "TSTEP\n 2*30 /\nDATES\n 20 APR 2020 /" in out
        and "'RATE' 2 1* 300 /\n/\nTSTEP\n 10 3*30 /" in out
    )


def test_apply_rates_restates_after_a_wildcard_record_it_cannot_remove():
    text = DECK.replace(
        "WCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\n",
        "WCONINJE\n 'I*' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\n",
    )
    out, notes = oe.apply_rates(text, TWO, RATES)
    assert (
        "WCONINJE\n 'I*' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\nWCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 100 1* 300 /\n"
        in out
    )
    assert any("I*" in n for n in notes)


def test_an_injector_drilled_later_gets_its_rate_when_it_is_defined():
    late = (
        DECK.replace(" 'I2' 'G' 3 2 1* 'GAS' /\n", "")
        .replace(" 'I2' 3 2 1 2 'OPEN' /\n", "")
        .replace(" 'I2' 'GAS' 'OPEN' 'BHP' 1* 1* 250 /\n", "")
        .replace(
            "WCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\n",
            "WELSPECS\n 'I2' 'G' 3 2 1* 'GAS' /\n/\nWCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n 'I2' 'GAS' 'OPEN' 'BHP' 1* 1* 250 /\n/\n",
        )
    )
    out, _ = oe.apply_rates(late, TWO, RATES)
    first, rest = out.split("DATES\n 1 FEB 2020 /", 1)
    assert "'I2'" not in first.split("SCHEDULE", 1)[1]  # not controlled before WELSPECS names it
    assert (
        "WELSPECS\n 'I2' 'G' 3 2 1* 'GAS' /\n/\nWCONINJE\n 'I2' 'GAS' 'OPEN' 'RATE' 2000 1* 250 /\n/\n"
        in rest
    )


def test_apply_rates_refuses_incomplete_or_wrong_rates():
    with pytest.raises(ValueError):
        oe.apply_rates(DECK, TWO, {("I1", 0): 100.0})  # period 1 missing
    with pytest.raises(ValueError):
        oe.apply_rates(DECK, TWO, {("I1", 0): -1.0, ("I1", 1): 1.0})
    with pytest.raises(ValueError):
        oe.apply_rates(DECK, TWO, {("I1", 0): 1.0, ("I1", 1): 1.0, ("I1", 2): 1.0})
    with pytest.raises(DeckError):
        oe.apply_rates(
            DECK, TWO, {("NOPE", 0): 1.0, ("NOPE", 1): 1.0}
        )  # no injector of that name to take the fluid from


def test_inline_schedule_includes_makes_the_timing_visible(tmp_path):
    (tmp_path / "sched.inc").write_text(
        "DATES\n 1 FEB 2020 /\n/\nWCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\n"
    )
    text = DECK.replace(
        "DATES\n 1 FEB 2020 /\n 1 MAR 2020 /\n/\nWCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\n",
        "INCLUDE\n 'sched.inc' /\n",
    )
    path = write(tmp_path, text)
    inlined, notes = oe.inline_schedule_includes(path)
    assert "\nINCLUDE" not in inlined.split("SCHEDULE\n", 1)[1] and "sched.inc" in notes[0]
    assert (
        (tmp_path / "sched.inc").read_text().startswith("DATES")
    )  # the included file is not changed
    assert path.read_text() == text
    out, _ = oe.apply_rates(inlined, TWO, RATES)
    assert "'RATE' 400" not in out


# ── multipliers ───────────────────────────────────────────────────────────────


def test_apply_multipliers_for_layers_and_regions_land_in_grid_after_the_properties(tmp_path):
    arrays = oe.read_region_arrays(write(tmp_path))
    edits = [
        MultiplierEdit("PERMX", None, None, (2, 2), "multiply", 1.5),
        MultiplierEdit("PORO", "MULTNUM", 2, None, "multiply", 0.9),
        MultiplierEdit("PERMX", "FIPNUM", 3, None, "multiply", 2.0),
        MultiplierEdit("PERMZ", "FIPNUM", 2, None, "multiply", 0.5),
    ]
    out, notes = oe.apply_multipliers(DECK, edits, region_arrays=arrays)
    inserted = """\
MULTIPLY
 'PERMX' 1.5 1* 1* 1* 1* 2 2 /
/
MULTIREG
 'PORO' 0.9 2 'M' /
/
MULTIPLY
 'PERMX' 2 2 3 2 2 1 2 /
 'PERMZ' 0.5 3 3 1 1 1 2 /
 'PERMZ' 0.5 1 1 2 2 1 2 /
/
"""
    assert out == DECK.replace(
        "MULTNUM\n 6*1 6*2 /\nEDIT\n", "MULTNUM\n 6*1 6*2 /\n" + inserted + "EDIT\n"
    )
    assert len(notes) == 4 and "FIPNUM" in notes[2] and "box" in notes[2]
    no_edit = DECK.replace("EDIT\n", "")
    out, _ = oe.apply_multipliers(no_edit, edits[:1])
    assert "MULTNUM\n 6*1 6*2 /\nMULTIPLY\n 'PERMX' 1.5 1* 1* 1* 1* 2 2 /\n/\nPROPS\n" in out


def test_a_region_box_fallback_needs_the_region_array():
    with pytest.raises(ValueError, match="FIPNUM"):
        oe.apply_multipliers(DECK, [MultiplierEdit("PERMX", "FIPNUM", 3, None, "multiply", 2.0)])


def test_the_box_form_can_be_asked_for_every_region(tmp_path):
    arrays = oe.read_region_arrays(write(tmp_path))
    out, _ = oe.apply_multipliers(
        DECK,
        [MultiplierEdit("PORO", "MULTNUM", 2, None, "multiply", 0.9)],
        region_arrays=arrays,
        region_form="box",
    )
    assert "MULTIPLY\n 'PORO' 0.9 1 3 1 2 2 2 /\n/\nEDIT" in out


def test_add_mode_for_porosity(tmp_path):
    arrays = oe.read_region_arrays(write(tmp_path))
    edits = [
        MultiplierEdit("PORO", None, None, (1, 1), "add", 0.02),
        MultiplierEdit("PORO", "MULTNUM", 1, None, "add", -0.01),
        MultiplierEdit("PORO", "FIPNUM", 1, None, "add", 0.03),
    ]
    out, _ = oe.apply_multipliers(DECK, edits, region_arrays=arrays)
    assert (
        "ADD\n 'PORO' 0.02 1* 1* 1* 1* 1 1 /\n/\nADDREG\n 'PORO' -0.01 1 'M' /\n/\nADD\n 'PORO' 0.03 1 2 1 1 1 2 /\n/\nEDIT\n"
    ) in out
    with pytest.raises(ValueError):
        oe.apply_multipliers(DECK, [MultiplierEdit("PERMX", None, None, (1, 1), "add", 1.0)])


def test_a_multiplier_names_a_region_or_layers_not_both():
    with pytest.raises(ValueError):
        oe.apply_multipliers(DECK, [MultiplierEdit("PORO", "MULTNUM", 1, (1, 2), "multiply", 1.1)])
    with pytest.raises(ValueError):
        oe.apply_multipliers(DECK, [MultiplierEdit("NTG", None, None, (1, 2), "multiply", 1.1)])  # type: ignore[arg-type]
    with pytest.raises(DeckError):
        oe.apply_multipliers(
            "RUNSPEC\nSCHEDULE\n", [MultiplierEdit("PORO", None, None, (1, 1), "multiply", 1.1)]
        )


def test_edits_never_change_the_input_text(tmp_path):
    path = write(tmp_path)
    arrays = oe.read_region_arrays(path)
    periods = oe.periods(path, 2)
    rates = dict(RATES)
    edits = [
        MultiplierEdit("PERMX", "FIPNUM", 3, None, "multiply", 2.0),
        MultiplierEdit("PORO", None, None, (1, 2), "add", 0.01),
    ]
    before = (
        copy.deepcopy(periods),
        copy.deepcopy(rates),
        copy.deepcopy(edits),
        arrays.arrays["FIPNUM"].copy(),
    )
    text = DECK
    oe.apply_rates(text, periods, rates)
    oe.apply_multipliers(text, edits, region_arrays=arrays)
    assert text == DECK and path.read_text() == DECK
    assert (periods, rates, edits) == before[:3] and (arrays.arrays["FIPNUM"] == before[3]).all()


# ── fix round 1 ───────────────────────────────────────────────────────────────


def test_control_starts_at_the_first_injecting_record():
    """I1 produces first and is converted to injection on 1 MAR: nothing of the optimisation before that."""
    text = DECK.replace(" 'I1' 'WATER' 'OPEN' 'RATE' 500 1* 300 /\n", "").replace(
        " 'P1' 'OPEN' 'BHP' 5* 100 /\n",
        " 'P1' 'OPEN' 'BHP' 5* 100 /\n 'I1' 'OPEN' 'BHP' 5* 120 /\n",
    )
    out, notes = oe.apply_rates(text, TWO, RATES)
    before, after = out.split("DATES\n 1 FEB 2020 /", 1)
    assert " 'I1' 'OPEN' 'BHP' 5* 120 /" in before and "'I1' 'WATER'" not in before
    assert "WCONINJE\n 'I2' 'GAS' 'OPEN' 'RATE' 2000 1* 250 /\n/\n" in before
    assert "'RATE' 400" not in after
    assert (
        " 1 MAR 2020 /\n/\nWCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 100 1* 300 /\n/\nDATES\n 2 MAR 2020 /"
        in after
    )
    assert any("I1" in n and "2020-03-01" in n for n in notes) and any(
        "I2" in n and "2020-01-01" in n for n in notes
    )


def test_a_record_that_starts_shut_is_left_alone():
    text = DECK.replace(
        "'I1' 'WATER' 'OPEN' 'RATE' 500 1* 300 /", "'I1' 'WATER' 'SHUT' 'RATE' 500 1* 300 /"
    )
    out, notes = oe.apply_rates(text, TWO, RATES)
    first = out.split("DATES\n 1 FEB 2020 /", 1)[0]
    assert (
        " 'I1' 'WATER' 'SHUT' 'RATE' 500 1* 300 /" in first and "'I1' 'WATER' 'OPEN'" not in first
    )
    assert any("I1" in n and "2020-03-01" in n for n in notes)


def test_an_injector_with_no_injecting_record_starts_with_the_first_period_and_says_so():
    text = DECK.replace(
        " 'P1' 'G' 2 1 1* 'OIL' /\n", " 'P1' 'G' 2 1 1* 'OIL' /\n 'I3' 'G' 2 2 1* 'WATER' /\n"
    )
    rates = {**RATES, ("I3", 0): 10.0, ("I3", 1): 20.0}
    out, notes = oe.apply_rates(text, TWO, rates)
    assert " 'I3' 'WATER' 'OPEN' 'RATE' 10 1* 1* /" in out.split("DATES\n 1 FEB 2020 /", 1)[0]
    assert any("I3" in n and "no WCONINJE" in n and "2020-01-01" in n for n in notes)


def test_weltarg_on_an_optimised_injector_is_noted_and_overridden():
    text = DECK.replace(
        "WCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\n",
        "WCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\nWELTARG\n 'I1' 'WRAT' 900 /\n/\n",
    )
    out, notes = oe.apply_rates(text, TWO, RATES)
    assert (
        "WELTARG\n 'I1' 'WRAT' 900 /\n/\nWCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 100 1* 300 /\n/\n"
        in out
    )
    assert any("WELTARG" in n and "I1" in n and "2020-03-01" in n for n in notes)


def test_welopen_on_an_optimised_injector_is_noted_and_its_shut_in_kept():
    text = DECK.replace(
        "WCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\n",
        "WCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\nWELOPEN\n 'I2' 'SHUT' /\n 'P1' 'SHUT' /\n/\n",
    )
    out, notes = oe.apply_rates(text, TWO, RATES)
    assert (
        "WELOPEN\n 'I2' 'SHUT' /\n 'P1' 'SHUT' /\n/\nWCONINJE\n 'I2' 'GAS' 'SHUT' 'RATE' 2000 1* 250 /\n/\n"
        in out
    )
    assert "'I2' 'GAS' 'SHUT' 'RATE' 2500 1* 250 /" in out  # the next period keeps it shut
    assert any("WELOPEN" in n and "I2" in n and "2020-03-01" in n for n in notes)
    assert not any("WELOPEN" in n and "P1" in n for n in notes)


def test_wconinje_through_a_well_list_is_noted_and_overridden():
    lists = DECK.replace("COMPDAT\n", "WLIST\n '*INJ' 'NEW' 'I1' 'I2' /\n/\nCOMPDAT\n", 1)
    text = lists.replace(
        "WCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\n",
        "WCONINJE\n '*INJ' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\n",
    )
    out, notes = oe.apply_rates(text, TWO, RATES)
    assert (
        "WCONINJE\n '*INJ' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\nWCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 100 1* 300 /\n"
        " 'I2' 'WATER' 'OPEN' 'RATE' 2000 1* 300 /\n/\n"
    ) in out
    assert any("'*INJ'" in n and "2020-03-01" in n for n in notes)
    unknown = DECK.replace(
        "WCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\n",
        "WCONINJE\n '*OTHER' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\n",
    )
    out, notes = oe.apply_rates(unknown, TWO, RATES)
    assert (
        "WCONINJE\n '*OTHER' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\nWCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 100 1* 300 /\n"
        in out
    )
    assert any("'*OTHER'" in n and "not" in n and "resolved" in n for n in notes)


def crlf(text: str) -> str:
    return text.replace("\n", "\r\n")


def test_crlf_decks_are_edited_with_their_line_endings_kept(tmp_path):
    out, _ = oe.apply_rates(crlf(DECK), TWO, RATES)
    assert out == crlf(HEAD + EXPECTED_SCHEDULE)
    path = tmp_path / "CRLF.DATA"
    path.write_bytes(crlf(DECK).encode())
    arrays = oe.read_region_arrays(path)
    edits = [
        MultiplierEdit("PERMX", None, None, (2, 2), "multiply", 1.5),
        MultiplierEdit("PERMX", "FIPNUM", 3, None, "multiply", 2.0),
    ]
    out, _ = oe.apply_multipliers(crlf(DECK), edits, region_arrays=arrays)
    plain, _ = oe.apply_multipliers(
        DECK, edits, region_arrays=oe.read_region_arrays(write(tmp_path))
    )
    assert out == crlf(plain) and "\r\nMULTIPLY\r\n" in out


def test_crlf_decks_are_read(tmp_path):
    path = tmp_path / "CRLF.DATA"
    path.write_bytes(crlf(DECK).encode())
    assert oe.periods(path, 2) == TWO
    info = oe.deck_info(path, 2)
    assert (
        info.end_date == "2020-05-01"
        and [i.name for i in info.injectors] == ["I1", "I2"]
        and info.regions["FIPNUM"] == [1, 2, 3]
    )


def test_numpy_rates_are_numbers():
    import numpy as np

    out, _ = oe.apply_rates(DECK, TWO, {("I1", 0): np.float32(100.0), ("I1", 1): np.int64(150)})
    assert "'I1' 'WATER' 'OPEN' 'RATE' 150 1* 300 /" in out


# ── final review: the deck's shut-ins and BHP targets hold ────────────────────

BHP_TSTEP_DECK = TSTEP_DECK.replace(
    " 'I1' 'WATER' 'OPEN' 'RATE' 500 1* 300 /", " 'I1' 'WATER' 'OPEN' 'BHP' 1* 1* 300 /"
)
HALVES = [
    Period(0, "2020-01-01", "2020-03-01", 0.0, 60.0),
    Period(1, "2020-03-01", "2020-04-30", 60.0, 120.0),
]
HALF_RATES = {("I1", 0): 300.0, ("I1", 1): 400.0}


def test_a_weltarg_bhp_is_folded_into_the_optimised_records():
    text = BHP_TSTEP_DECK.replace(
        "TSTEP\n 4*30 /\n", "TSTEP\n 30 /\nWELTARG\n 'I1' 'BHP' 350 /\n/\nTSTEP\n 3*30 /\n"
    )
    out, notes = oe.apply_rates(text, HALVES, HALF_RATES)
    assert (
        "WELTARG\n 'I1' 'BHP' 350 /\n/\nWCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 300 1* 350 /\n/\n"
        in out
    )
    assert (
        "'I1' 'WATER' 'OPEN' 'RATE' 400 1* 350 /" in out
    )  # the later period keeps the deck's new limit
    assert (
        "'RATE' 400 1* 300" not in out and "'RATE' 300 1* 300" in out
    )  # before the WELTARG the old limit
    said = [n for n in notes if "WELTARG" in n]
    assert (
        said
        and "350" in said[0]
        and "2020-01-31" in said[0]
        and "is kept and the optimised rate is written again" not in said[0]
    )


def test_a_welopen_shut_holds_until_the_deck_opens_the_well():
    text = BHP_TSTEP_DECK.replace(
        "TSTEP\n 4*30 /\n", "TSTEP\n 30 /\nWELOPEN\n 'I1' 'SHUT' /\n/\nTSTEP\n 3*30 /\n"
    )
    out, notes = oe.apply_rates(text, HALVES, HALF_RATES)
    assert (
        "WELOPEN\n 'I1' 'SHUT' /\n/\nWCONINJE\n 'I1' 'WATER' 'SHUT' 'RATE' 300 1* 300 /\n/\n"
        in out
    )
    assert (
        "'I1' 'WATER' 'SHUT' 'RATE' 400 1* 300 /" in out
        and "'I1' 'WATER' 'OPEN' 'RATE' 400" not in out
    )
    said = [n for n in notes if "WELOPEN" in n]
    assert said and "stays shut until the deck opens it" in said[0] and "2020-01-31" in said[0]
    # the deck opens it again on day 90: from there the optimised rate applies, open
    again = BHP_TSTEP_DECK.replace(
        "TSTEP\n 4*30 /\n",
        "TSTEP\n 30 /\nWELOPEN\n 'I1' 'SHUT' /\n/\nTSTEP\n 2*30 /\n"
        "WELOPEN\n 'I1' 'OPEN' /\n/\nTSTEP\n 30 /\n",
    )
    out, notes = oe.apply_rates(again, HALVES, HALF_RATES)
    assert "'I1' 'WATER' 'SHUT' 'RATE' 400 1* 300 /" in out
    assert (
        "WELOPEN\n 'I1' 'OPEN' /\n/\nWCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 400 1* 300 /\n/\n"
        in out
    )
    assert any("WELOPEN" in n and "OPEN" in n and "2020-03-31" in n for n in notes)


def test_a_welopen_on_connections_does_not_shut_the_well():
    text = BHP_TSTEP_DECK.replace(
        "TSTEP\n 4*30 /\n", "TSTEP\n 30 /\nWELOPEN\n 'I1' 'SHUT' 1 1 1 /\n/\nTSTEP\n 3*30 /\n"
    )
    out, _ = oe.apply_rates(text, HALVES, HALF_RATES)
    assert "'I1' 'WATER' 'SHUT'" not in out


def test_the_decks_own_shut_record_holds_too():
    text = BHP_TSTEP_DECK.replace(
        "TSTEP\n 4*30 /\n",
        "TSTEP\n 30 /\nWCONINJE\n 'I1' 'WATER' 'SHUT' 'BHP' 1* 1* 300 /\n/\nTSTEP\n 3*30 /\n",
    )
    out, notes = oe.apply_rates(text, HALVES, HALF_RATES)
    assert "TSTEP\n 30 /\nWCONINJE\n 'I1' 'WATER' 'SHUT' 'RATE' 300 1* 300 /\n/\n" in out
    assert "'I1' 'WATER' 'SHUT' 'RATE' 400 1* 300 /" in out
    assert any("stays shut until the deck opens it" in n and "2020-01-31" in n for n in notes)


def test_a_welopen_open_starts_an_injector_the_deck_set_up_shut():
    shut = BHP_TSTEP_DECK.replace(
        " 'I1' 'WATER' 'OPEN' 'BHP' 1* 1* 300 /", " 'I1' 'WATER' 'SHUT' 'BHP' 1* 1* 300 /"
    )
    out, notes = oe.apply_rates(
        shut.replace(
            "TSTEP\n 4*30 /\n", "TSTEP\n 30 /\nWELOPEN\n 'I1' 'OPEN' /\n/\nTSTEP\n 3*30 /\n"
        ),
        HALVES,
        HALF_RATES,
    )
    assert (
        " 'I1' 'WATER' 'SHUT' 'BHP' 1* 1* 300 /" in out
    )  # the deck's own records before it are kept
    assert (
        "WELOPEN\n 'I1' 'OPEN' /\n/\nWCONINJE\n 'I1' 'WATER' 'OPEN' 'RATE' 300 1* 300 /\n/\n"
        in out
    )
    assert any("I1" in n and "2020-01-31" in n and "WELOPEN" in n for n in notes)
    # a deck that never opens it: the optimisation opens it from the first period, as before
    out, _ = oe.apply_rates(shut, HALVES, HALF_RATES)
    assert (
        "'I1' 'WATER' 'OPEN' 'RATE' 300 1* 300 /" in out
        and "'I1' 'WATER' 'SHUT' 'RATE'" not in out
    )
