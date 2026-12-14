"""The measured history a deck carries in WCONHIST and WCONINJH, read as observed rows."""

from __future__ import annotations

import pytest

from runsim.adapters import deck, history
from runsim.adapters.history import HistoryRead, read_history

HEAD = """\
RUNSPEC
{units}
OIL
WATER
GAS
START
 1 JAN 2020 /
SCHEDULE
WELSPECS
 'P1' G 1 1 1* OIL /
 'P2' G 2 1 1* OIL /
 'I1' G 5 5 1* WATER /
/
"""

BODY = """\
-- history from the start
WCONHIST
 'P1' OPEN ORAT 100 20 5000 3* 150 /
 'P2' OPEN ORAT 40 5 1* 3* /
/
WCONINJH
 'I1' WATER OPEN 300 250 /
/
DATES
 1 FEB 2020 /
/
WCONHIST
 'P1' OPEN ORAT 90 25 4800 3* 140 /
/
DATES
 1 MAR 2020 /
/
WCONINJH
 'I1' WATER OPEN 280 /
/
DATES
 1 APR 2020 /
/
"""


def write(tmp_path, body=BODY, units="METRIC", name="H.DATA"):
    path = tmp_path / name
    path.write_text(HEAD.format(units=units) + body)
    return path


def at(read: HistoryRead, date, well):
    return {
        r["quantity"]: r["value"] for r in read.rows if r["date"] == date and r["well"] == well
    }


def series(read, well, quantity):
    return [
        (r["date"], r["value"])
        for r in read.rows
        if r["well"] == well and r["quantity"] == quantity
    ]


# ── the rows ──────────────────────────────────────────────────────────────────


def test_read_history_rates_and_bhp_per_date(tmp_path):
    read = read_history(write(tmp_path))
    assert isinstance(read, HistoryRead)
    assert [d for d, _ in series(read, "I1", "WWIR")] == [
        "2020-02-01",
        "2020-03-01",
        "2020-04-01",
    ]  # no row at the start date
    assert at(read, "2020-02-01", "P1") == {
        "WOPR": 100.0,
        "WWPR": 20.0,
        "WGPR": 5000.0,
        "WBHP": 150.0,
    }
    assert at(read, "2020-02-01", "I1") == {"WWIR": 300.0, "WBHP": 250.0}
    assert at(read, "2020-03-01", "P1") == {
        "WOPR": 90.0,
        "WWPR": 25.0,
        "WGPR": 4800.0,
        "WBHP": 140.0,
    }
    assert at(read, "2020-04-01", "I1") == {
        "WWIR": 280.0
    }  # the new record gives no BHP: none is kept
    assert at(read, "2020-02-01", "P2") == {
        "WOPR": 40.0,
        "WWPR": 5.0,
    }  # a defaulted gas rate and BHP are not measurements
    assert read.rows[0] == {"date": "2020-02-01", "well": "P1", "quantity": "WOPR", "value": 100.0}
    assert all(
        set(r) == {"date", "well", "quantity", "value"} and isinstance(r["value"], float)
        for r in read.rows
    )
    assert len(read.rows) == 23  # 3 dates: P1 4+4+4, P2 2+2+2, I1 2+2+1
    assert read.unit_system == "metric"


def test_the_row_at_a_date_is_what_was_in_force_before_the_keywords_that_follow_it(tmp_path):
    """The step-ending convention: the value at DATES D is the control of the step that ended at D (what a simulator reports at D)."""
    read = read_history(write(tmp_path))
    assert series(read, "P1", "WOPR") == [
        ("2020-02-01", 100.0),
        ("2020-03-01", 90.0),
        ("2020-04-01", 90.0),
    ]
    assert series(read, "I1", "WWIR") == [
        ("2020-02-01", 300.0),
        ("2020-03-01", 300.0),
        ("2020-04-01", 280.0),
    ]
    assert not [
        r for r in read.rows if r["date"] == "2020-01-01"
    ]  # the start date has no step behind it


def test_history_follows_changes_between_dates(tmp_path):
    read = read_history(write(tmp_path))
    assert [v for _, v in series(read, "P1", "WOPR")] == [
        100.0,
        90.0,
        90.0,
    ]  # in force until the next record for the well


def test_nothing_is_read_after_the_last_date(tmp_path):
    read = read_history(write(tmp_path, BODY + "WCONHIST\n 'P1' OPEN ORAT 1 1 1 3* 1 /\n/\n"))
    assert max(r["date"] for r in read.rows) == "2020-04-01" and series(read, "P1", "WOPR")[
        -1
    ] == (
        "2020-04-01",
        90.0,
    )


def test_a_deck_without_history_gives_no_rows(tmp_path):
    read = read_history(write(tmp_path, "DATES\n 1 FEB 2020 /\n/\n"))
    assert read.rows == [] and read.controlled == set()


def test_field_units_are_reported_and_values_are_kept_as_written(tmp_path):
    read = read_history(write(tmp_path, units="FIELD"))
    assert read.unit_system == "field" and at(read, "2020-02-01", "P1")["WOPR"] == 100.0


def test_tstep_advances_the_date(tmp_path):
    body = "WCONHIST\n 'P1' OPEN ORAT 10 1* 1* /\n/\nTSTEP\n 31 29 /\nWCONHIST\n 'P1' OPEN ORAT 7 1* 1* /\n/\nTSTEP\n 31 /\n"
    read = read_history(write(tmp_path, body))
    assert [(r["date"], r["value"]) for r in read.rows] == [
        ("2020-02-01", 10.0),
        ("2020-03-01", 10.0),
        ("2020-04-01", 7.0),
    ]


def test_a_well_name_with_a_wildcard_reaches_the_wells_it_matches(tmp_path):
    read = read_history(
        write(tmp_path, "WCONHIST\n 'P*' OPEN ORAT 5 1* 1* /\n/\nDATES\n 1 FEB 2020 /\n/\n")
    )
    assert sorted(w for w in {r["well"] for r in read.rows}) == ["P1", "P2"]


# ── what the history imposes ──────────────────────────────────────────────────

MODES = """\
WELSPECS
 'A' G 1 1 1* OIL /
 'B' G 1 1 1* OIL /
 'C' G 1 1 1* OIL /
 'D' G 1 1 1* OIL /
 'E' G 1 1 1* OIL /
 'F' G 1 1 1* OIL /
 'G' G 1 1 1* OIL /
 'J1' G 1 1 1* WATER /
 'J2' G 1 1 1* WATER /
 'J3' G 1 1 1* GAS /
/
WCONHIST
 'A' OPEN ORAT 10 2 3 3* 100 /
 'B' OPEN WRAT 10 2 3 3* 100 /
 'C' OPEN GRAT 10 2 3 3* 100 /
 'D' OPEN BHP 10 2 3 3* 100 /
 'E' OPEN LRAT 10 2 3 3* 100 /
 'F' OPEN RESV 10 2 3 3* 100 /
 'G' OPEN 1* 10 2 3 3* 100 /
/
WCONINJH
 'J1' WATER OPEN 300 250 /
 'J2' WATER OPEN 300 250 6* BHP /
 'J3' GAS OPEN 400 250 6* RATE /
/
DATES
 1 FEB 2020 /
/
"""


def test_controlled_follows_the_control_mode(tmp_path):
    read = read_history(write(tmp_path, MODES))
    assert read.controlled == {
        ("A", "WOPR"),
        ("B", "WWPR"),
        ("C", "WGPR"),
        ("D", "WBHP"),
        ("G", "WOPR"),  # G: ORAT is the default mode
        ("J1", "WWIR"),
        ("J2", "WBHP"),
        ("J3", "WGIR"),
    }
    assert not [
        c for c in read.controlled if c[0] in ("E", "F")
    ]  # a liquid or reservoir rate is no single phase rate


def test_every_measurement_is_still_a_row_whatever_the_mode(tmp_path):
    read = read_history(write(tmp_path, MODES))
    assert at(read, "2020-02-01", "E") == {"WOPR": 10.0, "WWPR": 2.0, "WGPR": 3.0, "WBHP": 100.0}
    assert at(read, "2020-02-01", "J2") == {"WWIR": 300.0, "WBHP": 250.0}


def test_controlled_marks_only_the_imposed_rates(tmp_path):
    read = read_history(write(tmp_path))
    assert read.controlled == {("P1", "WOPR"), ("P2", "WOPR"), ("I1", "WWIR")}
    assert ("P2", "WGPR") not in read.controlled and ("P1", "WBHP") not in read.controlled


# ── where the history ends ────────────────────────────────────────────────────

ENDS = """\
WCONHIST
 'P1' OPEN ORAT 100 20 5000 3* 150 /
 'P2' OPEN ORAT 40 5 1* 3* /
/
WCONINJH
 'I1' WATER OPEN 300 250 /
/
DATES
 1 FEB 2020 /
/
{change}
DATES
 1 MAR 2020 /
/
"""


@pytest.mark.parametrize(
    "change",
    [
        "WCONPROD\n 'P1' OPEN BHP 5* 100 /\n/",
        "WELOPEN\n 'P1' SHUT /\n/",
        "WELOPEN\n 'P1' STOP /\n/",
        "WELOPEN\n 'P*' SHUT /\n/",
    ],
)
def test_a_producers_history_ends_when_the_deck_takes_it_over_or_shuts_it(tmp_path, change):
    read = read_history(write(tmp_path, ENDS.format(change=change)))
    assert {r["date"] for r in read.rows if r["well"] == "P1"} == {"2020-02-01"}
    assert {r["date"] for r in read.rows if r["well"] == "I1"} == {
        "2020-02-01",
        "2020-03-01",
    }  # other wells go on


def test_an_injectors_history_ends_with_a_wconinje(tmp_path):
    read = read_history(
        write(tmp_path, ENDS.format(change="WCONINJE\n 'I1' WATER OPEN RATE 500 1* 400 /\n/"))
    )
    assert {r["date"] for r in read.rows if r["well"] == "I1"} == {"2020-02-01"}


def test_a_welopen_that_opens_the_well_does_not_end_its_history(tmp_path):
    read = read_history(write(tmp_path, ENDS.format(change="WELOPEN\n 'P1' OPEN /\n/")))
    assert {r["date"] for r in read.rows if r["well"] == "P1"} == {"2020-02-01", "2020-03-01"}


def test_a_history_record_that_is_not_open_gives_no_rows(tmp_path):
    body = ENDS.format(
        change="WCONHIST\n 'P1' STOP ORAT 50 1* 1* /\n 'P2' SHUT ORAT 50 1* 1* /\n/"
    )
    read = read_history(write(tmp_path, body))
    assert {r["date"] for r in read.rows if r["well"] in ("P1", "P2")} == {"2020-02-01"}
    assert ("P1", "WOPR") in read.controlled  # imposed while it was open


# ── includes and decks as they are in practice ────────────────────────────────


def test_history_in_an_included_file_is_found(tmp_path):
    (tmp_path / "hist.inc").write_text(BODY)
    path = write(tmp_path, "INCLUDE\n 'hist.inc' /\n")
    assert read_history(path).rows == read_history(write(tmp_path, name="B.DATA")).rows


def test_an_include_the_caller_may_not_read_is_skipped(tmp_path):
    (tmp_path / "hist.inc").write_text(BODY)
    path = write(tmp_path, "INCLUDE\n 'hist.inc' /\n", name="C.DATA")
    assert read_history(path, can_read=lambda p: False).rows == []


NORNE = """\
RUNSPEC
TITLE
 A deck as a history match has it
DIMENS
 4 4 2 /
OIL
WATER
GAS
DISGAS
FIELD
GRIDOPTS
 'YES' 0 /
START
 1 'JAN' 2020 /
GRID
INCLUDE
 'GRID.INC' /
EQUALS
 PORO 0.2 /
 PERMX 100 1 4 1 4 1 2 /
/
COPY
 PERMX PERMY /
/
MULTIPLY
 PERMZ 0.1 /
/
MINPV
 100 /
PROPS
SWL
 0.2 0.2 /
SOLUTION
SCHEDULE
GRUPTREE
 'PROD' 'FIELD' /
/
WELSPECS
 'P1' PROD 1 1 1* OIL /
 'I1' PROD 4 4 1* WATER /
/
WTEST
 'P1' 100 /
/
VFPPROD
 1 2000 'LIQ' 'WCT' 'GOR' 'THP' 'METRIC' 'BHP' /
 10 20 /
 0 /
 1 1 1 1 100 110 /
WCONHIST
 'P1' OPEN ORAT 100 20 5000 3* 150 /
/
WCONINJH
 'I1' WATER OPEN 300 250 /
/
RPTSCHED
 'PRES' 'SWAT' /
RPTRST
 BASIC=2 /
NEXTSTEP
 1 /
TUNING
 /
 /
 /
WRFTPLT
 'P1' 'YES' /
/
ACTIONX
 'SHUT' 10 /
 WWCT 'P1' > 0.9 /
/
 WELOPEN
  'P1' SHUT /
 /
ENDACTIO
DATES
 1 FEB 2020 /
/
NOECHO
WCONHIST
 'P1' OPEN ORAT 90 25 4800 3* 140 /
/
TSTEP
 29 /
"""


def test_a_deck_with_the_keywords_of_a_history_match_is_read(tmp_path):
    (tmp_path / "GRID.INC").write_text("ZCORN\n" + "1.0 2.0 3.0 4.0 5.0\n" * 200_000 + "/\n")
    path = tmp_path / "N.DATA"
    path.write_text(NORNE)
    read = read_history(path)
    assert series(read, "P1", "WOPR") == [("2020-02-01", 100.0), ("2020-03-01", 90.0)]
    assert series(read, "I1", "WWIR") == [("2020-02-01", 300.0), ("2020-03-01", 300.0)]
    assert read.unit_system == "field" and read.controlled == {("P1", "WOPR"), ("I1", "WWIR")}


def test_the_grid_is_not_tokenised(tmp_path, monkeypatch):
    (tmp_path / "GRID.INC").write_text(
        "ZCORN\n" + "1.0 2.0 3.0 4.0 5.0\n" * 200_000 + "/\n"
    )  # 4 MB
    path = tmp_path / "N.DATA"
    path.write_text(NORNE)
    sizes = []
    real = history._tokenize
    monkeypatch.setattr(
        history, "_tokenize", lambda text: (sizes.append(len(text)), real(text))[1]
    )
    read_history(path)
    assert sizes and max(sizes) < 10_000


def test_a_start_in_an_included_file_before_the_schedule_is_found(tmp_path):
    (tmp_path / "RUN.INC").write_text("METRIC\nSTART\n 15 MAR 2019 /\n")
    path = tmp_path / "S.DATA"
    path.write_text(
        "RUNSPEC\nINCLUDE\n 'RUN.INC' /\nSCHEDULE\nWELSPECS\n 'P1' G 1 1 1* OIL /\n/\nWCONHIST\n 'P1' OPEN ORAT 5 1* 1* /\n/\nTSTEP\n 17 /\n"
    )
    read = read_history(path)
    assert read.unit_system == "metric" and series(read, "P1", "WOPR") == [("2019-04-01", 5.0)]


def test_a_schedule_section_in_an_included_file_is_found(tmp_path):
    (tmp_path / "SCH.INC").write_text(
        "SCHEDULE\nWELSPECS\n 'P1' G 1 1 1* OIL /\n/\nWCONHIST\n 'P1' OPEN ORAT 5 1* 1* /\n/\n"
    )
    path = tmp_path / "S.DATA"
    path.write_text("RUNSPEC\nSTART\n 1 JAN 2020 /\nINCLUDE\n 'SCH.INC' /\nTSTEP\n 31 /\n")
    assert series(read_history(path), "P1", "WOPR") == [("2020-02-01", 5.0)]


def test_a_missing_include_in_the_schedule_is_an_error_but_before_it_is_ignored(tmp_path):
    path = tmp_path / "M.DATA"
    path.write_text("RUNSPEC\nINCLUDE\n 'GONE.INC' /\nSCHEDULE\n")
    assert read_history(path).rows == []
    path.write_text("RUNSPEC\nSCHEDULE\nINCLUDE\n 'GONE.INC' /\n")
    with pytest.raises(deck.DeckError, match="GONE.INC"):
        read_history(path)


def test_an_include_loop_is_an_error(tmp_path):
    (tmp_path / "A.INC").write_text("INCLUDE\n 'A.INC' /\n")
    path = tmp_path / "L.DATA"
    path.write_text("SCHEDULE\nINCLUDE\n 'A.INC' /\n")
    with pytest.raises(deck.DeckError, match="loop"):
        read_history(path)


def test_read_keywords_is_the_old_reader_and_still_refuses_history(tmp_path):
    path = write(tmp_path)
    with pytest.raises(deck.DeckError, match="unsupported keyword WCONHIST"):
        deck.read_keywords(path)
    kws = deck.read_keywords(path, also=("WCONHIST", "WCONINJH"))
    assert [k for k, _ in kws].count("WCONHIST") == 2 and [k for k, _ in kws].count(
        "WCONINJH"
    ) == 2


def test_jly_is_july_in_dates_and_start(tmp_path):
    path = tmp_path / "J.DATA"
    path.write_text(
        "RUNSPEC\nMETRIC\nSTART\n 1 JLY 2019 /\nSCHEDULE\nWELSPECS\n 'P1' G 1 1 1* OIL /\n/\n"
        "WCONHIST\n 'P1' OPEN ORAT 5 1* 1* /\n/\nDATES\n 1 AUG 2019 /\n 1 JLY 2020 /\n 1 JULY 2021 /\n/\n"
    )
    assert [r["date"] for r in read_history(path).rows] == [
        "2019-08-01",
        "2020-07-01",
        "2021-07-01",
    ]
    assert deck.MONTHS["JLY"] == 7


def test_the_free_text_after_title_is_not_read_as_keywords(tmp_path):
    path = tmp_path / "T.DATA"
    path.write_text(
        "RUNSPEC\nTITLE\nMETRIC study for START of production\nFIELD\nSTART\n 1 JAN 2019 /\nSCHEDULE\n"
    )
    assert read_history(path).unit_system == "field"


def test_a_deck_with_latin_1_comments_is_read(tmp_path):
    path = tmp_path / "L.DATA"
    path.write_bytes(
        "-- brønn på feltet\nRUNSPEC\nSTART\n 1 JAN 2019 /\nSCHEDULE\nWELSPECS\n 'P1' G 1 1 1* OIL /\n/\n-- Ålesund\n"
        "WCONHIST\n 'P1' OPEN ORAT 5 1* 1* /\n/\nTSTEP\n 31 /\n".encode("latin-1")
    )
    assert [r["value"] for r in read_history(path).rows] == [5.0]
