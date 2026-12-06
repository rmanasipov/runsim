"""Observed data: dated rows of measured quantities per well, loaded from long or wide tables, as
series in days since the run's start."""

import datetime as dt
import sys

import numpy as np
import pytest

from runsim.optimize.observed import ObservedData, ObservedRow

START = dt.date(2000, 1, 1)


def test_long_csv_loads_with_a_header_mapping(tmp_path):
    f = tmp_path / "h.csv"
    f.write_text(
        "When,Well Name,Kind,Reading\n2000-01-11,P1,WOPR,100\n2000-01-21,P1,WOPR,90\n"
        "2000-01-11,P1,WBHP,250\n"
    )
    data = ObservedData.from_csv(
        f, mapping={"When": "date", "Well Name": "well", "Kind": "quantity", "Reading": "value"}
    )
    assert sorted(data.quantities) == ["WBHP", "WOPR"]
    days, values, sigmas = data.series("WOPR", "P1", START)
    assert list(days) == [10.0, 20.0] and list(values) == [100.0, 90.0] and sigmas is None


def test_wide_csv_loads_one_series_per_quantity_column(tmp_path):
    f = tmp_path / "w.csv"
    f.write_text(
        "date,well,WOPR,WBHP\n2000-01-11,P1,100,250\n2000-01-21,P1,90,\n2000-01-11,P2,50,260\n"
    )
    data = ObservedData.from_csv(f, quantity_columns=["WOPR", "WBHP"])
    assert data.wells("WOPR") == ["P1", "P2"]
    assert data.wells("WBHP") == ["P1", "P2"]
    days, values, _ = data.series("WBHP", "P1", START)
    assert list(days) == [10.0] and list(values) == [
        250.0
    ]  # the empty cell is dropped, not read as zero
    assert data.dropped == 1


def test_series_is_sorted_deduplicated_and_in_days_since_start():
    rows = [
        ObservedRow(dt.date(2000, 1, 21), "P1", "WOPR", 80.0),
        ObservedRow(dt.date(2000, 1, 11), "P1", "WOPR", 100.0),
        ObservedRow(dt.date(2000, 1, 11), "P1", "WOPR", 120.0),  # a duplicate date: averaged
    ]
    days, values, _ = ObservedData.from_rows(rows).series("WOPR", "P1", START)
    assert list(days) == [10.0, 20.0] and list(values) == [110.0, 80.0]


def test_sigmas_are_returned_when_rows_carry_them():
    rows = [
        ObservedRow(dt.date(2000, 1, 11), "P1", "WBHP", 250.0, 5.0),
        ObservedRow(dt.date(2000, 1, 21), "P1", "WBHP", 240.0),
    ]
    _, _, sigmas = ObservedData.from_rows(rows).series("WBHP", "P1", START)
    assert sigmas[0] == 5.0 and np.isnan(sigmas[1])


def test_rows_with_nan_are_dropped_and_counted():
    rows = [
        ObservedRow(dt.date(2000, 1, 11), "P1", "WOPR", float("nan")),
        ObservedRow(dt.date(2000, 1, 21), "P1", "WOPR", 90.0),
    ]
    data = ObservedData.from_rows(rows)
    assert data.dropped == 1
    assert len(data.series("WOPR", "P1", START)[0]) == 1


def test_an_unknown_well_or_quantity_gives_an_empty_series_not_an_error():
    data = ObservedData.from_rows([ObservedRow(dt.date(2000, 1, 11), "P1", "WOPR", 1.0)])
    for q, w in (("WOPR", "P9"), ("WWPR", "P1")):
        days, values, sigmas = data.series(q, w, START)
        assert len(days) == 0 and len(values) == 0 and sigmas is None


def test_field_level_rows_use_the_well_name_FIELD():
    data = ObservedData.from_rows([ObservedRow(dt.date(2000, 1, 11), "FIELD", "FPR", 300.0)])
    assert data.wells("FPR") == ["FIELD"]


def test_excel_without_openpyxl_names_the_extra(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "openpyxl", None)
    f = tmp_path / "h.xlsx"
    f.write_bytes(b"not really")
    with pytest.raises(ImportError, match="runsim\\[excel\\]"):
        ObservedData.from_csv(f, quantity_columns=["WOPR"])


def test_excel_reads_cached_values_and_dates(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["date", "well", "WOPR"])
    ws.append([dt.date(2000, 1, 11), "P1", 100])
    ws.append([dt.datetime(2000, 1, 21, 12, 0), "P1", 90])
    f = tmp_path / "h.xlsx"
    wb.save(f)
    days, values, _ = ObservedData.from_csv(f, quantity_columns=["WOPR"]).series(
        "WOPR", "P1", START
    )
    assert list(days) == [10.0, 20.0] and list(values) == [100.0, 90.0]


def test_round_trip_through_a_dict():
    rows = [
        ObservedRow(dt.date(2000, 1, 11), "P1", "WOPR", 100.0, 3.0),
        ObservedRow(dt.date(2000, 1, 21), "P1", "WOPR", 90.0),
    ]
    data = ObservedData.from_rows(rows)
    again = ObservedData.from_dict(data.to_dict())
    assert again.to_dict() == data.to_dict() and again.series("WOPR", "P1", START)[1].tolist() == [
        100.0,
        90.0,
    ]


def test_unparseable_dates_are_an_error_naming_the_row(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("date,well,WOPR\nnot-a-date,P1,5\n")
    with pytest.raises(ValueError, match="row 2"):
        ObservedData.from_csv(f, quantity_columns=["WOPR"])
