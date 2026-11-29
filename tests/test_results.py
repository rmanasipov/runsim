"""Tests for the simulator-independent result layer."""

from pathlib import Path

import numpy as np
import pytest

from runsim.io.results import RunResult, compare_series, results_table
from runsim.io.summary import SummaryData


def make_summary(days, field=None, wells=None, source="test"):
    return SummaryData(np.asarray(days, float), field or {}, wells or {}, source=source)


def make_result(case="c", simulator="opm-flow", ok=True, wall=1.0, summary=None, **kwargs):
    return RunResult(
        case=case,
        simulator=simulator,
        ok=ok,
        wall_time=wall,
        deck=Path("/tmp/DECK.DATA"),
        output_dir=Path("/tmp/out"),
        _summary=summary,
        **kwargs,
    )


class TestSummaryData:
    def test_keywords_are_upper_cased(self):
        summary = make_summary([0, 1], field={"fopr": [1.0, 2.0]})
        assert summary.get("FOPR") is not None
        assert summary.get("fopr") is not None

    def test_get_returns_none_for_missing(self):
        assert make_summary([0, 1]).get("FOPR") is None

    def test_require_raises_for_missing(self):
        with pytest.raises(KeyError, match="FOPR"):
            make_summary([0, 1]).require("FOPR")

    def test_well_series(self):
        summary = make_summary([0, 1], wells={"P1": {"WOPR": [3.0, 4.0]}})
        assert summary.well_names == ["P1"]
        assert summary.get("WOPR", well="P1")[1] == 4.0

    def test_at_days_interpolates(self):
        summary = make_summary([0, 10], field={"FOPR": [0.0, 100.0]})
        np.testing.assert_allclose(summary.at_days("FOPR", [0, 5, 10]), [0.0, 50.0, 100.0])

    def test_from_jutuldarcy_recomputes_totals(self):
        # JutulDarcy 0.3.x inflates cumulative keys by 86400 (rates converted to
        # per-day, dt left in seconds). The adapter rebuilds them from the rate.
        raw = {
            "DAYS": [10.0, 20.0],
            "FIELD": {"FGIR": [100.0, 100.0], "FGIT": [8.64e7, 1.728e8]},
            "WELLS": {},
        }
        summary = SummaryData.from_jutuldarcy(raw)
        np.testing.assert_allclose(summary.get("FGIT"), [1000.0, 2000.0])

    def test_from_jutuldarcy_leaves_rates_alone(self):
        raw = {"DAYS": [1.0], "FIELD": {"FGIR": [5.0]}, "WELLS": {}}
        assert SummaryData.from_jutuldarcy(raw).get("FGIR")[0] == 5.0

    def test_totals_without_a_rate_are_untouched(self):
        raw = {"DAYS": [1.0], "FIELD": {"FGIT": [42.0]}, "WELLS": {}}
        assert SummaryData.from_jutuldarcy(raw).get("FGIT")[0] == 42.0


class TestRunResult:
    def test_summary_without_loader_raises(self):
        with pytest.raises(RuntimeError):
            make_result().summary()

    def test_loader_is_called_once(self):
        calls = []

        def loader():
            calls.append(1)
            return make_summary([0.0])

        result = make_result()
        result._loader = loader
        result.summary()
        result.summary()
        assert len(calls) == 1

    def test_as_row(self):
        row = make_result(wall=1.234, solver_time=1.0, n_cells=99).as_row()
        assert row == {
            "case": "c",
            "simulator": "opm-flow",
            "ok": True,
            "wall_time_s": 1.23,
            "solver_time_s": 1.0,
            "cells": 99,
            "message": "",
        }


class TestCompareSeries:
    def test_resamples_onto_common_axis(self):
        a = make_result(
            simulator="opm-flow", summary=make_summary([0, 5, 10], {"FOPR": [0, 5, 10]})
        )
        b = make_result(simulator="jutuldarcy", summary=make_summary([0, 10], {"FOPR": [0, 10]}))

        days, series = compare_series([a, b], "FOPR")
        assert set(series) == {"opm-flow", "jutuldarcy"}
        np.testing.assert_allclose(series["opm-flow"], series["jutuldarcy"])
        assert days[-1] == 10.0

    def test_skips_failed_runs(self):
        good = make_result(summary=make_summary([0, 1], {"FOPR": [1, 2]}))
        bad = make_result(simulator="jutuldarcy", ok=False)
        _, series = compare_series([good, bad], "FOPR")
        assert list(series) == ["opm-flow"]

    def test_skips_missing_keyword(self):
        run = make_result(summary=make_summary([0, 1], {"FOPR": [1, 2]}))
        _, series = compare_series([run], "FWPR")
        assert series == {}

    def test_no_usable_runs(self):
        days, series = compare_series([make_result(ok=False)], "FOPR")
        assert len(days) == 0 and series == {}


class TestResultsTable:
    def test_empty(self):
        assert results_table([]) == "(no runs)"

    def test_reports_ratio_between_simulators(self):
        runs = [
            make_result(simulator="opm-flow", wall=10.0),
            make_result(simulator="jutuldarcy", wall=20.0),
        ]
        text = results_table(runs)
        assert "opm-flow" in text and "jutuldarcy" in text
        assert "2.00x" in text

    def test_marks_failures(self):
        text = results_table([make_result(ok=False, wall=1.0)])
        assert "FAILED" in text
