"""Tests for saving and reloading optimization runs.

A Norne CO2 stage is an hour of simulation, so the store is what stands between
a change of wording in a notebook and re-running the whole thing. Everything it
promises to give back is pinned here.
"""

import numpy as np
import pytest

from runsim.io.store import RunStore
from runsim.io.summary import SummaryData
from runsim.optimize.base import ControlSpec, Evaluation, OptimizationResult


@pytest.fixture
def spec():
    return ControlSpec(
        names=["C-1H", "C-2H"],
        initial=np.array([100.0, 200.0]),
        lower=np.zeros(2),
        upper=np.array([500.0, 500.0]),
        unit="sm3/day",
        total=300.0,
    )


@pytest.fixture
def series():
    return SummaryData(
        np.array([0.0, 365.25, 730.5]),
        {"FGIT": np.array([0.0, 1.0e6, 2.0e6]), "FGPT": np.zeros(3)},
        {"C-1H": {"WGIR": np.array([0.0, 100.0, 100.0])}},
        source="opm-flow",
    )


@pytest.fixture
def problem(spec, series):
    class FakeProblem:
        def __init__(self):
            self.spec = spec
            self.case_options = {"dialect": "opm", "injection_years": 24}
            self.objective_names = ["cash flow", "retained"]
            self.history = [
                Evaluation(
                    index=i,
                    controls=spec.initial + i,
                    value=100.0 + i,
                    ok=True,
                    wall_time=12.0,
                    values={"cash flow": 100.0 + i, "retained": 40.0 + i},
                    summary=series,
                )
                for i in range(3)
            ]
            self.history.append(
                Evaluation(4, spec.initial, float("-inf"), False, 1.0, message="boom")
            )

    return FakeProblem()


@pytest.fixture
def result(spec):
    return OptimizationResult(
        optimizer="pymoo-ga",
        case="norne-co2",
        simulator="opm-flow",
        objective="cash flow",
        best_controls=np.array([150.0, 150.0]),
        best_value=102.0,
        baseline_value=100.0,
        n_evaluations=3,
        wall_time=36.0,
        simulation_time=35.0,
        history=[(0, 100.0), (1, 101.0), (2, 102.0)],
        spec=spec,
        extra={"stage": "(1,0)"},
    )


class TestRoundTrip:
    def test_result_survives(self, tmp_path, result, problem):
        store = RunStore(tmp_path)
        store.save("opm/stage-1-0", result, problem)
        back = store.load("opm/stage-1-0").result

        assert back.optimizer == "pymoo-ga"
        assert back.best_value == pytest.approx(102.0)
        assert back.baseline_value == pytest.approx(100.0)
        assert back.improvement == pytest.approx(0.02)
        assert back.history == [(0, 100.0), (1, 101.0), (2, 102.0)]
        assert back.best_controls == pytest.approx([150.0, 150.0])

    def test_the_control_spec_survives(self, tmp_path, result, problem):
        """Without it a reloaded result cannot be plotted or compared."""
        store = RunStore(tmp_path)
        store.save("run", result, problem)
        spec = store.load("run").result.spec

        assert spec is not None
        assert spec.names == ["C-1H", "C-2H"]
        assert spec.total == pytest.approx(300.0)
        assert spec.upper == pytest.approx([500.0, 500.0])

    def test_a_cap_stays_a_cap(self, tmp_path, result, problem):
        """A spec saved with `total_mode="max"` used to come back as "equal", which scales a
        schedule that sat under the cap up to it."""
        capped = ControlSpec(
            names=["C-1H", "C-2H"],
            initial=np.array([10.0, 20.0]),
            lower=np.zeros(2),
            upper=np.array([500.0, 500.0]),
            total=100.0,
            total_mode="max",
        )
        result.spec = capped
        store = RunStore(tmp_path)
        store.save("capped", result, problem)
        back = store.load("capped").result.spec

        assert back.total_mode == "max"
        assert back.enforce_total(np.array([30.0, 50.0])) == pytest.approx([30.0, 50.0])

    def test_every_candidate_is_recorded(self, tmp_path, result, problem):
        store = RunStore(tmp_path)
        store.save("run", result, problem)
        rows = store.load("run").evaluations

        assert len(rows) == 4  # three good, one failure
        assert rows[0]["x::C-1H"] == pytest.approx(100.0)
        assert rows[0]["obj::cash flow"] == pytest.approx(100.0)
        assert rows[0]["obj::retained"] == pytest.approx(40.0)
        assert rows[-1]["ok"] == 0
        assert "boom" in rows[-1]["message"]

    def test_time_series_come_back(self, tmp_path, result, problem):
        store = RunStore(tmp_path)
        store.save("run", result, problem)
        stored = store.load("run")

        s = stored.summary(0)
        assert s.days == pytest.approx([0.0, 365.25, 730.5])
        assert s.final("FGIT") == pytest.approx(2.0e6)
        assert s.final("WGIR", well="C-1H") == pytest.approx(100.0)
        assert s.source == "opm-flow"

    def test_the_best_evaluation_is_reachable(self, tmp_path, result, problem):
        store = RunStore(tmp_path)
        store.save("run", result, problem)
        assert store.load("run").best_summary().final("FGIT") == pytest.approx(2.0e6)

    def test_a_failed_evaluation_has_no_series(self, tmp_path, result, problem):
        store = RunStore(tmp_path)
        store.save("run", result, problem)
        with pytest.raises(FileNotFoundError, match="No stored summary"):
            store.load("run").summary(4)

    def test_case_options_and_extras_are_kept(self, tmp_path, result, problem):
        """What the run was configured with matters as much as what it found."""
        store = RunStore(tmp_path)
        store.save("run", result, problem, extra={"budget": 25, "stage": "(1,0)"})
        meta = store.load("run").meta

        assert meta["case_options"]["injection_years"] == 24
        assert meta["extra"]["budget"] == 25
        assert meta["case"] == "norne-co2"


class TestLookup:
    def test_has_is_false_before_saving(self, tmp_path):
        assert RunStore(tmp_path).has("nothing") is False

    def test_has_is_true_after(self, tmp_path, result, problem):
        store = RunStore(tmp_path)
        store.save("opm/stage-1-0", result, problem)
        assert store.has("opm/stage-1-0")

    def test_names_lists_nested_runs(self, tmp_path, result, problem):
        store = RunStore(tmp_path)
        store.save("opm/a", result, problem)
        store.save("jutuldarcy/b", result, problem)
        assert store.names() == ["jutuldarcy/b", "opm/a"]

    def test_loading_something_absent_says_what_is_there(self, tmp_path, result, problem):
        store = RunStore(tmp_path)
        store.save("opm/a", result, problem)
        with pytest.raises(FileNotFoundError, match="opm/a"):
            store.load("opm/missing")

    def test_a_run_saved_without_its_problem_still_loads(self, tmp_path, result):
        store = RunStore(tmp_path)
        store.save("bare", result)
        stored = store.load("bare")
        assert stored.result.best_value == pytest.approx(102.0)
        assert stored.evaluations == []


class TestStandaloneSummaries:
    def test_round_trip(self, tmp_path, series):
        """The base case is not the output of a search but still worth keeping."""
        store = RunStore(tmp_path)
        assert not store.has_summary("opm", label="base")
        store.save_summary("opm", series, label="base")
        assert store.has_summary("opm", label="base")

        back = store.load_summary("opm", label="base")
        assert back.final("FGIT") == pytest.approx(2.0e6)
        assert back.days == pytest.approx(series.days)

    def test_missing_summary_is_an_error(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No stored summary"):
            RunStore(tmp_path).load_summary("opm", label="base")


class TestFormatGuard:
    def test_a_future_format_is_refused(self, tmp_path, result, problem):
        """Half-reading a layout we do not understand would produce something
        plausible and wrong."""
        import json

        store = RunStore(tmp_path)
        store.save("run", result, problem)
        meta_path = store.path("run") / "meta.json"
        meta = json.loads(meta_path.read_text())
        meta["format"] = 999
        meta_path.write_text(json.dumps(meta))

        with pytest.raises(ValueError, match="format 999"):
            store.load("run")
