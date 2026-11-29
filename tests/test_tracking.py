"""Tests for MLflow tracking.

The tracker has to be inert without MLflow -- a notebook should not need to
branch on whether it happens to be installed -- and the physics metrics have to
mean the same thing whichever simulator produced the run.
"""

import numpy as np
import pytest

from runsim.io.summary import SummaryData
from runsim.tracking import Tracker, mlflow_available, physics_metrics

needs_mlflow = pytest.mark.skipif(not mlflow_available(), reason="mlflow not installed")


def co2_summary(**overrides):
    days = np.array([0.0, 365.25, 730.5])
    field = {
        "FGIT": np.array([0.0, 1.0e9, 2.0e9]),
        "FGPT": np.array([0.0, 1.0e8, 2.0e8]),
        "FWPT": np.array([0.0, 1.0e6, 2.0e6]),
        "FPR": np.array([273.0, 260.0, 250.0]),
    }
    field.update({k: np.asarray(v, dtype=float) for k, v in overrides.items()})
    return SummaryData(days, field, {}, source="opm-flow")


class TestPhysicsMetrics:
    def test_masses_use_the_given_surface_density(self):
        metrics = physics_metrics(co2_summary(), surface_density=1.8434)
        assert metrics["co2_injected_Mt"] == pytest.approx(2.0e9 * 1.8434 / 1000 / 1e6)

    def test_retained_is_injected_minus_recycled(self):
        metrics = physics_metrics(co2_summary())
        assert metrics["co2_retained_Mt"] == pytest.approx(
            metrics["co2_injected_Mt"] - metrics["co2_recycled_Mt"]
        )

    def test_retention_is_a_percentage(self):
        metrics = physics_metrics(co2_summary())
        assert metrics["retention_pct"] == pytest.approx(90.0)

    def test_pressure_records_the_peak_not_just_the_end(self):
        """Peak pressure is what the fracture limit is judged against."""
        metrics = physics_metrics(co2_summary())
        assert metrics["peak_pressure_bar"] == pytest.approx(273.0)
        assert metrics["final_pressure_bar"] == pytest.approx(250.0)

    def test_brine_follows_whichever_phase_carries_it(self):
        """JutulDarcy reports brine as liquid and leaves FWPT at zero."""
        opm = physics_metrics(co2_summary())
        jutul = physics_metrics(
            co2_summary(FWPT=np.zeros(3), FOPT=[0.0, 1.0e6, 2.0e6], FLPT=[0.0, 1.0e6, 2.0e6])
        )
        assert opm["brine_produced_Mm3"] == pytest.approx(jutul["brine_produced_Mm3"])

    def test_trapping_split_appears_when_the_simulator_reports_it(self):
        metrics = physics_metrics(
            co2_summary(
                FGMIP=[0.0, 5.0e8, 1.0e9],
                FGMGP=[0.0, 3.0e8, 6.0e8],
                FGMDS=[0.0, 2.0e8, 4.0e8],
                FGMMO=[0.0, 1.0e8, 2.0e8],
            )
        )
        assert metrics["dissolved_in_brine_pct"] == pytest.approx(40.0)
        assert metrics["mobile_free_gas_pct"] == pytest.approx(20.0)
        assert metrics["residually_trapped_pct"] == pytest.approx(40.0)

    def test_no_trapping_split_when_it_is_not_reported(self):
        """JutulDarcy writes none of the mass keywords; that is not an error."""
        metrics = physics_metrics(co2_summary())
        assert not any(k.startswith("mobile_free_gas") for k in metrics)
        assert "co2_injected_Mt" in metrics

    def test_a_run_with_no_gas_at_all_returns_what_it_can(self):
        summary = SummaryData(np.array([0.0, 1.0]), {"FPR": np.array([200.0, 190.0])}, {})
        metrics = physics_metrics(summary)
        assert metrics == {"peak_pressure_bar": 200.0, "final_pressure_bar": 190.0}


class TestInertWithoutMlflow:
    def test_calls_are_no_ops_when_disabled(self, tmp_path):
        """A notebook should not have to branch on whether tracking is on."""
        tracker = Tracker("test", tracking_uri=tmp_path, enabled=False)
        assert tracker.enabled is False

        tracker.log_params({"a": 1})
        tracker.log_metrics({"b": 2.0})
        tracker.log_artifact(tmp_path)
        with tracker.run("nothing") as run:
            assert run is None

    def test_repr_says_it_is_off(self, tmp_path):
        assert "disabled" in repr(Tracker("test", tracking_uri=tmp_path, enabled=False))


@needs_mlflow
class TestMlflowBackend:
    def test_a_bare_directory_becomes_a_sqlite_database(self, tmp_path):
        """MLflow 3 refuses the old ./mlruns file store outright."""
        tracker = Tracker("runsim-test-sqlite", tracking_uri=tmp_path)
        assert tracker.tracking_uri.startswith("sqlite:///")
        assert tracker.enabled

    def test_metrics_and_params_land(self, tmp_path):
        import mlflow

        tracker = Tracker("runsim-test-logging", tracking_uri=tmp_path)
        with tracker.run("one", params={"alpha": 3}, tags={"stage": "(1,0)"}):
            tracker.log_metrics({"objective": 1.0}, step=0)
            tracker.log_metrics({"objective": 2.0}, step=1)
            tracker.log_physics(co2_summary())

        mlflow.set_tracking_uri(tracker.tracking_uri)
        runs = mlflow.search_runs(experiment_names=["runsim-test-logging"])
        assert len(runs) == 1
        row = runs.iloc[0]
        assert row["params.alpha"] == "3"
        assert row["tags.stage"] == "(1,0)"
        assert row["metrics.objective"] == pytest.approx(2.0)  # last step wins
        assert row["metrics.retention_pct"] == pytest.approx(90.0)

    def test_non_finite_metrics_are_dropped(self, tmp_path):
        """An -inf objective from a failed candidate would otherwise break the
        run, and a NaN would poison every chart it appears in."""
        import mlflow

        tracker = Tracker("runsim-test-nonfinite", tracking_uri=tmp_path)
        with tracker.run("one"):
            tracker.log_metrics({"good": 1.0, "inf": float("-inf"), "nan": float("nan")})

        mlflow.set_tracking_uri(tracker.tracking_uri)
        row = mlflow.search_runs(experiment_names=["runsim-test-nonfinite"]).iloc[0]
        assert row["metrics.good"] == pytest.approx(1.0)
        assert "metrics.inf" not in row.index
        assert "metrics.nan" not in row.index
