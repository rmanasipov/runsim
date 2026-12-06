"""Recording optimization runs to MLflow.

None of this is machine learning, but the shape of the problem is the same one
MLflow was built for: many runs of an expensive function, each with settings
worth recording, numbers worth comparing, and files worth keeping. A reservoir
optimization stage is a run; its bounds and budgets are parameters; its
objective trajectory is a metric series; its decks and figures are artifacts.

The mapping used here:

=================  =========================================================
MLflow concept     What it holds
=================  =========================================================
experiment         one case and simulator, e.g. ``norne-co2/opm-flow``
run                one optimization stage, or one forward simulation
params             control-space size, bounds, fixed total, case options,
                   optimizer settings -- everything needed to repeat it
metrics            the objective per iteration, plus the physical outcome:
                   CO2 injected, retained, recycled, retention efficiency,
                   brine produced, peak pressure
artifacts          ``result.json``, ``evaluations.csv``, figures, the deck
tags               simulator, optimizer, case, refinement stage
=================  =========================================================

MLflow is optional. Without it every call here is a no-op that reports itself
once, so a notebook needs no branching::

    tracker = Tracker("norne-co2/opm-flow")        # inert if mlflow is absent
    with tracker.run("two groups", params={"variables": 2}):
        result = make_optimizer("pymoo").solve(problem)
        tracker.log_result(result, problem)
        tracker.log_physics(problem.best().run.summary(), objective)

Install with ``pip install mlflow``; browse with ``mlflow ui`` in the directory
holding ``mlruns``.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from runsim.io.summary import SummaryData
    from runsim.optimize.base import OptimizationProblem, OptimizationResult

__all__ = ["Tracker", "mlflow_available", "physics_metrics"]

#: Said once, not once per call, so a notebook without mlflow stays readable.
_WARNED = False


def mlflow_available() -> bool:
    """True when MLflow can be imported."""
    try:
        import mlflow  # noqa: F401, PLC0415
    except ImportError:
        return False
    return True


def physics_metrics(summary: SummaryData, *, surface_density: float = 1.8434) -> dict[str, float]:
    """What a CO2 storage run is judged on, as flat numbers.

    Kept separate from the objective so a run can be compared on physics even
    when two studies price it differently.

    Args:
        summary: A finished CO2 storage run.
        surface_density: kg/sm3, for turning volumes into tonnes.
    """
    from runsim.optimize.objectives import brine_total  # noqa: PLC0415

    metrics: dict[str, float] = {}
    injected = summary.get("FGIT")
    produced = summary.get("FGPT")
    if injected is not None:
        injected_t = float(injected[-1]) * surface_density / 1000.0
        produced_t = (
            float(produced[-1]) * surface_density / 1000.0 if produced is not None else 0.0
        )
        metrics["co2_injected_Mt"] = injected_t / 1e6
        metrics["co2_recycled_Mt"] = produced_t / 1e6
        metrics["co2_retained_Mt"] = (injected_t - produced_t) / 1e6
        if injected_t > 0:
            metrics["retention_pct"] = 100.0 * (1.0 - produced_t / injected_t)

    brine = brine_total(summary).sum()
    if brine:
        metrics["brine_produced_Mm3"] = float(brine) / 1e6

    pressure = summary.get("FPR")
    if pressure is not None:
        metrics["peak_pressure_bar"] = float(np.max(pressure))
        metrics["final_pressure_bar"] = float(pressure[-1])

    # Trapping split, when the simulator reports it. OPM does; JutulDarcy does not.
    with contextlib.suppress(Exception):
        from runsim.viz.storage import trapping_inventory  # noqa: PLC0415

        inventory = trapping_inventory(summary)
        total = float(inventory["total"][-1])
        if total > 0:
            for mechanism in ("mobile free gas", "residually trapped", "dissolved in brine"):
                key = mechanism.replace(" ", "_")
                metrics[f"{key}_Mt"] = float(inventory[mechanism][-1]) / 1e6
                metrics[f"{key}_pct"] = 100.0 * float(inventory[mechanism][-1]) / total
    return metrics


class Tracker:
    """Records runs to MLflow, or does nothing when it is not installed.

    Args:
        experiment: Experiment name. One per case-and-simulator reads best --
            runs inside it are then directly comparable.
        tracking_uri: Where MLflow writes. Defaults to a SQLite file under the
            runsim output root, so nothing leaves the machine unless asked.
            MLflow 3 refuses the old ``./mlruns`` file store outright -- "in
            maintenance mode and will not receive further updates" -- so a
            directory passed here becomes ``sqlite:///<dir>/mlflow.db`` rather
            than a file store. Pass a full URI to point somewhere else.
        artifact_location: Where figures and decks are copied. Defaults to an
            ``artifacts`` directory beside the database.
        enabled: Set ``False`` to turn tracking off without changing any calls.
    """

    def __init__(
        self,
        experiment: str,
        *,
        tracking_uri: str | Path | None = None,
        artifact_location: str | Path | None = None,
        enabled: bool = True,
    ):
        global _WARNED
        self.experiment = experiment
        self.enabled = enabled and mlflow_available()
        self._mlflow: Any = None

        if enabled and not self.enabled and not _WARNED:
            _WARNED = True
            print(
                "[runsim] mlflow is not installed; tracking calls will do nothing. "
                "`pip install mlflow` to record runs."
            )
        if not self.enabled:
            return

        import mlflow  # noqa: PLC0415

        if tracking_uri is None:
            from runsim.config import default_output_dir  # noqa: PLC0415

            tracking_uri = default_output_dir() / "mlflow"

        uri = str(tracking_uri)
        if not uri.startswith(
            ("http://", "https://", "sqlite:", "postgresql:", "mysql:", "databricks")
        ):
            # A bare directory means "keep it here", which in MLflow 3 has to be
            # a database rather than the retired file store.
            folder = Path(uri).expanduser().resolve()
            folder.mkdir(parents=True, exist_ok=True)
            uri = f"sqlite:///{folder / 'mlflow.db'}"
            artifact_location = artifact_location or folder / "artifacts"

        mlflow.set_tracking_uri(uri)
        self._mlflow = mlflow
        self.tracking_uri = uri
        self.artifact_location = str(artifact_location) if artifact_location else None

        # set_experiment cannot set an artifact location on an experiment that
        # does not exist yet, so create it explicitly the first time.
        existing = mlflow.get_experiment_by_name(experiment)
        if existing is None and self.artifact_location:
            Path(self.artifact_location).mkdir(parents=True, exist_ok=True)
            mlflow.create_experiment(experiment, artifact_location=self.artifact_location)
        mlflow.set_experiment(experiment)

    # ── Lifecycle ────────────────────────────────────────────────────────

    @contextlib.contextmanager
    def run(
        self,
        name: str,
        *,
        params: dict[str, Any] | None = None,
        tags: dict[str, str] | None = None,
    ):
        """Open an MLflow run, or yield ``None`` when tracking is off."""
        if not self.enabled:
            yield None
            return
        with self._mlflow.start_run(run_name=name) as active:
            if tags:
                self._mlflow.set_tags({k: str(v) for k, v in tags.items()})
            if params:
                self.log_params(params)
            yield active

    # ── Logging ──────────────────────────────────────────────────────────

    def log_params(self, params: dict[str, Any]) -> None:
        """Record settings. Values are stringified, as MLflow requires."""
        if not self.enabled:
            return
        self._mlflow.log_params({k: _short(v) for k, v in params.items()})

    def log_metrics(self, metrics: dict[str, float], *, step: int | None = None) -> None:
        """Record numbers, dropping any that are not finite."""
        if not self.enabled:
            return
        clean = {
            _key(k): float(v)
            for k, v in metrics.items()
            if isinstance(v, int | float | np.integer | np.floating) and np.isfinite(v)
        }
        if clean:
            self._mlflow.log_metrics(clean, step=step)

    def log_artifact(self, path: str | Path, *, folder: str | None = None) -> None:
        """Attach a file -- a deck, a figure, a stored result."""
        if not self.enabled:
            return
        path = Path(path)
        if path.is_dir():
            self._mlflow.log_artifacts(str(path), artifact_path=folder)
        elif path.is_file():
            self._mlflow.log_artifact(str(path), artifact_path=folder)

    def log_figure(self, figure: Any, name: str) -> None:
        """Attach a matplotlib figure without writing it to the project."""
        if not self.enabled:
            return
        self._mlflow.log_figure(figure, name)

    def log_result(
        self,
        result: OptimizationResult,
        problem: OptimizationProblem | None = None,
        *,
        store_path: str | Path | None = None,
    ) -> None:
        """Record a finished optimization: its settings, trajectory and outcome.

        Args:
            result: What the optimizer returned.
            problem: Supplies the control spec and case options.
            store_path: A :class:`~runsim.io.store.RunStore` directory to attach
                wholesale, so the run can be reconstructed from MLflow alone.
        """
        if not self.enabled:
            return

        spec = result.spec
        params: dict[str, Any] = {
            "optimizer": result.optimizer,
            "case": result.case,
            "simulator": result.simulator,
            "objective": result.objective,
        }
        if spec is not None:
            params |= {
                "n_controls": spec.size,
                "fixed_total": spec.total,
                "rate_min": float(np.min(spec.lower)),
                "rate_max": float(np.max(spec.upper)),
                "n_periods": len(spec.groups) if spec.groups else 1,
            }
        if problem is not None:
            params |= {f"case.{k}": v for k, v in problem.case_options.items()}
        self.log_params(params)

        # The trajectory as a metric series, so MLflow plots convergence.
        for step, value in result.history:
            self.log_metrics({"objective": value}, step=int(step))

        self.log_metrics(
            {
                "best": result.best_value,
                "baseline": result.baseline_value,
                "gain_absolute": result.best_value - result.baseline_value,
                "gain_pct": 100.0 * result.improvement,
                "n_evaluations": result.n_evaluations,
                "wall_time_s": result.wall_time,
                "simulation_time_s": result.simulation_time,
            }
        )

        if spec is not None:
            self.log_metrics(
                {
                    f"control::{n}": v
                    for n, v in zip(spec.names, result.best_controls, strict=False)
                }
            )
        if store_path:
            self.log_artifact(store_path, folder="run")

    def log_physics(self, summary: SummaryData, *, prefix: str = "", **kwargs: Any) -> None:
        """Record what the reservoir actually did -- see :func:`physics_metrics`."""
        metrics = physics_metrics(summary, **kwargs)
        self.log_metrics({f"{prefix}{k}": v for k, v in metrics.items()})

    def __repr__(self) -> str:
        state = f"-> {getattr(self, 'tracking_uri', '?')}" if self.enabled else "(disabled)"
        return f"Tracker({self.experiment!r} {state})"


def _key(name: str) -> str:
    """MLflow metric names allow a limited character set."""
    return "".join(c if (c.isalnum() or c in "_-./ ") else "_" for c in name)


def _short(value: Any) -> str:
    """Parameters are strings in MLflow, and long ones are truncated anyway."""
    text = str(value)
    return text if len(text) <= 250 else text[:247] + "..."
