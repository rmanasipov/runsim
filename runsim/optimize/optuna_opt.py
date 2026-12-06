"""Optuna samplers (``pip install runsim[optuna]``): ``tpe`` (a Bayesian-style sampler, good with
few evaluations) and ``cmaes``."""

from __future__ import annotations

from typing import Any

import numpy as np

from runsim.optimize.asktell import AskTellEngine, AskTellOptimizer

__all__ = ["OptunaOptimizer"]


class _Engine:
    def __init__(self, optuna: Any, x0: np.ndarray, batch: int, seed: int | None, sampler: str):
        self.batch = batch
        self.optuna = optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        if sampler == "cmaes":
            chosen = optuna.samplers.CmaEsSampler(
                seed=seed, x0={f"x{i}": float(v) for i, v in enumerate(x0)}, sigma0=0.25
            )
        else:
            chosen = optuna.samplers.TPESampler(seed=seed)
        self.study = optuna.create_study(direction="maximize", sampler=chosen)
        self.dim = len(x0)
        self._trials: list[Any] = []

    def ask(self, n: int) -> list[np.ndarray]:
        self._trials = [self.study.ask() for _ in range(n)]
        return [
            np.array([t.suggest_float(f"x{i}", 0.0, 1.0) for i in range(self.dim)])
            for t in self._trials
        ]

    def tell(self, xs: list[np.ndarray], scores: list[float | None]) -> None:
        for trial, score in zip(self._trials, scores, strict=True):
            if score is None:
                self.study.tell(trial, state=self.optuna.trial.TrialState.FAIL)
            else:
                self.study.tell(trial, float(score))


class OptunaOptimizer(AskTellOptimizer):
    def __init__(
        self,
        sampler: str = "tpe",
        *,
        max_evaluations: int = 100,
        batch_size: int = 1,
        seed: int | None = None,
    ):
        if sampler not in ("tpe", "cmaes"):
            raise ValueError(f"unknown optuna sampler {sampler!r}; use 'tpe' or 'cmaes'")
        try:
            import optuna  # noqa: F401, PLC0415 -- lazily imported: optional dependency

            if sampler == "cmaes":
                import cmaes  # noqa: F401, PLC0415
        except ImportError:
            raise ImportError("optuna is not installed: pip install runsim[optuna]") from None
        super().__init__(max_evaluations=max_evaluations, batch_size=batch_size, seed=seed)
        self.sampler = sampler
        self.name = f"optuna-{sampler}"

    def _engine(self, dim: int, x0_unit: np.ndarray) -> AskTellEngine:
        import optuna  # noqa: PLC0415

        return _Engine(optuna, x0_unit, self.batch_size, self.seed, self.sampler)
