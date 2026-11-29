"""Nevergrad's optimizers (``pip install runsim[nevergrad]``): its own ``CMA`` by default, or any
name in its registry.

``NGOpt`` (which picks a method for the problem) is not the default: with numpy 2.5 and nevergrad
1.0.12 it fails on the batches this loop asks for (``TypeError`` inside its metamodel), and when
asked for one candidate at a time it runs a method in a helper thread. It stays selectable."""

from __future__ import annotations

from typing import Any

import numpy as np

from runsim.optimize.asktell import AskTellEngine, AskTellOptimizer

__all__ = ["NevergradOptimizer"]


class _Engine:
    def __init__(
        self, ng: Any, x0: np.ndarray, batch: int, seed: int | None, budget: int, name: str
    ):
        self.batch = batch
        parametrization = ng.p.Array(init=[float(v) for v in x0]).set_bounds(0.0, 1.0)
        if seed is not None:
            parametrization.random_state.seed(int(seed))
        self.opt = ng.optimizers.registry[name](
            parametrization=parametrization, budget=budget, num_workers=batch
        )
        self._asked: list[Any] = []

    def ask(self, n: int) -> list[np.ndarray]:
        self._asked = [self.opt.ask() for _ in range(n)]
        return [np.asarray(c.value, dtype=float) for c in self._asked]

    def tell(self, xs: list[np.ndarray], scores: list[float | None]) -> None:
        for candidate, score in zip(self._asked, scores, strict=True):
            self.opt.tell(candidate, -score if score is not None else 1e30)

    def close(self) -> None:
        # Optimizers recast from scipy run in a helper thread that waits for results; left alone it
        # keeps the process from exiting.
        thread = getattr(self.opt, "_messaging_thread", None)
        if thread is not None:
            thread.stop()


class NevergradOptimizer(AskTellOptimizer):
    name = "nevergrad"

    def __init__(
        self,
        *,
        max_evaluations: int = 100,
        batch_size: int = 1,
        seed: int | None = None,
        optimizer: str = "CMA",
    ):
        try:
            import nevergrad as ng  # noqa: PLC0415 -- lazily imported: optional dependency
        except ImportError:
            raise ImportError(
                "nevergrad is not installed: pip install runsim[nevergrad]"
            ) from None
        if optimizer not in ng.optimizers.registry:
            raise ValueError(f"unknown nevergrad optimizer {optimizer!r}")
        super().__init__(max_evaluations=max_evaluations, batch_size=batch_size, seed=seed)
        self.optimizer = optimizer

    def _engine(self, dim: int, x0_unit: np.ndarray) -> AskTellEngine:
        import nevergrad as ng  # noqa: PLC0415

        return _Engine(
            ng, x0_unit, self.batch_size, self.seed, self.max_evaluations, self.optimizer
        )
