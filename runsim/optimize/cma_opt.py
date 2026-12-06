"""CMA-ES through the ``cma`` package (``pip install runsim[cma]``), asking a whole population each
round."""

from __future__ import annotations

from typing import Any

import numpy as np

from runsim.optimize.asktell import AskTellEngine, AskTellOptimizer

__all__ = ["CmaOptimizer"]


class _Engine:
    def __init__(
        self,
        cma: Any,
        x0: np.ndarray,
        batch: int,
        seed: int | None,
        sigma0: float,
        options: dict[str, Any],
    ):
        # CMA-ES needs a real population to adapt its covariance; asking fewer than its default
        # would stall it.
        self.batch = max(batch, 4 + int(3 * np.log(max(len(x0), 1))))
        opts = {"bounds": [0.0, 1.0], "popsize": self.batch, "verbose": -9, **options}
        if seed is not None:
            opts["seed"] = int(seed) + 1  # cma reads 0 as "pick one at random"
        self.es = cma.CMAEvolutionStrategy([float(v) for v in x0], sigma0, opts)
        self._asked: list[Any] = []

    def ask(self, n: int) -> list[np.ndarray]:
        self._asked = list(self.es.ask(number=n))
        return [np.asarray(x, dtype=float) for x in self._asked]

    def tell(self, xs: list[np.ndarray], scores: list[float | None]) -> None:
        losses = [-s if s is not None else 1e30 for s in scores]
        try:
            self.es.tell(self._asked, losses)
        except Exception:  # noqa: BLE001 -- a short last round (the budget ran out) is not worth failing the search over
            pass


class CmaOptimizer(AskTellOptimizer):
    """CMA-ES. ``batch_size`` is raised to CMA's own default population if smaller. ``sigma0`` is
    the first step as a fraction of the box."""

    name = "cma-es"

    def __init__(
        self,
        *,
        max_evaluations: int = 100,
        batch_size: int = 1,
        seed: int | None = None,
        sigma0: float = 0.25,
        options: dict[str, Any] | None = None,
    ):
        try:
            import cma  # noqa: F401, PLC0415 -- lazily imported: optional dependency
        except ImportError:
            raise ImportError("CMA-ES needs the cma package: pip install runsim[cma]") from None
        super().__init__(max_evaluations=max_evaluations, batch_size=batch_size, seed=seed)
        self.sigma0 = sigma0
        self.options = dict(options or {})

    def _engine(self, dim: int, x0_unit: np.ndarray) -> AskTellEngine:
        import cma  # noqa: PLC0415

        return _Engine(cma, x0_unit, self.batch_size, self.seed, self.sigma0, self.options)
