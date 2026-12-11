"""What a benchmark case has to provide.

A case owns everything model-specific: where its data lives, how to assemble a
deck from it, which wells and periods may be tuned, and how a control vector
turns back into a deck. Nothing else in ``runsim`` knows that Egg has four
producers or that Johansen stores CO2.

Two methods carry the weight:

``prepare()``
    Build the base-case deck. Used for a plain run.

``apply_controls(x, output_dir=...)``
    Build the deck for one control vector. Used for every optimization
    evaluation. Calling it with ``control_spec().initial`` must reproduce
    ``prepare()`` -- otherwise the "improvement over baseline" number is
    comparing two different models.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from runsim.config import default_datasets_dir, default_output_dir
from runsim.optimize.base import ControlSpec, Objective

__all__ = ["Case", "case_grid"]


class Case(ABC):
    """A reservoir model that can be run, and whose controls can be optimized."""

    #: Short name used on the command line and as a dictionary key.
    name: str = ""
    #: One-line description for listings.
    description: str = ""
    #: Model family, for grouping related cases.
    family: str = ""

    # ── Running ──────────────────────────────────────────────────────────

    @abstractmethod
    def prepare(
        self,
        *,
        datasets_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        **options: Any,
    ) -> Path:
        """Return a runnable ``.DATA`` deck for the base case."""

    # ── Optimizing ───────────────────────────────────────────────────────

    @abstractmethod
    def control_spec(self, **options: Any) -> ControlSpec:
        """Describe the decision variables: bounds, base case, constraints."""

    @abstractmethod
    def apply_controls(
        self,
        controls: np.ndarray,
        *,
        output_dir: str | Path,
        datasets_dir: str | Path | None = None,
        **options: Any,
    ) -> Path:
        """Write a deck realising ``controls`` and return its path."""

    @abstractmethod
    def default_objective(self, **options: Any) -> Objective:
        """The objective this case is usually optimized against."""

    def simulator_options(self, simulator: str) -> dict[str, Any]:
        """Extra options this case needs from ``simulator``, as ``simulate`` kwargs.

        Empty for almost every case: a deck says what to solve, and how to solve
        it is the simulator's business. SPE11-A is the exception that forced
        this -- it does not converge on OPM Flow without the benchmark's own
        flags, and they are command-line options rather than deck keywords, so
        there is nowhere in the deck to put them. A case that needs them
        declares them here, where :func:`~runsim.cases.run_case` can pass them,
        rather than leaving a registered case that only runs if the caller
        happens to know the flags.
        """
        return {}

    def unsupported_reason(self, simulator: str) -> str:
        """Why this case cannot run on ``simulator``, in a sentence; ``""`` when it can.

        Empty for almost every case: a deck most simulators read is the point of
        having cases. SPE11-A is the exception again -- its deck is written for
        OPM Flow and has never been run on anything else -- and a case like it
        says so here, so that :func:`~runsim.cases.run_case`, an optimisation and
        the agent tools refuse the pair before a simulator is started, in the
        same words, instead of handing over a deck and reporting whatever comes
        back. ``simulator`` is a name or an alias; one runsim does not know is
        not this method's to refuse.
        """
        return ""

    # ── Shared helpers ───────────────────────────────────────────────────

    def grid(self, deck: str | Path) -> tuple[np.ndarray, tuple[int, int, int]]:
        """``(actnum, (nx, ny, nz))`` for a deck of this case."""
        return case_grid(deck)

    @staticmethod
    def _paths(
        datasets_dir: str | Path | None, output_dir: str | Path | None
    ) -> tuple[Path, Path]:
        """Resolve the dataset and output roots, applying the defaults."""
        datasets = Path(datasets_dir) if datasets_dir else default_datasets_dir()
        output = Path(output_dir) if output_dir else default_output_dir()
        return datasets, output

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


def case_grid(deck: str | Path) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Return ``(actnum, (nx, ny, nz))`` for a deck, following its INCLUDEs.

    Feeds :func:`runsim.viz.comparison.plot_layer_map`, which needs the
    full-grid ACTNUM to scatter active-cell values back onto a layer.
    """
    from runsim.io.grdecl import read_deck_keyword

    dims = read_deck_keyword(deck, "DIMENS")
    if dims is None:
        dims = read_deck_keyword(deck, "SPECGRID")
    if dims is None:
        raise ValueError(f"No DIMENS or SPECGRID found in {deck}")
    nx, ny, nz = (int(v) for v in dims[:3])

    actnum = read_deck_keyword(deck, "ACTNUM")
    if actnum is None:
        actnum = np.ones(nx * ny * nz)
    return actnum, (nx, ny, nz)
