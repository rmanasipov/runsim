"""Where runsim looks for data and where it writes.

Every path is overridable by an environment variable so the same code runs
against a different dataset copy or scratch area without edits.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["REPO_ROOT", "default_datasets_dir", "default_output_dir", "describe_paths"]

#: Root of the runsim checkout (the directory holding ``runsim/`` and ``simulators/``).
REPO_ROOT = Path(__file__).resolve().parent.parent


def default_datasets_dir() -> Path:
    """Where the reservoir datasets live.

    ``RUNSIM_DATASETS_DIR`` wins; otherwise ``../datasets`` next to the repo.
    """
    env = os.environ.get("RUNSIM_DATASETS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT.parent / "datasets").resolve()


def default_output_dir() -> Path:
    """Where generated decks, results and figures go (``RUNSIM_OUTPUT_DIR``)."""
    env = os.environ.get("RUNSIM_OUTPUT_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return (REPO_ROOT / "output").resolve()


def describe_paths() -> str:
    """One-line-per-path summary, handy at the top of a notebook."""
    datasets = default_datasets_dir()
    output = default_output_dir()
    return "\n".join(
        [
            f"repo:     {REPO_ROOT}",
            f"datasets: {datasets}{'' if datasets.is_dir() else '   (MISSING)'}",
            f"output:   {output}",
        ]
    )
