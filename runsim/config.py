"""Where runsim looks for data and where it writes.

Every path is overridable by an environment variable so the same code runs
against a different dataset copy or scratch area without edits.

In a **checkout** the defaults sit beside the repository (``output/``, ``../datasets``). In an
**installed** copy the directory above the package is ``site-packages``, where nothing should be
written, so the defaults move: output goes to ``runsim-output`` in the current directory, and
datasets and jobs go to the per-user data directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

__all__ = [
    "REPO_ROOT",
    "default_datasets_dir",
    "default_jobs_dir",
    "default_output_dir",
    "describe_paths",
    "in_checkout",
]

#: The directory above the ``runsim`` package: the repository in a checkout, ``site-packages`` when
#: installed. Ask :func:`in_checkout` which one it is before treating it as a project directory.
REPO_ROOT = Path(__file__).resolve().parent.parent


def in_checkout() -> bool:
    """True when runsim is running from a source checkout (``pyproject.toml`` beside the package),
    false for an installed copy."""
    return (REPO_ROOT / "pyproject.toml").is_file()


def _user_data_dir() -> Path:
    """The per-user directory runsim keeps datasets and jobs in when it is installed."""
    if sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    elif sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return (base / "runsim").resolve()


def default_datasets_dir() -> Path:
    """Where the reservoir datasets live.

    ``RUNSIM_DATASETS_DIR`` wins; in a checkout ``../datasets`` next to the repo; otherwise a
    ``datasets`` folder in the per-user data directory.
    """
    env = os.environ.get("RUNSIM_DATASETS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    if in_checkout():
        return (REPO_ROOT.parent / "datasets").resolve()
    return _user_data_dir() / "datasets"


def default_output_dir() -> Path:
    """Where generated decks, results and figures go.

    ``RUNSIM_OUTPUT_DIR`` wins; in a checkout ``output/`` in the repo; otherwise ``runsim-output``
    in the current directory.
    """
    env = os.environ.get("RUNSIM_OUTPUT_DIR")
    if env:
        return Path(env).expanduser().resolve()
    if in_checkout():
        return (REPO_ROOT / "output").resolve()
    return (Path.cwd() / "runsim-output").resolve()


def default_jobs_dir() -> Path:
    """Where the agent keeps its jobs.

    ``RUNSIM_JOBS_DIR`` wins. Otherwise ``jobs`` under the output directory when that was set or
    this is a checkout, and ``jobs`` in the per-user data directory for an installed copy: a job
    outlives the directory a tool happened to be started in.
    """
    env = os.environ.get("RUNSIM_JOBS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    if os.environ.get("RUNSIM_OUTPUT_DIR") or in_checkout():
        return default_output_dir() / "jobs"
    return _user_data_dir() / "jobs"


def describe_paths() -> str:
    """One-line-per-path summary, handy at the top of a notebook."""
    datasets = default_datasets_dir()
    output = default_output_dir()
    where = "checkout" if in_checkout() else "installed copy"
    return "\n".join(
        [
            f"runsim:   {where} ({REPO_ROOT})",
            f"datasets: {datasets}{'' if datasets.is_dir() else '   (MISSING)'}",
            f"output:   {output}",
            f"jobs:     {default_jobs_dir()}",
        ]
    )
