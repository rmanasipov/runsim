"""Run ``runsim_dumux_wo`` on a deck and return an :class:`~runsim_adapters.eclipse.export.Export`."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from runsim_adapters import convert
from runsim_adapters import deck as deck_mod
from runsim_adapters.deck import DeckCase, DeckError
from runsim_adapters.dumux.inputs import write_input
from runsim_adapters.dumux.results import read_results
from runsim_adapters.eclipse.export import Export

BINARY_NAME = "runsim_dumux_wo"
BINARY_NAME_GAS = "runsim_dumux_wog"
ENV_BINARY = "RUNSIM_DUMUX_BIN"


class DumuxError(RuntimeError):
    """The run failed; the message is DuMux's own."""


def find_binary(
    binary: str | Sequence[str] | None = None, *, three_phase: bool = False
) -> list[str]:
    """The command that starts the application: ``binary`` if given, else ``$RUNSIM_DUMUX_BIN``, else PATH."""
    if binary:
        return [binary] if isinstance(binary, str) else list(binary)
    env = os.environ.get(ENV_BINARY, "").strip()
    if env:
        return env.split()
    name = BINARY_NAME_GAS if three_phase else BINARY_NAME
    found = shutil.which(name)
    if found:
        return [found]
    raise DumuxError(
        f"{name} not found. It is a compiled DuMux application that is not built by installing "
        "runsim-adapters: build it from packages/runsim-adapters/native/dumux in the runsim "
        f"repository (it needs Dune and DuMux), then set {ENV_BINARY} to the command that starts "
        "it or put it on PATH"
    )


_ERROR = re.compile(r"(Dune reported error|terminate called|what\(\):|Error)", re.I)


@dataclass
class Prepared:
    """A run ready to start: the parsed deck, DuMux's input file and the well-name map."""

    case: DeckCase  # in metric units, whatever the deck's
    names: dict[str, str]  # DuMux's well names (W0, W1, ...) -> the deck's
    params: Path  # the input file, inside work_dir
    work_dir: Path
    unit_system: str = "metric"  # the deck's own, which the result files are written in


def prepare(deck_path: str | Path, work_dir: str | Path, *, max_dt_days: float = 10.0) -> Prepared:
    """
    Stage the deck in ``work_dir`` (with its includes, unless it is already there), parse it, and write the
    application's input file. Raises :class:`~runsim_adapters.deck.DeckError` for anything DuMux cannot take,
    before anything starts.
    """
    deck_path, work_dir = Path(deck_path).resolve(), Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if (
        work_dir not in deck_path.parents
    ):  # the run happens in work_dir, with the deck and its includes there
        staged = work_dir / "deck"
        shutil.copytree(
            deck_path.parent, staged, dirs_exist_ok=True, ignore=shutil.ignore_patterns("deck")
        )
        deck_path = staged / deck_path.name
    parsed = deck_mod.parse(deck_path)
    case = convert.to_metric(parsed)
    params, names = write_input(
        case, deck_path, work_dir, max_dt_days=max_dt_days, deck_unit_system=parsed.unit_system
    )
    for stale in [*work_dir.glob("state_*.txt"), work_dir / "wells.txt"]:
        stale.unlink(missing_ok=True)
    return Prepared(case, names, params, work_dir, parsed.unit_system)


def collect(prepared: Prepared) -> Export:
    """Read the results of a finished run."""
    try:
        exp = read_results(prepared.case, prepared.work_dir, prepared.names)
    except (OSError, ValueError) as exc:
        raise DumuxError(f"DuMux finished but its results could not be read: {exc}") from exc
    return convert.export_in_deck_units(exp, prepared.unit_system)


def failure_message(tail: Sequence[str], returncode: int) -> str:
    """The most telling line of a failed run's output."""
    why = next(
        (ln for ln in reversed(tail) if _ERROR.search(ln)),
        tail[-1] if tail else f"exit code {returncode}",
    )
    return f"DuMux failed: {why.strip()}"


def run(
    deck_path: str | Path,
    work_dir: str | Path,
    *,
    binary: str | Sequence[str] | None = None,
    on_line: Callable[[str], None] | None = None,
    max_dt_days: float = 10.0,
    popen: Callable[..., subprocess.Popen] = subprocess.Popen,
) -> Export:
    emit = on_line or (lambda _l: None)
    prepared = prepare(deck_path, work_dir, max_dt_days=max_dt_days)
    cmd = [
        *find_binary(binary, three_phase=prepared.case.has_gas),
        prepared.params.name,
    ]  # relative: the run directory may be mounted anywhere
    emit(
        f"Starting DuMux ({BINARY_NAME_GAS if prepared.case.has_gas else BINARY_NAME}) on {Path(deck_path).name}"
    )
    proc = popen(
        cmd,
        cwd=str(prepared.work_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
        start_new_session=True,
    )
    tail: list[str] = []
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\n")
        emit(line)
        tail = (tail + [line])[-15:]
    rc = proc.wait()
    if rc != 0:
        raise DumuxError(failure_message(tail, rc))
    return collect(prepared)


__all__ = [
    "BINARY_NAME",
    "BINARY_NAME_GAS",
    "DeckError",
    "DumuxError",
    "Prepared",
    "collect",
    "failure_message",
    "find_binary",
    "prepare",
    "run",
]
