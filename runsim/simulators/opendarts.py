"""open-darts, through the adapter that writes Eclipse result files.

open-darts has no command-line program and no Eclipse output of its own:
``runsim-adapters`` builds its model from a deck, runs it, and writes EGRID,
INIT, UNRST, SMSPEC and UNSMRY. That is what lets the same objectives and the
same summary reader score it as they score OPM Flow.

The run goes through ``python -m runsim_adapters.opendarts`` rather than calling
the adapter in process. Two reasons: :meth:`Simulator.run` is defined as the
process-shaped call and must return a ``CompletedProcess``, and a C++ solver in
the caller's process is worth isolating anyway.

Availability is answered with :func:`importlib.util.find_spec`, never by
importing -- the adapter does the same, and for the same reason (importing is
slow, and a catalogue must be cheap).
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import time
from pathlib import Path

from runsim.io.results import RunResult
from runsim.io.summary import SummaryData, eclipse_path
from runsim.simulators.base import Simulator

__all__ = ["OpenDarts"]


class OpenDarts(Simulator):
    """open-darts on an Eclipse deck, via ``runsim-adapters``.

    Needs two things installed: ``runsim-adapters`` (the deck reader, the model
    builder and the Eclipse writer) and ``open-darts`` itself. ``readiness()``
    says which is missing.

    **Platform note**, from the adapter's own README: open-darts publishes Linux
    wheels from 1.2.0 onwards, and 1.1.3 is macOS-only. So there is no version
    that covers both, and on macOS this is usually unavailable.
    """

    id = "open-darts"
    #: Upstream is inconsistent: PyPI says GPL-3.0-or-later, the repository root
    #: says Apache-2.0. Recorded as the stricter of the two rather than the one
    #: that suits us.
    licence = "GPL-3.0-or-later (PyPI; repository root says Apache-2.0)"
    capabilities = frozenset({"eclipse-deck", "water-oil", "blackoil", "via-adapter"})
    cost_class = "moderate"
    needs_main_thread = False
    can_cancel = True
    reports_progress = True

    def __init__(self, executable: str | None = None, *, max_dt_days: float = 10.0):
        self.max_dt_days = max_dt_days
        super().__init__("open-darts", executable)

    def _find_executable(self) -> Path:
        """The interpreter that would run the adapter's module.

        open-darts is a Python package, so there is no binary of its own; this is
        reported for diagnostics, as JutulDarcy reports the Julia binary.
        """
        return Path(sys.executable)

    # ── availability ─────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """True when both the adapter and open-darts are installed."""
        return self.readiness()[0]

    def readiness(self) -> tuple[bool, str]:
        """``(can run now, why not)``, naming whichever piece is missing.

        Nothing is imported: ``find_spec`` answers from the module path. The
        adapter's own ``available()`` is used for open-darts itself, so there is
        one source of truth for that message.
        """
        if importlib.util.find_spec("runsim_adapters") is None:
            return False, "runsim-adapters is not installed: pip install 'runsim[adapters]'"
        try:
            from runsim_adapters.opendarts.common import available
        except ImportError as exc:  # pragma: no cover -- a broken adapter install
            return False, f"the runsim-adapters open-darts module did not import: {exc}"

        ok, why = available()
        if not ok:
            return False, why or "open-darts is not installed"
        return True, ""

    def version(self) -> str:
        """The installed open-darts version. Imports it, so it is not free."""
        ready, reason = self.readiness()
        if not ready:
            return reason
        try:
            import darts  # noqa: PLC0415 -- optional, and importing is the only way to ask

            return f"open-darts {getattr(darts, '__version__', 'unknown')}"
        except Exception as exc:  # noqa: BLE001 -- diagnostics only
            return f"open-darts (version unreadable: {type(exc).__name__})"

    # ── running ──────────────────────────────────────────────────────────────

    def run(
        self,
        deck_file: str | Path,
        output_dir: str | Path,
        **kwargs,
    ) -> subprocess.CompletedProcess:
        """Run the adapter's module on a deck and return the completed process.

        Args:
            deck_file: Path to the ``.DATA`` deck.
            output_dir: Where the Eclipse result files are written.
            **kwargs: ``max_dt_days`` overrides the instance's value;
                ``timeout`` bounds the run in seconds; anything else is ignored,
                so a caller sharing flags between simulators does not have to
                filter them.

        There is no default timeout, and that is deliberate: a legitimate
        reservoir run takes minutes to hours, so any number picked here would
        eventually kill real work. Without the parameter, though, a solver that
        deadlocks blocks the caller for ever -- so it can be bounded, and the
        wall-clock budget of a whole optimisation (`budget.max_minutes`) is what
        will pass it.
        """
        deck_file = Path(deck_file).expanduser().resolve()
        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        command = [
            sys.executable,
            "-m",
            "runsim_adapters.opendarts",
            "--deck",
            str(deck_file),
            "--out",
            str(output_dir),
            "--max-dt-days",
            str(kwargs.get("max_dt_days", self.max_dt_days)),
        ]
        return subprocess.run(
            command, capture_output=True, text=True, timeout=kwargs.get("timeout")
        )

    def simulate(
        self,
        deck_file: str | Path,
        output_dir: str | Path,
        *,
        case_name: str | None = None,
        **kwargs,
    ) -> RunResult:
        """Run a deck and return a timed :class:`RunResult`.

        The same shape OPM Flow and JutulDarcy return, so all three can be
        driven from one loop. Failures are reported, not raised.
        """
        deck_file = Path(deck_file).expanduser().resolve()
        output_dir = Path(output_dir).expanduser().resolve()
        case_name = case_name or deck_file.stem

        ready, reason = self.readiness()
        if not ready:
            # Reported rather than raised: a sweep over simulators finishes.
            return RunResult(
                case=case_name,
                simulator=self.id,
                ok=False,
                wall_time=0.0,
                deck=deck_file,
                output_dir=output_dir,
                message=reason,
            )

        start = time.perf_counter()
        try:
            proc = self.run(deck_file, output_dir, **kwargs)
        except (subprocess.TimeoutExpired, OSError) as exc:
            # Reported, like every other failure here: `simulate` promises a
            # sweep over simulators finishes, and a timeout used to be the one
            # failure that broke that promise by propagating.
            return RunResult(
                case=case_name,
                simulator=self.id,
                ok=False,
                wall_time=time.perf_counter() - start,
                deck=deck_file,
                output_dir=output_dir,
                message=f"{type(exc).__name__}: {exc}",
            )
        wall_time = time.perf_counter() - start

        stdout = proc.stdout or ""
        ok = proc.returncode == 0
        base = output_dir / deck_file.stem
        loader = None
        if ok and (
            eclipse_path(base, ".SMSPEC").exists() or eclipse_path(base, ".UNSMRY").exists()
        ):
            loader = lambda: SummaryData.from_eclipse(base)  # noqa: E731

        message = ""
        if not ok:
            tail = (proc.stderr or stdout).strip().splitlines()[-5:]
            message = " | ".join(line.strip() for line in tail) or f"exit {proc.returncode}"
        elif loader is None:
            # It exited 0 and wrote no summary, which is not success.
            ok = False
            message = f"no summary written next to {base.name}; see the log"

        return RunResult(
            case=case_name,
            simulator=self.id,
            ok=ok,
            wall_time=wall_time,
            deck=deck_file,
            output_dir=output_dir,
            message=message,
            n_cells=_active_cells(stdout),
            extra={"log": stdout, "returncode": proc.returncode},
            _loader=loader,
        )

    def __repr__(self) -> str:
        return f"OpenDarts(max_dt_days={self.max_dt_days})"


def _active_cells(log: str) -> int | None:
    """The active-cell count the adapter prints, when it got that far."""
    import re

    found = re.search(r"([\d,]+) active cells", log)
    return int(found.group(1).replace(",", "")) if found else None
