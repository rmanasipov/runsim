"""DuMux on an Eclipse deck, through the adapter.

DuMux has no general-purpose executable: each application compiles to its own
binary. runsim has one (``runsim_dumux_wo``, built from
``simulators/dumux/native``) that reads the supported deck subset, and
``runsim.adapters`` writes Eclipse result files so the same objectives score it.

The binary is found by ``$RUNSIM_DUMUX_BIN`` or on ``PATH``. It is not built by
installing runsim, so :meth:`DuMux.readiness` says so rather than pretending.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from runsim.simulators.base import Simulator

if TYPE_CHECKING:  # pragma: no cover
    from runsim.io.results import RunResult

#: The application the adapter builds and runs. Not a general DuMux binary:
#: DuMux compiles one executable per application.
DUMUX_APPLICATION = "runsim_dumux_wo"


class DuMux(Simulator):
    """Run DuMux on an Eclipse deck.

    ``simulate`` goes through ``runsim.adapters.dumux``: stage the deck, write
    the application's input, run it, collect the results and write the Eclipse
    files. ``run`` remains the raw, process-shaped call.

    Usage:
        sim = DuMux()                                  # finds the binary
        sim = DuMux(executable="images/dumux/run.sh")   # or name it
        result = sim.simulate("CASE.DATA", "out/")
    """

    id = "dumux"
    licence = "GPL-3.0-or-later"
    capabilities = frozenset({"eclipse-deck", "water-oil"})
    cost_class = "moderate"
    needs_main_thread = False
    can_cancel = True
    reports_progress = False

    def __init__(self, executable: str | None = None):
        # Kept so readiness() and simulate() can ask the adapter to resolve it
        # the way the adapter does for everyone else ($RUNSIM_DUMUX_BIN, PATH).
        self._binary = executable
        super().__init__(name="dumux", executable=executable)

    def _adapter_command(self) -> list[str] | None:
        """The command the adapter would run, or ``None`` if it cannot find one.

        One source of truth. ``_find_executable`` used to search
        ``dumux-build/dumux-install/bin`` and return the *first executable file*
        it found there, which is not necessarily DuMux at all -- so
        ``is_available()`` and ``version()`` could answer about one file while
        ``readiness()`` and ``simulate()`` meant another, and ``run()`` executed
        a placeholder called ``dumux`` that never exists.

        A command, not a path: ``$RUNSIM_DUMUX_BIN`` may name a launcher
        (``mpirun -n 4 runsim_dumux_wo``), which is what the adapter returns.
        """
        from runsim.adapters.dumux import DumuxError
        from runsim.adapters.dumux.runner import find_binary

        try:
            return list(find_binary(self._binary))
        except DumuxError:
            return None

    def is_available(self) -> bool:
        """True when the application is a file and its results can be written.

        The base class's file test, and the ``adapters`` extra: a binary that is there is not
        enough without what writes the result files, and ``is_available()`` saying yes while
        ``simulate()`` refuses is the kind of disagreement this class has had before.
        """
        from runsim.adapters import missing_extra

        return not missing_extra() and super().is_available()

    def readiness(self) -> tuple[bool, str]:
        """``(can run now, why not)``.

        Needs the ``adapters`` extra, which writes the result files, and the
        compiled application. The binary is not built by installing runsim -- it
        comes from ``simulators/dumux/native`` or the image -- so a missing one is
        the usual case and the reason says what to do.
        """
        from runsim.adapters import missing_extra

        missing = missing_extra()
        if missing:
            return False, missing
        # find_binary lives in .runner; it is not re-exported from the package.
        # The import is deliberately not wrapped: the adapter is part of runsim,
        # so a failure here is a bug in this file, and reporting it as "DuMux is
        # unavailable" would hide it -- which is what a broad handler here did do
        # until it was noticed.
        from runsim.adapters.dumux import DumuxError
        from runsim.adapters.dumux.runner import find_binary

        try:
            find_binary(self._binary)
        except DumuxError as exc:
            return False, str(exc)
        return True, ""

    def simulate(
        self,
        deck_file: str | Path,
        output_dir: str | Path,
        *,
        case_name: str | None = None,
        **kwargs,
    ) -> RunResult:
        """Run a deck and return a timed :class:`RunResult`.

        The same shape the other simulators return. Failures are reported, not
        raised, so a sweep over simulators finishes and reports.
        """
        import time

        from runsim.io.results import RunResult
        from runsim.io.summary import SummaryData, eclipse_path

        deck_file = Path(deck_file).expanduser().resolve()
        output_dir = Path(output_dir).expanduser().resolve()
        case_name = case_name or deck_file.stem

        ready, reason = self.readiness()
        if not ready:
            return RunResult(
                case=case_name,
                simulator=self.id,
                ok=False,
                wall_time=0.0,
                deck=deck_file,
                output_dir=output_dir,
                message=reason,
            )

        from runsim.adapters.dumux import run
        from runsim.adapters.eclipse.writer import write_eclipse

        output_dir.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        try:
            # The adapter's `run` stages the deck, starts the application and reads
            # the results back, so it takes the deck and a work directory.
            export = run(deck_file, output_dir, binary=self._binary)
            write_eclipse(export, output_dir)
        # Every failure, not three kinds of it: the docstring promises a sweep
        # over simulators finishes and reports, and a KeyError from `collect` or
        # the Eclipse writer used to escape and end the sweep.
        except Exception as exc:  # noqa: BLE001 -- reported on the RunResult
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

        base = output_dir / deck_file.stem
        loader = None
        if eclipse_path(base, ".SMSPEC").exists() or eclipse_path(base, ".UNSMRY").exists():
            loader = lambda: SummaryData.from_eclipse(base)  # noqa: E731

        return RunResult(
            case=case_name,
            simulator=self.id,
            ok=loader is not None,
            wall_time=wall_time,
            deck=deck_file,
            output_dir=output_dir,
            message="" if loader else f"no summary written next to {base.name}",
            n_cells=getattr(export, "n_active", None),
            _loader=loader,
        )

    def _find_executable(self) -> Path:
        """The adapter's application binary, or its bare name when there is none.

        The name is returned rather than a guess: ``executable`` then names
        what ``readiness()`` asks about and what ``simulate()`` would use.
        """
        command = self._adapter_command()
        # The first word is what starts the run, so it is what a file test should
        # ask about; with no command at all, the application's bare name, which
        # does not exist as a file.
        return Path(command[0]) if command else Path(DUMUX_APPLICATION)

    def run(
        self,
        deck_file: str | Path = "",
        output_dir: str | Path = ".",
        **kwargs,
    ) -> subprocess.CompletedProcess:
        """Run a DuMux simulation.

        Args:
            deck_file: Path to input file (DuMux uses .input parameter files).
            output_dir: Directory for simulation output.
            **kwargs: Additional parameters.

        Returns:
            subprocess.CompletedProcess with stdout/stderr.
        """
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        command = self._adapter_command()
        if command is None:
            # Refused by name. Running the placeholder produced
            # "FileNotFoundError: 'dumux'", which says nothing about what is
            # actually missing or how to get it.
            raise FileNotFoundError(self.readiness()[1])

        cmd = list(command)
        if deck_file:
            cmd.append(str(Path(deck_file).resolve()))

        timeout = kwargs.pop("timeout", None)
        for key, value in kwargs.items():
            cmd.append(f"-{key}")
            cmd.append(str(value))

        return subprocess.run(cmd, capture_output=True, text=True, cwd=output_dir, timeout=timeout)
