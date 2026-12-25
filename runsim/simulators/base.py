"""Abstract base class for reservoir simulators, and the metadata every one reports."""

from __future__ import annotations

import shutil
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar


@dataclass(frozen=True)
class BackendInfo:
    """What a simulator is, and whether it can run here.

    One shape for every backend, so a caller -- a comparison, a web API, an
    agent -- never branches on which simulator it is holding.

    ``available`` means **can run now**, not "a file by that name exists".
    ``reason`` carries the actionable sentence when it cannot: "not installed",
    or "podman is installed but not running. Run: podman machine start".

    ``needs_main_thread`` is declared on the class, not discovered, because
    discovering it would mean importing the backend -- and for JutulDarcy that
    import is exactly what cannot happen off the main thread.
    """

    id: str
    version: str
    available: bool
    reason: str = ""
    licence: str = ""
    capabilities: frozenset[str] = field(default_factory=frozenset)
    cost_class: str = "moderate"
    needs_main_thread: bool = False
    can_cancel: bool = False
    reports_progress: bool = False

    def as_row(self) -> dict[str, object]:
        """Plain JSON, for an API or a tool result."""
        return {
            "id": self.id,
            "version": self.version,
            "available": self.available,
            "reason": self.reason,
            "licence": self.licence,
            "capabilities": sorted(self.capabilities),
            "cost_class": self.cost_class,
            "needs_main_thread": self.needs_main_thread,
            "can_cancel": self.can_cancel,
            "reports_progress": self.reports_progress,
        }


class Simulator(ABC):
    """Base class for all simulator wrappers.

    Subclasses must implement `_find_executable` and `run`. `run` is the raw,
    process-shaped call and returns a `subprocess.CompletedProcess`.

    Simulators that take part in cross-simulator comparisons also implement
    `simulate(deck_file, output_dir, case_name=None, **kwargs)`, returning a
    `runsim.results.RunResult` -- the same shape whatever the simulator, with
    the run's wall-clock time and its summary data attached, and failures
    reported rather than raised. `OPMFlow` and `JutulDarcy` both do; `DuMux`
    does not yet, because its executables are problem-specific.
    """

    #: Canonical id, as ``make_simulator`` takes it.
    id: ClassVar[str] = ""
    #: The backend's own licence, not runsim's.
    licence: ClassVar[str] = ""
    #: What it can do: ``"eclipse-deck"``, ``"co2"``, ``"adjoint"``, ``"thermal"``...
    capabilities: ClassVar[frozenset[str]] = frozenset()
    #: Rough cost of one run: ``"cheap"``, ``"moderate"``, ``"expensive"``.
    cost_class: ClassVar[str] = "moderate"
    #: True when the backend can only be used from the main thread. Declared
    #: rather than detected: detecting it would mean importing the backend, and
    #: for a Julia backend that import is what hangs a worker thread.
    needs_main_thread: ClassVar[bool] = False
    #: True when a running simulation can actually be stopped.
    can_cancel: ClassVar[bool] = False
    #: True when progress is reported while a run is in flight.
    reports_progress: ClassVar[bool] = False

    def __init__(self, name: str, executable: str | None = None):
        self.name = name
        if executable is not None:
            self.executable = Path(executable)
        else:
            self.executable = self._find_executable()

    @abstractmethod
    def _find_executable(self) -> Path:
        """Locate the simulator binary on this system."""
        ...

    @abstractmethod
    def run(
        self,
        deck_file: str | Path,
        output_dir: str | Path,
        **kwargs,
    ) -> subprocess.CompletedProcess:
        """Run a simulation and return the completed process."""
        ...

    def version(self) -> str:
        """Return the simulator version string."""
        if not self.is_available():
            return "not installed"
        return self._version_of(self.executable)

    @staticmethod
    def _version_of(executable: str | Path | None) -> str:
        """The first line ``executable --version`` prints, or ``unknown``."""
        try:
            result = subprocess.run(
                [str(executable), "--version"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            output = result.stdout.strip() or result.stderr.strip()
            return output.split("\n")[0] if output else "unknown"
        except (subprocess.TimeoutExpired, OSError):
            return "unknown"

    def is_available(self) -> bool:
        """Check if the simulator binary exists and is executable.

        A file test only. It is not the same question as "can this run now" --
        see :meth:`readiness`, which a containerised backend overrides.
        """
        return self.executable is not None and self.executable.is_file()

    def readiness(self) -> tuple[bool, str]:
        """``(can run now, why not)``.

        Separate from :meth:`is_available` because the file existing is not
        always enough: a container wrapper is present whether or not the
        container engine is running. A backend whose readiness needs more than
        a file test overrides this, and the reason it returns should say what to
        do about it.

        **Must not import the backend.** It is called to build a catalogue, from
        whatever thread the caller happens to be on.
        """
        return (True, "") if self.is_available() else (False, "not installed")

    def info(self, *, probe_version: bool = True) -> BackendInfo:
        """This backend as a :class:`BackendInfo`.

        Args:
            probe_version: Ask the backend its version. That may run the
                executable or import a package -- for JutulDarcy it boots Julia
                -- so pass ``False`` when building a catalogue from a worker
                thread, or when the cost is not wanted. The version is then
                empty and everything else is still right.
        """
        ready, reason = self.readiness()
        version = self.version() if (ready and probe_version) else ""
        return BackendInfo(
            id=self.id or self.name,
            version=version,
            available=ready,
            reason=reason,
            licence=self.licence,
            capabilities=self.capabilities,
            cost_class=self.cost_class,
            needs_main_thread=self.needs_main_thread,
            can_cancel=self.can_cancel,
            reports_progress=self.reports_progress,
        )

    def __repr__(self) -> str:
        return f"{type(self).__name__}(executable={self.executable!r})"


def find_in_paths(*candidates: str | Path) -> Path | None:
    """Return the first existing executable from a list of candidate paths."""
    for p in candidates:
        path = Path(p)
        if path.is_file():
            return path
    # Fall back to PATH lookup
    return None


def find_on_path(name: str) -> Path | None:
    """Find an executable on the system PATH."""
    found = shutil.which(name)
    return Path(found) if found else None
