"""JutulDarcy reservoir simulator wrapper.

JutulDarcy.jl is a fully differentiable reservoir simulator written in Julia.
Unlike OPM Flow it is not a binary that runs a deck and writes Eclipse output;
it runs *in process* through ``juliacall`` and hands the results back as Python
objects. This module presents it behind the same :class:`~runsim.base.Simulator`
surface as :class:`~runsim.opm.OPMFlow` so scripts and notebooks can run a deck
through either one without special-casing.

    from runsim import JutulDarcy

    sim = JutulDarcy()
    result = sim.simulate("SPE1CASE1.DATA", output_dir="./out")
    print(result.wall_time)
    print(result.summary().field["FPR"])

The first call in a fresh process pays a one-off Julia JIT cost of roughly ten
seconds. :meth:`JutulDarcy.warmup` gets that out of the way before timing runs,
so a benchmark measures the solver rather than the compiler.
"""

from __future__ import annotations

import io
import os
import subprocess
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from runsim.io.results import RunResult
from runsim.io.summary import SummaryData
from runsim.simulators.base import Simulator

__all__ = ["JutulDarcy", "julia_module", "JULIA_PACKAGES"]

# Must be set before juliacall is imported. On macOS JutulDarcy pulls in
# HYPRE_jll, whose bundled libomp collides with the one already linked into a
# Homebrew-installed Julia; without this the Julia side aborts with
# "OMP: Error #15 ... libomp.dylib already initialized".
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")


class JutulDarcy(Simulator):
    """Run reservoir simulations with JutulDarcy.

    Args:
        threads: Value for ``PYTHON_JULIACALL_THREADS``. Applied on import, so
            it only takes effect if Julia has not been started yet.
        quiet: Suppress JutulDarcy's progress and timing tables.
    """

    id = "jutuldarcy"
    licence = "MIT"
    capabilities = frozenset({"eclipse-deck", "co2", "adjoint", "thermal", "in-process"})
    cost_class = "moderate"
    #: Julia only initialises on the main thread; see :meth:`is_available`.
    needs_main_thread = True
    #: True since jobs became child processes: a JutulDarcy run is started in its
    #: own process group, so cancelling signals the group and Julia goes with it.
    #: In process -- called directly rather than through a job -- nothing can
    #: interrupt a Julia call, which is what this used to record.
    can_cancel = True
    reports_progress = True

    def __init__(self, threads: int | str | None = None, quiet: bool = False, **kwargs):
        if threads is not None:
            os.environ.setdefault("PYTHON_JULIACALL_THREADS", str(threads))
        self.quiet = quiet
        self._jd: Any = None
        super().__init__(name="jutuldarcy", executable=kwargs.get("executable"))

    # ── Simulator interface ──────────────────────────────────────────────

    def _find_executable(self) -> Path:
        """JutulDarcy runs in process; report the Julia binary for diagnostics."""
        from runsim.simulators.base import find_on_path

        return find_on_path("julia") or Path("julia")

    def is_available(self) -> bool:
        """True when the ``jutuldarcy`` package is installed.

        Asks :func:`importlib.util.find_spec`, which does **not** import it.
        Importing ``jutuldarcy`` boots Julia through juliacall, and Julia only
        initialises on the main thread -- off it the import blocks for ever,
        with no exception to catch. Answering "is it installed?" must not be
        able to hang the caller, so the question is answered from the module
        path alone.
        """
        import importlib.util

        try:
            return importlib.util.find_spec("jutuldarcy") is not None
        except (ImportError, ValueError):
            return False

    def version(self) -> str:
        """Version of the JutulDarcy.jl package behind the Python wrapper."""
        try:
            jd = self._module()
        except ImportError:
            return "not installed"
        try:
            version = jd.jl.seval(
                "string(pkgversion("
                "Base.loaded_modules[Base.PkgId("
                'Base.UUID("82210473-ab04-4dce-b31b-11573c4f8e0a"), "JutulDarcy")]))'
            )
            return f"JutulDarcy.jl {version}"
        except Exception:  # noqa: BLE001 -- diagnostics only
            return "JutulDarcy.jl (version unknown)"

    def run(
        self,
        deck_file: str | Path,
        output_dir: str | Path = ".",
        **kwargs,
    ) -> subprocess.CompletedProcess:
        """Run a deck and report the outcome as a CompletedProcess.

        Provided for interface parity with :class:`~runsim.opm.OPMFlow`.
        :meth:`simulate` is the richer entry point -- it keeps the results.
        """
        result = self.simulate(deck_file, output_dir, **kwargs)
        return subprocess.CompletedProcess(
            args=[str(self.executable), str(deck_file)],
            returncode=0 if result.ok else 1,
            stdout=result.extra.get("log", ""),
            stderr="" if result.ok else result.message,
        )

    # ── Main entry point ─────────────────────────────────────────────────

    def simulate(
        self,
        deck_file: str | Path,
        output_dir: str | Path = ".",
        *,
        case_name: str | None = None,
        **kwargs,
    ) -> RunResult:
        """Simulate a ``.DATA`` deck and return a timed :class:`RunResult`.

        Args:
            deck_file: Path to the Eclipse-style deck.
            output_dir: Directory JutulDarcy may use for restart output. Created
                if missing; JutulDarcy writes there only when asked to.
            case_name: Label for the result. Defaults to the deck stem.
            **kwargs: Forwarded to ``jutuldarcy.simulate_data_file``, e.g.
                ``restart=True``, ``output_path=...``, ``info_level=-1``.

        Returns:
            A :class:`RunResult`. On failure ``ok`` is False and ``message``
            carries the exception text rather than raising.
        """
        jd = self._module()
        deck_file = Path(deck_file).expanduser().resolve()
        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        case_name = case_name or deck_file.stem

        options: dict[str, Any] = {"convert": True}
        if self.quiet:
            options["info_level"] = -1
        options.update(kwargs)

        log = io.StringIO()
        start = time.perf_counter()
        try:
            # JutulDarcy resolves relative INCLUDE paths against the process
            # working directory, so run from the deck's own directory.
            with _chdir(deck_file.parent):
                if self.quiet:
                    with redirect_stdout(log):
                        raw = jd.simulate_data_file(str(deck_file), **options)
                else:
                    raw = jd.simulate_data_file(str(deck_file), **options)
        except Exception as exc:  # noqa: BLE001 -- reported, not raised
            return RunResult(
                case=case_name,
                simulator="jutuldarcy",
                ok=False,
                wall_time=time.perf_counter() - start,
                deck=deck_file,
                output_dir=output_dir,
                message=f"{type(exc).__name__}: {exc}",
                extra={"log": log.getvalue()},
            )
        wall_time = time.perf_counter() - start

        summary = SummaryData.from_jutuldarcy(raw)
        states = raw.get("STATES") or []
        n_cells = None
        if states:
            saturations = states[0].get("Saturations")
            if saturations is not None:
                n_cells = int(saturations.shape[-1])

        return RunResult(
            case=case_name,
            simulator="jutuldarcy",
            ok=True,
            wall_time=wall_time,
            deck=deck_file,
            output_dir=output_dir,
            n_cells=n_cells,
            extra={"raw": raw, "log": log.getvalue()},
            _summary=summary,
        )

    def warmup(self) -> float:
        """Force Julia's JIT to compile the simulation path.

        Returns the seconds spent. Call once before timing a benchmark, so the
        first case does not carry the compilation cost of all the others.
        """
        jd = self._module()
        start = time.perf_counter()
        log = io.StringIO()
        with redirect_stdout(log):
            deck = jd.test_file_path("SPE1", "SPE1.DATA")
            jd.simulate_data_file(str(deck), convert=True, info_level=-1)
        return time.perf_counter() - start

    # ── Internals ────────────────────────────────────────────────────────

    def _module(self):
        """Import ``jutuldarcy`` lazily -- it boots Julia, which is slow."""
        if self._jd is None:
            import jutuldarcy  # noqa: PLC0415 -- deliberate lazy import

            self._jd = jutuldarcy
        return self._jd

    def __repr__(self) -> str:
        return f"JutulDarcy(available={self.is_available()})"


class _chdir:
    """``contextlib.chdir`` equivalent; kept local for Python 3.11 support."""

    def __init__(self, path: Path):
        self.path = path
        self.previous: str | None = None

    def __enter__(self) -> None:
        self.previous = os.getcwd()
        os.chdir(self.path)

    def __exit__(self, *exc_info) -> None:
        if self.previous is not None:
            os.chdir(self.previous)


#: UUIDs of the Julia packages runsim reaches into directly.
JULIA_PACKAGES = {
    "JutulDarcy": "82210473-ab04-4dce-b31b-11573c4f8e0a",
    "Jutul": "2b460a1a-8a2b-45b2-b125-b5c536396eb9",
    "GeoEnergyIO": "3b1dd628-313a-45bb-9d8d-8f3c48dcb5d4",
}


def julia_module(name: str = "JutulDarcy"):
    """Return the *real* Julia module, including its non-exported names.

    PyJutulDarcy runs inside ``juliacall.newmodule("JutulDarcy")`` -- a sandbox
    module rather than ``Main``. Reaching through it with ``jd.jl.JutulDarcy``
    only finds names the package *exports*, because that binding comes from a
    ``using``. Anything internal, such as
    ``setup_rate_optimization_objective``, raises ``UndefVarError``.

    Looking the package up in Julia's loaded-modules table sidesteps that and
    hands back the module itself.

    Args:
        name: A key of :data:`JULIA_PACKAGES`.

    Returns:
        The Julia module, as a juliacall object.
    """
    try:
        uuid = JULIA_PACKAGES[name]
    except KeyError:
        known = ", ".join(JULIA_PACKAGES)
        raise KeyError(f"Unknown Julia package {name!r}. Known: {known}") from None

    import jutuldarcy  # noqa: PLC0415 -- boots Julia

    return jutuldarcy.jl.seval(f'Base.loaded_modules[Base.PkgId(Base.UUID("{uuid}"), "{name}")]')
