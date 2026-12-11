"""OPM Flow reservoir simulator wrapper."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from runsim import config
from runsim.io.results import RunResult
from runsim.io.summary import SummaryData, eclipse_path
from runsim.simulators.base import Simulator, find_in_paths, find_on_path

#: "Simulation time:   38.66 s" in the end-of-run report.
_SOLVER_TIME = re.compile(r"^\s*Simulation time:\s+([0-9.]+)\s*s", re.MULTILINE)
#: "Total number of active cells: 88775 / total pore volume: ..." in the grid report.
_ACTIVE_CELLS = re.compile(r"[Tt]otal number of active cells:\s+(\d+)")
#: "Problem: Solver failed to converge but timestep 1799.999 is smaller or equal to 8640"
#: in the ``.PRT`` log: OPM gave up on a step and **accepted it unconverged**.
_UNCONVERGED = re.compile(r"Solver failed to converge but timestep")
_TIME_STEP = re.compile(r"^Starting time step", re.MULTILINE)


#: "flow: ./opm/models/blackoil/blackoilintensivequantities.hh:680: void ...assertFiniteMembers()
#: [...]: Assertion `isfinite(fluidState_.density(phaseIdx))' failed." on stderr, from a build of
#: OPM with assertions on (the container's is one).
_ASSERTION = re.compile(r"Assertion [`'](?P<what>.+?)' failed")
#: The assertions that mean a state stopped being finite, which is what a diverging Newton
#: iteration ends in.
_NON_FINITE = re.compile(r"assertFiniteMembers|isfinite\(")

#: ``RunResult.extra["failure"]`` for a run that died because the nonlinear solve diverged. The
#: same deck and options die the same way, so a caller has no reason to run it again.
NEWTON_DIVERGENCE = "newton-divergence"


#: The cap on Newton iterations at or under which a diverging solve is cut before it aborts
#: (measured on SPE11-A; OPM's default is 20).
NEWTON_CAP = 6


def abort_report(output: str, newton_max_iterations: int | None = None) -> tuple[str, str]:
    """``(message, failure)`` for a run that ended on a failed assertion, else ``("", "")``.

    A build of OPM without assertions cuts the time step when a Newton iteration diverges. A
    build with them aborts the whole process first, on the check that a density or a saturation
    is still finite, and what it leaves on stderr ends in a stack trace: the last lines of the
    output, which is what a failed run reports otherwise, say nothing a person can act on.
    ``failure`` is :data:`NEWTON_DIVERGENCE` only for a non-finite state; another assertion is
    reported in words and given no reason, because nothing is known about its cause.

    ``newton_max_iterations`` is the cap the run was started with, when it had one: a run that
    was already capped is not told to cap.
    """
    found = _ASSERTION.search(output)
    if found is None:
        return "", ""
    what = f"`{found['what']}'"
    # Only the line of the assertion that failed says what failed: it carries the function
    # (assertFiniteMembers) and the condition. A finite check named elsewhere in the log, in a
    # warning or a stack frame, says nothing about this abort.
    start = output.rfind("\n", 0, found.start()) + 1
    end = output.find("\n", found.end())
    line = output[start : end if end != -1 else len(output)]
    if not _NON_FINITE.search(line):
        return f"OPM Flow aborted on a failed assertion ({what}).", ""
    if newton_max_iterations is not None and newton_max_iterations <= NEWTON_CAP:
        advice = (
            f"The Newton iterations were already capped at {newton_max_iterations}, so try "
            "shorter time steps (--solver-max-time-step-in-days) or slower step growth "
            "(--time-step-control-growth-rate)."
        )
    else:
        advice = (
            f"Try --newton-max-iterations={NEWTON_CAP} (newton_max_iterations={NEWTON_CAP}), "
            "which cuts the step before the iteration gets that far, or shorter time steps."
        )
    return (
        f"OPM Flow aborted on a failed assertion ({what}): a Newton iteration diverged until a "
        "value was no longer finite, and this build of OPM stops there where one without "
        f"assertions would cut the time step. It is not an error in the deck's syntax. {advice}",
        NEWTON_DIVERGENCE,
    )


def convergence_counts(prt: Path) -> tuple[int, int]:
    """``(steps accepted without converging, time steps taken)`` from a ``.PRT`` log.

    OPM does not fail when it cannot converge a step it is not allowed to cut
    further: it prints a ``Problem:`` line, accepts the result, and carries on. A
    run in which that happens at every step *finishes normally, with the exit
    code 0 and a full set of output files*, and the solution in them is whatever
    the last Newton iterate was. runsim reported that as ``ok``: the SPE11-A case
    ran for months on a deck whose 126 report steps all did this, in 17 seconds,
    with a frozen solution and 41 times too little CO2, and nothing said so.

    ``(0, 0)`` when there is no log to read, which says nothing either way.

    :meth:`OPMFlow.simulate` marks a run ``ok = False`` only when **every** step was
    accepted this way; some unconverged steps among converged ones are reported in
    the message and left to the caller.
    """
    try:
        text = prt.read_text(errors="replace")
    except OSError:
        return 0, 0
    return len(_UNCONVERGED.findall(text)), len(_TIME_STEP.findall(text))


def _is_container_wrapper(path: Path) -> bool:
    """True when ``path`` is really the containerised launcher in disguise."""
    if not path.exists():
        return False
    if path.is_symlink() and "flow-docker" in os.readlink(path):
        return True
    try:
        return "RUNSIM_CONTAINER_ENGINE" in path.read_text(errors="ignore")
    except OSError:
        return False


#: Container engines in preference order. ``docker`` first: it is the Docker CLI
#: talking to whatever ``docker context`` is current, which on this machine is
#: OrbStack and may be something else tomorrow -- the point of going through the
#: CLI is that the engine behind it is not this module's business. Podman stays
#: supported and is tried next.
CONTAINER_ENGINES = ("docker", "podman")

#: Force one engine, by name, and skip the preference order:
#: ``RUNSIM_CONTAINER_ENGINE=podman``. The same variable the ``flow-docker``
#: wrapper reads, so the gate and the run agree.
ENGINE_VARIABLE = "RUNSIM_CONTAINER_ENGINE"

#: ``<engine> info`` verdicts, with the monotonic time each was taken:
#: ``{engine: (when, ready, reason)}``. ``readiness()`` is asked repeatedly --
#: once per backend when a catalogue is built, again before every job is
#: accepted -- and each miss is a round trip to the container engine with a
#: 20-second deadline. Not kept for the life of the process: an engine the owner
#: starts has to be seen without restarting the server, so the answer expires.
_ENGINE_CHECKED: dict[str, tuple[float, bool, str]] = {}

#: How long an engine verdict is trusted.
ENGINE_CACHE_SECONDS = 30.0


def container_engines() -> tuple[str, ...]:
    """The engines to try, in order, honouring :data:`ENGINE_VARIABLE`.

    A forced engine is the only one returned: an explicit choice that quietly
    fell back to the other engine would be worse than a clear refusal.
    """
    forced = os.environ.get(ENGINE_VARIABLE, "").strip()
    if forced:
        return (forced,)
    return CONTAINER_ENGINES


def engine_context(engine: str, binary: str) -> str:
    """Which context the Docker CLI is pointed at, or ``""`` when it cannot be read.

    Only meaningful for ``docker``: the CLI is a front end for whatever context
    is current, so the context is the only honest way to name what would run.
    """
    if engine != "docker":
        return ""
    try:
        done = subprocess.run(
            [binary, "context", "show"], capture_output=True, text=True, timeout=10
        )
    except (subprocess.TimeoutExpired, OSError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


#: The start command first, then what to check when it does not help. On macOS the machine can
#: fail while it boots and still be listed as running, and then nothing answers until it is
#: stopped. One line: the sentence is carried in one-line messages and in JSON. The installer
#: scripts in ``simulators/`` print the same words, which a test compares.
PODMAN_HINT = (
    "Run: podman machine start. If that fails or changes nothing, see what 'podman machine "
    "list' says: when it calls the machine running while 'podman info' still fails, run "
    "'podman machine stop' and start it again. To use Docker instead, set "
    f"{ENGINE_VARIABLE}=docker"
)


def start_hint(engine: str, context: str = "") -> str:
    """How to start this engine, as a sentence for a person.

    A message-level lookup, deliberately: the code paths treat every Docker
    context alike, and only the *advice* differs, because telling someone to
    start Docker Desktop when their context is an OrbStack one sends them to an
    application they may not have.
    """
    if engine == "podman":
        return PODMAN_HINT
    hints = {"orbstack": "Run: orbctl start", "desktop-linux": "Start Docker Desktop"}
    return hints.get(context.lower(), "Start the engine behind your current docker context")


def clear_engine_cache() -> None:
    """Forget the cached container-engine verdicts (for tests, and after a restart)."""
    _ENGINE_CHECKED.clear()


def _engine_ready(engine: str, binary: str) -> tuple[bool | None, str]:
    """Whether a container engine answers ``info``.

    ``(None, "")`` means it could not be told -- the call timed out or the binary
    would not run -- and the caller should try the next engine. That answer is
    **not** cached: a hang is not a verdict.
    """
    cached = _ENGINE_CHECKED.get(engine)
    now = time.monotonic()
    if cached is not None and now - cached[0] < ENGINE_CACHE_SECONDS:
        return cached[1], cached[2]

    try:
        done = subprocess.run([binary, "info"], capture_output=True, text=True, timeout=20)
    except (subprocess.TimeoutExpired, OSError):
        return None, ""

    if done.returncode == 0:
        verdict, reason = True, ""
    else:
        where = engine_context(engine, binary)
        named = f"{engine} (context {where})" if where else engine
        verdict, reason = (
            False,
            f"{named} is installed but not running. {start_hint(engine, where)}",
        )
    _ENGINE_CHECKED[engine] = (now, verdict, reason)
    return verdict, reason


class OPMFlow(Simulator):
    """Run OPM Flow simulations (native or containerised).

    Usage:
        sim = OPMFlow()                         # auto-detect executable
        sim = OPMFlow(mode="docker")            # containerised (Podman or Docker)
        sim = OPMFlow(executable="/path/to/flow")  # explicit path

        result = sim.run("SPE1CASE1.DATA", output_dir="./output")

    The ``docker`` mode goes through the ``flow-docker`` wrapper written into
    the venv by ``simulators/opm/write-wrapper.sh``. Despite the name that
    wrapper uses Podman when it is available and falls back to Docker.

    ``run_options`` are Flow flags applied to every run this instance makes.
    An optimiser drives ``simulate`` itself and has no way to pass flags per
    call, so binding them to the simulator is how a search gets, say,
    ``threads_per_process=4``.
    """

    id = "opm-flow"
    licence = "GPL-3.0-or-later"
    capabilities = frozenset({"eclipse-deck", "co2", "blackoil", "thermal"})
    cost_class = "moderate"
    needs_main_thread = False
    can_cancel = True
    reports_progress = False

    def __init__(
        self,
        mode: str = "native",
        executable: str | None = None,
        run_options: dict[str, Any] | None = None,
    ):
        self.mode = mode  # "native" or "docker"
        self.run_options = dict(run_options or {})
        super().__init__(name="opm-flow", executable=executable)

    def _find_executable(self) -> Path:
        """Search for the flow binary in common locations."""
        # Determine project paths relative to this file
        # In a checkout: its .venv, and an opm-build/ beside it. Installed: the environment runsim
        # is installed in, never site-packages or the directory above it.
        if config.in_checkout():
            project_root = config.REPO_ROOT.parent  # holds opm-build/
            venv_dir = config.REPO_ROOT / ".venv"
            built = [project_root / "opm-build" / "opm-install" / "bin" / "flow"]
        else:
            venv_dir = Path(sys.prefix)
            built = []

        if self.mode == "docker":
            candidates = [
                venv_dir / "bin" / "flow-docker",
            ]
        else:
            # PET's runner symlinks .venv/bin/flow -> flow-docker so that
            # SimulatorWrap picks up the container. Native mode must not fall
            # for that, or it silently runs the container instead.
            venv_flow = venv_dir / "bin" / "flow"
            candidates = [
                *([] if _is_container_wrapper(venv_flow) else [venv_flow]),
                *built,
            ]

        found = find_in_paths(*candidates)
        if found is not None:
            return found

        # Try system PATH
        binary_name = "flow-docker" if self.mode == "docker" else "flow"
        on_path = find_on_path(binary_name)
        if on_path is not None:
            return on_path

        # Return the most likely path even if it doesn't exist yet
        return candidates[0] if candidates else Path("flow")

    def readiness(self) -> tuple[bool, str]:
        """``(can run now, why not)``.

        In ``docker`` mode the wrapper file existing is not enough: it is written
        into the venv once and stays there whether or not the container engine is
        running. A stopped Podman machine made OPM Flow report itself available
        and then answer ``--version`` with ``flow-docker: <engine> is not ready``,
        which anything trusting availability would act on.

        Runs nothing heavier than ``docker info`` / ``podman info``, with a short
        deadline, and never imports anything.

        **Every engine present is tried.** Docker first -- the CLI in front of
        whatever ``docker context`` is current -- then Podman. One that is
        installed but stopped is not the end of the search: it used to be, so a
        machine with Docker running and Podman installed-but-stopped was told
        OPM Flow could not run. When none will run, the reason names each engine
        that was tried and how to start it.
        """
        if not self.is_available():
            which = "flow-docker wrapper" if self.mode == "docker" else "flow binary"
            return False, f"not installed (no {which} found)"
        if self.mode != "docker":
            return True, ""

        wanted = container_engines()
        found, reasons = [], []
        for engine in wanted:
            binary = shutil.which(engine)
            if binary is None:
                continue
            found.append(engine)
            ready, reason = _engine_ready(engine, binary)
            if ready:
                return True, ""
            if ready is None:
                # Could not tell: a hang is not a verdict, and the next engine
                # may answer.
                where = engine_context(engine, binary)
                reasons.append(
                    f"{engine} is installed but did not answer `info` within the deadline"
                    + (f" (context {where})" if where else "")
                )
            else:
                reasons.append(reason)
        if not found:
            looked = " or ".join(wanted)
            return False, f"no container engine found (looked for {looked})"
        # Every engine present was tried: a stopped one is not the end of the
        # search. Before this, podman answering "not running" ended it, so a
        # machine with Docker up and Podman installed-but-stopped reported OPM
        # Flow as unavailable while it could in fact run.
        return False, "; ".join(reasons)

    def run(
        self,
        deck_file: str | Path,
        output_dir: str | Path,
        **kwargs,
    ) -> subprocess.CompletedProcess:
        """Run an OPM Flow simulation.

        Args:
            deck_file: Path to the .DATA deck file.
            output_dir: Directory for simulation output.
            **kwargs: Additional flags passed as --key=value.

        Returns:
            subprocess.CompletedProcess with stdout/stderr.
        """
        deck_file = Path(deck_file).resolve()
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            str(self.executable),
            f"--output-dir={output_dir}",
        ]

        # Add extra keyword arguments as --key=value flags. Per-call values win
        # over the instance defaults.
        for key, value in {**self.run_options, **kwargs}.items():
            flag = key.replace("_", "-")
            cmd.append(f"--{flag}={value}")

        cmd.append(str(deck_file))

        # Decks resolve INCLUDE paths relative to their own directory, so run
        # from there rather than from wherever the caller happens to be.
        return subprocess.run(cmd, capture_output=True, text=True, cwd=deck_file.parent)

    def _newton_cap(self, kwargs: dict) -> int | None:
        """The ``newton_max_iterations`` a run is started with, or ``None`` for OPM's default."""
        value = {**self.run_options, **kwargs}.get("newton_max_iterations")
        try:
            return None if value is None else int(value)
        except (TypeError, ValueError):
            return None

    def simulate(
        self,
        deck_file: str | Path,
        output_dir: str | Path,
        *,
        case_name: str | None = None,
        **kwargs,
    ) -> RunResult:
        """Run a deck and return a timed :class:`~runsim.results.RunResult`.

        The counterpart of :meth:`runsim.jutuldarcy.JutulDarcy.simulate`, so the
        two simulators can be driven from the same loop.

        Args:
            deck_file: Path to the ``.DATA`` deck.
            output_dir: Where Flow writes its Eclipse output.
            case_name: Label for the result. Defaults to the deck stem.
            **kwargs: Extra ``--key=value`` flags for Flow.

        Returns:
            A :class:`RunResult`. Failures are reported, not raised.
        """
        deck_file = Path(deck_file).expanduser().resolve()
        output_dir = Path(output_dir).expanduser().resolve()
        case_name = case_name or deck_file.stem

        start = time.perf_counter()
        proc = self.run(deck_file, output_dir, **kwargs)
        wall_time = time.perf_counter() - start

        stdout = proc.stdout or ""
        solver_match = _SOLVER_TIME.search(stdout)
        cells_match = _ACTIVE_CELLS.search(stdout)
        ok = proc.returncode == 0

        base = output_dir / deck_file.stem
        loader = None
        if ok and (
            eclipse_path(base, ".SMSPEC").exists() or eclipse_path(base, ".ESMRY").exists()
        ):
            loader = lambda: SummaryData.from_eclipse(base)  # noqa: E731

        message, failure = "", ""
        if not ok:
            message, failure = abort_report(
                f"{proc.stderr or ''}\n{stdout}", self._newton_cap(kwargs)
            )
        if not ok and not message:
            # stderr when it says anything, else stdout: a lone newline on stderr is not a word.
            said = (proc.stderr or "").strip() or stdout.strip()
            message = " | ".join(line.strip() for line in said.splitlines()[-5:])
        if not ok and not message:
            # Killed from outside (a negative status), or through a shell that reports 128 + n.
            # There are 64 signals at most, so a status above 192 (a wrapper's 255) is not one.
            code = proc.returncode
            signal_number = -code if code < 0 else code - 128 if 128 < code <= 192 else 0
            message = (
                f"OPM Flow ended on signal {signal_number} (exit status {code}) "
                "and printed nothing"
                if signal_number
                else f"exit {code}"
            )

        unconverged, time_steps = convergence_counts(eclipse_path(base, ".PRT")) if ok else (0, 0)
        log_name = eclipse_path(base, ".PRT").name
        if unconverged and unconverged == time_steps:
            # Not one step converged: what is in the output files is whatever the
            # last Newton iterate was, so there is no answer to hand back. `ok`
            # is False, so an optimisation scores it as a failed evaluation
            # instead of optimising a frozen solution. The summary stays readable
            # (`has_summary`) for whoever wants to see what OPM wrote.
            ok = False
            message = (
                f"OPM accepted every one of {time_steps} time steps without converging "
                f"('Solver failed to converge' in {log_name}): the run produced no valid "
                "solution. A minimum time step larger than the report steps is a common "
                "cause (--enable-tuning with no TUNING record in the deck)."
            )
        elif unconverged:
            # Some steps only: `ok` stays True -- the simulator finished, and
            # whether a few accepted steps matter is the caller's judgement --
            # but it is said, in words, where `message` is already shown (the
            # agent tools return it, the optimiser prints it), and counted in
            # `extra` for code.
            message = (
                f"OPM accepted {unconverged} of {time_steps} time steps without converging "
                f"('Solver failed to converge' in {log_name}); the solution may not be valid. "
                "A minimum time step larger than the report steps is a common cause "
                "(--enable-tuning with no TUNING record in the deck)."
            )

        return RunResult(
            case=case_name,
            simulator="opm-flow",
            ok=ok,
            wall_time=wall_time,
            deck=deck_file,
            output_dir=output_dir,
            message=message,
            solver_time=float(solver_match.group(1)) if solver_match else None,
            n_cells=int(cells_match.group(1)) if cells_match else None,
            extra={
                "log": stdout,
                "returncode": proc.returncode,
                "time_steps": time_steps,
                "unconverged_steps": unconverged,
                # Present only when the cause is known: see abort_report().
                **({"failure": failure} if failure else {}),
            },
            _loader=loader,
        )
