"""Jobs, because a reservoir simulation outlives a tool call -- and runs in its own process.

An OPM Flow run on Norne is about a minute; one optimisation stage is an hour. No
MCP or agent tool call survives that, so the tools that simulate *start* a job and
return its id, and the agent polls.

**Each job is a child process**, not a thread. Three reasons, and the first is the
one that forced it:

* ``import jutuldarcy`` boots Julia, and Julia only initialises on the **main
  thread** -- off it the import blocks for ever with no exception to catch. A
  child process has a main thread of its own, so a Julia backend can run as a
  job at all.
* **Cancellation can be real.** A thread cannot be killed. The child is started
  in its own process group, so cancelling signals the group and takes the
  simulator with it.
* A simulator that crashes, or exhausts memory, takes its own process down and
  not the server.

The price is that a child cannot be handed a closure: work is named by an
entrypoint from :data:`runsim_agent.work.ENTRYPOINTS` and given a JSON payload.
That is also a safety property -- a request cannot choose what code runs.

The store is a directory per job holding ``job.json`` (the record), ``work.json``
(what to run) and then ``result.json`` or ``error.json``. State therefore survives
the server being restarted, which an MCP server on stdio is, routinely.

A host that already has a job system (HTTP jobs, say) subclasses
:class:`JobStore` and overrides :meth:`submit`, leaving the tools and their
schemas untouched.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from runsim_agent.schemas import Job, JobList

__all__ = ["JobStore", "default_jobs_dir"]


#: How far past a job's wall-clock budget the store lets it run before killing
#: it. The budget itself is the *soft* stop, honoured inside the search by
#: ``OptimizationProblem``: it stops starting evaluations and the search ends
#: with the best of what ran. This is the backstop for the case where that does
#: not happen -- a single simulation that hangs, a backend that ignores the
#: problem, a child wedged in a container start -- so it is deliberately not
#: tight: killing a search that was about to finish cleanly loses more than
#: waiting a few more minutes.
HARD_DEADLINE_FACTOR = 1.2


def absolute_path(value: str | Path) -> str:
    """``value`` as an absolute path. A job runs in its own folder, so a relative path in its
    request would name a different file there than it did to the tool that checked it."""
    return str(Path(value).expanduser().resolve())


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def default_jobs_dir() -> Path:
    """Where jobs are kept: ``$RUNSIM_JOBS_DIR``, else ``<output>/jobs``."""
    env = os.environ.get("RUNSIM_JOBS_DIR")
    if env:
        return Path(env)
    from runsim.config import default_output_dir

    return Path(default_output_dir()) / "jobs"


def _alive(pid: int | None) -> bool:
    """Whether a process we did **not** start is still running.

    Only correct for a process this one did not spawn. For our own children see
    :meth:`JobStore._running`: an unreaped child is a zombie, and a zombie
    answers this with True for ever.
    """
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # someone else's process, but it exists
    return True


def _process_identity(pid: int) -> str | None:
    """Something that tells this process apart from a later one with the same pid.

    Pids are reused. A ``running`` record left behind by an earlier server can
    therefore name a process that is not this job's at all, and signalling *its*
    group would kill a stranger's -- the owner's shell, in the worst case. A
    start time tells them apart: Linux reports it in ``/proc/<pid>/stat``
    (field 22, clock ticks since boot), macOS and the BSDs through
    ``ps -o lstart``. ``None`` means it could not be read, which callers must
    treat as "cannot prove", not as a match.

    ``ps`` resolves to the second, so a pid reused *within the same second* as
    the original would still pass. That needs the pid space to wrap in under a
    second: this guards against a stale record, not against a race.
    """
    stat = Path(f"/proc/{pid}/stat")
    if stat.is_file():
        try:
            # "pid (comm) state ppid ...", and comm may hold spaces or ')', so
            # the last ") " is the only safe split; field 22 is then index 19.
            return "boot+" + stat.read_text().rsplit(") ", 1)[-1].split()[19]
        except (OSError, IndexError):
            return None
    try:
        done = subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None


class JobStore:
    """Jobs on disk, each run in a child process.

    Args:
        root: Directory for the job folders. Created on first write.
    """

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root) if root is not None else default_jobs_dir()
        #: Handles for children this process started, so they can be reaped.
        #: A child that is never waited on becomes a zombie, and a zombie still
        #: answers ``os.kill(pid, 0)`` -- so without this, a killed job would
        #: read as alive and the store would never settle it. Jobs started by an
        #: earlier process are not here; those are orphans, reparented to init
        #: and reaped by it, so the pid check is right for them.
        self._processes: dict[str, subprocess.Popen] = {}

    # ── storage ───────────────────────────────────────────────────────────────

    def _dir(self, job_id: str) -> Path:
        # Job ids are generated here, never taken from a caller verbatim, but the
        # id reaches this from `job_status(job_id)` -- so it is checked.
        if not job_id.replace("-", "").isalnum():
            raise ValueError(f"not a job id: {job_id!r}")
        return self.root / job_id

    def _write(self, record: dict[str, Any]) -> None:
        folder = self._dir(record["id"])
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "job.json"
        tmp = folder / "job.json.tmp"
        tmp.write_text(json.dumps(record, indent=2, default=str))
        tmp.replace(path)  # atomic: a reader never sees half a record

    def _read(self, job_id: str) -> dict[str, Any]:
        path = self._dir(job_id) / "job.json"
        if not path.is_file():
            raise KeyError(f"no such job: {job_id}")
        return json.loads(path.read_text())

    # ── the API the tools use ────────────────────────────────────────────────

    def submit(
        self,
        kind: str,
        entrypoint: str,
        payload: dict[str, Any],
        *,
        output_dir: str | None = None,
        detail: str = "",
        budget_minutes: float | None = None,
    ) -> Job:
        """Start a child process running ``entrypoint(payload)`` and return at once.

        Args:
            kind: ``"simulation"`` or ``"optimization"``.
            entrypoint: ``"module:function"``, which must be a key of
                :data:`runsim_agent.work.ENTRYPOINTS`. Refused otherwise, before
                anything is spawned.
            payload: JSON-able arguments -- the dump of the request model.
            output_dir: Recorded on the job, for the caller's convenience.
            detail: A one-line description, shown while it runs.
            budget_minutes: The job's own wall-clock budget, if it has one --
                ``budget.max_minutes`` for an optimisation. The store kills the
                process group at :data:`HARD_DEADLINE_FACTOR` times this, as a
                backstop behind the soft stop inside the search. Whatever the
                checkpoint cache has written survives, because it is on disk.

        Raises:
            ValueError: If ``entrypoint`` is not a known one.
        """
        from runsim_agent.work import ENTRYPOINTS

        if entrypoint not in ENTRYPOINTS:
            known = ", ".join(sorted(ENTRYPOINTS))
            raise ValueError(f"unknown job entrypoint {entrypoint!r}; known: {known}")

        job_id = uuid.uuid4().hex[:16]
        folder = self._dir(job_id)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "work.json").write_text(
            json.dumps({"entrypoint": entrypoint, "payload": payload}, indent=2, default=str)
        )

        # start_new_session puts the child in its own process group, which is what
        # lets cancellation signal the simulator the child started, not just the
        # child. Output is kept for diagnosis; the result arrives as a file.
        log = open(folder / "output.log", "wb")  # noqa: SIM115 -- owned by the child
        try:
            process = subprocess.Popen(
                [sys.executable, "-m", "runsim_agent._child", str(folder)],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
                cwd=str(folder),
            )
        finally:
            log.close()
        self._processes[job_id] = process

        record = {
            "id": job_id,
            "kind": kind,
            "state": "running",
            "created": _now(),
            "finished": None,
            "detail": detail,
            "output_dir": output_dir,
            "result": None,
            "pid": process.pid,
            "entrypoint": entrypoint,
            # Read now, while the pid is certainly this child's, so that a later
            # server can tell this process from one that reuses the pid.
            "process_identity": _process_identity(process.pid),
            # Wall clock, not the monotonic clock: the store is asked about this
            # job by whichever process is running later, and a restarted server
            # has to reach the same verdict.
            "hard_deadline": (
                None
                if budget_minutes is None
                else time.time() + float(budget_minutes) * 60.0 * HARD_DEADLINE_FACTOR
            ),
        }
        self._write(record)
        return Job.model_validate(_public(record))

    def get(self, job_id: str) -> Job:
        """One job, with its state brought up to date from disk.

        A child writes ``result.json`` or ``error.json`` and exits; nobody is
        waiting on it, so the state is settled here, when asked.
        """
        # Reap first, unconditionally. A child that exited and was never waited
        # on is a zombie: it still answers os.kill(pid, 0), so the store would
        # read it as alive, and in a long-running server they accumulate. The
        # settling branches below do not all consult the process, so reaping
        # cannot be left to them -- a job that wrote error.json and exited was
        # left a zombie for exactly that reason.
        self._reap(job_id)

        record = self._read(job_id)
        if record["state"] != "running":
            return Job.model_validate(_public(record))

        folder = self._dir(job_id)
        result_path, error_path = folder / "result.json", folder / "error.json"

        # A job that wrote its answer is finished, however late it is first asked about: the
        # record stays "running" until someone polls, so the backstop must not be applied to a
        # job that was done long before it was reached.
        if not result_path.is_file() and not error_path.is_file():
            overrun = self._past_hard_deadline(job_id, record)
            if overrun is not None:
                return overrun

        if result_path.is_file():
            record.update(
                state="succeeded",
                finished=record.get("finished") or _now(),
                result=json.loads(result_path.read_text()),
                detail="",
            )
        elif error_path.is_file():
            failure = json.loads(error_path.read_text())
            record.update(
                state="failed",
                finished=record.get("finished") or _now(),
                detail=failure.get("detail", "the job failed"),
            )
        elif not self._running(job_id, record):
            # Gone without writing either file: killed, or it died hard.
            tail = ""
            log = folder / "output.log"
            if log.is_file():
                tail = log.read_text(errors="replace")[-500:].strip()
            record.update(
                state="failed",
                finished=record.get("finished") or _now(),
                detail=(
                    "the job's process exited without a result"
                    + (f"; last output: {tail}" if tail else "")
                ),
            )
        else:
            return Job.model_validate(_public(record))  # still running

        self._write(record)
        return Job.model_validate(_public(record))

    def _past_hard_deadline(self, job_id: str, record: dict[str, Any]) -> Job | None:
        """Kill a job that has outrun its budget by the backstop factor.

        Here rather than in a timer because the store has no thread of its own:
        it is asked about a job when something polls, which is how the job layer
        works throughout. A job nobody asks about is not killed -- an honest
        limitation, written down rather than papered over with a watchdog this
        design cannot support.

        Returns the settled job when it killed one, otherwise ``None``.
        """
        deadline = record.get("hard_deadline")
        if deadline is None or time.time() < float(deadline):
            return None

        signalled = self._is_ours(job_id, record) and _signal_group(
            record.get("pid"), signal.SIGKILL
        )
        process = self._processes.get(job_id)
        if process is not None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass

        budget = (float(deadline) - _created_seconds(record)) / 60.0 / HARD_DEADLINE_FACTOR
        record.update(
            state="failed",
            finished=_now(),
            detail=(
                f"killed at the hard backstop: the job outran its {budget:.3g}-minute budget "
                f"by more than {HARD_DEADLINE_FACTOR:g}x"
                + ("" if signalled else ", and its process was already gone")
                + ". Anything the checkpoint cache wrote is on disk and a resumed "
                "search will pick it up."
            ),
        )
        self._write(record)
        return Job.model_validate(_public(record))

    def _reap(self, job_id: str) -> None:
        """Wait on this job's child if it has exited. Non-blocking."""
        process = self._processes.get(job_id)
        if process is not None:
            process.poll()

    def _is_ours(self, job_id: str, record: dict[str, Any]) -> bool:
        """Whether the recorded pid is still **this job's** process.

        True without a check for a child this process started: ``Popen`` holds
        the pid, so it cannot be reused while we hold it. For an orphan from an
        earlier server the pid alone proves nothing, so it is matched against the
        start time recorded at submit. Anything unverifiable is False -- failing
        to signal a live job is a nuisance; signalling a stranger's process group
        is not.
        """
        if job_id in self._processes:
            return True
        pid = record.get("pid")
        if pid is None or not _alive(pid):
            return False
        recorded = record.get("process_identity")
        if not recorded:
            return False  # a record written before this was kept: unprovable
        return _process_identity(pid) == recorded

    def _running(self, job_id: str, record: dict[str, Any]) -> bool:
        """Whether this job's process is still running, reaping it if it is not.

        ``poll()`` both tests and reaps a child of this process. A job from an
        earlier server has no handle here, so it falls back to the identity
        check: a pid that is alive but not provably this job's counts as **not**
        running, or a stale record would read as running for ever and the job
        would never settle.
        """
        process = self._processes.get(job_id)
        if process is not None:
            return process.poll() is None
        return self._is_ours(job_id, record)

    def list(self, *, limit: int = 50) -> JobList:
        """Jobs, newest first."""
        if not self.root.is_dir():
            return JobList(jobs=[])
        folders = sorted(
            (p for p in self.root.iterdir() if (p / "job.json").is_file()),
            key=lambda p: (p / "job.json").stat().st_mtime,
            reverse=True,
        )
        jobs = []
        for folder in folders[:limit]:
            try:
                jobs.append(self.get(folder.name))
            except (KeyError, ValueError, json.JSONDecodeError):
                continue  # a half-written or foreign folder is not a job
        return JobList(jobs=jobs)

    def cancel(self, job_id: str) -> Job:
        """Stop a job, for real.

        The child was started in its own process group, so the group is signalled
        -- ``SIGTERM``, then ``SIGKILL`` if it is still there -- which stops the
        simulator the child launched and not merely the child.
        """
        record = self._read(job_id)
        if record["state"] in ("succeeded", "failed", "cancelled"):
            return Job.model_validate(_public(record))

        pid = record.get("pid")
        ours = self._is_ours(job_id, record)
        killed = _signal_group(pid, signal.SIGTERM) if ours else False
        process = self._processes.get(job_id)
        if killed:
            if process is not None:
                try:
                    process.wait(timeout=5)  # also reaps it
                except subprocess.TimeoutExpired:
                    _signal_group(pid, signal.SIGKILL)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
            elif _alive(pid):
                _signal_group(pid, signal.SIGKILL)

        if killed:
            detail = "cancelled; the process group was signalled"
        elif ours or not _alive(pid):
            detail = "cancelled; its process was already gone"
        else:
            # Alive, but the record cannot be shown to belong to it. Saying so is
            # the honest answer; signalling on a guess is not.
            detail = (
                f"cancelled; nothing was signalled -- pid {pid} is running but could not be "
                "confirmed as this job's process (the record predates this server)"
            )
        record.update(state="cancelled", finished=_now(), detail=detail)
        self._write(record)
        return Job.model_validate(_public(record))


def _created_seconds(record: dict[str, Any]) -> float:
    """When the job was created, as a wall-clock time. ``0`` if it cannot be read."""
    from datetime import datetime

    try:
        return datetime.fromisoformat(str(record.get("created"))).timestamp()
    except (TypeError, ValueError):
        return 0.0


def _signal_group(pid: int | None, sig: int) -> bool:
    """Signal the child's whole process group. True when something was signalled."""
    if pid is None:
        return False
    try:
        os.killpg(os.getpgid(pid), sig)
    except (ProcessLookupError, PermissionError, OSError):
        return False
    return True


#: Record fields that are the store's own business: ``Job`` forbids extras, so
#: anything added to a record must be listed here or every submit fails.
_PRIVATE_FIELDS = ("pid", "entrypoint", "process_identity", "hard_deadline")


def _public(record: dict[str, Any]) -> dict[str, Any]:
    """The record without the fields that are ours (pid, entrypoint, identity)."""
    return {k: v for k, v in record.items() if k not in _PRIVATE_FIELDS}
