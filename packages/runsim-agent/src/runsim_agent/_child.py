"""The body of a job's child process.

Run as ``python -m runsim_agent._child <job-dir>``. Reads ``work.json`` from the
directory, imports the entrypoint it names, calls it with the payload, and writes
``result.json`` or ``error.json`` beside it. Nothing is printed on the happy
path; the files are the protocol.

It runs in its own process so that a simulator can be killed (which is what makes
cancellation real), so that a crash cannot take the server with it, and so that a
backend needing the main thread -- JutulDarcy boots Julia -- has one.
"""

from __future__ import annotations

import importlib
import json
import sys
import traceback
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python -m runsim_agent._child <job-dir>", file=sys.stderr)
        return 2

    job_dir = Path(args[0])
    spec = json.loads((job_dir / "work.json").read_text())

    try:
        from runsim_agent.work import ENTRYPOINTS

        entrypoint = spec["entrypoint"]
        if entrypoint not in ENTRYPOINTS:
            raise ValueError(f"{entrypoint!r} is not a known entrypoint")

        module_name, _, function_name = entrypoint.partition(":")
        function = getattr(importlib.import_module(module_name), function_name)
        result = function(spec.get("payload") or {})
    except BaseException as exc:  # noqa: BLE001 -- a failed job is a report, not a crash
        _write_atomically(
            job_dir / "error.json",
            {
                "detail": f"{type(exc).__name__}: {exc}",
                "traceback": "".join(traceback.format_exception(exc))[-8000:],
            },
        )
        return 1

    _write_atomically(job_dir / "result.json", result)
    return 0


def _write_atomically(path: Path, payload: object) -> None:
    """Write JSON under a temporary name and rename it into place.

    The parent polls for these files and reads whichever appears, so it must
    never see half of one: a truncated ``error.json`` raised a
    ``JSONDecodeError`` out of ``JobStore.get`` rather than reporting the
    failure the child had gone to the trouble of recording.
    """
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    tmp.replace(path)


if __name__ == "__main__":  # pragma: no cover -- the child's own entry
    raise SystemExit(main())
