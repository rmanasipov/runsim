"""Checkpoint and resume: every finished evaluation is appended to a file, and a restarted search
reuses them.

The file is JSON lines. The first line is a header holding the setup's *signature*; each further
line is one evaluation (``x``, ``value``, ``values``, ``terms``, ``ok``, ``message``,
``wall_time``), written and flushed as soon as it finishes, so a search that dies loses at most the
run in flight. A last line cut off mid-write is dropped; damage anywhere else is an error rather
than a silent loss.

Reuse is by control vector (rounded to 12 significant digits). Failed evaluations are recorded but
never reused: a failed launch is often flaky, and running it again on resume is cheap next to
trusting it."""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from runsim.optimize.base import ControlSpec

__all__ = ["EvaluationCache", "resume_x0", "signature_of"]

_DIGITS = 12


def _key(x: Any) -> tuple[float, ...]:
    return tuple(float(f"{float(v):.{_DIGITS}g}") for v in np.asarray(x, dtype=float).ravel())


def signature_of(spec: ControlSpec, objective_dict: dict[str, Any], **context: Any) -> str:
    """A short hash of what a checkpoint's numbers depend on: the control names, bounds and total,
    the objective's description (which includes a digest of the observed data its misfit terms
    compare with), and anything else passed as keywords, such as ``deck=``, ``simulator=`` or
    ``start_date=``."""
    payload = {
        "names": list(spec.names),
        "lower": [float(v) for v in spec.lower],
        "upper": [float(v) for v in spec.upper],
        "total": spec.total,
        "total_mode": spec.total_mode,
        "groups": spec.groups,
        "objective": objective_dict,
        "context": context,
    }
    text = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class EvaluationCache:
    """The evaluations of one setup, kept in a file and in memory.

    Args:
        path: The JSON-lines file. Created (with its header) when missing. signature: From
        :func:`signature_of`. A file written under another signature raises ``ValueError``.
    """

    def __init__(self, path: str | Path, *, signature: str):
        self.path = Path(path)
        self.signature = signature
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []
        self._by_key: dict[tuple[float, ...], dict[str, Any]] = {}
        if self.path.exists() and self.path.stat().st_size > 0:
            self._load()
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._rewrite()

    def _load(self) -> None:
        lines = self.path.read_text().splitlines()
        try:
            header = json.loads(lines[0])
        except json.JSONDecodeError as exc:
            raise ValueError(f"{self.path} is not a checkpoint file (line 1: {exc})") from exc
        if not isinstance(header, dict) or header.get("signature") != self.signature:
            raise ValueError("the checkpoint belongs to a different setup")
        damaged_tail = False
        for number, line in enumerate(lines[1:], start=2):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                if number == len(lines):
                    damaged_tail = True  # the process died while writing it
                    break
                raise ValueError(f"{self.path}: line {number} is damaged ({exc})") from exc
            self._remember(record)
        ends_cleanly = self.path.read_text().endswith("\n")
        if damaged_tail or not ends_cleanly:
            self._rewrite()  # so the next record starts on a line of its own

    def _rewrite(self) -> None:
        with self.path.open("w") as handle:
            handle.write(json.dumps({"signature": self.signature}) + "\n")
            for record in self._records:
                handle.write(json.dumps(record) + "\n")

    def _remember(self, record: dict[str, Any]) -> None:
        self._records.append(record)
        if record.get("ok"):
            self._by_key[_key(record["x"])] = record

    def lookup(self, x: Any) -> dict[str, Any] | None:
        """The successful record for this control vector, or ``None``."""
        with self._lock:
            return self._by_key.get(_key(x))

    def add(self, evaluation: Any) -> None:
        """Append one finished :class:`~runsim.optimize.base.Evaluation` and flush it to disk."""
        record = {
            "x": [float(v) for v in np.asarray(evaluation.controls, dtype=float)],
            "value": float(evaluation.value),
            "values": {k: float(v) for k, v in evaluation.values.items()},
            "terms": {k: float(v) for k, v in evaluation.terms.items()},
            "ok": bool(evaluation.ok),
            "message": evaluation.message,
            "wall_time": float(evaluation.wall_time),
        }
        # The simulator's reason code for a failed run, when it gave one. Left out otherwise,
        # so a record of a successful evaluation is what it always was.
        if getattr(evaluation, "failure", ""):
            record["failure"] = str(evaluation.failure)
        with self._lock:
            with self.path.open("a") as handle:
                handle.write(json.dumps(record) + "\n")
                handle.flush()
            self._remember(record)

    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._records)

    def __len__(self) -> int:
        with self._lock:
            return len(self._records)


def resume_x0(cache: EvaluationCache, spec: ControlSpec) -> np.ndarray | None:
    """The best control vector in the cache (clipped into the spec's bounds), or ``None`` when
    nothing succeeded yet."""
    best = None
    for record in cache.records():
        if record["ok"] and (best is None or record["value"] > best["value"]):
            best = record
    return None if best is None else spec.clip(np.array(best["x"], dtype=float))
