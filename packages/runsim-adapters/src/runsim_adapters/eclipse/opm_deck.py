"""
The OPM parser's view of an Eclipse deck, for the deck editor: run only in a child process of the API, never imported with ``opm`` loaded in
the API process (a wheel that fails to load, or a parse that crashes or hangs, must not take the API down).

    python -I -m runsim_adapters.eclipse.opm_deck <op> <json args>

prints one JSON document to stdout and nothing else (the file descriptor the simulator libraries write to is pointed at stderr while they
run). The operations:

* ``probe`` ``{}``: ``{"available": true, "version": "2026.4"}``, or ``{"available": false, "reason": "import failed: <first line>"}``.
* ``diagnostics`` ``{"path", "strict"}``: ``{"problems": [{file, line, keyword, severity, message}]}`` (:func:`diagnostics`).
* ``summary`` ``{"path"}``: :func:`summary`.
* ``keyword`` ``{"name"}``: :func:`keyword_help`.

The caller (``server/decks/opm.py``) runs this in a private snapshot of the deck and the files it INCLUDEs (the only files there), as the
current folder, after refusing decks that would make OPM read or run other files; nothing here decides what may be read. The child limits
itself: address space (:data:`MEMORY`), the size of a file it writes (:data:`FILE_SIZE`) and, on Linux, the processes and threads it may
start (:data:`EXTRA_TASKS` more than the user runs already).

**What the installed wheel offers** (``opm`` 2026.4, the pip wheel of opm-common): ``Parser(add_default=True)`` with ``parse(file)``,
``parse(file, context)``, ``parse_string(text)``, ``parse_string(text, context)`` and ``parser[name]`` (a ``ParserKeyword`` that says only
its ``name``: the wheel carries no keyword documentation); ``ParseContext()`` / ``ParseContext([(key, action)])`` with ``update(key,
action)`` and ``ignore_keyword(name)``, keys may hold ``*``; ``action.throw|warn|ignore``; ``EclipseState(deck)``, ``Schedule(deck, state)``.
A parse error is raised as an exception whose text names the keyword, the file and the line; warnings go to OPM's log, which the wheel does
not hand back, so only errors are reported.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Any

MAX_ROUNDS = 8  # parses of one deck while unknown keywords are found and skipped
MAX_PROBLEMS = 50
MAX_MESSAGE = 400  # characters of OPM's words kept per problem
MAX_KEYWORDS = 400  # keywords of the deck the summary lists with their item names
MAX_STEPS = 400  # report steps the summary looks at for the wells' connections
BUDGET = 15.0  # seconds of work, inside the caller's limit
MEMORY = 3 * 1024**3  # bytes of address space the child may take (where the system lets it be set)
FILE_SIZE = (
    100 * 1024 * 1024
)  # the largest file the child may write (the snapshot's cap; it writes none)
EXTRA_TASKS = 16  # processes or threads the child may start beyond what its user runs (Linux)

# what flow does by default (FlowGenericVanguard's parse context when strict parsing is off), plus a missing INCLUDE raised rather than
# ending the process, and a keyword longer than 8 characters an error (OPM would cut it to 8 and read it as that keyword)
LENIENT = [
    ("PARSE_RANDOM_SLASH", "ignore"),
    ("PARSE_MISSING_DIMS_KEYWORD", "warn"),
    ("SUMMARY_UNKNOWN_WELL", "warn"),
    ("SUMMARY_UNKNOWN_GROUP", "warn"),
    ("PARSE_MISSING_INCLUDE", "throw"),
    ("PARSE_LONG_KEYWORD", "throw"),
]
STRICT = [("*", "throw")]
PHASES = [
    "OIL",
    "WATER",
    "GAS",
    "DISGAS",
    "VAPOIL",
    "VAPWAT",
    "DISGASW",
    "SOLVENT",
    "POLYMER",
    "FOAM",
    "BRINE",
    "THERMAL",
    "CO2STORE",
    "H2STORE",
]
REGIONS = ["FIPNUM", "SATNUM", "PVTNUM", "EQLNUM", "IMBNUM", "ROCKNUM", "MULTNUM", "OPERNUM"]
UNITS = ["METRIC", "FIELD", "LAB", "PVT-M"]

_KEYWORD = re.compile(r"Problem with keyword\s+(\S+)")
_WHERE = re.compile(r"\bIn\s+(.+?)\s+line\s+(\d+)")
_UNKNOWN = re.compile(
    r"(unknown|unrecognized|not recognized|not a known)\b.*\bkeyword|keyword\b.*\b(unknown|not recognized|not known)",
    re.IGNORECASE | re.DOTALL,
)
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_+-]{0,7}")
_PATHLIKE = re.compile(r"(?:[A-Za-z]:)?(?:[/\\][^\s/\\'\"():,]+)+[/\\]?")


# ── the operations (inside the child only) ─────────────────────────────────────


def _opm():
    import opm.io as io  # here, never at module import

    return io


def _context(io: Any, pairs: list[tuple[str, str]]) -> Any:
    return io.ParseContext([(key, getattr(io.action, name)) for key, name in pairs])


def _call(obj: Any, name: str, *args: Any) -> Any:
    """``obj.name(*args)`` when it is a method, ``obj.name`` when it is a property (the bindings have both kinds)."""
    value = getattr(obj, name)
    return value(*args) if callable(value) else value


def _short(text: str, limit: int = MAX_MESSAGE) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _problem(exc: BaseException, default_file: str | None, severity: str = "error") -> dict:
    """A problem from OPM's exception text: ``Problem with keyword K`` / ``In <file> line <n>`` / the reason."""
    text = str(exc) or type(exc).__name__
    keyword = m.group(1) if (m := _KEYWORD.search(text)) else None
    where = _WHERE.search(text)
    file = where.group(1).strip() if where else default_file
    line = int(where.group(2)) if where else 1
    reason = (
        "\n".join(
            part
            for part in text.splitlines()
            if part.strip() and not _KEYWORD.search(part) and not _WHERE.search(part)
        )
        or text
    )
    message = _short(f"{keyword}: {reason}" if keyword and keyword not in reason else reason)
    return {
        "file": file,
        "line": max(1, line),
        "keyword": keyword,
        "severity": severity,
        "message": message,
    }


def _parse(io: Any, parser: Any, path: str, text: str | None, ctx: Any) -> Any:
    return parser.parse_string(text, ctx) if text is not None else parser.parse(path, ctx)


def diagnostics(path: str, strict: bool, text: str | None = None) -> list[dict]:
    """OPM's errors in the deck at ``path`` (or in ``text``, read with the current folder as the deck's): each
    ``{file, line, keyword, severity, message}``, ``file`` the absolute file OPM names (None: the deck), ``line`` 1-based.

    Strict: every input error OPM knows of is one (``("*", throw)``); lenient (the default): flow's own default. The deck is parsed again
    after each unknown keyword, with that keyword skipped, so several are listed (up to :data:`MAX_ROUNDS`); any other parse error ends the
    parse. A deck that parses is then made into OPM's ``EclipseState`` and ``Schedule``, whose errors are listed too."""
    io = _opm()
    started = time.monotonic()
    parser = io.Parser()
    ctx = _context(io, STRICT if strict else LENIENT)
    found: list[dict] = []
    skipped: set[str] = set()
    deck = None
    for _ in range(MAX_ROUNDS):
        try:
            deck = _parse(io, parser, path, text, ctx)
            break
        except Exception as exc:  # noqa: BLE001  (OPM's errors arrive as RuntimeError, ValueError, ...)
            problem = _problem(exc, None if text is not None else path)
            found.append(problem)
            keyword = problem["keyword"]
            if (
                not keyword
                or not _UNKNOWN.search(str(exc))
                or keyword in skipped
                or time.monotonic() - started > BUDGET
            ):
                break
            skipped.add(keyword)
            ctx.ignore_keyword(keyword)
    if deck is not None and len(found) < MAX_PROBLEMS:
        try:
            state = io.EclipseState(deck)
            io.Schedule(deck, state)
        except Exception as exc:  # noqa: BLE001
            found.append(_problem(exc, None if text is not None else path))
    return found[:MAX_PROBLEMS]


def _deck(io: Any, path: str) -> tuple[Any, list[str]]:
    """The deck parsed leniently, else with every input error ignored (a summary of a deck with a slip is still worth having)."""
    parser = io.Parser()
    try:
        return parser.parse(path, _context(io, LENIENT)), []
    except Exception as exc:  # noqa: BLE001
        first = _problem(exc, path)
        deck = parser.parse(path, _context(io, [("*", "ignore")]))
        return deck, [
            f"Read with OPM's input errors ignored: line {first['line']}: {first['message']}"
        ]


def _in(deck: Any, name: str) -> bool:
    try:
        return name in deck
    except Exception:  # noqa: BLE001
        return False


def _item_names(record: Any) -> list[str]:
    names = []
    for i in range(len(record)):
        try:
            names.append(str(_call(record[i], "name")))
        except Exception:  # noqa: BLE001
            break
    return names


def _keywords(deck: Any) -> dict[str, dict]:
    """The deck's keywords (file order, at most :data:`MAX_KEYWORDS`) with how often each is there and its first record's item names."""
    out: dict[str, dict] = {}
    try:
        for i in range(len(deck)):
            kw = deck[i]
            name = str(_call(kw, "name"))
            if name in out:
                out[name]["count"] += 1
                continue
            if len(out) >= MAX_KEYWORDS:
                continue
            items: list[str] = []
            try:
                if len(kw) > 0:
                    items = _item_names(kw[0])
            except Exception:  # noqa: BLE001
                items = []
            out[name] = {"count": 1, "items": items}
    except Exception:  # noqa: BLE001
        pass
    return out


def _regions(state: Any) -> dict[str, int]:
    """How many distinct values each region array of the model holds."""
    out: dict[str, int] = {}
    try:
        props = _call(state, "field_props")
    except Exception:  # noqa: BLE001
        return out
    for name in REGIONS:
        try:
            if name not in props:
                continue
            values = props[name] if not hasattr(props, "get_int") else props.get_int(name)
            out[name] = len({int(v) for v in values})
        except Exception:  # noqa: BLE001
            continue
    return out


def _wells(schedule: Any) -> list[dict]:
    """Each well with its type and its most connections at any report step looked at (at most :data:`MAX_STEPS`, spread evenly)."""
    wells: dict[str, dict] = {}
    try:
        steps = len(schedule)
    except Exception:  # noqa: BLE001
        steps = 1
    look = (
        sorted({round(i * (steps - 1) / (MAX_STEPS - 1)) for i in range(MAX_STEPS)})
        if steps > MAX_STEPS
        else range(steps)
    )
    for step in look:
        try:
            listed = schedule.get_wells(step)
        except Exception:  # noqa: BLE001
            continue
        for well in listed:
            try:
                name = str(_call(well, "name"))
                connections = len(_call(well, "connections"))
            except Exception:  # noqa: BLE001
                continue
            w = wells.setdefault(
                name, {"name": name, "type": None, "group": None, "completions": 0}
            )
            w["completions"] = max(w["completions"], connections)
            for kind, attr in (("producer", "isproducer"), ("injector", "isinjector")):
                try:
                    if _call(well, attr):
                        w["type"] = kind
                except Exception:  # noqa: BLE001
                    pass
            try:
                w["group"] = str(_call(well, "group"))
            except Exception:  # noqa: BLE001
                pass
    return sorted(wells.values(), key=lambda w: w["name"])


def summary(path: str) -> dict:
    """``{title, units, grid: {nx, ny, nz, active, cells}, start, end, steps, phases, wells: [{name, type, group, completions}], regions:
    {FIPNUM: n, ...}, keywords: {NAME: {count, items}}, notes}``; a part OPM cannot give is null (and a note says why)."""
    io = _opm()
    deck, notes = _deck(io, path)
    out: dict[str, Any] = {
        "title": None,
        "units": None,
        "grid": None,
        "start": None,
        "end": None,
        "steps": None,
        "phases": [p for p in PHASES if _in(deck, p)],
        "wells": [],
        "regions": {},
        "keywords": _keywords(deck),
        "notes": notes,
    }
    try:
        out["units"] = str(_call(_call(deck, "active_unit_system"), "name"))
    except Exception:  # noqa: BLE001
        out["units"] = next((u for u in UNITS if _in(deck, u)), None)
    try:
        state = io.EclipseState(deck)
    except Exception as exc:  # noqa: BLE001
        notes.append(f"OPM could not make the model: {_problem(exc, path)['message']}")
        return out
    try:
        out["title"] = str(_call(state, "title")) or None
    except Exception:  # noqa: BLE001
        pass
    try:
        grid = _call(state, "grid")
        out["grid"] = {
            "nx": int(_call(grid, "nx")),
            "ny": int(_call(grid, "ny")),
            "nz": int(_call(grid, "nz")),
            "active": int(_call(grid, "nactive")),
            "cells": int(_call(grid, "cartesianSize")),
        }
    except Exception as exc:  # noqa: BLE001
        notes.append(f"No grid: {_short(str(exc), 120)}")
    out["regions"] = _regions(state)
    try:
        schedule = io.Schedule(deck, state)
    except Exception as exc:  # noqa: BLE001
        notes.append(f"OPM could not read the schedule: {_problem(exc, path)['message']}")
        return out
    for key, attr in (("start", "start"), ("end", "end")):
        try:
            out[key] = _call(schedule, attr).isoformat()
        except Exception:  # noqa: BLE001
            pass
    try:
        out["steps"] = len(schedule)
    except Exception:  # noqa: BLE001
        pass
    out["wells"] = _wells(schedule)
    return out


def keyword_help(name: str) -> dict | None:
    """What OPM's parser knows of keyword ``name``: ``{name, known, items}`` (``items``: the item names of one record, when a record of it
    can be made from nothing but defaults), or None for a name that is not a keyword's. The wheel has no keyword descriptions."""
    if not _NAME.fullmatch(name or ""):
        return None
    name = name.upper()
    io = _opm()
    parser = io.Parser()
    try:
        parser[name]
        known = True
    except Exception:  # noqa: BLE001
        known = False
    items: list[str] = []
    if known:
        ctx = _context(io, [("*", "ignore")])
        for text in (f"{name}\n1* /\n", f"{name}\n/\n"):
            try:
                deck = parser.parse_string(text, ctx)
                if _in(deck, name):
                    kw = deck[name]
                    if len(kw) > 0:
                        items = _item_names(kw[0])
                if items:
                    break
            except Exception:  # noqa: BLE001
                continue
    return {"name": name, "known": known, "items": items}


def probe() -> dict:
    try:
        _opm()
    except BaseException as exc:  # noqa: BLE001  (an ImportError, an OSError from the loader, ...)
        first = (str(exc).strip().splitlines() or [type(exc).__name__])[0]
        return {
            "available": False,
            "version": None,
            "reason": f"import failed: {_strip_paths(first)}",
        }
    try:
        from importlib.metadata import version

        found = version("opm")
    except Exception:  # noqa: BLE001
        found = None
    return {"available": True, "version": found, "reason": None}


def _strip_paths(text: str) -> str:
    """``text`` with every path in it cut to its last part (a reason is shown to people; the server's folders are not)."""
    return _short(
        _PATHLIKE.sub(lambda m: os.path.basename(m.group().rstrip("/\\")) or m.group(), text), 200
    )


# ── the child's entry point ────────────────────────────────────────────────────


def _tasks_of_user() -> int | None:
    """How many processes and threads this user runs (Linux, from /proc); None elsewhere."""
    if not sys.platform.startswith("linux"):
        return None
    uid, count = os.getuid(), 0
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/status") as fh:
                status = fh.read()
        except OSError:
            continue
        uid_line = re.search(r"^Uid:\s+(\d+)", status, re.MULTILINE)
        threads = re.search(r"^Threads:\s+(\d+)", status, re.MULTILINE)
        if uid_line and int(uid_line.group(1)) == uid:
            count += int(threads.group(1)) if threads else 1
    return count


def _limit() -> None:
    """Address space, written file size and (Linux) new processes or threads, each where the system lets it be set."""
    try:
        import resource
    except ImportError:
        return
    for name, value in (("RLIMIT_AS", MEMORY), ("RLIMIT_FSIZE", FILE_SIZE)):
        try:
            resource.setrlimit(getattr(resource, name), (value, value))
        except (AttributeError, ValueError, OSError):
            pass
    try:
        tasks = _tasks_of_user()
        if tasks is not None:
            resource.setrlimit(resource.RLIMIT_NPROC, (tasks + EXTRA_TASKS, tasks + EXTRA_TASKS))
    except (AttributeError, ValueError, OSError):
        pass


def run(op: str, args: dict) -> Any:
    if op == "probe":
        return probe()
    if op == "diagnostics":
        return {"problems": diagnostics(str(args["path"]), bool(args.get("strict")))}
    if op == "summary":
        return summary(str(args["path"]))
    if op == "keyword":
        return {"keyword": keyword_help(str(args.get("name", "")))}
    raise ValueError(f"unknown operation {op!r}")


def main(argv: list[str]) -> int:
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # whatever the libraries print goes to stderr, not into the answer
    sys.stdout = sys.stderr
    if len(argv) != 2:
        out.write(json.dumps({"error": "usage: opm_deck <op> <json args>"}))
        out.close()
        return 2
    _limit()
    try:
        answer = run(argv[0], json.loads(argv[1]))
        code = 0
    except Exception as exc:  # noqa: BLE001
        answer, code = (
            {
                "error": _strip_paths(
                    str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
                )
            },
            1,
        )
    out.write(json.dumps(answer, ensure_ascii=True, default=str))
    out.flush()
    out.close()
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
