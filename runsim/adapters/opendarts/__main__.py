"""``python -m runsim.adapters.opendarts --deck CASE.DATA --out DIR``: run a deck and write the Eclipse result files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from runsim.adapters import missing_extra
from runsim.adapters.deck import DeckError
from runsim.adapters.opendarts.runner import OpenDartsError, run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m runsim.adapters.opendarts", description=__doc__)
    ap.add_argument("--deck", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-dt-days", type=float, default=10.0)
    args = ap.parse_args(argv)
    missing = missing_extra()
    if missing:
        print(f"Error: {missing}", flush=True)
        return 1
    # After the check: the writer imports resfo, which the ``adapters`` extra installs.
    from runsim.adapters.eclipse.writer import write_eclipse

    out = Path(args.out)
    try:
        exp = run(
            args.deck,
            out,
            on_line=lambda line: print(line, flush=True),
            max_dt_days=args.max_dt_days,
        )
        written = write_eclipse(exp, out)
    except (DeckError, OpenDartsError) as exc:
        print(f"Error: {exc}", flush=True)
        return 1
    for note in written.notes:
        print(f"Warning: {note}", flush=True)
    print(
        f"Simulation complete. {exp.n_steps} report steps, {exp.n_active:,} active cells; wrote "
        + ", ".join(sorted(Path(p).suffix.lstrip(".") for p in written.values())),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
