#!/usr/bin/env python
"""Run every case through every simulator and report the timings.

Covers the Egg model, Brugge, Norne and all five Johansen models, through OPM
Flow and JutulDarcy. Writes a timing table (stdout, plus CSV and JSON) and a bar
chart.

Sleipner is excluded from the default sweep: at two million cells it takes hours
per simulator, which is not a benchmark so much as an afternoon. Ask for it by
name to include it.

    ./examples/benchmark.py                            # the default sweep
    ./examples/benchmark.py --case egg --case johansen-npd5
    ./examples/benchmark.py --case sleipner            # hours, opt-in
    ./examples/benchmark.py --injection-years 5 --migration-years 5
    ./examples/benchmark.py --skip-fullfield           # the slow Johansen one

Reading the numbers: JutulDarcy runs in process, so its time is pure solve,
while OPM Flow runs in a container and its time includes container start-up
(about a second) and writing Eclipse output to disk. Julia's JIT is compiled
before the first timed run unless --no-warmup is given.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runsim.cases import (  # noqa: E402
    CASES,
    SIMULATORS,
    default_output_dir,
    make_simulator,
    run_case,
)
from runsim.io.results import results_table  # noqa: E402
from runsim.viz.comparison import plot_timings, save_figure  # noqa: E402

#: Cases the default sweep covers. Sleipner is left out on purpose -- see above.
DEFAULT_CASES = [name for name in CASES if name != "sleipner"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--case",
        action="append",
        choices=list(CASES),
        help="Case to run; repeat for several. Default: everything except sleipner.",
    )
    parser.add_argument(
        "--simulator",
        action="append",
        choices=list(SIMULATORS),
        help="Simulator to run; repeat for several. Default: both.",
    )
    parser.add_argument("--injection-years", type=int, default=25, help="Johansen only.")
    parser.add_argument("--migration-years", type=int, default=25, help="Johansen only.")
    parser.add_argument(
        "--skip-fullfield",
        action="store_true",
        help="Leave out johansen-fullfield, by far the most expensive case.",
    )
    parser.add_argument("--datasets-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    cases = args.case or DEFAULT_CASES
    if args.skip_fullfield:
        cases = [c for c in cases if c != "johansen-fullfield"]
    simulators = tuple(args.simulator) if args.simulator else SIMULATORS

    print("=" * 78)
    print("runsim benchmark")
    print(f"Cases:      {', '.join(cases)}")
    print(f"Simulators: {', '.join(simulators)}")
    print("=" * 78)

    for name in simulators:
        simulator = make_simulator(name)
        available = simulator.is_available()
        print(f"  {name:12s} available={available!s:5s}  {simulator.version()}")
        if not available:
            print(f"  -> install it first; see simulators/{name.split('-')[0]}/README.md")

    all_runs = []
    warmup = not args.no_warmup
    started = time.perf_counter()

    for case in cases:
        print(f"\n--- {case}: {CASES[case].description} ---")
        johansen_options = (
            {}
            if CASES[case].family != "johansen"
            else {
                "injection_years": args.injection_years,
                "migration_years": args.migration_years,
            }
        )
        runs = run_case(
            case,
            simulators=simulators,
            datasets_dir=args.datasets_dir,
            output_dir=args.output_dir,
            warmup=warmup,
            **johansen_options,
        )
        warmup = False  # Julia stays warm for the rest of the process.
        all_runs.extend(runs)
        for run in runs:
            status = "ok" if run.ok else f"FAILED -- {run.message[:110]}"
            print(f"  {run.simulator:12s} {run.wall_time:7.1f}s  cells={run.n_cells}  {status}")

    elapsed = time.perf_counter() - started
    print()
    print("=" * 78)
    print(results_table(all_runs))
    print(f"\nTotal sweep: {elapsed:.0f}s")

    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir()
    rows = [run.as_row() for run in all_runs]

    csv_path = output_dir / "benchmark.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    json_path = output_dir / "benchmark.json"
    json_path.write_text(json.dumps({"total_seconds": round(elapsed, 1), "runs": rows}, indent=2))
    print(f"Wrote {csv_path}\n      {json_path}")

    if not args.no_plots:
        figure = save_figure(
            plot_timings(all_runs, title="runsim benchmark: wall-clock by simulator"),
            output_dir / "figures" / "benchmark_timings.png",
        )
        print(f"      {figure}")

    return 0 if all(run.ok for run in all_runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
