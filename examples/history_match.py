#!/usr/bin/env python
"""Assisted history matching: fit a deck's multipliers to observed data.

    ./examples/history_match.py --deck CASE.DATA --observed history.csv
    ./examples/history_match.py --deck CASE.DATA --observed history.csv --layers 1 3
    ./examples/history_match.py --deck CASE.DATA --observed history.csv \
        --backend cma-es --evaluations 60
    ./examples/history_match.py --setup job.json          # a saved setup, as JSON

The counterpart of ``optimize.py``. That one maximises value by changing well
rates on a built-in case; this one minimises the misfit to measured history by
changing rock multipliers on **any deck**.

The job is a :class:`~runsim.optimize.OptimizationSetup` -- plain data, which
reads and writes JSON. So the same job can be written here, by a web form, or by
an agent, and ``--save`` writes it out to be re-run or sent elsewhere.

What the misfit needs, and gets automatically:

  * the deck's ``START`` date, to map a dated observation onto a day of the run.
    ``DeckCase`` reads it; without it every evaluation fails.
  * an error scale per point: the observation's own sigma, else ``--sigma``,
    else ``--relative`` times the observed magnitude.

The observed CSV wants columns ``date, well, quantity, value`` and optionally
``sigma``; use ``FIELD`` as the well for a field quantity such as ``FOPT``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runsim.optimize import (  # noqa: E402
    OptimizationSetup,
    ParameterSet,
    ParameterSpec,
    run_setup,
)
from runsim.optimize.observed import ObservedData  # noqa: E402
from runsim.optimize.terms import MisfitTerm, WeightedObjective  # noqa: E402

PROPERTIES = ("PERMX", "PERMY", "PERMZ", "PORO")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--setup", help="Run a saved setup (JSON) and ignore the options below.")
    parser.add_argument("--deck", help="The deck to match.")
    parser.add_argument("--observed", help="CSV of observed data.")
    parser.add_argument(
        "--property",
        action="append",
        choices=PROPERTIES,
        default=None,
        help="Which property to vary; repeatable. Default: PERMX.",
    )
    parser.add_argument(
        "--layers",
        nargs=2,
        type=int,
        metavar=("FIRST", "LAST"),
        help="Vary a multiplier over layers FIRST..LAST (1-based, inclusive).",
    )
    parser.add_argument("--region-keyword", help="Vary per region, e.g. FIPNUM.")
    parser.add_argument("--region", type=int, action="append", help="Region id; repeatable.")
    parser.add_argument(
        "--bounds", nargs=2, type=float, default=(0.1, 10.0), metavar=("LOW", "HIGH")
    )
    parser.add_argument(
        "--quantity", action="append", help="Observed quantity to match; repeatable."
    )
    parser.add_argument("--sigma", type=float, help="Error scale for every point.")
    parser.add_argument("--relative", type=float, help="Error scale as a fraction of each value.")
    parser.add_argument("--simulator", default="opm-flow")
    parser.add_argument("--backend", default="cma-es")
    parser.add_argument("--evaluations", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", default="output/history-match")
    parser.add_argument("--save", help="Write the setup to this path as JSON and exit.")
    parser.add_argument("--store", help="RunStore root to save the finished run under.")
    return parser.parse_args(argv)


def build_parameters(args: argparse.Namespace) -> ParameterSet:
    """One multiplier per property per region (or one per property over layers)."""
    low, high = args.bounds
    properties = args.property or ["PERMX"]
    specs: list[ParameterSpec] = []

    for prop in properties:
        if args.region_keyword:
            for region in args.region or [1]:
                specs.append(
                    ParameterSpec(
                        id=f"{prop}@{args.region_keyword}{region}",
                        kind="multiplier",
                        target={
                            "prop": prop,
                            "mode": "multiply",
                            "region_keyword": args.region_keyword,
                            "region_id": region,
                        },
                        lower=low,
                        upper=high,
                        initial=1.0,
                        # A multiplier is a ratio, so the search is better behaved
                        # on its logarithm: halving and doubling are then the same
                        # size of step.
                        transform="log",
                        unit="x",
                    )
                )
        else:
            first, last = args.layers or (1, 1)
            specs.append(
                ParameterSpec(
                    id=f"{prop}@k{first}-{last}",
                    kind="multiplier",
                    target={"prop": prop, "mode": "multiply", "k_range": [first, last]},
                    lower=low,
                    upper=high,
                    initial=1.0,
                    transform="log",
                    unit="x",
                )
            )
    return ParameterSet(specs)


def build_setup(args: argparse.Namespace) -> OptimizationSetup:
    if not args.deck or not args.observed:
        raise SystemExit("--deck and --observed are both needed (or use --setup)")

    observed = ObservedData.from_csv(args.observed)
    quantities = args.quantity or observed.quantities
    if not quantities:
        raise SystemExit(f"{args.observed} holds no observations this can match")

    terms = [
        (
            1.0,
            MisfitTerm(
                id=f"misfit-{quantity}",
                quantity=quantity,
                observed=observed,
                sigma=args.sigma,
                relative=args.relative,
            ),
        )
        for quantity in quantities
    ]

    return OptimizationSetup(
        name=Path(args.deck).stem.lower() + "-history-match",
        mode="history_match",
        simulator=args.simulator,
        deck=str(Path(args.deck).resolve()),
        parameters=build_parameters(args),
        objective=WeightedObjective(terms, name="misfit"),
        observed=observed,
        optimiser={"name": args.backend, "options": {}},
        budget={"max_evaluations": args.evaluations},
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.setup:
        setup = OptimizationSetup.from_dict(json.loads(Path(args.setup).read_text()))
    else:
        setup = build_setup(args)

    problems = setup.validate()
    if problems:
        print("The setup is not ready to run:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    if args.save:
        Path(args.save).write_text(json.dumps(setup.to_dict(), indent=2, default=str))
        print(f"Wrote {args.save}. Run it with --setup {args.save}.")
        return 0

    print(f"{setup.name}: {len(setup.parameters.ids)} multiplier(s) on {setup.simulator}")
    print(f"  matching   : {', '.join(setup.observed.quantities)}")
    budget = setup.budget["max_evaluations"]
    print(f"  budget     : {budget} evaluations, {setup.optimiser['name']}")

    try:
        result = run_setup(setup, output_dir=args.output_dir)
    except RuntimeError as exc:
        # Every evaluation failed -- usually the simulator cannot run here. A
        # message beats a traceback for something run from a shell.
        print(f"\n  the run produced nothing: {exc}")
        return 1

    print()
    print(f"  evaluations: {result.n_evaluations} in {result.wall_time:.0f} s")
    print(f"  misfit     : {-result.baseline_value:,.4g} -> {-result.best_value:,.4g}")
    for name, value in setup.parameters.physical(result.best_controls).items():
        print(f"  {name:28} {value:.4g}")

    if args.store:
        from runsim.io.store import RunStore

        path = RunStore(args.store).save(setup.name, result)
        print(f"  stored     : {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
