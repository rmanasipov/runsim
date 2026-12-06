"""The Brugge benchmark.

TNO built Brugge for the 2008 SPE Applied Technology Workshop on closed-loop
reservoir management, and it remains the reference case for waterflood
optimisation. See Peters et al. (2010), *Results of the Brugge benchmark study
for flooding optimisation and history matching*, SPE Res Eval & Eng
13(3):391-405, `SPE-119094-PA <https://doi.org/10.2118/119094-PA>`_.

Where Egg is a 60x60x7 sketch with eight injectors, Brugge is a 139x48x9 field
(60,048 cells, 43,474 active) with **20 producers and 10 injectors** and a
decade of schedule -- the same optimisation problem at a scale where the answer
is not obvious. Every injector runs at the same 635.95 sm3/day behind a 180 bar
limit, which is a default rather than a design, and that is what an optimiser
improves on.

The schedule brings the injectors on stream one per month from September 2001 to
June 2002, so the field is only fully flooding for the last 7.5 years of the
ten-year run. Producers are on ``WCONPROD`` liquid-rate control with a ``WECON``
90% water-cut limit, so a well that waters out is shut in automatically -- which
is what gives the allocation problem its teeth.

Two phases, oil and water, so the objective is the discounted waterflood NPV
used for Egg.

One deliberate change to the published deck: its ``SUMMARY`` section requests
rates but no cumulative totals, so ``FOPT``/``FWPT``/``FWIT`` are simply absent
from the results. :meth:`BruggeCase.prepare` writes a copy that asks for them.
Nothing else about the model is touched.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from runsim.cases.base import Case
from runsim.optimize.base import ControlSpec
from runsim.optimize.objectives import NPVOilWater

__all__ = ["BruggeCase", "INJECTORS", "PRODUCERS", "BASE_RATE"]

#: The ten water injectors.
INJECTORS = [f"BR-I-{i}" for i in range(1, 11)]
#: The twenty producers.
PRODUCERS = [f"BR-P-{i}" for i in range(1, 21)]

#: Published per-injector water rate, sm3/day.
BASE_RATE = 635.95
#: Published injector BHP limit, bar.
INJECTOR_BHP_LIMIT = 180.0
#: DATES records in the published schedule (Feb 2000 - Jan 2010).
FULL_STEPS = 37
#: DATES index from which every injector is open, so rates can be reallocated.
FIRST_CONTROL_STEP = 30

#: Cumulative totals the published SUMMARY omits but the objective needs.
_EXTRA_SUMMARY = ("FOPT", "FWPT", "FWIT", "FLPT", "FOPTH", "FWIT")

#: Where the deck may sit under the datasets root.
_DECK_CANDIDATES = (
    Path("Brugge")
    / "Brugge-master"
    / "BRUGGE60K_FY-SF-KM-1-1_JAN2017"
    / "BRUGGE60K_FY-SF-KM-1-1.DATA",
    Path("Brugge") / "BRUGGE60K_FY-SF-KM-1-1_JAN2017" / "BRUGGE60K_FY-SF-KM-1-1.DATA",
    Path("Brugge") / "BRUGGE60K_FY-SF-KM-1-1.DATA",
)

# INCLUDE names sit on the line after the keyword, which itself often carries a
# "-- Generated : Petrel" comment.
_INCLUDE = re.compile(r"^INCLUDE[ \t]*(?:--[^\n]*)?\n[ \t]*'?([^'\n]+?)'?[ \t]*/", re.MULTILINE)
_WCONINJE = re.compile(r"^WCONINJE.*?^\s*/\s*$", re.MULTILINE | re.DOTALL)
_RPTRST = re.compile(r"^RPTRST\b[^\n]*\n(?:[^\n]*\n)*?[^\n]*/[ \t]*\n?", re.MULTILINE)
_DATES = re.compile(r"^DATES.*?^\s*/\s*$", re.MULTILINE | re.DOTALL)


class BruggeCase(Case):
    """Brugge: run the published waterflood, or optimise its injection rates."""

    name = "brugge"
    family = "brugge"
    description = "Brugge benchmark, 139x48x9 oil/water waterflood, 20 producers + 10 injectors"

    # ── Running ──────────────────────────────────────────────────────────

    def prepare(
        self,
        *,
        datasets_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        restart_output: bool = True,
        **_: Any,
    ) -> Path:
        """Write the published Brugge deck with cumulative totals in SUMMARY.

        Goes through the same writer as :meth:`apply_controls` with the rates
        left alone, so the base case and an optimiser's starting point are the
        same deck by construction.

        Args:
            restart_output: Keep the deck's ``RPTRST``. Each restart file is
                65 MB, which an optimiser multiplies by every candidate, so a
                search should turn this off -- and pass the same value here, or
                the two decks stop matching.
        """
        datasets, output = self._paths(datasets_dir, output_dir)
        return _write_deck(
            self.deck_path(datasets),
            output / "brugge" / "BRUGGE.DATA",
            rates=None,
            restart_output=restart_output,
        )

    @staticmethod
    def deck_path(datasets_dir: str | Path | None = None) -> Path:
        """Locate the published Brugge deck inside the dataset."""
        from runsim.config import default_datasets_dir

        root = Path(datasets_dir) if datasets_dir else default_datasets_dir()
        for candidate in _DECK_CANDIDATES:
            if (root / candidate).is_file():
                return root / candidate

        looked = "\n  ".join(str(root / c) for c in _DECK_CANDIDATES)
        raise FileNotFoundError(
            f"Brugge deck not found. Looked in:\n  {looked}\n"
            "The dataset is at https://github.com/TNO/Brugge"
        )

    # ── Optimizing ───────────────────────────────────────────────────────

    def control_spec(
        self,
        *,
        periods: int = 1,
        min_rate: float = 150.0,
        max_rate: float = 1300.0,
        fixed_total: bool = True,
        **_: Any,
    ) -> ControlSpec:
        """Injection rates as decision variables.

        Args:
            periods: Control periods. One set of rates for the whole run, or
                several so the allocation can follow the flood front, at
                ``10 * periods`` decision variables. Extra periods split the
                window in which every injector is open (mid-2002 onwards).
            min_rate, max_rate: Per-injector bounds, sm3/day.
            fixed_total: Hold total field injection at its published value
                (10 x 635.95 = 6359.5 sm3/day) so the optimiser redistributes
                rather than simply injecting more.
        """
        names = (
            list(INJECTORS)
            if periods == 1
            else [f"{w}@p{p}" for p in range(periods) for w in INJECTORS]
        )
        n = len(names)
        groups = (
            None
            if periods == 1
            else [
                list(range(p * len(INJECTORS), (p + 1) * len(INJECTORS))) for p in range(periods)
            ]
        )
        return ControlSpec(
            names=names,
            initial=np.full(n, BASE_RATE),
            lower=np.full(n, min_rate),
            upper=np.full(n, max_rate),
            unit="sm3/day",
            total=BASE_RATE * len(INJECTORS) if fixed_total else None,
            groups=groups,
        )

    def apply_controls(
        self,
        controls: np.ndarray,
        *,
        output_dir: str | Path,
        datasets_dir: str | Path | None = None,
        periods: int = 1,
        restart_output: bool = True,
        **_: Any,
    ) -> Path:
        """Write a Brugge deck whose injectors follow ``controls``.

        The deck's own includes -- grid, properties, VFP tables -- are referenced
        by absolute path, so only the small ``.DATA`` and a rewritten schedule are
        written per candidate.
        """
        datasets, _ = self._paths(datasets_dir, None)
        source = self.deck_path(datasets)
        rates = np.asarray(controls, dtype=float).reshape(periods, len(INJECTORS))
        return _write_deck(
            source,
            Path(output_dir) / "BRUGGE.DATA",
            rates=rates,
            restart_output=restart_output,
        )

    def default_objective(self, **options: Any) -> NPVOilWater:
        """Discounted waterflood NPV, as for Egg."""
        return NPVOilWater(**options)


def _write_deck(
    source: Path, target: Path, *, rates: np.ndarray | None, restart_output: bool = True
) -> Path:
    """Copy the deck with absolute includes, cumulative totals, and given rates.

    ``rates=None`` keeps the published rates, which is what makes the base case
    and ``apply_controls(spec.initial)`` the same model.
    """
    text = source.read_text(errors="replace")
    source_dir = source.parent
    target.parent.mkdir(parents=True, exist_ok=True)

    # The schedule lives in an include; it carries the WCONINJE blocks.
    schedule_name = next(
        (
            name
            for name in (m.group(1).strip() for m in _INCLUDE.finditer(text))
            if (source_dir / name).is_file()
            and "WCONINJE" in (source_dir / name).read_text(errors="replace")
        ),
        None,
    )
    if schedule_name is None:
        raise ValueError(f"No include with a WCONINJE block found next to {source}")

    schedule_target = target.parent / "SCHEDULE.INC"
    schedule_target.write_text(
        _rewrite_schedule((source_dir / schedule_name).read_text(errors="replace"), rates)
    )

    # Quote and absolutise every remaining include: an unquoted absolute path is
    # terminated at its first "/", which the parser reads as an empty record.
    def absolutise(match: re.Match) -> str:
        name = match.group(1).strip()
        if name == schedule_name:
            return f"INCLUDE\n  '{schedule_target}' /"
        resolved = source_dir / name
        return f"INCLUDE\n  '{resolved}' /" if resolved.exists() else match.group(0)

    text = _INCLUDE.sub(absolutise, text)

    # The published SUMMARY asks for rates only, so no cumulative totals reach
    # the results and the NPV has nothing to work with.
    extra = "\n".join(dict.fromkeys(_EXTRA_SUMMARY))
    banner = "-- cumulative totals the published SUMMARY omits (added by runsim)"
    text = text.replace("\nSCHEDULE", f"\n{banner}\n{extra}\n\nSCHEDULE", 1)

    if not restart_output:
        note = "-- RPTRST dropped by runsim: 65 MB per candidate is not worth keeping\n"
        text = _RPTRST.sub(note, text)
        for include in re.findall(r"^INCLUDE[^\n]*\n\s*'([^']+)'", text, re.MULTILINE):
            path = Path(include)
            if path.is_file() and _RPTRST.search(path.read_text(errors="replace")):
                stripped = target.parent / path.name
                stripped.write_text(_RPTRST.sub(note, path.read_text(errors="replace")))
                text = text.replace(include, str(stripped))

    target.write_text(text)
    return target


def _rewrite_schedule(text: str, rates: np.ndarray | None) -> str:
    """Apply per-period injection rates to a Brugge schedule.

    Period 0 rewrites the published ``WCONINJE`` blocks in place, preserving each
    well's open/shut sequencing. Later periods are new blocks inserted at DATES
    inside the window where every injector is already open, so a multi-period
    schedule is genuinely time-varying rather than a relabelling of the
    staggered start-up.
    """
    if rates is None:
        return text

    rates = np.atleast_2d(rates)
    periods = rates.shape[0]

    pieces, cursor = [], 0
    for block in _WCONINJE.finditer(text):
        pieces.append(text[cursor : block.start()])
        pieces.append(_wconinje_block(block.group(0), rates[0]))
        cursor = block.end()
    pieces.append(text[cursor:])
    text = "".join(pieces)

    if periods == 1:
        return text

    dates = [m.start() for m in _DATES.finditer(text)]
    window = len(dates) - FIRST_CONTROL_STEP
    if window < periods:
        raise ValueError(
            f"Brugge has {window} report steps after every injector opens, "
            f"which cannot carry {periods} control periods."
        )

    # Insert back to front so earlier offsets stay valid.
    for period in range(periods - 1, 0, -1):
        at = dates[FIRST_CONTROL_STEP + round(period * window / periods)]
        text = text[:at] + _new_wconinje(rates[period], period, periods) + text[at:]
    return text


def _new_wconinje(rates: np.ndarray, period: int, periods: int) -> str:
    """A full-field WCONINJE block for one control period."""
    records = "\n".join(
        f"  {well} WATER OPEN RATE {rate:.4f} 1* {INJECTOR_BHP_LIMIT:.4f} /"
        for well, rate in zip(INJECTORS, rates, strict=True)
    )
    return f"-- runsim control period {period + 1}/{periods}\nWCONINJE\n{records}\n  /\n\n"


def _wconinje_block(block: str, rates: np.ndarray) -> str:
    """Rewrite one WCONINJE block's rates, keeping each well's open/shut state."""
    lines = []
    for line in block.splitlines():
        stripped = line.split("--")[0].strip()
        matched = False
        for index, well in enumerate(INJECTORS):
            # Match the well name as a whole token, so BR-I-1 does not catch BR-I-10.
            if re.match(rf"^{re.escape(well)}\b", stripped):
                fields = stripped.rstrip("/").split()
                if len(fields) >= 5:
                    fields[4] = f"{rates[index]:.4f}"  # surface rate
                    lines.append("  " + " ".join(fields) + " /")
                    matched = True
                break
        if not matched:
            lines.append(line)
    return "\n".join(lines)
