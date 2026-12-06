"""The Egg model.

A 60x60x7 channelised two-phase oil/water waterflood: eight rate-controlled
water injectors, four BHP-controlled producers, 3600 days on 30-day report
steps. 18,553 of the 25,200 cells are active. See Jansen et al. (2014), *The
Egg model -- a geological ensemble for reservoir simulation*, Geoscience Data
Journal 1(2):192-195, https://doi.org/10.1002/gdj3.21.

The dataset ships a ready-to-run Eclipse deck, so a plain run feeds both
simulators byte-identical input. For optimization the deck is rewritten with a
``WCONINJE`` driven by the control vector; with the base controls that
rewrite reproduces the published case exactly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from runsim.cases.base import Case
from runsim.optimize.base import ControlSpec
from runsim.optimize.objectives import NPVOilWater

__all__ = ["EggCase", "INJECTORS", "PRODUCERS", "BASE_RATE"]

INJECTORS = [f"INJECT{i}" for i in range(1, 9)]
PRODUCERS = [f"PROD{i}" for i in range(1, 5)]

#: Published per-injector water rate, sm3/day.
BASE_RATE = 79.5
#: Published injector BHP limit, bar.
INJECTOR_BHP_LIMIT = 420.0
#: Report-step length in the published schedule, days.
STEP_DAYS = 30
#: Number of report steps in the published schedule.
FULL_STEPS = 120

#: Where the Eclipse deck may sit under the datasets root, newest layout first.
#: The dataset has been reorganised at least once (``Egg/`` was added as a
#: grouping directory alongside the papers and the source link), so both are
#: tried rather than pinning one.
_DECK_CANDIDATES = (
    Path("Egg") / "Egg_Model_Data_Files_v2" / "Eclipse" / "Egg_Model_ECL.DATA",
    Path("Egg_Model_Data_Files_v2") / "Eclipse" / "Egg_Model_ECL.DATA",
)
_INCLUDES = ("ACTIVE.INC", "mDARCY.INC")


class EggCase(Case):
    """Egg model: run it, or optimize its injection rates."""

    name = "egg"
    family = "egg"
    description = "Egg model, 60x60x7 channelised oil/water waterflood, 12 wells"

    # ── Running ──────────────────────────────────────────────────────────

    def prepare(
        self,
        *,
        datasets_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        days: int | None = None,
        **_: Any,
    ) -> Path:
        """Path to a runnable Egg deck.

        With the default full schedule this is the dataset's own deck, untouched.
        A shorter ``days`` writes a truncated copy into ``output_dir`` -- useful
        for optimization, where a 3600-day run per evaluation is too slow.
        """
        datasets, output = self._paths(datasets_dir, output_dir)
        source = self.deck_path(datasets)
        if days is None or days >= FULL_STEPS * STEP_DAYS:
            return source

        target = Path(output) / "egg" / f"EGG_{days}D.DATA"
        rates = np.full(len(INJECTORS), BASE_RATE)
        return self._write_deck(source, target, rates=rates, days=days)

    @staticmethod
    def deck_path(datasets_dir: str | Path | None = None) -> Path:
        """Locate the published Egg deck inside the dataset."""
        from runsim.config import default_datasets_dir

        root = Path(datasets_dir) if datasets_dir else default_datasets_dir()
        for candidate in _DECK_CANDIDATES:
            deck = root / candidate
            if deck.is_file():
                return deck

        looked = "\n  ".join(str(root / c) for c in _DECK_CANDIDATES)
        raise FileNotFoundError(
            f"Egg model deck not found. Looked in:\n  {looked}\n"
            "Set RUNSIM_DATASETS_DIR to the directory holding the Egg dataset."
        )

    # ── Optimizing ───────────────────────────────────────────────────────

    def control_spec(
        self,
        *,
        periods: int = 1,
        min_rate: float = 20.0,
        max_rate: float = 160.0,
        fixed_total: bool = True,
        **_: Any,
    ) -> ControlSpec:
        """Injection rates as decision variables.

        Args:
            periods: Control periods. 1 keeps the rates constant for the whole
                run; more lets the allocation change over time, at the cost of
                ``8 * periods`` decision variables.
            min_rate, max_rate: Per-injector bounds, sm3/day.
            fixed_total: Hold total field injection at its published value
                (8 x 79.5 = 636 sm3/day) so the optimizer redistributes rather
                than simply injecting more. This matches the
                ``:total_sum_injected`` constraint JutulDarcy's own rate
                optimization example uses.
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
        days: int = FULL_STEPS * STEP_DAYS,
        periods: int = 1,
        **_: Any,
    ) -> Path:
        """Write an Egg deck whose injectors follow ``controls``."""
        datasets, _ = self._paths(datasets_dir, None)
        source = self.deck_path(datasets)
        target = Path(output_dir) / "EGG.DATA"
        rates = np.asarray(controls, dtype=float).reshape(periods, len(INJECTORS))
        return self._write_deck(source, target, rates=rates, days=days)

    def default_objective(self, **options: Any) -> NPVOilWater:
        """Discounted waterflood NPV."""
        return NPVOilWater(**options)

    # ── Deck writing ─────────────────────────────────────────────────────

    @staticmethod
    def _write_deck(source: Path, target: Path, *, rates: np.ndarray, days: int) -> Path:
        """Rewrite the published deck with a control-driven schedule.

        Three edits, none of which touch the physics:

        1. INCLUDE targets become absolute and quoted. The deck is written
           somewhere else, so the relative paths would miss -- and an *unquoted*
           absolute path is terminated at its first ``/``, which Eclipse reads
           as an empty record.
        2. The dataset's fixed schedule is replaced by one ``WCONINJE`` per
           control period.
        3. The run is truncated to ``days``.
        """
        text = source.read_text()
        include_dir = source.parent
        for include in _INCLUDES:
            text = text.replace(include, f"'{include_dir / include}'")

        # Cut from the INCLUDE of the dataset's schedule onwards.
        marker = text.index("SCHEDULE_NEW.INC")
        text = text[: text.rindex("INCLUDE", 0, marker)]

        rates = np.atleast_2d(rates)
        periods = rates.shape[0]
        total_steps = max(1, days // STEP_DAYS)
        # Spread the report steps evenly; the last period absorbs the remainder.
        per_period = [total_steps // periods] * periods
        per_period[-1] += total_steps - sum(per_period)

        blocks = ["-- Injection rates set by runsim (sm3/day)"]
        for period in range(periods):
            wells = "\n".join(
                f"    '{name}' 'WATER' 'OPEN' 'RATE' {rates[period, i]:.6g} "
                f"1* {INJECTOR_BHP_LIMIT} /"
                for i, name in enumerate(INJECTORS)
            )
            blocks += [
                "",
                f"-- period {period + 1}/{periods}",
                "WCONINJE",
                wells,
                "/",
                "",
                "TSTEP",
                f"    {per_period[period]}*{STEP_DAYS} /",
            ]
        blocks += ["", "END", ""]

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n".join(blocks))
        return target
