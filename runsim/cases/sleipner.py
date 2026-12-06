"""The Sleipner CO2 storage benchmark.

The Sleipner project has injected CO2 into the Utsira sand since 1996 -- the
first commercial-scale geological storage operation anywhere, and the most
closely monitored. Equinor and the Sleipner Group published the 2019 benchmark
model through `CO2 DataShare <https://co2datashare.org/dataset/
sleipner-2019-benchmark-model>`_; OPM redistributes a simulation deck built on
it, history-matched against the observed plume by NORCE and SINTEF.

Why this case, given a Johansen model already exists: Sleipner is *real*. The
plume geometry has been imaged by repeated seismic surveys since injection
began, so the model has been matched to observation rather than assumed. It is
also the field Liu & Shi (2024) optimise injection rate for -- the same paper
behind the Johansen objective -- so the optimisation transfers directly.

The deck as published injects at a constant rate for 171 monthly steps, Oct 1996
to Dec 2010. That single number is what an optimiser turns into a schedule.

Scale is the practical difference: 64 x 118 x 263 is 1,986,176 active cells,
roughly eight times the Johansen full field, so one forward run is minutes
rather than seconds. :meth:`SleipnerCase.prepare` can coarsen the schedule for
optimisation work without touching the grid.
"""

from __future__ import annotations

import gzip
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from runsim.cases.base import Case
from runsim.optimize.base import ControlSpec
from runsim.optimize.objectives import CO2StorageNPV

__all__ = ["SleipnerCase", "SLEIPNER_FILES", "prepare_sleipner", "sleipner_dataset_dir"]

#: Files that make up the deck, relative to the dataset directory.
SLEIPNER_FILES = (
    "SLEIPNER_ORG.DATA",
    "PORO.INC",
    "PERMX.INC",
    "FEEDERS.INC",
    "FIPNUM.INC",
    "RTEMPVD.INC",
    "SCHEDULE.INC",
    "SUMMARY.INC",
    "README",
    "COPYING",
)
#: The grid ships gzipped -- uncompressed it is 198 MB, over GitHub's limit.
GRID_GZ = "Sleipner_Reference_Model_cleaned.grdecl.gz"
GRID = "Sleipner_Reference_Model_cleaned.grdecl"

#: opm-data is the redistribution point for the deck.
OPM_DATA_RAW = "https://raw.githubusercontent.com/OPM/opm-data/master/sleipner"

#: Where the dataset may already sit under the datasets root.
_DATASET_CANDIDATES = (
    Path("Sleipner"),
    Path("opm-data-master") / "sleipner",
    Path("opm-data") / "sleipner",
    Path("sleipner"),
)

#: Published constant injection rate, sm3/day (about 1 Mt CO2/year).
BASE_RATE = 1.4637919453317623e6
#: CO2 surface density OPM Flow computes for this deck, kg/sm3.
CO2_SURFACE_DENSITY = 1.868433
#: Report steps in the published schedule (monthly, Oct 1996 - Dec 2010).
FULL_STEPS = 171
DAYS_PER_YEAR = 365.25


def sleipner_dataset_dir(datasets_dir: str | Path | None = None) -> Path | None:
    """Find an existing Sleipner dataset under the datasets root."""
    from runsim.config import default_datasets_dir

    root = Path(datasets_dir) if datasets_dir else default_datasets_dir()
    for candidate in _DATASET_CANDIDATES:
        if (root / candidate / "SLEIPNER_ORG.DATA").is_file():
            return root / candidate
    return None


def download_sleipner(target: str | Path, *, force: bool = False) -> Path:
    """Fetch the Sleipner deck from opm-data into ``target``.

    Only the files that are missing are downloaded. The grid arrives gzipped
    and is expanded once.

    Args:
        target: Directory to populate.
        force: Re-download even when a file is already present.

    Returns:
        The directory, ready to run from.
    """
    target = Path(target).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)

    for name in SLEIPNER_FILES:
        destination = target / name
        if destination.is_file() and not force:
            continue
        url = f"{OPM_DATA_RAW}/{name}"
        print(f"  downloading {name} ...", flush=True)
        try:
            urllib.request.urlretrieve(url, destination)  # noqa: S310 -- fixed https URL
        except urllib.error.HTTPError as exc:
            # README and COPYING are courtesy files; the deck runs without them.
            if name in ("README", "COPYING"):
                print(f"    skipped {name} ({exc.code})")
                continue
            raise

    grid = target / GRID
    if not grid.is_file() or force:
        archive = target / GRID_GZ
        if not archive.is_file() or force:
            print(f"  downloading {GRID_GZ} (26 MB) ...", flush=True)
            urllib.request.urlretrieve(f"{OPM_DATA_RAW}/{GRID_GZ}", archive)  # noqa: S310
        print(f"  expanding {GRID_GZ} -> 198 MB ...", flush=True)
        with gzip.open(archive, "rb") as source, open(grid, "wb") as sink:
            shutil.copyfileobj(source, sink, length=8 * 1024 * 1024)

    return target


def prepare_sleipner(
    *,
    datasets_dir: str | Path | None = None,
    work_dir: str | Path | None = None,
    rates: np.ndarray | list[float] | None = None,
    steps: int = FULL_STEPS,
    deck_path: str | Path | None = None,
    bhp_limit: float | None = None,
    restart_output: bool = False,
    download: bool = True,
    force: bool = False,
) -> Path:
    """Return a runnable Sleipner deck, downloading the dataset if needed.

    The published deck is used verbatim when ``rates`` is None and ``steps`` is
    the full schedule. Otherwise a deck is written that references the same
    include files by absolute path and carries its own schedule -- so the
    198 MB grid is read from one place however many variants exist.

    Args:
        datasets_dir: Root of the reservoir datasets. An existing copy is used
            when found; otherwise the deck is downloaded into
            ``<datasets_dir>/Sleipner``.
        work_dir: Where generated decks go. Defaults to the output directory.
        rates: Injection rate (sm3/day) per control period. ``None`` keeps the
            published constant rate.
        steps: Monthly report steps to simulate. Fewer makes an optimisation
            affordable; the full 171 is Oct 1996 to Dec 2010.
        deck_path: Write the ``.DATA`` here instead of into ``work_dir``.
        bhp_limit: Upper BHP limit on the injector, bar. The published deck has
            none, which is fine at a fixed historical rate but lets an optimiser
            ask for a rate the formation cannot take -- and drives bottom-hole
            pressure to OPM's absurd 100,000 psi default during Newton.
        restart_output: Keep the deck's ``RPTRST BASIC=1``. Off by default:
            a restart at every one of 171 steps on 1.99M cells is gigabytes
            nothing here reads back.
        download: Fetch the dataset when it is not already present.
        force: Re-download and rebuild.

    Returns:
        Path to a runnable ``.DATA`` deck.
    """
    from runsim.config import default_datasets_dir, default_output_dir

    source = sleipner_dataset_dir(datasets_dir)
    if source is None:
        if not download:
            root = Path(datasets_dir) if datasets_dir else default_datasets_dir()
            raise FileNotFoundError(
                f"Sleipner dataset not found under {root}. Pass download=True, or "
                "fetch it from https://github.com/OPM/opm-data/tree/master/sleipner"
            )
        root = Path(datasets_dir) if datasets_dir else default_datasets_dir()
        print(f"Sleipner dataset not found; downloading into {root / 'Sleipner'}")
        source = download_sleipner(root / "Sleipner", force=force)

    # The grid ships gzipped; expand it once, next to the rest of the deck.
    if not (source / GRID).is_file():
        archive = source / GRID_GZ
        if not archive.is_file():
            raise FileNotFoundError(f"Neither {GRID} nor {GRID_GZ} found in {source}")
        print(f"Expanding {GRID_GZ} -> 198 MB (one time) ...", flush=True)
        with gzip.open(archive, "rb") as handle, open(source / GRID, "wb") as sink:
            shutil.copyfileobj(handle, sink, length=8 * 1024 * 1024)

    published = source / "SLEIPNER_ORG.DATA"
    if (
        rates is None
        and steps >= FULL_STEPS
        and bhp_limit is None
        and deck_path is None
        and restart_output
    ):
        return published

    work = Path(work_dir) if work_dir else default_output_dir() / "sleipner"
    target = Path(deck_path) if deck_path else work / f"SLEIPNER_{steps}M.DATA"
    return _write_deck(
        published,
        target,
        rates=rates,
        steps=steps,
        bhp_limit=bhp_limit,
        restart_output=restart_output,
    )


def _write_deck(
    source: Path,
    target: Path,
    *,
    rates: np.ndarray | list[float] | None,
    steps: int,
    bhp_limit: float | None,
    restart_output: bool = False,
) -> Path:
    """Rewrite the published deck with absolute includes and a new schedule."""
    text = source.read_text()
    include_dir = source.parent

    # Point every INCLUDE at the dataset, since the deck moves. Quotes matter:
    # an unquoted absolute path is terminated at its first "/".
    for name in (
        GRID,
        "PORO.INC",
        "PERMX.INC",
        "FEEDERS.INC",
        "FIPNUM.INC",
        "RTEMPVD.INC",
        "SUMMARY.INC",
    ):
        text = text.replace(f"'{name}'", f"'{include_dir / name}'")
        text = text.replace(f"\n {name}\n", f"\n '{include_dir / name}'\n")
        text = text.replace(f"\n{name}\n", f"\n'{include_dir / name}'\n")

    # Cut the published WCONINJE and the schedule include; both are replaced.
    marker = text.index("WCONINJE")
    text = text[:marker]

    if not restart_output:
        # RPTRST BASIC=1 writes a full restart at every one of 171 report steps.
        # On 1.99M cells that is gigabytes of output and a large in-memory
        # buffer, for data a forward run or an optimisation never reads back.
        text = text.replace("RPTRST\nBASIC=1\n/\n", "-- RPTRST disabled by runsim\n")

    rates = (
        np.array([BASE_RATE]) if rates is None else np.atleast_1d(np.asarray(rates, dtype=float))
    )
    periods = len(rates)
    per_period = [steps // periods] * periods
    per_period[-1] += steps - sum(per_period)

    limit = "3* 0" if bhp_limit is None else f"2* {bhp_limit:.1f} 0"
    blocks = [f"-- Injection schedule written by runsim: {periods} control period(s)"]
    for period, (rate, months) in enumerate(zip(rates, per_period, strict=True)):
        if months <= 0:
            continue
        megatonnes = rate * DAYS_PER_YEAR * CO2_SURFACE_DENSITY / 1.0e9
        blocks += [
            "",
            f"-- period {period + 1}/{periods}: {megatonnes:.4f} Mt CO2/yr for {months} month(s)",
            "WCONINJE",
            f"Injector GAS OPEN RATE {rate:.10E} {limit} /",
            "/",
            "",
            "TSTEP",
            f"  {months}*30.4375 /",
        ]
    blocks += ["", "END", ""]

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text + "\n".join(blocks))
    return target


class SleipnerCase(Case):
    """Sleipner: run the published CO2 injection, or optimise its schedule."""

    name = "sleipner"
    family = "sleipner"
    description = "Sleipner CO2 storage, Utsira sand, 64x118x263, 1.99M active cells"

    # ── Running ──────────────────────────────────────────────────────────

    def prepare(
        self,
        *,
        datasets_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
        steps: int = FULL_STEPS,
        **options: Any,
    ) -> Path:
        datasets, output = self._paths(datasets_dir, output_dir)
        return prepare_sleipner(
            datasets_dir=datasets,
            work_dir=Path(output) / "sleipner",
            steps=steps,
            **options,
        )

    # ── Optimizing ───────────────────────────────────────────────────────

    def control_spec(
        self,
        *,
        periods: int = 4,
        min_rate_factor: float = 0.2,
        max_rate_factor: float = 2.5,
        fixed_total: bool = False,
        **_: Any,
    ) -> ControlSpec:
        """The injector's rate schedule as decision variables.

        Bounds are multiples of the published rate. The upper bound is what the
        well is *asked* for; without a BHP limit in the published deck, pass
        ``bhp_limit`` to :meth:`prepare` so the formation can push back.
        """
        return ControlSpec(
            names=[f"INJ@p{p}" for p in range(periods)],
            initial=np.full(periods, BASE_RATE),
            lower=np.full(periods, BASE_RATE * min_rate_factor),
            upper=np.full(periods, BASE_RATE * max_rate_factor),
            unit="sm3/day",
            total=BASE_RATE * periods if fixed_total else None,
        )

    def apply_controls(
        self,
        controls: np.ndarray,
        *,
        output_dir: str | Path,
        datasets_dir: str | Path | None = None,
        steps: int = FULL_STEPS,
        bhp_limit: float | None = None,
        **_: Any,
    ) -> Path:
        """Write a deck whose injector follows ``controls``.

        The 198 MB grid stays in the dataset directory and is referenced by
        absolute path, so each evaluation writes only a small ``.DATA``.
        """
        datasets, _ = self._paths(datasets_dir, None)
        return prepare_sleipner(
            datasets_dir=datasets,
            rates=np.asarray(controls, dtype=float),
            steps=steps,
            bhp_limit=bhp_limit,
            deck_path=Path(output_dir) / "SLEIPNER.DATA",
        )

    def default_objective(self, **options: Any) -> CO2StorageNPV:
        """Discounted CO2 storage NPV, in this deck's CO2 surface density."""
        options.setdefault("surface_density", CO2_SURFACE_DENSITY)
        return CO2StorageNPV(**options)
