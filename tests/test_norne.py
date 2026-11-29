"""Tests for the Norne case.

Norne's published schedule is a history match, so the interesting part is the
forecast the case appends after it: history must come through untouched, the
history include's own ``END`` must not cut the run short, and the base case must
be a faithful continuation of what the wells were actually doing.
"""

import re

import numpy as np
import pytest

from runsim.cases import get_case
from runsim.cases.norne import _INCLUDE as INCLUDE_RE
from runsim.cases.norne import (
    FINAL_HISTORICAL_RATES,
    FORECAST_INJECTORS,
    FORECAST_MARKER,
    FORECAST_PRODUCERS,
    HISTORY_END_DAY,
    PRODUCER_BHP_LIMIT,
    _forecast,
    _include_name,
)

# Set up lazily: the deck is a downloaded artifact, and Julia has to be up to
# find it, so the deck tests skip rather than fail when it is unavailable.
try:
    DECK = get_case("norne").deck_path()
except Exception:  # pragma: no cover - depends on the environment
    DECK = None
needs_deck = pytest.mark.skipif(DECK is None, reason="NORNE_NOHYST artifact not available")


class TestIncludeRegex:
    """An include name may be quoted or bare, on the line after the keyword."""

    @pytest.mark.parametrize(
        "text",
        [
            "INCLUDE\n'./INCLUDE/PVT/PVT-WET-GAS.INC' / ",
            "INCLUDE\n './INCLUDE/PVT/PVT-WET-GAS.INC' /",
            "INCLUDE   -- Generated : Petrel\n  './INCLUDE/PVT/PVT-WET-GAS.INC' /",
        ],
    )
    def test_relative_paths_are_captured_whole(self, text):
        """Matching lazily up to a '/' would stop at the first slash of the path."""
        match = INCLUDE_RE.search(text)
        assert match is not None
        assert _include_name(match) == "./INCLUDE/PVT/PVT-WET-GAS.INC"

    def test_unquoted_name(self):
        match = INCLUDE_RE.search("INCLUDE\n  GRID.INC /")
        assert match is not None and _include_name(match) == "GRID.INC"


class TestForecastBlock:
    def test_producers_leave_history_control(self):
        text = _forecast(np.zeros((1, 4)), FORECAST_INJECTORS, 5.0)
        assert "WCONPROD" in text
        for well in FORECAST_PRODUCERS:
            assert re.search(rf"'{re.escape(well)}'\s+'OPEN'\s+'LRAT'", text)

    def test_producers_get_a_pressure_floor(self):
        """History wells have no BHP limit; five more years of fixed rates would
        produce the field down to nothing."""
        text = _forecast(np.zeros((1, 4)), FORECAST_INJECTORS, 5.0)
        assert text.count(f"{PRODUCER_BHP_LIMIT:.1f} /") == len(FORECAST_PRODUCERS)

    def test_a_zero_rate_shuts_the_well(self):
        rates = np.array([[1000.0, 0.0, 0.0, 0.0]])
        text = _forecast(rates, FORECAST_INJECTORS, 5.0)
        assert "'F-1H' 'WATER' 'OPEN'" in text
        assert "'F-4H' 'WATER' 'SHUT'" in text

    def test_one_block_and_one_tstep_per_period(self):
        text = _forecast(np.zeros((3, 4)), FORECAST_INJECTORS, 6.0)
        assert len(re.findall(r"^WCONINJE$", text, re.MULTILINE)) == 3
        assert len(re.findall(r"^TSTEP$", text, re.MULTILINE)) == 3

    def test_the_schedule_spans_the_requested_years(self):
        text = _forecast(np.zeros((2, 4)), FORECAST_INJECTORS, 5.0)
        days = sum(
            int(count) * float(step) for count, step in re.findall(r"(\d+)\*([\d.]+) /", text)
        )
        assert days == pytest.approx(5.0 * 365.25)

    def test_it_ends_the_deck(self):
        assert _forecast(np.zeros((1, 4)), FORECAST_INJECTORS, 1.0).rstrip().endswith("END")


class TestControlSpec:
    def test_base_case_continues_the_last_historical_rates(self):
        spec = get_case("norne").control_spec()
        assert spec.names == FORECAST_INJECTORS
        expected = [FINAL_HISTORICAL_RATES[w] for w in FORECAST_INJECTORS]
        assert spec.initial == pytest.approx(expected)

    def test_shutting_a_well_stays_feasible(self):
        """History had F-4H shut, so a zero lower bound is what makes the base
        case a point in the feasible set rather than an infeasible one."""
        spec = get_case("norne").control_spec()
        assert spec.lower.min() == 0.0
        assert np.all(spec.initial >= spec.lower)
        assert np.all(spec.initial <= spec.upper)

    def test_total_is_the_end_of_history_injection(self):
        spec = get_case("norne").control_spec()
        assert spec.total == pytest.approx(sum(FINAL_HISTORICAL_RATES.values()))

    def test_voidage_is_balanced_at_the_start(self):
        """End-of-history liquid production and water injection agree to within
        a fraction of a percent, so the base case starts in balance."""
        injection = sum(FINAL_HISTORICAL_RATES.values())
        production = sum(FORECAST_PRODUCERS.values())
        assert injection == pytest.approx(production, rel=1e-3)

    def test_periods_scale_the_problem(self):
        spec = get_case("norne").control_spec(periods=2)
        assert spec.size == 8
        assert spec.names[:2] == ["F-1H@p0", "F-2H@p0"]
        assert spec.groups == [[0, 1, 2, 3], [4, 5, 6, 7]]


class TestVariants:
    def test_unknown_variant_is_refused(self):
        with pytest.raises(ValueError, match="nohyst"):
            get_case("norne").deck_path(variant="cornerpoint")


@needs_deck
class TestDeck:
    def test_history_is_copied_through_untouched(self, tmp_path):
        case = get_case("norne")
        deck = case.apply_controls(case.control_spec().initial, output_dir=tmp_path)
        written = (deck.parent / "SCHEDULE.INC").read_text()
        published = (DECK.parent / "INCLUDE" / "BC0407_HIST01122006.SCH").read_text(
            errors="replace"
        )
        history, _, _ = written.partition(FORECAST_MARKER)
        assert history.strip() == re.sub(r"\bEND\b\s*$", "", published.strip()).strip()

    def test_the_history_include_end_is_removed(self, tmp_path):
        """The history file ends with its own END, which would stop the run
        before the forecast is ever reached."""
        case = get_case("norne")
        deck = case.apply_controls(case.control_spec().initial, output_dir=tmp_path)
        schedule = (deck.parent / "SCHEDULE.INC").read_text()
        assert len(re.findall(r"^END\b", schedule, re.MULTILINE)) == 1
        assert schedule.rstrip().endswith("END")

    def test_includes_are_absolute_and_resolve(self, tmp_path):
        from pathlib import Path

        case = get_case("norne")
        deck = case.apply_controls(case.control_spec().initial, output_dir=tmp_path)
        names = [_include_name(m) for m in INCLUDE_RE.finditer(deck.read_text())]
        assert names
        assert all(Path(n).is_absolute() and Path(n).exists() for n in names)

    def test_restart_output_is_dropped(self, tmp_path):
        """The published deck writes a restart file every step -- 180 MB, which
        an optimiser would multiply by every candidate."""
        case = get_case("norne")
        deck = case.apply_controls(case.control_spec().initial, output_dir=tmp_path)
        assert not re.search(r"^RPTRST\b", deck.read_text(), re.MULTILINE)

    def test_prepare_returns_the_published_history(self):
        """A forward run reproduces 1997-2006; the forecast is opt-in."""
        assert get_case("norne").prepare() == DECK

    def test_history_end_day_matches_the_schedule(self):
        published = (DECK.parent / "INCLUDE" / "BC0407_HIST01122006.SCH").read_text(
            errors="replace"
        )
        last = re.findall(r"--\s*([\d.]+) days from start of simulation", published)[-1]
        assert float(last) == pytest.approx(HISTORY_END_DAY)


class TestObjective:
    def test_valuation_starts_where_history_ends(self):
        """History is the same for every candidate, so counting it would add a
        constant to every score and shrink every reported improvement."""
        objective = get_case("norne").default_objective()
        assert objective.start_day == pytest.approx(HISTORY_END_DAY)

    def test_history_is_excluded_from_the_score(self):
        from runsim.io.summary import SummaryData

        days = np.array([0.0, HISTORY_END_DAY, HISTORY_END_DAY + 365.25])
        summary = SummaryData(
            days,
            {"FOPT": np.array([0.0, 1e6, 2e6]), "FWPT": np.zeros(3), "FWIT": np.zeros(3)},
            {},
        )
        objective = get_case("norne").default_objective(discount_rate=0.0)
        forecast_only = objective.oil_price * 1e6 / objective.scale
        assert objective(summary) == pytest.approx(forecast_only)

    def test_discounting_is_referenced_to_the_start_day(self):
        from runsim.io.summary import SummaryData

        days = np.array([HISTORY_END_DAY, HISTORY_END_DAY + 365.25])
        summary = SummaryData(
            days,
            {"FOPT": np.array([0.0, 1e6]), "FWPT": np.zeros(2), "FWIT": np.zeros(2)},
            {},
        )
        objective = get_case("norne").default_objective(discount_rate=0.1)
        expected = objective.oil_price * 1e6 / 1.1 / objective.scale
        assert objective(summary) == pytest.approx(expected)
