"""Tests for the Brugge case.

The deck writer is the interesting part: it has to leave the published model
alone while making two changes the case depends on -- cumulative totals in the
SUMMARY section, and injection rates that follow the controls. The heavy path
skips when the dataset is not present.
"""

import re

import numpy as np
import pytest

from runsim.cases import default_datasets_dir, get_case
from runsim.cases.brugge import (
    BASE_RATE,
    FIRST_CONTROL_STEP,
    INJECTORS,
    PRODUCERS,
    _wconinje_block,
)

DATASET = default_datasets_dir() / "Brugge"
needs_dataset = pytest.mark.skipif(not DATASET.is_dir(), reason="Brugge dataset not available")

BLOCK = """WCONINJE
  BR-I-1 WATER SHUT RATE 635.95 1* 180.0000 /
  BR-I-10 WATER OPEN RATE 635.95 1* 180.0000 /
  /"""


class TestWells:
    def test_well_counts(self):
        assert len(INJECTORS) == 10
        assert len(PRODUCERS) == 20

    def test_registered(self):
        assert get_case("brugge").name == "brugge"


class TestWconinjeBlock:
    def test_rate_is_replaced(self):
        rates = np.arange(1.0, 11.0)
        out = _wconinje_block(BLOCK, rates)
        assert "RATE 1.0000" in out
        assert "RATE 10.0000" in out

    def test_prefix_well_names_do_not_collide(self):
        """BR-I-1 must not match BR-I-10, which is why the match is anchored."""
        rates = np.arange(1.0, 11.0)
        first, tenth = (line for line in _wconinje_block(BLOCK, rates).splitlines()[1:3])
        assert first.split()[0] == "BR-I-1" and "1.0000" in first
        assert tenth.split()[0] == "BR-I-10" and "10.0000" in tenth

    def test_open_shut_state_survives(self):
        out = _wconinje_block(BLOCK, np.full(10, 500.0))
        assert "BR-I-1 WATER SHUT" in out
        assert "BR-I-10 WATER OPEN" in out

    def test_other_lines_untouched(self):
        out = _wconinje_block(BLOCK, np.full(10, 500.0))
        assert out.splitlines()[0] == "WCONINJE"
        assert out.splitlines()[-1].strip() == "/"


class TestControlSpec:
    def test_defaults_to_the_published_rates(self):
        spec = get_case("brugge").control_spec()
        assert spec.size == 10
        assert np.allclose(spec.initial, BASE_RATE)
        assert spec.total == pytest.approx(BASE_RATE * 10)

    def test_periods_scale_the_problem(self):
        spec = get_case("brugge").control_spec(periods=3)
        assert spec.size == 30
        assert spec.groups is not None and len(spec.groups) == 3
        assert spec.names[:2] == ["BR-I-1@p0", "BR-I-2@p0"]

    def test_total_can_be_released(self):
        assert get_case("brugge").control_spec(fixed_total=False).total is None


@needs_dataset
class TestDeck:
    def test_base_case_and_initial_controls_agree(self, tmp_path):
        """The optimiser's starting point has to be the base case, or the
        improvement it reports compares two different models."""
        case = get_case("brugge")
        base = case.prepare(output_dir=tmp_path / "base")
        applied = case.apply_controls(case.control_spec().initial, output_dir=tmp_path / "applied")

        def without_paths(deck):
            return re.sub(r"'[^']*SCHEDULE\.INC'", "'SCHEDULE.INC'", deck.read_text())

        def injection_rates(deck):
            schedule = (deck.parent / "SCHEDULE.INC").read_text()
            pattern = r"BR-I-\d+\s+WATER\s+\w+\s+RATE\s+([\d.]+)"
            return [float(m) for m in re.findall(pattern, schedule)]

        assert without_paths(base) == without_paths(applied)
        assert injection_rates(base) == pytest.approx(injection_rates(applied))

    def test_summary_gains_the_cumulative_totals(self, tmp_path):
        """The published SUMMARY asks for rates only, so the NPV has nothing to
        integrate unless the totals are added."""
        deck = get_case("brugge").prepare(output_dir=tmp_path).read_text()
        for keyword in ("FOPT", "FWPT", "FWIT"):
            assert re.search(rf"^{keyword}$", deck, re.MULTILINE)

    def test_includes_are_absolute_and_quoted(self, tmp_path):
        """An unquoted absolute path is terminated at its first '/'."""
        from pathlib import Path

        deck = get_case("brugge").prepare(output_dir=tmp_path)
        includes = re.findall(r"^INCLUDE[^\n]*\n\s*'([^']+)'", deck.read_text(), re.MULTILINE)
        assert includes
        assert all(Path(name).is_absolute() and Path(name).exists() for name in includes)

    def test_controls_reach_every_injector(self, tmp_path):
        case = get_case("brugge")
        controls = np.linspace(200.0, 1100.0, 10)
        deck = case.apply_controls(controls, output_dir=tmp_path)
        schedule = (deck.parent / "SCHEDULE.INC").read_text()
        for well, rate in zip(INJECTORS, controls, strict=True):
            assert re.search(rf"{re.escape(well)}\s+WATER\s+\w+\s+RATE\s+{rate:.4f}", schedule)

    def test_extra_periods_add_blocks_after_every_injector_opens(self, tmp_path):
        case = get_case("brugge")
        spec = case.control_spec(periods=3)
        deck = case.apply_controls(spec.initial, output_dir=tmp_path, periods=3)
        schedule = (deck.parent / "SCHEDULE.INC").read_text()

        blocks = [m.start() for m in re.finditer(r"^WCONINJE", schedule, re.MULTILINE)]
        assert len(blocks) == 13  # 11 published + 2 inserted
        for start in blocks[-2:]:
            before = len(re.findall(r"^DATES", schedule[:start], re.MULTILINE))
            assert before >= FIRST_CONTROL_STEP

    def test_restart_output_can_be_dropped(self, tmp_path):
        """Each restart file is 65 MB, which a search multiplies by every
        candidate. The keyword lives in an include, so that has to be rewritten
        too."""
        from pathlib import Path as P

        case = get_case("brugge")
        deck = case.prepare(output_dir=tmp_path, restart_output=False)
        text = deck.read_text()
        assert not re.search(r"^RPTRST\b", text, re.MULTILINE)
        for include in re.findall(r"^INCLUDE[^\n]*\n\s*'([^']+)'", text, re.MULTILINE):
            assert not re.search(
                r"^RPTRST\b", P(include).read_text(errors="replace"), re.MULTILINE
            )

    def test_base_and_controls_still_agree_without_restart_output(self, tmp_path):
        case = get_case("brugge")
        base = case.prepare(output_dir=tmp_path / "base", restart_output=False)
        applied = case.apply_controls(
            case.control_spec().initial, output_dir=tmp_path / "applied", restart_output=False
        )
        pattern = r"'[^']*/(SCHEDULE|BRUGGE60K[^']*)\.INC'"
        assert re.sub(pattern, r"'\1.INC'", base.read_text()) == re.sub(
            pattern, r"'\1.INC'", applied.read_text()
        )

    def test_too_many_periods_is_refused(self, tmp_path):
        case = get_case("brugge")
        with pytest.raises(ValueError, match="control periods"):
            case.apply_controls(np.full(200, BASE_RATE), output_dir=tmp_path, periods=20)
