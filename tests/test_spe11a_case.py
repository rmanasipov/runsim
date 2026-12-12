"""SPE11-A as a registered `Case`, and the region-total term its objective needs.

SPE11-A is registered as a case, with
the two injection rates as controls. The thing to keep honest is what those
controls *are* -- the benchmark **prescribes** the injection, so the controls are
ours and `control_spec().initial` has to be the benchmark's own schedule. A case
whose base case is not the benchmark run would make every "improvement over
baseline" a comparison with something SPE11 never asked for.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from runsim.cases import CASES, get_case
from runsim.cases.spe11a import OPM_FLAGS, SCHEDULE, Spe11aCase


@pytest.fixture
def case():
    return Spe11aCase(nx=28, nz=12)


class TestItIsRegistered:
    def test_run_case_can_find_it(self):
        assert "spe11a" in CASES
        assert isinstance(get_case("spe11a"), Spe11aCase)

    def test_it_describes_itself(self):
        found = get_case("spe11a")
        assert found.name == "spe11a"
        assert found.description.strip()
        assert found.family == "spe11"

    def test_the_default_grid_is_the_benchmark_one(self):
        found = get_case("spe11a")
        assert (found.nx, found.nz) == (280, 120)


class TestTheControlsAreOursAndTheBaseCaseIsTheBenchmark:
    def test_the_base_case_is_the_benchmark_schedule(self, case):
        """The property everything else rests on."""
        spec = case.control_spec()
        assert spec.names == ["INJ0", "INJ1"]
        assert spec.initial[0] == pytest.approx(SCHEDULE[0][2])
        assert spec.initial[1] == pytest.approx(SCHEDULE[1][3])
        assert spec.unit == "kg/s"

    def test_the_bounds_bracket_the_benchmark_rate(self, case):
        spec = case.control_spec()
        assert np.all(spec.lower < spec.initial)
        assert np.all(spec.upper > spec.initial)

    def test_the_bounds_can_be_widened_by_a_caller(self, case):
        spec = case.control_spec(min_rate_factor=0.1, max_rate_factor=10.0)
        assert spec.lower[0] == pytest.approx(SCHEDULE[0][2] * 0.1)
        assert spec.upper[0] == pytest.approx(SCHEDULE[0][2] * 10.0)

    def test_the_docstring_says_the_benchmark_prescribes_the_rates(self):
        """A reader must not take these controls for the benchmark's question."""
        text = Spe11aCase.__doc__ or ""
        assert "prescribes" in text
        assert "not the benchmark's" in text or "not the benchmark" in text


class TestTheBaseCaseReproducesPrepare:
    """`base.py` requires it: otherwise "improvement over baseline" compares two models."""

    def test_the_initial_controls_write_the_same_deck_as_prepare(self, case, tmp_path):
        prepared = case.prepare(output_dir=tmp_path / "prepared")
        applied = case.apply_controls(case.control_spec().initial, output_dir=tmp_path / "applied")

        assert prepared.name == applied.name
        assert prepared.read_text() == applied.read_text()
        for name in ("SPE11A_FLUXNUM.INC", "SPE11A_FIPNUM.INC", "SPE11A_TABLES.INC"):
            assert (prepared.parent / name).read_text() == (applied.parent / name).read_text()

    def test_a_different_rate_reaches_the_deck(self, case, tmp_path):
        doubled = case.control_spec().initial * 2.0
        deck = case.apply_controls(doubled, output_dir=tmp_path / "doubled")
        # SOURCE takes mass per day, so the rate is only a change of unit.
        assert f"{doubled[0] * 86400.0:E}" in deck.read_text()

    def test_the_protocol_survives_a_change_of_rate(self, case, tmp_path):
        """Well 2 is still off for the first period: that is the benchmark, not a setting."""
        deck = case.apply_controls(np.array([3.4e-7, 3.4e-7]), output_dir=tmp_path / "changed")
        schedule = deck.read_text().split("SCHEDULE")[-1]
        first = re.search(r"^SOURCE\n(.*?)^/", schedule, flags=re.S | re.M).group(1).splitlines()
        assert float(first[1].split()[4]) == 0.0, first
        assert float(first[0].split()[4]) == pytest.approx(3.4e-7 * 86400.0, rel=1e-6), first

    def test_the_wrong_number_of_controls_is_refused(self, case, tmp_path):
        with pytest.raises(ValueError, match="two injection rates"):
            case.apply_controls(np.array([1.0, 2.0, 3.0]), output_dir=tmp_path / "bad")


class TestTheCaseCarriesTheFlagsItNeeds:
    """The flags are the benchmark's own, and one flag in particular is forbidden.

    This class used to say "the deck does not converge without them, measured
    2026-11-13". That was half the story: it did not converge *with wells*, and
    the flag that "fixed" it (`enable_tuning`) made OPM accept every time step
    unconverged -- 126 of 126 on the benchmark grid -- so the run finished in 17
    seconds having simulated nothing.
    """

    def test_opm_flow_gets_the_benchmark_flags(self, case):
        options = case.simulator_options("opm-flow")
        assert options == OPM_FLAGS
        assert options["relaxed_max_pv_fraction"] == 0
        # The two that matter at the benchmark's 1 cm grid: the linear solver the
        # benchmark's own configuration names, and a cap on the step.
        assert options["linear_solver"] == "cpr_trueimpes"
        assert options["solver_max_time_step_in_days"] == pytest.approx(0.02)
        # What keeps OPM alive: at its default of 20 a diverging Newton iteration
        # runs on until a density is not finite and the container's build aborts.
        assert options["newton_max_iterations"] == 6
        # What lets the finer grids finish: OPM's default controller grows a step
        # 1.8x straight after chopping one and the next step diverges.
        assert options["time_step_control"] == "newtoniterationcount"
        assert options["time_step_control_growth_rate"] == pytest.approx(1.15)
        # Left at OPM's default on purpose: set to 0, as the benchmark's own configuration
        # does, the 280 x 120 grid aborted at 3.47 h; with the default it ran to 20 h.
        assert "use_update_stabilization" not in options

    def test_tuning_is_not_enabled_without_a_tuning_record(self, case, tmp_path):
        """The rule that was broken, stated as a rule and not as a one-off.

        `--enable-tuning` makes OPM read its minimum time step from `TUNING`, and
        a deck without one gets the default of 0.1 day -- longer than this
        benchmark's 15 to 60 minute report steps, so a failed Newton solve can
        never be retried with a smaller step and is accepted as it stands. The
        flag is safe only beside a `TUNING` record, so either both or neither.
        """
        deck = case.prepare(output_dir=tmp_path)
        has_record = "\nTUNING\n" in deck.read_text()
        enabled = str(OPM_FLAGS.get("enable_tuning", "")).lower() in ("true", "1")
        assert not enabled or has_record, "enable_tuning without a TUNING record in the deck"

    def test_the_deck_asks_for_no_wells_the_solver_would_have_to_converge(self, case, tmp_path):
        """The other half: the well model did not converge at this rate and cell size."""
        text = case.prepare(output_dir=tmp_path).read_text()
        assert "\nSOURCE\n" in text
        for keyword in ("WELSPECS", "COMPDAT", "WCONINJE"):
            assert f"\n{keyword}\n" not in text, keyword

    def test_another_simulator_gets_nothing(self, case):
        assert case.simulator_options("jutuldarcy") == {}

    def test_a_case_that_needs_nothing_says_nothing(self):
        assert get_case("egg").simulator_options("opm-flow") == {}

    def test_run_case_passes_them_to_the_simulator(self, monkeypatch, tmp_path):
        """A hook nothing reads would be worse than no hook."""
        import runsim.cases as cases

        seen: dict = {}

        class Recorder:
            name = "opm-flow"

            def simulate(self, deck, output_dir, **kwargs):
                seen.update(kwargs)
                from runsim.io.results import RunResult

                return RunResult(
                    case="spe11a",
                    simulator="opm-flow",
                    ok=True,
                    wall_time=0.0,
                    deck=deck,
                    output_dir=output_dir,
                )

        monkeypatch.setattr(cases, "make_simulator", lambda name, **kw: Recorder())
        monkeypatch.setitem(cases.CASES, "spe11a", Spe11aCase(nx=4, nz=4))
        cases.run_case("spe11a", ("opm-flow",), output_dir=tmp_path)

        assert seen.get("relaxed_max_pv_fraction") == 0, seen
        assert seen.get("case_name") == "spe11a"


class TestItRefusesASimulatorItsDeckIsNotWrittenFor:
    """The deck is OPM Flow's: its keywords, its ``SOURCE`` injection, the benchmark's flags.

    It has never been run on another simulator, so asking for one is refused in a sentence
    rather than tried.
    """

    @pytest.mark.parametrize("name", ["opm-flow", "flow", "OPM"])
    def test_opm_flow_is_accepted_under_any_of_its_names(self, case, name):
        assert case.unsupported_reason(name) == ""

    @pytest.mark.parametrize("name", ["jutuldarcy", "jd", "open-darts", "dumux"])
    def test_another_simulator_is_refused_and_told_why(self, case, name):
        reason = case.unsupported_reason(name)

        assert "OPM Flow" in reason
        assert "SPE11-A" in reason

    def test_an_unknown_name_is_left_to_whoever_builds_the_simulator(self, case):
        assert case.unsupported_reason("no-such-simulator") == ""

    def test_a_case_with_nothing_to_say_accepts_every_simulator(self):
        from runsim.simulators import SIMULATORS

        assert [get_case("egg").unsupported_reason(name) for name in SIMULATORS] == [""] * 4

    def test_run_case_reports_the_refusal_and_runs_the_others(self, monkeypatch, tmp_path):
        import runsim.cases as cases
        from runsim.io.results import RunResult

        built: list[str] = []

        class Recorder:
            def __init__(self, name):
                self.name = self.id = name

            def simulate(self, deck, output_dir, **kwargs):
                return RunResult(
                    case="spe11a",
                    simulator=self.name,
                    ok=True,
                    wall_time=0.0,
                    deck=deck,
                    output_dir=output_dir,
                )

        def make(name, **kwargs):
            built.append(name)
            return Recorder(name)

        monkeypatch.setattr(cases, "make_simulator", make)
        monkeypatch.setitem(cases.CASES, "spe11a", Spe11aCase(nx=4, nz=4))
        opm, jutul = cases.run_case("spe11a", ("opm-flow", "jutuldarcy"), output_dir=tmp_path)

        assert opm.ok and opm.simulator == "opm-flow"
        assert not jutul.ok
        assert jutul.simulator == "jutuldarcy"
        assert "OPM Flow" in jutul.message
        assert built == ["opm-flow"], "the refused simulator must not even be built (Julia boots)"

    def test_an_optimisation_is_refused_when_it_is_built(self, case, tmp_path):
        from runsim.optimize.base import OptimizationProblem

        class Named:
            id = "jutuldarcy"
            name = "jutuldarcy"

        with pytest.raises(ValueError, match="OPM Flow"):
            OptimizationProblem(case, Named(), case.default_objective(), output_dir=tmp_path)

    def test_an_optimisation_on_opm_flow_is_built(self, case, tmp_path):
        from runsim.optimize.base import OptimizationProblem

        class Named:
            id = "opm-flow"
            name = "opm-flow"

        problem = OptimizationProblem(case, Named(), case.default_objective(), output_dir=tmp_path)
        assert problem.case is case


class TestDiffusionIsInTheDecksUnits:
    """The benchmark states diffusion per second; a METRIC deck reads it per day.

    The deck carried the benchmark's two numbers unconverted until 2026-11-28, so
    OPM diffused 86400 times too slowly. A 56 x 24 run could not tell: the deck gave
    the same result as one with no diffusion at all. Numerical mixing is strong on
    cells that size, and OPM 2026.04 applies even the correct value about 357 times
    weaker than written (see ``write_deck``). So the number itself is what is tested.
    """

    @staticmethod
    def record(text, keyword):
        line = re.search(rf"^{keyword}\n(.*?)/", text, flags=re.M).group(1)
        return [float(value) for value in line.split()]

    def test_the_deck_is_metric(self, case, tmp_path):
        assert "\nMETRIC\n" in case.prepare(output_dir=tmp_path).read_text()

    @pytest.mark.parametrize(
        ("keyword", "square_metres_per_second"),
        [("DIFFAWAT", 1.0e-9), ("DIFFAGAS", 1.6e-5)],
    )
    def test_the_benchmark_coefficient_is_written_per_day(
        self, case, tmp_path, keyword, square_metres_per_second
    ):
        text = case.prepare(output_dir=tmp_path).read_text()
        per_day = square_metres_per_second * 86400.0
        assert self.record(text, keyword) == pytest.approx([per_day, per_day], rel=1e-6)


class TestTheObjective:
    def test_it_is_the_co2_in_box_a_at_the_end(self, case):
        objective = case.default_objective()
        ((weight, term),) = objective.terms
        assert weight == 1.0
        assert term.kind == "region"
        assert term.reduce == "final"
        assert term.sense == "max"
        assert set(term.keywords) == {"RGKMO", "RGKTR", "RGMDS"}

    def test_box_a_includes_box_c_which_lies_inside_it(self, case):
        """Leaving them out loses exactly the CO2 that reached box C."""
        ((_, term),) = case.default_objective().terms
        assert set(term.regions) == {"2", "5", "4", "12"}

    def test_another_box_can_be_asked_for(self, case):
        ((_, term),) = case.default_objective(box="B").terms
        assert set(term.regions) == {"3", "6"}

    def test_it_scores_a_summary(self, case):
        from runsim.io.summary import SummaryData

        regions = {
            str(r): {k: np.array([0.0, float(r)]) for k in ("RGKMO", "RGKTR", "RGMDS")}
            for r in (1, 2, 3, 4, 5, 6, 7)
        }
        summary = SummaryData(np.array([0.0, 5.0]), {}, {}, regions=regions)
        # Regions 2, 5 and 4 at the final step, over three keywords; 12 is absent.
        assert case.default_objective().breakdown(summary)["co2_box_a"] == pytest.approx(
            (2 + 5 + 4) * 3
        )


class TestTheDeckDirectoryCannotCollideWithTheDeckName:
    """A collision here is a `SIGSEGV`, not a wrong answer.

    ``resdata`` scans a summary case's directory for sibling files. When that
    directory holds a **non-empty** subdirectory whose name matches the case's
    base name ignoring case, ``numeric_extension_predicate`` is handed a ``NULL``
    and ``strlen`` dies: the interpreter goes down, so no ``pytest.raises`` and no
    error message, just an exit code. ``prepare`` used to write the deck into
    ``<out>/spe11a/``, and a run whose results landed beside that directory --
    the natural thing to write by hand -- could not have its summary read at all.

    These tests pin the invariant rather than reproduce the crash, because a test
    that reproduced it would take the whole session with it.
    """

    def test_the_deck_directory_is_not_the_deck_name(self):
        from runsim.cases.spe11a import DECK_SUBDIRECTORY

        assert DECK_SUBDIRECTORY.casefold() != "spe11a"

    def test_prepare_puts_the_deck_in_that_directory(self, case, tmp_path):
        from runsim.cases.spe11a import DECK_SUBDIRECTORY

        deck = case.prepare(output_dir=tmp_path)
        assert deck.parent == tmp_path / DECK_SUBDIRECTORY

    def test_no_sibling_directory_shares_the_deck_base_name(self, case, tmp_path):
        """The real invariant: whatever `prepare` creates, nothing beside the
        deck is named like it. Written against the directory tree rather than
        the constant, so renaming the constant alone cannot satisfy it."""
        deck = case.prepare(output_dir=tmp_path)
        base = deck.stem.casefold()
        for directory in (tmp_path, deck.parent):
            clashing = [
                child.name
                for child in directory.iterdir()
                if child.is_dir() and child.name.casefold() == base
            ]
            assert clashing == [], f"{directory} holds a directory named like {deck.stem}"
