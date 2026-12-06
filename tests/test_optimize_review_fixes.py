"""Findings from the whole-branch review of the optimize layer, each pinned by a test that failed
before its fix."""

import datetime as dt

import numpy as np
import pytest

from runsim.optimize import (
    MisfitTerm,
    ObservedData,
    ObservedRow,
    ParameterSet,
    ParameterSpec,
    WeightedObjective,
)
from runsim.optimize.base import OptimizationProblem
from runsim.optimize.checkpoint import signature_of
from tests.helpers_optimize import FunctionSimulator, VectorCase, box, summary_of

START = dt.date(2000, 1, 1)
DAYS = np.arange(0, 101, 10, dtype=float)


def observed(values, days=DAYS, sigma=None, quantity="WOPR", well="P1"):
    return ObservedData.from_rows(
        [
            ObservedRow(START + dt.timedelta(days=int(d)), well, quantity, float(v), sigma)
            for d, v in zip(days, values, strict=True)
        ]
    )


def run(values, quantity="WOPR", well="P1", days=DAYS):
    return summary_of(days, wells={well: {quantity: np.asarray(values, dtype=float)}})


# 1. The checkpoint signature follows everything the stored numbers depend on.


def test_the_signature_follows_the_observed_data_and_the_run_context():
    spec = box(3)
    one = WeightedObjective([(1.0, MisfitTerm("m", "WOPR", observed([1.0] * 11), well="P1"))])
    other = WeightedObjective([(1.0, MisfitTerm("m", "WOPR", observed([999.0] * 11), well="P1"))])
    assert signature_of(spec, one.to_dict()) == signature_of(spec, one.to_dict())
    assert signature_of(spec, one.to_dict()) != signature_of(spec, other.to_dict())
    assert signature_of(spec, one.to_dict(), deck="a.DATA") != signature_of(
        spec, one.to_dict(), deck="b.DATA"
    )
    assert signature_of(spec, one.to_dict(), simulator="opm-flow") != signature_of(
        spec, one.to_dict(), simulator="jutuldarcy"
    )
    capped = box(3, total=2.0, total_mode="max")
    assert signature_of(spec, one.to_dict()) != signature_of(capped, one.to_dict())


# 2. A score that is not a finite number is a failed evaluation, with the reason.


class Scores:
    name, unit = "scores", ""

    def __init__(self, value):
        self.value = value

    def __call__(self, summary, **context):
        return self.value


@pytest.mark.parametrize(
    "value,word", [(float("-inf"), "finite"), (float("inf"), "finite"), (float("nan"), "NaN")]
)
def test_a_score_that_is_not_finite_is_a_failed_evaluation(value, word, tmp_path):
    problem = OptimizationProblem(
        VectorCase(box(1)),
        FunctionSimulator(lambda x: summary_of([0.0, 1.0], field={"FOPT": [0, 1]})),
        Scores(value),
        output_dir=tmp_path,
        retries=0,
    )
    evaluation = problem.evaluate(np.array([0.5]))
    assert not evaluation.ok
    assert word in evaluation.message


def test_a_zero_sigma_row_does_not_make_the_misfit_infinite():
    truth = np.linspace(100, 50, len(DAYS))
    term = MisfitTerm("m", "WOPR", observed(truth + 1.0, sigma=0.0), well="P1", sigma=2.0)
    assert np.isfinite(term.value(run(truth), start_date=START))


@pytest.mark.parametrize("field", ["sigma", "relative"])
def test_a_misfit_scale_must_be_positive(field):
    with pytest.raises(ValueError, match=field):
        MisfitTerm("m", "WOPR", observed([1.0] * 11), well="P1", **{field: 0.0})


# 3. A relative error scale does not blow up where the observed value is zero.


def test_a_relative_scale_is_floored_where_the_observed_value_is_zero():
    obs = [0.0, 10.0, 10.0, 10.0]
    days = [0.0, 10.0, 20.0, 30.0]
    term = MisfitTerm("m", "WOPR", observed(obs, days=days), well="P1", relative=0.1)
    value = term.value(run([2.0, 10.0, 10.0, 10.0], days=np.array(days)), start_date=START)
    assert 0 < value < 1e3


# 4. A total caps the rates, not the multipliers beside them.


def _rate(id, group=None, upper=10.0):
    return ParameterSpec(id, "rate", {"well": id, "period": 0}, 0.0, upper, 5.0, group=group)


def _mult(id="PORO@1"):
    return ParameterSpec(id, "multiplier", {"prop": "PORO"}, 0.5, 2.0, 1.0)


def test_a_total_leaves_multipliers_alone():
    spec = ParameterSet([_rate("I1"), _mult()], total=8.0).to_control_spec()
    out = spec.enforce_total(np.array([10.0, 2.0]))
    assert out[0] == pytest.approx(8.0)
    assert out[1] == pytest.approx(2.0)


def test_a_total_without_rates_is_refused():
    with pytest.raises(ValueError, match="rate"):
        ParameterSet([_mult()], total=8.0)


def test_a_total_with_some_rates_outside_every_group_is_refused():
    with pytest.raises(ValueError, match="group"):
        ParameterSet([_rate("I1", group="p0"), _rate("I2")], total=8.0)


# 5. A misfit says how many of the observed points it used.


def test_the_evaluation_says_how_many_observed_points_were_used(tmp_path):
    days = np.arange(0, 201, 20, dtype=float)  # twice the length of the run
    objective = WeightedObjective(
        [
            (
                1.0,
                MisfitTerm(
                    "rate", "WOPR", observed(np.full(len(days), 5.0), days=days), well="P1"
                ),
            )
        ]
    )

    def f(x):
        return run(np.full(len(DAYS), 5.0))

    problem = OptimizationProblem(
        VectorCase(box(1)),
        FunctionSimulator(f),
        objective,
        output_dir=tmp_path,
        objective_context={"start_date": START},
    )
    evaluation = problem.evaluate(np.array([0.5]))
    assert evaluation.ok
    assert "rate: 6 of 11 observed points" in evaluation.message


def test_nothing_is_said_when_every_point_is_used(tmp_path):
    objective = WeightedObjective(
        [(1.0, MisfitTerm("rate", "WOPR", observed(np.full(len(DAYS), 5.0)), well="P1"))]
    )
    problem = OptimizationProblem(
        VectorCase(box(1)),
        FunctionSimulator(lambda x: run(np.full(len(DAYS), 5.0))),
        objective,
        output_dir=tmp_path,
        objective_context={"start_date": START},
    )
    assert problem.evaluate(np.array([0.5])).message == ""


def test_a_setups_signature_ignores_the_budget_but_not_the_data():
    from tests.test_optimize_recovery import full_setup, observed_from

    base = full_setup()
    assert (
        base.signature()
        == full_setup(budget={"max_evaluations": 999}, seed=1, concurrency=8).signature()
    )
    assert base.signature() != full_setup(deck="decks/other.DATA").signature()
    assert base.signature() != full_setup(observed=observed_from(1.0, 1.0)).signature()


# 9. `optimize()` gives `apply_controls` the options the control spec was built from.
class _PeriodCase(VectorCase):
    """A case whose spec has `periods` blocks of two controls, and whose deck writer needs the same
    `periods` to lay a vector out (as the Egg, Brugge and Norne cases do)."""

    def __init__(self):
        super().__init__(box(2))
        self.apply_options: list[dict] = []

    def control_spec(self, *, periods: int = 1, **_):
        return box(2 * periods)

    def apply_controls(self, controls, *, output_dir, periods: int = 1, **options):
        self.apply_options.append({"periods": periods, **options})
        assert np.asarray(controls).size == 2 * periods, "the writer laid out the wrong blocks"
        return super().apply_controls(controls, output_dir=output_dir)


def test_periods_given_as_a_spec_option_reach_apply_controls(tmp_path):
    from runsim.optimize import optimize

    case = _PeriodCase()
    result = optimize(
        case,
        FunctionSimulator(lambda x: run(np.full(11, float(x.sum())))),
        output_dir=str(tmp_path),
        backend="scipy",
        objective=WeightedObjective(
            [(1.0, MisfitTerm("m", "WOPR", observed(np.zeros(11)), well="P1"))]
        ),
        spec_options={"periods": 3},
        backend_options={"method": "Powell", "max_evaluations": 5},
    )

    assert result.spec.size == 6
    assert case.apply_options, "no candidate reached the deck writer"
    assert {o["periods"] for o in case.apply_options} == {3}


# 10. The signature follows the deck's text and its includes, not only the deck's name.
def test_a_setups_signature_follows_the_decks_contents(tmp_path):
    from tests.test_optimize_recovery import full_setup

    (tmp_path / "PERM.INC").write_text("PERMX\n 100 /\n")
    deck = tmp_path / "FIELD.DATA"
    deck.write_text("GRID\nINCLUDE\n  'PERM.INC' /\n")
    before = full_setup(deck=str(deck)).signature()
    assert full_setup(deck=str(deck)).signature() == before

    (tmp_path / "PERM.INC").write_text("PERMX\n 900 /\n")
    after_include = full_setup(deck=str(deck)).signature()
    assert after_include != before, "an edited include kept the old checkpoint"

    deck.write_text("GRID\nINCLUDE\n  'PERM.INC' /\nSCHEDULE\n")
    assert full_setup(deck=str(deck)).signature() != after_include


def test_a_setups_signature_still_works_when_the_deck_is_not_there_yet():
    from tests.test_optimize_recovery import full_setup

    assert full_setup(deck="decks/missing.DATA").signature() == (
        full_setup(deck="decks/missing.DATA").signature()
    )


# 11. A setup job keeps a checkpoint, as the job layer's messages say it does.
def test_a_setup_job_runs_with_a_checkpoint_cache(tmp_path, monkeypatch):
    from runsim_agent.work import run_setup_optimization

    import runsim.optimize as optimize_module
    from runsim.optimize.checkpoint import EvaluationCache
    from tests.test_optimize_recovery import full_setup

    seen: dict = {}

    class Stop(Exception):
        pass

    def fake_run_setup(setup, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(optimize_module, "run_setup", fake_run_setup)
    setup = full_setup()
    out = tmp_path / "job"

    with pytest.raises(Stop):
        run_setup_optimization({"setup": setup.to_dict(), "output_dir": str(out)})

    cache = seen.get("cache")
    assert isinstance(cache, EvaluationCache), "no checkpoint cache was passed to run_setup"
    assert cache.signature == setup.signature()
    assert out in cache.path.parents


# 12. Only `periods` of the spec options reaches `apply_controls`; the rest are for the spec.
class _StrictCase(_PeriodCase):
    """A deck writer that, like Johansen's, hands what it does not know to a function without
    `**kwargs`."""

    def apply_controls(self, controls, *, output_dir, periods: int = 1):
        self.apply_options.append({"periods": periods})
        return VectorCase.apply_controls(self, controls, output_dir=output_dir)

    def control_spec(self, *, periods: int = 1, min_rate: float = 0.0, **_):
        return box(2 * periods, lower=min_rate)


def test_a_spec_only_option_does_not_reach_a_strict_deck_writer(tmp_path):
    from runsim.optimize import optimize

    case = _StrictCase()
    result = optimize(
        case,
        FunctionSimulator(lambda x: run(np.full(11, float(x.sum())))),
        output_dir=str(tmp_path),
        backend="scipy",
        objective=WeightedObjective(
            [(1.0, MisfitTerm("m", "WOPR", observed(np.zeros(11)), well="P1"))]
        ),
        spec_options={"periods": 2, "min_rate": 0.1},
        backend_options={"method": "Powell", "max_evaluations": 5},
    )

    assert result.spec.size == 4
    assert result.spec.lower.min() == pytest.approx(0.1), "the spec did not get its option"
    # A strict writer raises TypeError on an option it does not take, before it records anything.
    assert case.apply_options and {o["periods"] for o in case.apply_options} == {2}


# 13. The checkpoint sits where the evaluations do, however the directory was written.
def test_a_relative_output_directory_gets_its_checkpoint_beside_the_runs(tmp_path, monkeypatch):
    from runsim_agent.work import run_setup_optimization

    import runsim.optimize as optimize_module
    from tests.test_optimize_recovery import full_setup

    seen: dict = {}

    class Stop(Exception):
        pass

    def fake_run_setup(setup, **kwargs):
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr(optimize_module, "run_setup", fake_run_setup)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(Stop):
        run_setup_optimization({"setup": full_setup().to_dict(), "output_dir": "job/../job"})

    assert seen["cache"].path == (tmp_path / "job" / "checkpoint.jsonl").resolve()


# 14. A deck's digest is not recomputed for a file that has not changed, and a huge file is hashed
#     in full but not read for nested includes.
def test_the_deck_digest_is_not_recomputed_for_an_unchanged_deck(tmp_path, monkeypatch):
    import runsim.io.grdecl as grdecl
    from tests.test_optimize_recovery import full_setup

    (tmp_path / "PERM.INC").write_text("PERMX\n 100 /\n")
    deck = tmp_path / "FIELD.DATA"
    deck.write_text("GRID\nINCLUDE\n  'PERM.INC' /\n")
    setup = full_setup(deck=str(deck))
    setup.signature()  # fills the cache

    calls: list = []
    real = grdecl.include_files
    monkeypatch.setattr(grdecl, "include_files", lambda p: calls.append(p) or real(p))
    setup.signature()
    setup.signature()

    assert calls == [], f"an unchanged deck was read again: {calls}"


def test_a_huge_include_is_hashed_whole_but_not_scanned_for_nested_includes(tmp_path, monkeypatch):
    import runsim.optimize.setup as setup_module
    from tests.test_optimize_recovery import full_setup

    monkeypatch.setattr(setup_module, "_SCAN_LIMIT_BYTES", 40)
    big = tmp_path / "BIG.INC"
    big.write_text("PORO\n" + "0.2 " * 100 + "/\n")
    deck = tmp_path / "FIELD.DATA"
    deck.write_text("GRID\nINCLUDE\n  'BIG.INC' /\n")
    before = full_setup(deck=str(deck)).signature()

    big.write_text("PORO\n" + "0.3 " * 100 + "/\n")
    assert full_setup(deck=str(deck)).signature() != before, "a changed huge include was missed"


# 15. A deck path means the same file to `validate_setup` and to the job it starts.
def test_a_relative_deck_path_signs_like_its_absolute_form(tmp_path, monkeypatch):
    from tests.test_optimize_recovery import full_setup

    deck = tmp_path / "FIELD.DATA"
    deck.write_text("GRID\n")
    monkeypatch.chdir(tmp_path)

    assert full_setup(deck="FIELD.DATA").signature() == full_setup(deck=str(deck)).signature()


def test_a_setup_job_is_given_an_absolute_deck_path(tmp_path, monkeypatch):
    from runsim_agent.schemas import SetupRequest
    from runsim_agent.tools import start_setup_optimization

    from runsim.simulators.opm import OPMFlow
    from tests.test_optimize_recovery import full_setup

    class Jobs:
        def submit(self, kind, entrypoint, payload, **kwargs):
            self.payload = payload
            return "submitted"

    (tmp_path / "FIELD.DATA").write_text("GRID\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(OPMFlow, "readiness", lambda self: (True, ""))
    jobs = Jobs()
    request = SetupRequest(
        setup=full_setup(deck="FIELD.DATA").to_dict(), output_dir=str(tmp_path / "out")
    )

    start_setup_optimization(request, jobs=jobs)

    assert jobs.payload["setup"]["deck"] == str((tmp_path / "FIELD.DATA").resolve())
