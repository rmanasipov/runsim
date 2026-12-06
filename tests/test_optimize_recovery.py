"""End to end on synthetic simulators: a history match recovers known multipliers, a production
optimisation beats its baseline under a cap, and a setup survives being written down and read
back."""

import datetime as dt
import json

import numpy as np
import pytest

from runsim.optimize import (
    MisfitTerm,
    NpvTerm,
    ObservedData,
    ObservedRow,
    OptimizationSetup,
    ParameterSet,
    ParameterSpec,
    PenaltyTerm,
    WeightedObjective,
    make_optimizer,
)
from runsim.optimize.base import OptimizationProblem
from tests.helpers_optimize import FunctionSimulator, VectorCase, summary_of

START = dt.date(2000, 1, 1)
DAYS = np.arange(0.0, 721.0, 30.0)
TRUTH = (1.7, 0.6)  # the porosity and permeability multipliers the observed data is made from


def model(m_poro: float, m_perm: float):
    """A closed-form reservoir: the porosity multiplier scales the rate, the permeability
    multiplier sets how fast it declines and the pressure falls."""
    rate = 100.0 * m_poro * np.exp(-DAYS / (400.0 * m_perm))
    pressure = 250.0 - 60.0 * (1.0 - np.exp(-DAYS / 200.0)) * m_perm / m_poro
    return rate, pressure


def observed_from(m_poro, m_perm, noise=0.0, seed=0):
    rate, pressure = model(m_poro, m_perm)
    rng = np.random.default_rng(seed)
    rows = []
    for d, r, p in zip(DAYS, rate, pressure, strict=True):
        day = START + dt.timedelta(days=int(d))
        rows.append(
            ObservedRow(day, "FIELD", "FOPR", float(r * (1 + noise * rng.standard_normal())), 5.0)
        )
        rows.append(
            ObservedRow(day, "FIELD", "FPR", float(p * (1 + noise * rng.standard_normal())), 5.0)
        )
    return ObservedData.from_rows(rows)


def multipliers():
    return ParameterSet(
        [
            ParameterSpec(
                "PORO@FIELD",
                "multiplier",
                {"prop": "PORO", "region_keyword": "FIPNUM", "region_id": 1},
                0.2,
                5.0,
                1.0,
                transform="log",
            ),
            ParameterSpec(
                "PERMX@FIELD",
                "multiplier",
                {"prop": "PERMX", "region_keyword": "FIPNUM", "region_id": 1},
                0.2,
                5.0,
                1.0,
                transform="log",
            ),
        ]
    )


def history_simulator(parameters):
    def run(x):
        m = parameters.physical(x)
        rate, pressure = model(m["PORO@FIELD"], m["PERMX@FIELD"])
        return summary_of(DAYS, field={"FOPR": rate, "FPR": pressure})

    return FunctionSimulator(run)


def history_problem(tmp_path, observed):
    parameters = multipliers()
    objective = WeightedObjective(
        [
            (1.0, MisfitTerm("rate", "FOPR", observed)),
            (1.0, MisfitTerm("pressure", "FPR", observed)),
        ],
        name="history misfit",
    )
    problem = OptimizationProblem(
        VectorCase(parameters.to_control_spec()),
        history_simulator(parameters),
        objective,
        output_dir=tmp_path / "runs",
        objective_context={"start_date": START},
    )
    return problem, parameters


@pytest.mark.parametrize("name", ["cma-es", "scipy-powell"])
def test_history_match_recovers_known_multipliers(name, tmp_path):
    if name == "cma-es":
        pytest.importorskip("cma")
    problem, parameters = history_problem(tmp_path, observed_from(*TRUTH))
    options = (
        {"seed": 3} if name == "cma-es" else {}
    )  # scipy's methods are deterministic and take no seed
    result = make_optimizer(name, max_evaluations=200, **options).solve(problem)
    found = parameters.physical(result.best_controls)
    assert found["PORO@FIELD"] == pytest.approx(TRUTH[0], rel=0.05)
    assert found["PERMX@FIELD"] == pytest.approx(TRUTH[1], rel=0.05)
    assert (
        -result.best_value < 1e-3 * -result.baseline_value
    )  # the misfit that is left, against the one the start gave


def test_history_match_with_noisy_data_stays_close(tmp_path):
    pytest.importorskip("cma")
    problem, parameters = history_problem(tmp_path, observed_from(*TRUTH, noise=0.02, seed=11))
    result = make_optimizer("cma-es", max_evaluations=200, seed=3).solve(problem)
    found = parameters.physical(result.best_controls)
    assert found["PORO@FIELD"] == pytest.approx(TRUTH[0], rel=0.10)
    assert found["PERMX@FIELD"] == pytest.approx(TRUTH[1], rel=0.10)


def test_production_optimisation_beats_the_baseline_under_a_cap(tmp_path):
    pytest.importorskip("cma")
    weights = [
        3.0,
        2.0,
        1.0,
    ]  # how much oil a unit of each injector's rate brings, with diminishing returns
    cap = 100.0
    params = [
        ParameterSpec(
            f"INJ{w + 1}@p{p}",
            "rate",
            {"well": f"INJ{w + 1}", "period": p},
            0.0,
            60.0,
            20.0,
            group=f"p{p}",
            unit="sm3/day",
        )
        for p in range(2)
        for w in range(3)
    ]
    parameters = ParameterSet(params, total=cap, total_mode="max")
    days = np.array([0.0, 180.0, 360.0])

    def run(x):
        rates = np.asarray(x).reshape(2, 3)
        oil = np.array(
            [0.0] + [float(np.sum(np.array(weights) * np.sqrt(r)) * 180.0) for r in rates]
        )
        injected = np.array([0.0] + [float(r.sum() * 180.0) for r in rates])
        return summary_of(
            days, field={"FOPT": np.cumsum(oil), "FWPT": np.zeros(3), "FWIT": np.cumsum(injected)}
        )

    objective = WeightedObjective(
        [(1.0, NpvTerm("npv", oil_price=10.0, water_injection_cost=0.4))], name="NPV"
    )
    problem = OptimizationProblem(
        VectorCase(parameters.to_control_spec()),
        FunctionSimulator(run),
        objective,
        output_dir=tmp_path / "runs",
    )
    result = make_optimizer("cma-es", max_evaluations=150, seed=5).solve(problem)

    assert result.best_value > result.baseline_value
    best = np.asarray(result.best_controls).reshape(2, 3)
    assert (best.sum(axis=1) <= cap + 1e-6).all()
    assert (best >= -1e-9).all() and (best <= 60.0 + 1e-9).all()
    assert best[:, 0].mean() > best[:, 2].mean()  # more goes where it pays more


def full_setup(**changes) -> OptimizationSetup:
    observed = observed_from(*TRUTH)
    base = {
        "name": "match the field",
        "mode": "history_match",
        "simulator": "opm-flow",
        "deck": "decks/field.DATA",
        "parameters": multipliers(),
        "objective": WeightedObjective(
            [
                (1.0, MisfitTerm("rate", "FOPR", observed)),
                (0.5, PenaltyTerm("pressure-floor", "FPR", 100.0, kind="lower", scale=10.0)),
            ]
        ),
        "observed": observed,
        "optimiser": {"name": "cma-es", "options": {"popsize": 8}},
        "budget": {"max_evaluations": 120, "max_minutes": 90},
        "seed": 7,
        "concurrency": 4,
    }
    base.update(changes)
    return OptimizationSetup(**base)


def test_a_setup_round_trips_and_validates():
    setup = full_setup()
    assert setup.validate() == []
    text = json.dumps(setup.to_dict())  # plain JSON all the way down
    again = OptimizationSetup.from_dict(json.loads(text))
    assert again.to_dict() == setup.to_dict()
    assert again.parameters.ids == ["PORO@FIELD", "PERMX@FIELD"]
    assert [t.id for _, t in again.objective.terms] == ["rate", "pressure-floor"]
    assert again.observed.quantities == ["FOPR", "FPR"]
    assert (again.concurrency, again.seed, again.budget["max_evaluations"]) == (4, 7, 120)


def test_a_setup_with_python_needs_the_gate_to_load():
    from runsim.optimize import PythonTerm

    setup = full_setup(
        objective=WeightedObjective(
            [
                (
                    1.0,
                    PythonTerm(
                        "mine", "def term(summary, **c):\n    return 1.0", allow_python=True
                    ),
                ),
                (1.0, MisfitTerm("rate", "FOPR", observed_from(*TRUTH))),
            ]
        )
    )
    data = setup.to_dict()
    with pytest.raises(PermissionError, match="switched off"):
        OptimizationSetup.from_dict(data)
    assert OptimizationSetup.from_dict(data, allow_python=True).objective.terms[0][1].id == "mine"


def test_validation_names_each_problem_in_words():
    empty = full_setup(parameters=ParameterSet([]))
    assert any("no parameters" in p for p in empty.validate())

    no_data = full_setup(observed=None)
    assert any("observed data" in p for p in no_data.validate())

    only_penalty = full_setup(
        objective=WeightedObjective([(1.0, PenaltyTerm("cap", "FPR", 100.0, kind="lower"))])
    )
    assert any("misfit" in p for p in only_penalty.validate())

    missing = full_setup(
        objective=WeightedObjective([(1.0, MisfitTerm("water", "FWPR", observed_from(*TRUTH)))])
    )
    assert any("FWPR" in p and "observed data" in p for p in missing.validate())

    production = full_setup(
        mode="production",
        observed=None,
        objective=WeightedObjective([(1.0, PenaltyTerm("cap", "FPR", 100.0))]),
    )
    assert any("NPV" in p for p in production.validate())

    tiny = full_setup(budget={"max_evaluations": 1, "max_minutes": 5})
    assert any("max_evaluations" in p and "2" in p for p in tiny.validate())

    bad_mode = full_setup(mode="guess")
    assert any("mode" in p for p in bad_mode.validate())

    several = full_setup(parameters=ParameterSet([]), observed=None, budget={"max_evaluations": 1})
    assert len(several.validate()) >= 3
