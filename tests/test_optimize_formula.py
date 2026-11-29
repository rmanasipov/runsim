"""Formulas over named series: arithmetic and a few numpy-style functions, evaluated by walking a
checked syntax tree, never by eval()."""

import numpy as np
import pytest

from runsim.optimize.formula import FormulaError, SafeExpression
from runsim.optimize.terms import FormulaTerm, WeightedObjective
from tests.helpers_optimize import summary_of

DAYS = np.arange(0, 50, 10, dtype=float)


def ev(source, **values):
    return SafeExpression(source, values.keys()).evaluate(
        {k: np.asarray(v, dtype=float) for k, v in values.items()}
    )


def test_arithmetic_and_whitelisted_functions_evaluate():
    wopr, wwpr = np.array([10.0, 20.0, 0.0]), np.array([10.0, 5.0, 4.0])
    assert np.allclose(ev("wwpr / (wwpr + wopr)", wopr=wopr, wwpr=wwpr), [0.5, 0.2, 1.0])
    assert np.allclose(ev("where(a > b, a, b)", a=[1.0, 5.0], b=[3.0, 2.0]), [3.0, 5.0])
    assert np.allclose(ev("sqrt(a) + abs(-2) + 2 ** 3", a=[4.0, 9.0]), [12.0, 13.0])
    assert np.allclose(ev("cumsum(a)", a=[1.0, 2.0, 3.0]), [1.0, 3.0, 6.0])
    assert ev("mean(a) + sum(a) + max(a) + min(a)", a=[1.0, 3.0]) == pytest.approx(2 + 4 + 3 + 1)
    assert np.allclose(ev("min(a, b)", a=[1.0, 5.0], b=[3.0, 2.0]), [1.0, 2.0])
    assert np.allclose(ev("log(exp(a))", a=[1.0, 2.0]), [1.0, 2.0])


@pytest.mark.parametrize(
    "source",
    [
        "a.__class__",
        "a.real",
        "().__class__.__bases__",
        "(1).__add__(2)",
    ],
)
def test_attribute_access_is_refused(source):
    with pytest.raises(FormulaError, match="attribute"):
        SafeExpression(source, ["a"])


@pytest.mark.parametrize(
    "source",
    [
        "__import__('os')",
        "open('x')",
        "eval('1')",
        "exec('1')",
        "getattr(a, 'x')",
        "print(a)",
        "np.sum(a)",
    ],
)
def test_calls_outside_the_whitelist_are_refused(source):
    with pytest.raises(FormulaError):
        SafeExpression(source, ["a"])


def test_unknown_names_are_refused_at_parse_time():
    with pytest.raises(FormulaError, match="unknown name 'b'"):
        SafeExpression("a + b", ["a"])


@pytest.mark.parametrize(
    "source",
    [
        "a[0]",
        "lambda: 1",
        "[x for x in a]",
        "(y := a)",
        "a if a else a",
        "a and a",
        "'text'",
        "a, a",
        "{1: 2}",
        "*a",
        "f'{a}'",
    ],
)
def test_subscripts_lambda_comprehensions_and_other_syntax_are_refused(source):
    with pytest.raises(FormulaError):
        SafeExpression(source, ["a"])


def test_keyword_arguments_and_nested_forbidden_calls_are_refused():
    with pytest.raises(FormulaError):
        SafeExpression("sum(a, axis=0)", ["a"])
    with pytest.raises(FormulaError):
        SafeExpression("sqrt(open('x'))", ["a"])


def test_long_or_deep_expressions_are_refused():
    with pytest.raises(FormulaError, match="long"):
        SafeExpression("a + " * 400 + "a", ["a"])
    with pytest.raises(FormulaError, match="deep"):
        SafeExpression("abs(" * 40 + "a" + ")" * 40, ["a"])


def test_syntax_errors_are_a_formula_error():
    with pytest.raises(FormulaError, match="syntax"):
        SafeExpression("a +", ["a"])


def test_division_by_zero_gives_nan_not_an_exception():
    out = ev("a / b", a=[0.0, 1.0, 2.0], b=[0.0, 0.0, 2.0])
    assert np.isnan(out[0]) and np.isnan(out[1]) and out[2] == 1.0


def test_huge_powers_do_not_blow_up():
    out = ev("a ** 1000", a=[10.0, 0.5])
    assert np.isnan(out[0]) and out[1] == pytest.approx(0.5**1000)


def test_formula_term_reduces_and_reports_nan_for_a_missing_series():
    s = summary_of(
        DAYS,
        wells={
            "P1": {"WOPR": [10.0, 10.0, 10.0, 10.0, 10.0], "WWPR": [10.0, 10.0, 10.0, 10.0, 10.0]}
        },
    )
    term = FormulaTerm(
        id="wc",
        expression="wwpr / (wwpr + wopr)",
        series={"wopr": ("WOPR", "P1"), "wwpr": ("WWPR", "P1")},
        reduce="mean",
        sense="min",
    )
    assert term.value(s) == pytest.approx(0.5)
    assert (
        FormulaTerm(
            id="x", expression="a", series={"a": ("WOPR", "P1")}, reduce="final", sense="max"
        ).value(s)
        == 10.0
    )
    missing = FormulaTerm(
        id="m", expression="a", series={"a": ("WGPR", "P1")}, reduce="mean", sense="min"
    )
    assert np.isnan(missing.value(s))


def test_formula_term_ignores_undefined_points_in_its_reduction():
    s = summary_of(
        DAYS,
        wells={
            "P1": {"WOPR": [0.0, 10.0, 10.0, 10.0, 10.0], "WWPR": [0.0, 10.0, 10.0, 10.0, 10.0]}
        },
    )
    term = FormulaTerm(
        id="wc",
        expression="wwpr / (wwpr + wopr)",
        series={"wopr": ("WOPR", "P1"), "wwpr": ("WWPR", "P1")},
        reduce="mean",
        sense="min",
    )
    assert term.value(s) == pytest.approx(0.5)  # the 0/0 first point is skipped


def test_formula_term_construction_checks_the_expression():
    with pytest.raises(FormulaError):
        FormulaTerm(id="bad", expression="__import__('os')", series={}, reduce="mean", sense="min")


def test_formula_term_round_trips_and_loads_inside_an_objective():
    term = FormulaTerm(
        id="wc",
        expression="wwpr / (wwpr + wopr)",
        series={"wopr": ("WOPR", "P1"), "wwpr": ("WWPR", "P1")},
        reduce="mean",
        sense="min",
    )
    objective = WeightedObjective([(2.0, term)])
    again = WeightedObjective.from_dict(objective.to_dict())
    assert again.to_dict() == objective.to_dict()
