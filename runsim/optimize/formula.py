"""A small, safe expression language for objective terms.

A formula is arithmetic over named series (``wwpr / (wwpr + wopr)``) with a few numpy-style
functions. It is parsed with :mod:`ast`, checked once against an allow-list of syntax, and
evaluated by walking the tree; ``eval`` and ``exec`` are never used. Anything else -- attribute
access, subscripts, lambdas, comprehensions, strings, keyword arguments, calls to anything but the
functions below -- is refused when the formula is built.

Functions: ``abs sqrt log exp`` (one argument), ``where(condition, a, b)``, ``sum mean cumsum``
(one argument), ``min max`` (one argument reduces, two compare element by element). Comparison
operators give 0/1 arrays. A result that is not finite (division by zero, overflow) becomes NaN.
"""

from __future__ import annotations

import ast
import operator
from collections.abc import Iterable
from typing import Any

import numpy as np

__all__ = ["FormulaError", "SafeExpression"]

MAX_CHARS = 500
MAX_NODES = 150
MAX_DEPTH = 30


class FormulaError(ValueError):
    """The formula is not allowed, or cannot be read."""


def _min(*a):
    return np.min(a[0]) if len(a) == 1 else np.minimum(a[0], a[1])


def _max(*a):
    return np.max(a[0]) if len(a) == 1 else np.maximum(a[0], a[1])


#: name -> (function, allowed argument counts)
_FUNCTIONS: dict[str, tuple[Any, tuple[int, ...]]] = {
    "abs": (np.abs, (1,)),
    "sqrt": (np.sqrt, (1,)),
    "log": (np.log, (1,)),
    "exp": (np.exp, (1,)),
    "where": (np.where, (3,)),
    "sum": (np.sum, (1,)),
    "mean": (np.mean, (1,)),
    "cumsum": (np.cumsum, (1,)),
    "min": (_min, (1, 2)),
    "max": (_max, (1, 2)),
}
_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_COMPARE = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}


class SafeExpression:
    """A checked formula. Build it with the names it may use; :meth:`evaluate` takes the arrays for
    them."""

    def __init__(self, source: str, names: Iterable[str]):
        self.source = source
        self.names = set(names)
        if len(source) > MAX_CHARS:
            raise FormulaError(
                f"the formula is too long ({len(source)} characters; at most {MAX_CHARS})"
            )
        try:
            tree = ast.parse(source.strip(), mode="eval")
        except SyntaxError as exc:
            raise FormulaError(f"syntax error in the formula: {exc.msg}") from None
        except (RecursionError, MemoryError):
            raise FormulaError("the formula is too deeply nested") from None
        self._count = 0
        self._check(tree.body, 1)
        self._tree = tree.body

    # ── checking ─────────────────────────────────────────────────────────

    def _check(self, node: ast.AST, depth: int) -> None:
        self._count += 1
        if self._count > MAX_NODES:
            raise FormulaError(f"the formula is too long (more than {MAX_NODES} operations)")
        if depth > MAX_DEPTH:
            raise FormulaError(f"the formula is too deep (more than {MAX_DEPTH} levels)")
        if isinstance(node, ast.Attribute):
            raise FormulaError("attribute access is not allowed in a formula")
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int | float):
                raise FormulaError("only numbers may appear as constants in a formula")
        elif isinstance(node, ast.Name):
            if node.id not in self.names:
                raise FormulaError(
                    f"unknown name {node.id!r}; the names available are: "
                    f"{', '.join(sorted(self.names)) or 'none'}"
                )
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _BINOPS:
                raise FormulaError(
                    f"the operator {type(node.op).__name__} is not allowed in a formula"
                )
            self._check(node.left, depth + 1)
            self._check(node.right, depth + 1)
        elif isinstance(node, ast.UnaryOp):
            if type(node.op) not in _UNARY:
                raise FormulaError(
                    f"the operator {type(node.op).__name__} is not allowed in a formula"
                )
            self._check(node.operand, depth + 1)
        elif isinstance(node, ast.Compare):
            if len(node.ops) != 1 or type(node.ops[0]) not in _COMPARE:
                raise FormulaError("only a single comparison (<, <=, >, >=, ==, !=) is allowed")
            self._check(node.left, depth + 1)
            self._check(node.comparators[0], depth + 1)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                raise FormulaError("attribute access is not allowed in a formula")
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
                called = node.func.id if isinstance(node.func, ast.Name) else "that"
                raise FormulaError(
                    f"the function {called!r} is not allowed; use {', '.join(sorted(_FUNCTIONS))}"
                )
            if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
                raise FormulaError("function arguments must be plain values, not keywords")
            if len(node.args) not in _FUNCTIONS[node.func.id][1]:
                raise FormulaError(
                    f"{node.func.id}() takes {' or '.join(map(str, _FUNCTIONS[node.func.id][1]))} "
                    f"argument(s), not {len(node.args)}"
                )
            for arg in node.args:
                self._check(arg, depth + 1)
        else:
            raise FormulaError(f"this syntax is not allowed in a formula: {type(node).__name__}")

    # ── evaluating ───────────────────────────────────────────────────────

    def evaluate(self, values: dict[str, np.ndarray]) -> np.ndarray | float:
        with np.errstate(all="ignore"):
            result = self._eval(
                self._tree, {k: np.asarray(v, dtype=float) for k, v in values.items()}
            )
        result = np.asarray(result, dtype=float)
        result = np.where(np.isfinite(result), result, np.nan)
        return float(result) if result.ndim == 0 else result

    def _eval(self, node: ast.AST, values: dict[str, np.ndarray]) -> Any:
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.BinOp):
            return _BINOPS[type(node.op)](
                self._eval(node.left, values), self._eval(node.right, values)
            )
        if isinstance(node, ast.UnaryOp):
            return _UNARY[type(node.op)](self._eval(node.operand, values))
        if isinstance(node, ast.Compare):
            return _COMPARE[type(node.ops[0])](
                self._eval(node.left, values), self._eval(node.comparators[0], values)
            ).astype(float)
        if isinstance(node, ast.Call):
            fn = _FUNCTIONS[node.func.id][0]  # type: ignore[attr-defined]
            return fn(*[self._eval(a, values) for a in node.args])
        raise FormulaError("unsupported syntax")  # unreachable: _check admits nothing else
