"""FLOAT64 to STRING casts print a whole value without a fractional part.

GoogleSQL renders ``CAST(CAST(7 AS FLOAT64) AS STRING)`` as ``7``; DuckDB renders the same
double as ``7.0``. Every other shape (``7.5``, ``1e+20``, ``inf``) already agrees.
https://cloud.google.com/bigquery/docs/reference/standard-sql/conversion_rules
"""

from __future__ import annotations

from sqlglot import exp

from bqemulator.sql.rules import register
from bqemulator.sql.rules._base import TranslationRule

_FLOATS = {exp.DataType.Type.DOUBLE, exp.DataType.Type.FLOAT}
_TEXT = {exp.DataType.Type.VARCHAR, exp.DataType.Type.TEXT, exp.DataType.Type.NVARCHAR}


_PATTERN = r"\.0$"


def _unwrap(operand: exp.Expression) -> exp.Expression:
    while isinstance(operand, (exp.Neg, exp.Paren)):
        operand = operand.this
    return operand


def _is_float(operand: exp.Expression) -> bool:
    operand = _unwrap(operand)
    if isinstance(operand, exp.Literal) and not operand.is_string:
        # a GoogleSQL numeric literal with a point or an exponent is FLOAT64
        return any(ch in operand.name for ch in ".eE")
    kind = getattr(getattr(operand, "type", None), "this", None)
    if kind in _FLOATS:
        return True
    return isinstance(operand, exp.Cast) and operand.to.this in _FLOATS


def _is_unknown(operand: exp.Expression) -> bool:
    """True when the operand's type is not statically known, so DuckDB must decide."""
    operand = _unwrap(operand)
    # Only a bare column or UNNEST/alias reference can hide a FLOAT64; function calls and other
    # expressions are generated or relied on by other rules (JSON extractors, LENGTH dispatch).
    if not isinstance(operand, exp.Column):
        return False
    kind = getattr(getattr(operand, "type", None), "this", None)
    return kind is None or kind == exp.DataType.Type.UNKNOWN


@register
class FloatToStringRule(TranslationRule):
    """Strip the ``.0`` DuckDB appends to a whole-valued double cast to text; zero is ``0``."""

    name = "FLOAT_TO_STRING"

    def applies_to(self, node: exp.Expression) -> bool:
        if not isinstance(node, exp.Cast) or node.to.this not in _TEXT:
            return False
        if node.meta.get("float_text"):
            return False  # a cast this rule wrote
        parent = node.parent
        if (
            isinstance(parent, exp.RegexpReplace)
            and parent.this is node
            and parent.expression.name == _PATTERN
        ):
            return False  # already rewritten
        return _is_float(node.this) or _is_unknown(node.this)

    def rewrite(self, node: exp.Expression) -> exp.Expression:
        operand = node.this
        if not _is_float(operand):
            return self._rewrite_at_runtime(node)
        text = type(node)(this=operand.copy(), to=exp.DataType.build("VARCHAR"))
        trimmed = exp.RegexpReplace(
            this=text, expression=exp.Literal.string(_PATTERN), replacement=exp.Literal.string("")
        )
        # GoogleSQL never prints a signed zero: -0.0 is "0"
        return exp.Case(
            ifs=[
                exp.If(
                    this=exp.EQ(this=operand.copy(), expression=exp.Literal.number(0)),
                    true=exp.Literal.string("0"),
                )
            ],
            default=trimmed,
        )

    def _rewrite_at_runtime(self, node: exp.Expression) -> exp.Expression:
        """An operand of unknown type (a quoted column, an UNNEST element): DuckDB's typeof decides."""
        operand = node.this
        plain = type(node)(this=operand.copy(), to=exp.DataType.build("VARCHAR"))
        text = type(node)(this=operand.copy(), to=exp.DataType.build("VARCHAR"))
        plain.meta["float_text"] = text.meta["float_text"] = True
        trimmed = exp.RegexpReplace(
            this=text, expression=exp.Literal.string(_PATTERN), replacement=exp.Literal.string("")
        )
        printed = exp.Case(
            ifs=[
                exp.If(
                    this=exp.In(
                        this=exp.Anonymous(this="typeof", expressions=[operand.copy()]),
                        expressions=[exp.Literal.string("DOUBLE"), exp.Literal.string("FLOAT")],
                    ),
                    true=exp.Case(
                        ifs=[
                            exp.If(
                                this=exp.In(
                                    this=text.copy(),
                                    expressions=[
                                        exp.Literal.string("0.0"),
                                        exp.Literal.string("-0.0"),
                                    ],
                                ),
                                true=exp.Literal.string("0"),
                            )
                        ],
                        default=trimmed,
                    ),
                )
            ],
            default=plain,
        )
        return printed
