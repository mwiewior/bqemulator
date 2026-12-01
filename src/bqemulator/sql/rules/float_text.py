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


def _is_float(operand: exp.Expression) -> bool:
    kind = getattr(getattr(operand, "type", None), "this", None)
    if kind in _FLOATS:
        return True
    return isinstance(operand, exp.Cast) and operand.to.this in _FLOATS


@register
class FloatToStringRule(TranslationRule):
    """Strip the ``.0`` DuckDB appends to a whole-valued double cast to text."""

    name = "FLOAT_TO_STRING"

    def applies_to(self, node: exp.Expression) -> bool:
        if not isinstance(node, exp.Cast) or node.to.this not in _TEXT:
            return False
        if isinstance(node.parent, exp.RegexpReplace):
            return False  # already rewritten
        return _is_float(node.this)

    def rewrite(self, node: exp.Expression) -> exp.Expression:
        text = exp.Cast(this=node.this.copy(), to=exp.DataType.build("VARCHAR"))
        if isinstance(node, exp.TryCast):
            text = exp.TryCast(this=node.this.copy(), to=exp.DataType.build("VARCHAR"))
        return exp.RegexpReplace(
            this=text, expression=exp.Literal.string(r"\.0$"), replacement=exp.Literal.string("")
        )
