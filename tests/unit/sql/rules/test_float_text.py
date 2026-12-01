"""FLOAT64 to STRING casts print a whole value without ``.0`` (rule FLOAT_TO_STRING).

https://cloud.google.com/bigquery/docs/reference/standard-sql/conversion_rules
"""

from __future__ import annotations

import duckdb
import pytest

from bqemulator.domain.result import Ok
from bqemulator.sql.translator import SQLTranslator

pytestmark = pytest.mark.unit


@pytest.fixture
def t() -> SQLTranslator:
    return SQLTranslator()


def _run(t: SQLTranslator, con: duckdb.DuckDBPyConnection, sql: str) -> list[tuple]:
    result = t.translate(sql)
    assert isinstance(result, Ok), result
    return con.execute(result.value).fetchall()


@pytest.fixture
def con() -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    c.execute(
        'CREATE TABLE m ("Hrs btwn Crashes" DOUBLE, "Wait %" DOUBLE, i BIGINT, s VARCHAR)'
    )
    c.execute("INSERT INTO m VALUES (865.0, 0.0, 7, 'x'), (-7.0, -0.0, -3, 'y'), (NULL, NULL, NULL, NULL)")
    return c


class TestStaticOperands:
    def test_literal_and_cast(self, t, con) -> None:
        sql = "SELECT CAST(CAST(7 AS FLOAT64) AS STRING), CAST(-7.0 AS STRING), CAST(0.0 AS STRING)"
        assert _run(t, con, sql) == [("7", "-7", "0")]


class TestRuntimeCheckOnColumns:
    def test_quoted_float_columns(self, t, con) -> None:
        sql = (
            "SELECT CAST(`Hrs btwn Crashes` AS STRING), CAST(`Wait %` AS STRING) "
            "FROM m ORDER BY i DESC NULLS LAST"
        )
        assert _run(t, con, sql) == [("865", "0"), ("-7", "0"), (None, None)]

    def test_null_stays_null(self, t, con) -> None:
        assert _run(t, con, "SELECT CAST(`Wait %` AS STRING) FROM m WHERE i IS NULL") == [(None,)]

    def test_int_and_string_columns_untouched(self, t, con) -> None:
        rows = _run(t, con, "SELECT CAST(i AS STRING), CAST(s AS STRING) FROM m WHERE i = 7")
        assert rows == [("7", "x")]

    def test_unnest_float(self, t, con) -> None:
        sql = "SELECT CAST(x AS STRING) FROM UNNEST([865.0, 0.0, -7.0, 1.5]) AS x"
        assert _run(t, con, sql) == [("865",), ("0",), ("-7",), ("1.5",)]


class TestNoWrapOnExpressions:
    def test_string_json_not_wrapped(self, t) -> None:
        result = t.translate("SELECT STRING(PARSE_JSON('\"hello\"'))")
        assert isinstance(result, Ok)
        assert "typeof" not in result.value.lower()

    def test_function_call_not_wrapped(self, t) -> None:
        result = t.translate("SELECT CAST(UPPER('a') AS STRING)")
        assert isinstance(result, Ok)
        assert "typeof" not in result.value.lower()
