import json

import pytest

from filinglens.evals.judge import cohen_kappa
from filinglens.evals.metrics import numbers_match
from filinglens.tools import calculate, query_financials


@pytest.mark.parametrize("sql", ["DROP TABLE table_rows", "SELECT 1; DROP TABLE table_rows",
                                 "SELECT * FROM read_csv('/etc/passwd')", "COPY table_rows TO 'x.csv'",
                                 "SELECT getenv('OPENAI_API_KEY')", "INSTALL httpfs"])
def test_sql_tool_refuses_unsafe(sql):
    assert "error" in json.loads(query_financials(sql))


def test_calculator_tool():
    assert json.loads(calculate("10 / 4"))["result"] == 2.5
    assert "error" in json.loads(calculate("__import__('os')"))


def test_numbers_match_units_and_tolerance():
    assert numbers_match(93736, "USD_millions", 93736e6, "USD")[0]
    assert numbers_match(93.736, "USD_billions", 93736e6, "USD")[0]
    assert numbers_match(0.2397, "ratio", 23.97, "percent")[0]
    assert numbers_match(0.17, "USD_per_share", 1.74, "USD_per_share", [0.17])[0]  # split-adjusted alternate
    assert numbers_match(-12.6, "percent", 12.63, "percent") == (False, "sign_error")
    assert numbers_match(93.736, "USD_millions", 93736e6, "USD") == (False, "unit_error")
    assert numbers_match(None, None, 1.0, "ratio") == (False, "no_value")


def test_kappa():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0
    assert cohen_kappa([5, 4, 2, 1], [5, 4, 2, 1], "quadratic", [1, 2, 3, 4, 5]) == 1.0
