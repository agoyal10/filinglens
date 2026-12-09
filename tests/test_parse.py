import pytest

from filinglens.ingest.parse import parse_number


@pytest.mark.parametrize("tok,val", [("$1,234", 1234), ("(56)", -56), ("12.5%", 12.5), ("—", 0.0), ("abc", None)])
def test_parse_number(tok, val):
    assert parse_number(tok) == val
