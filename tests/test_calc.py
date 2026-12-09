import pytest

from filinglens.calc import compute, evaluate, pct_change, to_base


def test_evaluate_arithmetic():
    assert evaluate("(130,497 - 60,922) / 60,922 * 100") == pytest.approx(114.2, rel=1e-3)
    assert evaluate("-(5 + 3) * 2") == -16


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "open('x')", "2 ** 1000", "a + 1", "[1, 2]"])
def test_evaluate_rejects_code(expr):
    with pytest.raises((ValueError, SyntaxError)):
        evaluate(expr)


def test_compute_operations():
    assert pct_change(110, 100) == pytest.approx(10)
    assert pct_change(90, -100) == pytest.approx(190)  # change measured against |old|
    assert compute("ratio_pct", 93736, 391035) == pytest.approx(23.971, rel=1e-4)
    assert compute("difference", 10, 4) == 6
    with pytest.raises(ValueError):
        compute("ratio", 1)


def test_to_base_units():
    assert to_base(93736, "USD_millions") == (93736e6, "USD")
    assert to_base(1.74, "USD_per_share") == (1.74, "USD_per_share")
