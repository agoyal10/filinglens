"""Deterministic arithmetic. The LLM picks the numbers; Python does the maths.

`evaluate` accepts a small arithmetic expression ("(130497 - 60922) / 60922 * 100") and walks
the syntax tree itself, so no arbitrary code can run.
"""
import ast
import operator

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Pow: operator.pow}


def evaluate(expression: str) -> float:
    if len(expression) > 300:
        raise ValueError("expression too long")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            if isinstance(node.op, ast.Pow):
                raise ValueError("powers are not allowed")
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError(f"unsupported expression element: {type(node).__name__}")

    return ev(ast.parse(expression.replace(",", ""), mode="eval"))


def pct_change(new: float, old: float) -> float:
    return (new - old) / abs(old) * 100


def compute(operation: str, a: float, b: float | None = None) -> float:
    if operation == "none":
        return a
    if b is None:
        raise ValueError(f"{operation} needs two operands")
    return {
        "pct_change": lambda: pct_change(a, b),
        "ratio_pct": lambda: a / b * 100,
        "ratio": lambda: a / b,
        "difference": lambda: a - b,
        "sum": lambda: a + b,
    }[operation]()


UNIT_SCALE = {"USD": 1.0, "USD_thousands": 1e3, "USD_millions": 1e6, "USD_billions": 1e9}


def to_base(value: float, unit: str | None) -> tuple[float, str]:
    """Normalise money to plain USD so answers in millions or billions compare equally."""
    if unit in UNIT_SCALE:
        return value * UNIT_SCALE[unit], "USD"
    return value, unit or "unknown"
