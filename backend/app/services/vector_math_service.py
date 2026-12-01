"""Vector mathematics written from scratch so every step can be shown.

We deliberately use only Python's `math` module here. In the tests we verify
the results against NumPy, the library used in real projects.
"""

import math
from dataclasses import dataclass


class VectorMathError(ValueError):
    """Raised when an operation is mathematically impossible."""


@dataclass(frozen=True)
class OperationResult:
    operation: str
    result: float | list[float]
    steps: list[str]
    explanation: str


# ---------- formatting helpers ----------

def _num(x: float) -> str:
    text = f"{x:.6g}"
    return "0" if text == "-0" else text


def _term(x: float) -> str:
    """Wrap negatives in parentheses: 3 + (-2)."""
    return f"({_num(x)})" if x < 0 else _num(x)


def _shorten(items: list[str], limit: int = 6) -> list[str]:
    """Keep long vectors readable: show the first few items only."""
    if len(items) <= limit:
        return items
    return items[:limit] + [f"… ({len(items) - limit} more)"]


def _vec(values: list[float]) -> str:
    return "[" + ", ".join(_shorten([_num(v) for v in values], 10)) + "]"


def _norm(values: list[float]) -> float:
    return math.sqrt(sum(x * x for x in values))


def _require_same_dimension(a: list[float], b: list[float]) -> None:
    if len(a) != len(b):
        raise VectorMathError(
            f"Vectors must have the same number of dimensions "
            f"(A has {len(a)}, B has {len(b)})."
        )


def _require_not_empty(v: list[float]) -> None:
    if not v:
        raise VectorMathError("A vector needs at least one number.")


# ---------- operations ----------

def vector_info(v: list[float]) -> OperationResult:
    _require_not_empty(v)
    n = len(v)
    kinds = {
        1: "1-dimensional: a single number, like a point on a line",
        2: "2-dimensional: a point (or arrow) on a flat plane",
        3: "3-dimensional: a point in space",
    }
    kind = kinds.get(
        n, f"{n}-dimensional: too many directions to draw, but the math works the same"
    )
    return OperationResult(
        operation="info",
        result=float(n),
        steps=[
            f"Vector: {_vec(v)}",
            f"Count the numbers: there are {n}",
            f"So the dimension is {n}",
        ],
        explanation=(
            f"This vector is {kind}. Each number is a coordinate along one axis. "
            "Embedding models produce vectors with hundreds of dimensions, so "
            "the dimension is one of the first things to check about any vector."
        ),
    )


def magnitude(v: list[float]) -> OperationResult:
    _require_not_empty(v)
    squares = [x * x for x in v]
    total = sum(squares)
    result = math.sqrt(total)
    steps = ["Square each number:"]
    steps += _shorten([f"{_term(x)}² = {_num(x * x)}" for x in v])
    steps.append(
        f"Add the squares: {' + '.join(_shorten([_num(s) for s in squares]))} = {_num(total)}"
    )
    steps.append(f"Take the square root: √{_num(total)} = {_num(result)}")
    return OperationResult(
        operation="magnitude",
        result=result,
        steps=steps,
        explanation=(
            f"The magnitude (length) of the vector is {_num(result)}. Picture an arrow "
            "from the origin to the point: its length comes from the Pythagorean "
            "theorem, extended to any number of dimensions."
        ),
    )


def add(a: list[float], b: list[float]) -> OperationResult:
    _require_not_empty(a)
    _require_same_dimension(a, b)
    result = [x + y for x, y in zip(a, b)]
    steps = ["Add the numbers in matching positions:"]
    steps += _shorten(
        [f"{_num(x)} + {_term(y)} = {_num(x + y)}" for x, y in zip(a, b)]
    )
    steps.append(f"Result: {_vec(result)}")
    return OperationResult(
        operation="add",
        result=result,
        steps=steps,
        explanation=(
            "Vector addition combines two vectors position by position. Geometrically, "
            "place B's tail at A's tip: the sum points from the start of A to the end of B."
        ),
    )


def subtract(a: list[float], b: list[float]) -> OperationResult:
    _require_not_empty(a)
    _require_same_dimension(a, b)
    result = [x - y for x, y in zip(a, b)]
    steps = ["Subtract B from A in matching positions:"]
    steps += _shorten(
        [f"{_num(x)} − {_term(y)} = {_num(x - y)}" for x, y in zip(a, b)]
    )
    steps.append(f"Result: {_vec(result)}")
    return OperationResult(
        operation="subtract",
        result=result,
        steps=steps,
        explanation=(
            "A − B is the arrow that leads from B to A. Its magnitude is the straight-line "
            "(Euclidean) distance between the two points, which you will use in Phase 6."
        ),
    )


def dot(a: list[float], b: list[float]) -> OperationResult:
    _require_not_empty(a)
    _require_same_dimension(a, b)
    products = [x * y for x, y in zip(a, b)]
    total = sum(products)
    steps = ["Multiply the numbers in matching positions:"]
    steps += _shorten(
        [f"{_term(x)} × {_term(y)} = {_num(x * y)}" for x, y in zip(a, b)]
    )
    steps.append(
        f"Add the products: {' + '.join(_shorten([_term(p) for p in products]))} = {_num(total)}"
    )

    mag_a, mag_b = _norm(a), _norm(b)
    if mag_a > 0 and mag_b > 0:
        cosine = max(-1.0, min(1.0, total / (mag_a * mag_b)))
        angle = math.degrees(math.acos(cosine))
        steps.append(
            f"Bonus: cos(angle) = dot ÷ (|A| × |B|) = {_num(total)} ÷ "
            f"({_num(mag_a)} × {_num(mag_b)}) = {_num(cosine)}, "
            f"so the angle between them is about {_num(angle)}°"
        )

    if abs(total) < 1e-12:
        meaning = "The dot product is 0: the vectors are perpendicular (unrelated directions)."
    elif total > 0:
        meaning = "The dot product is positive: the vectors point in broadly the same direction."
    else:
        meaning = "The dot product is negative: the vectors point in broadly opposite directions."

    return OperationResult(
        operation="dot",
        result=total,
        steps=steps,
        explanation=(
            f"{meaning} The dot product also grows with vector length, so it mixes "
            "direction and magnitude. Normalizing both vectors first removes the "
            "length effect and gives cosine similarity."
        ),
    )


def normalize(v: list[float]) -> OperationResult:
    _require_not_empty(v)
    mag = _norm(v)
    if mag == 0:
        raise VectorMathError(
            "The zero vector has no direction, so it cannot be normalized."
        )
    result = [x / mag for x in v]
    check = _norm(result)
    steps = [f"Find the magnitude: {_num(mag)}", "Divide each number by the magnitude:"]
    steps += _shorten([f"{_num(x)} ÷ {_num(mag)} = {_num(x / mag)}" for x in v])
    steps.append(f"Result: {_vec(result)}")
    steps.append(f"Check: the new magnitude is {_num(check)} (a unit vector has length 1)")
    return OperationResult(
        operation="normalize",
        result=result,
        steps=steps,
        explanation=(
            "Normalization keeps the direction but rescales the length to exactly 1. "
            "Many embedding workflows normalize vectors so that comparisons depend only "
            "on direction (meaning), not on length."
        ),
    )