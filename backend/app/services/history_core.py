"""Flattening and diffing of experiment data. Pure functions: easy to test."""

import math
from typing import Any


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """{'a': {'b': 1}, 'c': [5]} -> {'a.b': 1, 'c.0': 5}"""
    out: dict[str, Any] = {}
    if isinstance(value, dict):
        for key, inner in value.items():
            out.update(flatten(inner, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list):
        for i, inner in enumerate(value):
            out.update(flatten(inner, f"{prefix}.{i}" if prefix else str(i)))
    elif prefix:
        out[prefix] = value
    return out


def numeric_metrics(result: Any) -> dict[str, float]:
    return {
        k: float(v)
        for k, v in flatten(result).items()
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    }


def diff(a: Any, b: Any) -> list[dict[str, Any]]:
    """Only keys whose values differ (or exist on one side only)."""
    fa, fb = flatten(a), flatten(b)
    rows = []
    for key in sorted(set(fa) | set(fb)):
        left, right = fa.get(key, None), fb.get(key, None)
        if key not in fa or key not in fb or left != right:
            rows.append({"key": key, "a": left, "b": right,
                         "only_in": "a" if key not in fb else "b" if key not in fa else None})
    return rows