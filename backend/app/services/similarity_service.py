"""Similarity and distance metrics.

Every score is computed from real vectors. The metric catalog (METRICS) is the
single source of truth: the API sends it to the frontend, so the explanations
shown in the UI can never drift out of sync with the code.
"""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np


class SimilarityError(ValueError):
    """Raised when scores cannot be computed from the given vectors."""


@dataclass(frozen=True)
class MetricSpec:
    id: str
    label: str
    kind: str  # "similarity" or "distance"
    higher_is_better: bool
    value_range: str
    formula: str
    explanation: str
    caveat: str


METRICS: dict[str, MetricSpec] = {
    spec.id: spec
    for spec in [
        MetricSpec(
            id="cosine",
            label="Cosine similarity",
            kind="similarity",
            higher_is_better=True,
            value_range="-1 to 1",
            formula="cos(θ) = (A · B) / (|A| × |B|)",
            explanation=(
                "Measures the angle between two vectors and ignores their length. "
                "1 means the same direction, 0 means unrelated (perpendicular), "
                "-1 means opposite."
            ),
            caveat=(
                "Undefined for an all-zero vector. Scores are only comparable "
                "within one embedding model."
            ),
        ),
        MetricSpec(
            id="euclidean",
            label="Euclidean distance",
            kind="distance",
            higher_is_better=False,
            value_range="0 to infinity (0 = identical)",
            formula="√( Σ (Aᵢ − Bᵢ)² )",
            explanation=(
                "The straight-line distance between the two points. Smaller means "
                "closer. It is affected by vector length as well as direction."
            ),
            caveat=(
                "For unit-length vectors, distance² = 2 − 2 × cosine, so it ranks "
                "results the same way cosine does."
            ),
        ),
        MetricSpec(
            id="dot",
            label="Dot product",
            kind="similarity",
            higher_is_better=True,
            value_range="no fixed range",
            formula="A · B = Σ Aᵢ × Bᵢ",
            explanation=(
                "Multiplies matching positions and adds them up. It combines "
                "direction and length: longer vectors get larger scores."
            ),
            caveat=(
                "Equals cosine similarity only when both vectors have length 1. "
                "Best used with models trained for dot-product similarity."
            ),
        ),
        MetricSpec(
            id="manhattan",
            label="Manhattan distance",
            kind="distance",
            higher_is_better=False,
            value_range="0 to infinity (0 = identical)",
            formula="Σ |Aᵢ − Bᵢ|",
            explanation=(
                "Adds up the absolute difference along each dimension, like walking "
                "city blocks instead of cutting across. Smaller means closer."
            ),
            caveat=(
                "Included for learning. It is rarely used for text embeddings, and "
                "not every vector database offers it."
            ),
        ),
    ]
}

METRIC_IDS = tuple(METRICS.keys())


# ---------- core calculations ----------

def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length 1 (all-zero rows stay zero)."""
    arr = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def score_all(query: np.ndarray, matrix: np.ndarray) -> dict[str, list[Optional[float]]]:
    """Score one query vector against every row of `matrix` with all 4 metrics.

    Cosine is None when it is mathematically undefined (a zero vector).
    """
    q = np.asarray(query, dtype=np.float64)
    m = np.asarray(matrix, dtype=np.float64)
    if q.ndim != 1 or m.ndim != 2 or m.shape[1] != q.shape[0]:
        raise SimilarityError("The vectors must all have the same number of dimensions.")
    if m.shape[0] == 0:
        raise SimilarityError("At least one candidate vector is required.")

    dots = m @ q
    q_norm = float(np.linalg.norm(q))
    row_norms = np.linalg.norm(m, axis=1)

    cosines: list[Optional[float]] = []
    for dot_value, row_norm in zip(dots, row_norms):
        if q_norm == 0 or row_norm == 0:
            cosines.append(None)
        else:
            cosines.append(float(np.clip(dot_value / (q_norm * row_norm), -1.0, 1.0)))

    return {
        "cosine": cosines,
        "euclidean": [float(x) for x in np.linalg.norm(m - q, axis=1)],
        "dot": [float(x) for x in dots],
        "manhattan": [float(x) for x in np.abs(m - q).sum(axis=1)],
    }


def rank_positions(metric: str, values: list[Optional[float]]) -> list[Optional[int]]:
    """Return each item's rank (1 = best).

    Similarities rank from high to low; distances rank from low to high.
    """
    spec = METRICS[metric]
    scored = [(i, v) for i, v in enumerate(values) if v is not None]
    scored.sort(key=lambda p: (-p[1] if spec.higher_is_better else p[1], p[0]))
    ranks: list[Optional[int]] = [None] * len(values)
    for position, (index, _) in enumerate(scored, start=1):
        ranks[index] = position
    return ranks


# ---------- teaching helpers ----------

def build_notes(
    query: np.ndarray,
    matrix: np.ndarray,
    normalized: bool,
    ranks: dict[str, list[Optional[int]]],
) -> list[str]:
    """Plain-language observations computed from the REAL vectors."""
    notes: list[str] = []
    norms = [float(np.linalg.norm(query))] + [float(x) for x in np.linalg.norm(matrix, axis=1)]
    lo, hi = min(norms), max(norms)

    if all(abs(n - 1.0) < 1e-3 for n in norms):
        notes.append(
            "All vectors have length 1.0, so dot product equals cosine similarity and "
            "Euclidean distance ranks results the same way cosine does."
        )
    else:
        notes.append(
            f"Vector lengths range from {lo:.3f} to {hi:.3f}. Cosine ignores length, but "
            "dot product and the distances are affected by it, so the metrics can disagree."
        )
    if normalized:
        notes.append("You chose to L2-normalize the vectors before comparing them.")

    differing = [
        METRICS[m].label
        for m in METRIC_IDS
        if m != "cosine" and ranks[m] != ranks["cosine"]
    ]
    if differing:
        notes.append(
            "These metrics rank the candidates differently from cosine: "
            + ", ".join(differing)
            + "."
        )
    else:
        notes.append("All four metrics produce the same ranking for these candidates.")
    return notes


def pair_notes(scores: dict[str, list[Optional[float]]], a_norm: float, b_norm: float) -> list[str]:
    notes: list[str] = []
    cosine = scores["cosine"][0]
    if cosine is None:
        notes.append("Cosine similarity is undefined because one vector is all zeros.")
        return notes
    if cosine > 0.999999 and abs(a_norm - b_norm) > 1e-9:
        notes.append(
            "The vectors point in the same direction but have different lengths. Cosine "
            "says they are identical; dot product and the distances still notice the difference."
        )
    if abs(cosine) < 1e-9:
        notes.append("The vectors are perpendicular: cosine and dot product are 0.")
    if cosine < -0.999999:
        notes.append("The vectors point in exactly opposite directions: cosine is -1.")
    return notes


def _num(x: float) -> str:
    text = f"{x:.6g}"
    return "0" if text == "-0" else text


def _term(x: float) -> str:
    return f"({_num(x)})" if x < 0 else _num(x)


def _shorten(items: list[str], limit: int = 6) -> list[str]:
    if len(items) <= limit:
        return items
    return items[:limit] + [f"… ({len(items) - limit} more)"]


def explain_pair(a: list[float], b: list[float]) -> dict[str, list[str]]:
    """Step-by-step calculations for two (small) vectors, in the style of Phase 4."""
    if len(a) != len(b):
        raise SimilarityError("The vectors must have the same number of dimensions.")

    products = [x * y for x, y in zip(a, b)]
    dot_total = sum(products)
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    squares = [(x - y) ** 2 for x, y in zip(a, b)]
    abs_diffs = [abs(x - y) for x, y in zip(a, b)]

    steps: dict[str, list[str]] = {}

    if norm_a == 0 or norm_b == 0:
        steps["cosine"] = [
            "One vector is all zeros, so it has no direction and cosine similarity is undefined."
        ]
    else:
        cosine = max(-1.0, min(1.0, dot_total / (norm_a * norm_b)))
        steps["cosine"] = [
            f"Dot product A · B = {_num(dot_total)}",
            f"Lengths: |A| = {_num(norm_a)}, |B| = {_num(norm_b)}",
            f"cosine = {_num(dot_total)} ÷ ({_num(norm_a)} × {_num(norm_b)}) = {_num(cosine)}",
        ]

    steps["euclidean"] = [
        "Subtract matching positions and square each difference:",
        *_shorten([f"({_num(x)} − {_term(y)})² = {_num(s)}" for (x, y), s in zip(zip(a, b), squares)]),
        f"Add the squares: {_num(sum(squares))}",
        f"Take the square root: √{_num(sum(squares))} = {_num(math.sqrt(sum(squares)))}",
    ]
    steps["dot"] = [
        "Multiply matching positions:",
        *_shorten([f"{_term(x)} × {_term(y)} = {_num(p)}" for (x, y), p in zip(zip(a, b), products)]),
        f"Add the products: {_num(dot_total)}",
    ]
    steps["manhattan"] = [
        "Take the absolute difference at each position:",
        *_shorten([f"|{_num(x)} − {_term(y)}| = {_num(d)}" for (x, y), d in zip(zip(a, b), abs_diffs)]),
        f"Add them: {_num(sum(abs_diffs))}",
    ]
    return steps