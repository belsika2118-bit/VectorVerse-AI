"""Relevance matching, rank metrics and confidence intervals. Pure functions: easy to test."""

import math
import re
from typing import Optional

_WS = re.compile(r"\s+")


def norm(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


def is_answerable(expected_title: Optional[str], expected_contains: Optional[str]) -> bool:
    return bool(expected_title or expected_contains)


def is_relevant(
    title: Optional[str], text: str, expected_title: Optional[str], expected_contains: Optional[str]
) -> bool:
    if not is_answerable(expected_title, expected_contains):
        return False
    if expected_title and norm(title or "") != norm(expected_title):
        return False
    if expected_contains and norm(expected_contains) not in norm(text):
        return False
    return True


def first_relevant_rank(
    hits: list[tuple[Optional[str], str]], expected_title: Optional[str], expected_contains: Optional[str]
) -> Optional[int]:
    """hits: [(document title, chunk text), ...] best first. Returns a 1-based rank or None."""
    for rank, (title, text) in enumerate(hits, start=1):
        if is_relevant(title, text, expected_title, expected_contains):
            return rank
    return None


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion. With no data it says 'anything is possible'."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize_mode(answerable_ranks: list[Optional[int]], unanswerable_returned: list[int]) -> dict:
    """answerable_ranks: first relevant rank (or None) per answerable question.
    unanswerable_returned: number of results returned per unanswerable question."""
    n_a, n_u = len(answerable_ranks), len(unanswerable_returned)
    hits = sum(1 for r in answerable_ranks if r is not None)
    abstained = sum(1 for count in unanswerable_returned if count == 0)
    low, high = wilson_interval(hits, n_a)
    return {
        "answerable": n_a,
        "hits": hits,
        "hit_rate": round(hits / n_a, 4) if n_a else None,
        "hit_ci_low": round(low, 4) if n_a else None,
        "hit_ci_high": round(high, 4) if n_a else None,
        "mrr": round(sum(1 / r for r in answerable_ranks if r) / n_a, 4) if n_a else None,
        "unanswerable": n_u,
        "abstained": abstained,
        "abstain_rate": round(abstained / n_u, 4) if n_u else None,
    }