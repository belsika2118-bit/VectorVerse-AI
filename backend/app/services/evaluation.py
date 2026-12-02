"""Retrieval metrics. No database, no network: easy to test."""


def normalize(text: str) -> str:
    """Lower-case and collapse all whitespace, so line breaks do not break a match."""
    return " ".join(text.casefold().split())


def first_relevant_rank(texts: list[str], phrase: str) -> int | None:
    """1-based rank of the first text that contains the phrase, or None for a miss."""
    needle = normalize(phrase)
    if not needle:
        return None
    for rank, text in enumerate(texts, start=1):
        if needle in normalize(text):
            return rank
    return None


def summarize(ranks: list[int | None]) -> tuple[float, float, float]:
    """Returns (hit_at_1, hit_at_k, mrr) for a list of first-relevant ranks."""
    n = len(ranks)
    if n == 0:
        return 0.0, 0.0, 0.0
    hit_1 = sum(1 for r in ranks if r == 1) / n
    hit_k = sum(1 for r in ranks if r is not None) / n
    mrr = sum(1 / r for r in ranks if r) / n
    return hit_1, hit_k, mrr