import pytest

from app.services.evaluation_core import (
    first_relevant_rank, is_relevant, summarize_mode, wilson_interval,
)


def test_relevance_needs_every_condition_that_was_given():
    assert is_relevant("Pets", "The  stock\nmarket fell", "pets", "stock market")
    assert not is_relevant("space", "The stock market fell", "pets", "stock market")
    assert not is_relevant("pets", "Kittens sleep", "pets", "stock market")
    assert is_relevant("anything", "has the snippet", None, "snippet")
    assert is_relevant("pets", "any text", "pets", None)
    assert not is_relevant("pets", "any text", None, None)  # unanswerable: nothing is relevant


def test_first_relevant_rank():
    hits = [("a", "x"), ("b", "needle here"), ("c", "needle too")]
    assert first_relevant_rank(hits, None, "needle") == 2
    assert first_relevant_rank(hits, None, "missing") is None
    assert first_relevant_rank([], None, "needle") is None


def test_wilson_interval_is_wide_for_small_samples():
    low, high = wilson_interval(10, 10)
    assert low == pytest.approx(0.722, abs=0.01) and high == pytest.approx(1.0, abs=0.001)
    low, high = wilson_interval(5, 10)
    assert low + high == pytest.approx(1.0, abs=0.001) and high - low > 0.4
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_summary_counts_hits_mrr_and_abstaining():
    s = summarize_mode([1, 2, None, 4], [0, 3, 0])
    assert (s["answerable"], s["hits"], s["hit_rate"]) == (4, 3, 0.75)
    assert s["mrr"] == pytest.approx((1 + 0.5 + 0 + 0.25) / 4, abs=1e-4)
    assert (s["unanswerable"], s["abstained"]) == (3, 2)
    assert s["abstain_rate"] == pytest.approx(0.6667, abs=1e-4)


def test_summary_with_nothing_to_measure():
    s = summarize_mode([], [])
    assert s["hit_rate"] is None and s["mrr"] is None and s["abstain_rate"] is None