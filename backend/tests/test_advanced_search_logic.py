from app.services.advanced_search import fuse, threshold_keeps, tokenize


def test_threshold_works_in_both_directions():
    assert threshold_keeps(0.8, 0.5, True) and not threshold_keeps(0.3, 0.5, True)
    assert threshold_keeps(0.3, 0.5, False) and not threshold_keeps(0.8, 0.5, False)
    assert threshold_keeps(0.5, 0.5, True) and threshold_keeps(0.5, 0.5, False)  # boundary is kept


def test_fusion_rewards_agreement_between_methods():
    items = fuse(["a", "b", "c"], ["c", "d", "a"], alpha=0.5)
    assert {items[0].key, items[1].key} == {"a", "c"}  # found by both methods
    assert {items[2].key, items[3].key} == {"b", "d"}  # found by one method each
    a = next(i for i in items if i.key == "a")
    assert (a.vector_rank, a.keyword_rank) == (1, 3)


def test_alpha_moves_the_balance():
    vector, keyword = ["a", "b"], ["c", "d"]
    assert [i.key for i in fuse(vector, keyword, 1.0)] == ["a", "b", "c", "d"]
    assert [i.key for i in fuse(vector, keyword, 0.0)] == ["c", "d", "a", "b"]


def test_fusion_edge_cases_and_missing_ranks():
    assert fuse([], [], 0.5) == []
    only_vector = fuse(["a"], [], 0.5)
    assert only_vector[0].keyword_rank is None and only_vector[0].vector_rank == 1


def test_fusion_is_deterministic_on_ties():
    first = [i.key for i in fuse(["x", "y"], ["y", "x"], 0.5)]
    again = [i.key for i in fuse(["x", "y"], ["y", "x"], 0.5)]
    assert first == again == ["x", "y"]


def test_tokenizer_keeps_non_latin_words_whole():
    assert tokenize("Cats, are-pets!") == ["cats", "are", "pets"]
    assert tokenize("தமிழ் மொழி") == ["தமிழ்", "மொழி"]