from app.services.highlight import find_highlights, query_terms


def test_words_match_case_insensitively_with_simple_plurals():
    text = "Cats are small. A cat sleeps."
    spans = find_highlights(text, "CAT sleeps")
    assert [text[s:e] for s, e in spans] == ["Cats", "cat", "sleeps"]


def test_stopwords_and_short_words_are_ignored():
    assert query_terms("the and of it cat") == {"cat"}
    assert find_highlights("anything at all", "the of") == []


def test_tamil_words_are_not_cut_at_vowel_signs():
    text = "தமிழ் மொழி இனிமை"
    spans = find_highlights(text, "மொழி")
    assert [text[s:e] for s, e in spans] == ["மொழி"]


def test_highlight_count_is_limited():
    assert len(find_highlights("cat " * 200, "cat")) == 50