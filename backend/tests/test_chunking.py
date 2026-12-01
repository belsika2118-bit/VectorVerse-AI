import pytest

from app.services.chunking import chunk_text, validate_settings

WORDS = " ".join(f"word{i}" for i in range(400))


def test_fixed_chunks_respect_size_and_map_back_to_the_text():
    chunks = chunk_text(WORDS, "fixed", 200, 40)
    assert len(chunks) > 5
    for c in chunks:
        assert 0 < len(c.text) <= 200
        assert WORDS[c.start:c.end] == c.text
        assert not c.text[0].isspace() and not c.text[-1].isspace()
    assert [c.index for c in chunks] == list(range(len(chunks)))


def test_fixed_chunks_overlap_and_cover_everything():
    chunks = chunk_text(WORDS, "fixed", 200, 40)
    assert chunks[0].start == 0 and chunks[-1].end == len(WORDS)
    for a, b in zip(chunks, chunks[1:]):
        assert a.start < b.start < a.end  # moves forward, and overlaps


def test_zero_overlap_chunks_do_not_overlap():
    chunks = chunk_text(WORDS, "fixed", 200, 0)
    for a, b in zip(chunks, chunks[1:]):
        assert b.start >= a.end


def test_text_without_spaces_still_terminates():
    chunks = chunk_text("x" * 5000, "fixed", 300, 50)
    assert len(chunks) == 17 and all(len(c.text) <= 300 for c in chunks)


def test_paragraphs_are_packed_up_to_the_size():
    text = "\n\n".join(["Paragraph number %d has some words in it." % i for i in range(10)])
    chunks = chunk_text(text, "paragraph", 200, 0)
    assert 1 < len(chunks) < 10
    for c in chunks:
        assert len(c.text) <= 200 and text[c.start:c.end] == c.text


def test_a_huge_paragraph_is_split_and_neighbours_stay_whole():
    text = "A short one.\n\n" + ("long sentence " * 60).strip() + "\n\nEnd."
    chunks = chunk_text(text, "paragraph", 200, 20)
    assert chunks[0].text == "A short one." and chunks[-1].text == "End."
    assert all(len(c.text) <= 200 and text[c.start:c.end] == c.text for c in chunks)
    assert len(chunks) >= 5


def test_short_text_is_one_chunk_and_blank_text_is_none():
    assert [c.text for c in chunk_text("Hello world.", "fixed", 100, 0)] == ["Hello world."]
    assert chunk_text("   \n\n  ", "paragraph", 100, 0) == []


def test_settings_are_validated():
    for strategy, size, overlap in [("nope", 200, 0), ("fixed", 50, 0), ("fixed", 2000, 0),
                                    ("fixed", 200, 101), ("fixed", 200, -1)]:
        with pytest.raises(ValueError):
            validate_settings(strategy, size, overlap)
    validate_settings("fixed", 200, 100)