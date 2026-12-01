"""Find the query words inside a chunk. Pure functions, no database.

Offsets are Python string positions, so text[start:end] is always the word.
Tamil needs care: vowel signs and the pulli are combining marks, which
str.isalnum() rejects, so we accept the Unicode "Mark" categories too.
"""

import unicodedata
from collections.abc import Iterator

MAX_SPANS = 50
MIN_TERM_CHARS = 3
STOPWORDS = frozenset(
    "the and for are was were with that this from have has had not but you your what when "
    "where which who how why into about over than then them they their there been will would "
    "can could should its our out all any one".split()
)


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or unicodedata.category(ch).startswith("M")


def _words(text: str) -> Iterator[tuple[int, int]]:
    start: int | None = None
    for i, ch in enumerate(text):
        if _is_word_char(ch):
            if start is None:
                start = i
        elif start is not None:
            yield start, i
            start = None
    if start is not None:
        yield start, len(text)


def _stem(word: str) -> str:
    """Very small plural rule: cats -> cat. Good enough to teach the idea."""
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def query_terms(query: str) -> set[str]:
    terms = set()
    for s, e in _words(query):
        word = query[s:e].lower()
        if len(word) >= MIN_TERM_CHARS and word not in STOPWORDS:
            terms.add(_stem(word))
    return terms


def find_highlights(text: str, query: str, limit: int = MAX_SPANS) -> list[tuple[int, int]]:
    terms = query_terms(query)
    if not terms:
        return []
    spans: list[tuple[int, int]] = []
    for s, e in _words(text):
        if _stem(text[s:e].lower()) in terms:
            spans.append((s, e))
            if len(spans) >= limit:
                break
    return spans