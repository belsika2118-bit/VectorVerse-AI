"""Split text into chunks. Pure functions, no database: easy to test and to read.

Every chunk keeps char_start/char_end, so text[start:end] == chunk.text always.
"""

import re
from dataclasses import dataclass

STRATEGIES = ("fixed", "paragraph")
MIN_SIZE = 100
MAX_SIZE = 1500  # stays below the 2000-character record limit of the vector stores


@dataclass(frozen=True)
class ChunkData:
    index: int
    text: str
    start: int
    end: int

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def validate_settings(strategy: str, size: int, overlap: int) -> None:
    if strategy not in STRATEGIES:
        raise ValueError(f"Chunk strategy must be one of: {', '.join(STRATEGIES)}.")
    if not MIN_SIZE <= size <= MAX_SIZE:
        raise ValueError(f"Chunk size must be between {MIN_SIZE} and {MAX_SIZE} characters.")
    if not 0 <= overlap <= size // 2:
        raise ValueError("Overlap must be between 0 and half of the chunk size.")


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _fixed_spans(text: str, size: int, overlap: int, base: int = 0) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    n = len(text)
    start = 0
    while start < n:
        end = min(start + size, n)
        if end < n:
            # Prefer to cut at whitespace, but only in the last 20% of the window.
            floor = start + int(size * 0.8)
            cut = end
            while cut > floor and not text[cut - 1].isspace():
                cut -= 1
            if cut > floor:
                end = cut
        s, e = _trim(text, start, end)
        if e > s:
            spans.append((base + s, base + e))
        if end >= n:
            break
        nxt = max(end - overlap, start + 1)  # always moves forward
        while nxt < end and not text[nxt - 1].isspace():
            nxt += 1  # start the next chunk at a word boundary
        start = nxt
    return spans


def _paragraph_spans(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    paragraphs: list[tuple[int, int]] = []
    pos = 0
    for m in re.finditer(r"\n[ \t]*\n\s*", text):
        paragraphs.append((pos, m.start()))
        pos = m.end()
    paragraphs.append((pos, len(text)))
    paragraphs = [
        (s, e) for s, e in (_trim(text, s, e) for s, e in paragraphs) if e > s
    ]

    spans: list[tuple[int, int]] = []
    cur_start: int | None = None
    cur_end = 0
    for s, e in paragraphs:
        if e - s > size:  # one huge paragraph: flush, then split it like fixed text
            if cur_start is not None:
                spans.append((cur_start, cur_end))
                cur_start = None
            spans.extend(_fixed_spans(text[s:e], size, overlap, base=s))
        elif cur_start is None:
            cur_start, cur_end = s, e
        elif e - cur_start <= size:
            cur_end = e
        else:
            spans.append((cur_start, cur_end))
            cur_start, cur_end = s, e
    if cur_start is not None:
        spans.append((cur_start, cur_end))
    return spans


def chunk_text(text: str, strategy: str, size: int, overlap: int) -> list[ChunkData]:
    validate_settings(strategy, size, overlap)
    spans = (
        _fixed_spans(text, size, overlap)
        if strategy == "fixed"
        else _paragraph_spans(text, size, overlap)
    )
    return [ChunkData(i, text[s:e], s, e) for i, (s, e) in enumerate(spans)]