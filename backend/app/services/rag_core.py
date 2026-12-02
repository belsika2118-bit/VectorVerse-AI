"""Pure helpers for constructing grounded RAG prompts and validating citations."""

import re

SYSTEM_PROMPT = (
    "Answer the question using only the supplied sources. Cite factual claims with "
    "the source number in square brackets, such as [1]. If the sources do not contain "
    "the answer, say so. Do not invent citations."
)

_CITATION_PATTERN = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_SOURCE_END_PATTERN = re.compile(r"</sources\s*>", re.IGNORECASE)


def clip(text: str, limit: int) -> str:
    """Return no more than `limit` characters from a passage."""
    return text[:max(0, limit)]


def fit_count(texts: list[str], budget: int) -> int:
    """Count passages that fit, always retaining the first when available."""
    if not texts:
        return 0

    count = 1
    used = len(texts[0])
    for text in texts[1:]:
        if used + len(text) > budget:
            break
        used += len(text)
        count += 1
    return count


def extract_citations(answer: str, source_count: int) -> tuple[list[int], list[int]]:
    """Split distinct cited source numbers into valid and out-of-range values."""
    valid: list[int] = []
    invalid: list[int] = []
    seen: set[int] = set()

    for match in _CITATION_PATTERN.finditer(answer):
        for value in re.findall(r"\d+", match.group(1)):
            number = int(value)
            if number in seen:
                continue
            seen.add(number)
            (valid if 1 <= number <= source_count else invalid).append(number)

    return sorted(valid), sorted(invalid)


def build_user_message(question: str, sources: list[tuple[str, str]]) -> str:
    """Number source passages and prevent their text from closing the source block."""
    entries = []
    for number, (title, text) in enumerate(sources, start=1):
        safe_title = _SOURCE_END_PATTERN.sub("&lt;/sources&gt;", title)
        safe_text = _SOURCE_END_PATTERN.sub("&lt;/sources&gt;", text)
        entries.append(f"[{number}] (document: {safe_title})\n{safe_text}")

    source_block = "\n\n".join(entries)
    return f"<sources>\n{source_block}\n</sources>\n\nQuestion: {question}"
