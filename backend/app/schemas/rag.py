from typing import Optional

from pydantic import BaseModel, Field

from app.schemas.advanced_search import AdvancedSearchRequest


class RagRequest(AdvancedSearchRequest):
    """Same retrieval options as Advanced Search; `query` is the question."""
    max_context_chars: int = Field(default=6000, ge=1000, le=20000)


class RagSource(BaseModel):
    n: int
    document_id: Optional[int] = None
    document_title: str
    chunk_index: Optional[int] = None
    text: str
    cited: bool


class RagResponse(BaseModel):
    question: str
    answer: Optional[str]
    no_answer_reason: Optional[str] = None
    sources: list[RagSource]
    cited: list[int]
    invalid_citations: list[int]
    retrieved: int
    used_in_prompt: int
    llm_model: Optional[str] = None
    retrieval_ms: float
    llm_ms: float
    warnings: list[str]