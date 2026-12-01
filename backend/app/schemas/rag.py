from typing import Annotated, Literal, Optional

from pydantic import BaseModel, Field, StringConstraints


class RagRequest(BaseModel):
    provider: str = Field(min_length=1, max_length=20)
    index_name: str = Field(min_length=1, max_length=50)
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=1000)]
    k: int = Field(default=4, ge=1, le=10)
    doc_id: Optional[int] = Field(default=None, ge=1)
    use_llm: bool = True


class RagStatus(BaseModel):
    configured: bool
    model: str


class RagSource(BaseModel):
    n: int
    document_id: int
    document_title: str
    chunk_id: int
    chunk_index: int
    char_start: int
    char_end: int
    score: float
    text: str


class RagAnswerResponse(BaseModel):
    question: str
    mode: Literal["answer", "retrieve_only"]
    note: Optional[str] = None
    answer: Optional[str] = None
    cited: list[int]
    sources: list[RagSource]
    system_prompt: str
    user_prompt: str
    model: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    retrieval_ms: float
    llm_ms: Optional[float] = None