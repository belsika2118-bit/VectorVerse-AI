from typing import Annotated, Optional

from pydantic import BaseModel, Field, StringConstraints

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]
Phrase = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=200)]


class EvalSetCreate(BaseModel):
    name: Name


class EvalSetOut(BaseModel):
    id: int
    name: str
    case_count: int
    run_count: int
    created_at: str


class EvalCaseCreate(BaseModel):
    question: Question
    expected_phrase: Phrase


class EvalCaseOut(BaseModel):
    id: int
    question: str
    expected_phrase: str


class EvalRunRequest(BaseModel):
    provider: str = Field(min_length=1, max_length=20)
    index_name: str = Field(min_length=1, max_length=50)
    k: int = Field(default=5, ge=1, le=20)


class EvalCaseResult(BaseModel):
    case_id: int
    question: str
    expected_phrase: str
    rank: Optional[int] = None
    top_text: str
    top_score: Optional[float] = None


class EvalRunOut(BaseModel):
    id: int
    set_id: int
    provider: str
    index_name: str
    model_id: str
    k: int
    case_count: int
    hit_at_1: float
    hit_at_k: float
    mrr: float
    avg_search_ms: float
    created_at: str
    details: list[EvalCaseResult]