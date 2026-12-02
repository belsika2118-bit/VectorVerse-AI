import math
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from app.schemas.advanced_search import SearchMode
from app.schemas.databases import RecordText
from app.schemas.documents import IndexDocumentRequest


class EvalCase(BaseModel):
    question: RecordText
    expected_title: Optional[str] = Field(default=None, max_length=300)
    expected_contains: Optional[str] = Field(default=None, max_length=500)

    @field_validator("expected_title", "expected_contains")
    @classmethod
    def blank_is_none(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        value = value.strip()
        return value or None


class EvalRequest(IndexDocumentRequest):
    cases: list[EvalCase] = Field(min_length=1, max_length=50)
    modes: list[SearchMode] = Field(min_length=1, max_length=3)
    k: int = Field(default=5, ge=1, le=20)
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    score_threshold: Optional[float] = None
    keyword_language: Literal["english", "simple"] = "english"
    rerank: bool = False

    @field_validator("score_threshold")
    @classmethod
    def finite(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not math.isfinite(value):
            raise ValueError("The score threshold must be a finite number.")
        return value

    @model_validator(mode="after")
    def unique_modes(self):
        if len(set(self.modes)) != len(self.modes):
            raise ValueError("Each mode can appear only once.")
        return self


class CaseModeResult(BaseModel):
    first_relevant_rank: Optional[int] = None
    returned: int
    top_title: Optional[str] = None


class CaseResult(BaseModel):
    question: str
    answerable: bool
    expected_title: Optional[str] = None
    expected_contains: Optional[str] = None
    results: dict[str, CaseModeResult]


class ModeSummary(BaseModel):
    mode: SearchMode
    answerable: int
    hits: int
    hit_rate: Optional[float] = None
    hit_ci_low: Optional[float] = None
    hit_ci_high: Optional[float] = None
    mrr: Optional[float] = None
    unanswerable: int
    abstained: int
    abstain_rate: Optional[float] = None
    mean_ms: float


class EvalResponse(BaseModel):
    k: int
    reranked: bool
    score_threshold: Optional[float] = None
    summaries: list[ModeSummary]
    cases: list[CaseResult]
    warnings: list[str]