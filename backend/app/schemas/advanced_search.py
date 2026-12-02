import math
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.schemas.databases import RecordText
from app.schemas.documents import IndexDocumentRequest

SearchMode = Literal["vector", "keyword", "hybrid"]


class AdvancedSearchRequest(IndexDocumentRequest):
    query: RecordText
    mode: SearchMode = "hybrid"
    k: int = Field(default=5, ge=1, le=20)
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)  # share of vector search in hybrid
    score_threshold: Optional[float] = None
    doc_ids: list[int] = Field(default_factory=list, max_length=10)
    keyword_language: Literal["english", "simple"] = "english"
    rerank: bool = False

    @field_validator("score_threshold")
    @classmethod
    def finite(cls, value: Optional[float]) -> Optional[float]:
        if value is not None and not math.isfinite(value):
            raise ValueError("The score threshold must be a finite number.")
        return value


class AdvancedHit(BaseModel):
    rank: int
    text: str
    orphan: bool
    document_id: Optional[int] = None
    document_title: Optional[str] = None
    chunk_id: Optional[int] = None
    chunk_index: Optional[int] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    vector_record_id: Optional[str] = None
    vector_rank: Optional[int] = None
    vector_score: Optional[float] = None
    keyword_rank: Optional[int] = None
    keyword_score: Optional[float] = None
    fused_score: Optional[float] = None
    rerank_score: Optional[float] = None
    rank_before_rerank: Optional[int] = None


class Timings(BaseModel):
    embed_ms: float = 0.0
    vector_ms: float = 0.0
    keyword_ms: float = 0.0
    db_ms: float = 0.0
    rerank_ms: float = 0.0


class AdvancedSearchResponse(BaseModel):
    query: str
    mode: SearchMode
    metric: Optional[str] = None
    higher_is_better: Optional[bool] = None
    approximate: Optional[bool] = None
    keyword_engine: Optional[str] = None
    filter_mode: Literal["none", "pre", "post"]
    threshold_rule: Optional[str] = None
    vector_candidates: int
    vector_dropped_by_threshold: int
    filtered_out: int
    keyword_candidates: int
    vector_scores: list[float]
    reranked: bool
    reranker_model: Optional[str] = None
    hits: list[AdvancedHit]
    timings: Timings
    warnings: list[str]