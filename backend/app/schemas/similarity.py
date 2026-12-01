from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.embeddings import Sentence

MetricId = Literal["cosine", "euclidean", "dot", "manhattan"]


class MetricInfo(BaseModel):
    id: MetricId
    label: str
    kind: Literal["similarity", "distance"]
    higher_is_better: bool
    value_range: str
    formula: str
    explanation: str
    caveat: str


class MetricListResponse(BaseModel):
    metrics: list[MetricInfo]


class SimilaritySearchRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    query: Sentence
    candidates: Annotated[list[Sentence], Field(min_length=1, max_length=9)]
    metric: MetricId = "cosine"
    model_id: Optional[str] = Field(default=None, max_length=200)
    # If true, vectors are scaled to length 1 before scoring.
    normalize: bool = False


class CandidateResult(BaseModel):
    index: int  # position in the submitted candidate list
    text: str
    rank: Optional[int]  # rank under the requested metric
    scores: dict[MetricId, Optional[float]]
    ranks: dict[MetricId, Optional[int]]


class SimilaritySearchResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    dimension: int
    metric: MetricId
    kind: Literal["similarity", "distance"]
    higher_is_better: bool
    query: str
    normalized: bool
    results: list[CandidateResult]
    notes: list[str]
    encode_ms: float


class NumericSimilarityResponse(BaseModel):
    dimensions: int
    scores: dict[MetricId, Optional[float]]
    steps: dict[str, list[str]]
    notes: list[str]