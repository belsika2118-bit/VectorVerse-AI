from typing import Annotated, Any, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.schemas.similarity import MetricId

NAME_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,49}$"
IndexType = Literal["flat", "hnsw", "ivf", "managed"]
MetaValue = Union[str, int, float, bool]
RecordText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class ProviderInfo(BaseModel):
    provider: str
    label: str
    kind: str
    integrated: bool
    optional: bool
    phase: int
    summary: str
    status: str
    version: Optional[str] = None
    capabilities: Optional[dict[str, Any]] = None


class IndexInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    name: str
    provider: str
    model_id: str
    dimension: int
    metric: MetricId
    index_type: IndexType
    params: dict[str, int]
    count: int
    is_trained: bool
    approximate: bool
    higher_is_better: bool
    created_at: str
    vector_bytes: int
    notes: list[str]


class CreateIndexRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    name: str = Field(pattern=NAME_PATTERN)
    model_id: Optional[str] = Field(default=None, max_length=200)
    metric: MetricId = "cosine"
    index_type: IndexType = "flat"
    params: dict[str, int] = Field(default_factory=dict)


class RecordIn(BaseModel):
    text: RecordText
    metadata: dict[str, MetaValue] = Field(default_factory=dict)

    @field_validator("metadata")
    @classmethod
    def check_metadata(cls, value: dict[str, MetaValue]) -> dict[str, MetaValue]:
        if len(value) > 10:
            raise ValueError("At most 10 metadata fields per record.")
        for key, item in value.items():
            if not key or len(key) > 50:
                raise ValueError("Metadata keys must be 1 to 50 characters.")
            if isinstance(item, str) and len(item) > 200:
                raise ValueError("Metadata text values can have at most 200 characters.")
        return value


class AddRecordsRequest(BaseModel):
    records: Annotated[list[RecordIn], Field(min_length=1, max_length=50)]


class AddRecordsResponse(BaseModel):
    added_ids: list[str]
    count: int
    dimension: int
    embed_ms: float
    index_ms: float


class SearchRequest(BaseModel):
    query: RecordText
    k: int = Field(default=5, ge=1, le=50)
    search_params: dict[str, int] = Field(default_factory=dict)
    where: dict[str, MetaValue] = Field(default_factory=dict)

    @field_validator("where")
    @classmethod
    def check_where(cls, value: dict[str, MetaValue]) -> dict[str, MetaValue]:
        if len(value) > 5:
            raise ValueError("At most 5 filter fields.")
        for key in value:
            if not key or len(key) > 50:
                raise ValueError("Filter keys must be 1 to 50 characters.")
        return value


class SearchHitOut(BaseModel):
    rank: int
    record_id: str
    score: float
    text: str
    metadata: dict[str, Any]


class SearchResponse(BaseModel):
    query: str
    metric: MetricId
    higher_is_better: bool
    approximate: bool
    params_used: dict[str, int]
    hits: list[SearchHitOut]
    embed_ms: float
    search_ms: float


class DeleteRecordsRequest(BaseModel):
    ids: Annotated[list[str], Field(min_length=1, max_length=100)]


class DeleteRecordsResponse(BaseModel):
    deleted: int
    missing: list[str]
    count: int


class RecordItem(BaseModel):
    id: str
    text: str
    metadata: dict[str, Any]
    vector_preview: list[float]


class RecordListResponse(BaseModel):
    total: int
    offset: int
    items: list[RecordItem]


class RebuildRequest(BaseModel):
    index_type: Optional[IndexType] = None
    params: Optional[dict[str, int]] = None