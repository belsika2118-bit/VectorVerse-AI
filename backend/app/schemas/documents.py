from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, Field, StringConstraints, model_validator

from app.schemas.databases import MetaValue, RecordText

ChunkStrategy = Literal["fixed", "paragraph"]


class ChunkSettings(BaseModel):
    chunk_strategy: ChunkStrategy = "paragraph"
    chunk_size: int = Field(default=800, ge=100, le=1500)
    chunk_overlap: int = Field(default=100, ge=0, le=750)

    @model_validator(mode="after")
    def check_overlap(self) -> "ChunkSettings":
        if self.chunk_overlap > self.chunk_size // 2:
            raise ValueError("Overlap must be at most half of the chunk size.")
        return self


class IndexTarget(BaseModel):
    provider: str
    index_name: str
    chunks: int


class DocumentOut(BaseModel):
    id: int
    title: str
    filename: str
    content_type: str
    size_bytes: int
    text_chars: int
    chunk_strategy: ChunkStrategy
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    created_at: str
    indexed_in: list[IndexTarget]


class ChunkOut(BaseModel):
    id: int
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    word_count: int


class ChunkListResponse(BaseModel):
    total: int
    offset: int
    items: list[ChunkOut]


class ChunkContextItem(BaseModel):
    id: int
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    is_target: bool


class ChunkContextResponse(BaseModel):
    focus_chunk_id: int
    items: list[ChunkOut]
    document_id: int
    document_title: str
    total_chunks: int
    chunks: list[ChunkContextItem]


class SearchTargetOut(BaseModel):
    provider: str
    index_name: str
    chunks: int
    documents: int
    model_id: str | None


class ChunkPreviewRequest(ChunkSettings):
    text: Annotated[str, StringConstraints(min_length=1, max_length=30000)]


class ChunkPreviewItem(BaseModel):
    index: int
    text: str
    char_start: int
    char_end: int
    word_count: int


class ChunkPreviewResponse(BaseModel):
    total_chunks: int
    shown: int
    average_chars: float
    chunks: list[ChunkPreviewItem]


class IndexDocumentRequest(BaseModel):
    provider: str = Field(min_length=1, max_length=20)
    index_name: str = Field(min_length=1, max_length=50)


class IndexDocumentResponse(BaseModel):
    indexed: int
    skipped: int
    total_chunks: int
    model_id: str
    embed_ms: float
    index_ms: float


class RemoveFromIndexResponse(BaseModel):
    removed: int


class DeleteDocumentResponse(BaseModel):
    deleted_chunks: int
    vectors_removed: int
    cleanup_failures: list[str]


class DocSearchRequest(IndexDocumentRequest):
    query: RecordText
    k: int = Field(default=5, ge=1, le=50)
    where: dict[str, MetaValue] = Field(default_factory=dict)


class DocSearchHit(BaseModel):
    rank: int
    score: float
    text: str
    document_id: Optional[int] = None
    document_title: Optional[str] = None
    chunk_id: Optional[int] = None
    chunk_index: Optional[int] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    highlights: list[tuple[int, int]] = Field(default_factory=list)
    orphan: bool
    vector_record_id: str


class DocSearchResponse(BaseModel):
    query: str
    metric: str
    higher_is_better: bool
    approximate: bool
    hits: list[DocSearchHit]
    embed_ms: float
    search_ms: float
    db_ms: float