from typing import Annotated, Optional

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

# Each sentence: trimmed, 1 to 1000 characters.
Sentence = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)
]


class EmbedRequest(BaseModel):
    # "model_id" starts with "model_", which Pydantic reserves by default.
    model_config = ConfigDict(protected_namespaces=())

    texts: Annotated[list[Sentence], Field(min_length=1, max_length=10)]
    model_id: Optional[str] = Field(default=None, max_length=200)


class CompareRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    texts: Annotated[list[Sentence], Field(min_length=2, max_length=10)]
    model_id: Optional[str] = Field(default=None, max_length=200)


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    label: str
    description: str
    approx_size_mb: int
    languages: str
    loaded: bool
    # Known only after the model has been loaded: we never guess it.
    dimension: Optional[int] = None


class ModelListResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    default_model_id: str
    models: list[ModelInfo]


class EmbeddingItem(BaseModel):
    text: str
    dimension: int
    token_count: int
    truncated: bool
    norm: float
    values: list[float]


class EmbedResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    dimension: int
    max_seq_length: Optional[int]
    items: list[EmbeddingItem]
    model_load_ms: float
    encode_ms: float


class PairScore(BaseModel):
    a_index: int
    b_index: int
    cosine: float


class CompareResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_id: str
    dimension: int
    texts: list[str]
    matrix: list[list[float]]
    pairs: list[PairScore]  # sorted from most to least similar
    encode_ms: float