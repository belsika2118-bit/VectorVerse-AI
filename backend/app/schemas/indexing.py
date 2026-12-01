from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator

EfValue = Annotated[int, Field(ge=1, le=1000)]
NprobeValue = Annotated[int, Field(ge=1, le=1024)]


class IndexExperimentRequest(BaseModel):
    n_vectors: int = Field(default=5000, ge=100, le=30000)
    dimension: int = Field(default=64, ge=2, le=256)
    n_queries: int = Field(default=100, ge=5, le=200)
    n_clusters: int = Field(default=20, ge=1, le=200)
    k: int = Field(default=10, ge=1, le=100)
    metric: Literal["cosine", "euclidean", "dot"] = "cosine"
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    repeats: int = Field(default=3, ge=1, le=5)

    include_hnsw: bool = True
    hnsw_m: int = Field(default=16, ge=4, le=64)
    hnsw_ef_construction: int = Field(default=100, ge=8, le=500)
    hnsw_ef_search: Annotated[list[EfValue], Field(min_length=1, max_length=8)] = [16, 32, 64, 128]

    include_ivf: bool = True
    ivf_nlist: int = Field(default=64, ge=1, le=1024)
    ivf_nprobe: Annotated[list[NprobeValue], Field(min_length=1, max_length=8)] = [1, 2, 4, 8, 16]

    @model_validator(mode="after")
    def check_ivf(self) -> "IndexExperimentRequest":
        if self.include_ivf:
            if self.ivf_nlist > self.n_vectors:
                raise ValueError("nlist cannot be larger than the number of vectors.")
            if max(self.ivf_nprobe) > self.ivf_nlist:
                raise ValueError("nprobe values cannot be larger than nlist.")
        return self


class ExperimentEntry(BaseModel):
    id: str
    family: Literal["flat", "hnsw", "ivf"]
    label: str
    params: dict[str, int]
    build_ms: float
    avg_latency_ms: float
    p95_latency_ms: float
    qps: float
    recall_at_k: float
    serialized_mb: float


class IndexExperimentResponse(BaseModel):
    dataset: dict[str, Any]
    results: list[ExperimentEntry]
    insights: list[str]
    warnings: list[str]
    hardware: dict[str, Any]
    total_ms: float