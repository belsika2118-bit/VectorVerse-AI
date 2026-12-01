"""Common interface for vector stores.

Every provider implements these classes. Differences between databases are
NOT hidden: each provider reports its own capabilities, and unsupported
combinations raise clear errors.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np


# ---------- errors (each one maps to one HTTP status in api/errors.py) ----------

class VectorStoreError(Exception):
    """Base class for vector store problems."""


class ProviderNotFoundError(VectorStoreError):
    """Unknown provider name."""


class ProviderNotIntegratedError(VectorStoreError):
    """The provider exists on the roadmap but is not built yet."""


class LibraryMissingError(VectorStoreError):
    """The provider's Python package is not installed."""


class IndexNotFoundError(VectorStoreError):
    pass


class IndexExistsError(VectorStoreError):
    pass


class InvalidRequestError(VectorStoreError):
    """Bad parameters, unsupported combination, wrong dimension..."""


class IndexNotReadyError(VectorStoreError):
    """The index exists but cannot answer yet (e.g. IVF needs training)."""


class ExperimentBusyError(VectorStoreError):
    """Another timing experiment is running."""


# ---------- result types ----------

@dataclass
class SearchHit:
    rank: int
    record_id: str
    score: float
    text: str
    metadata: dict[str, Any]


@dataclass
class SearchResult:
    hits: list[SearchHit]
    metric: str
    higher_is_better: bool
    approximate: bool
    latency_ms: float  # time spent inside the index search call only
    params_used: dict[str, int]


# ---------- interfaces ----------

class VectorIndex(ABC):
    """One searchable collection of vectors."""

    @abstractmethod
    def info(self) -> dict[str, Any]: ...

    @abstractmethod
    def add(
        self, texts: list[str], vectors: np.ndarray, metadatas: list[dict[str, Any]]
    ) -> list[str]:
        """Add records and return their new record ids."""

    @abstractmethod
    def search(
        self,
        vector: np.ndarray,
        k: int,
        search_params: Optional[dict[str, int]] = None,
        where: Optional[dict[str, Any]] = None,
    ) -> SearchResult: ...

    @abstractmethod
    def delete(self, record_ids: list[str]) -> tuple[int, list[str]]:
        """Return (number deleted, ids that were not found)."""

    @abstractmethod
    def list_records(self, offset: int, limit: int) -> tuple[int, list[dict[str, Any]]]: ...

    @abstractmethod
    def rebuild(
        self, index_type: Optional[str], params: Optional[dict[str, int]]
    ) -> dict[str, Any]: ...


class VectorStoreProvider(ABC):
    """A vector database or library: it owns many indexes/collections."""

    provider_id: str

    @abstractmethod
    def status(self) -> dict[str, Any]: ...

    @abstractmethod
    def capabilities(self) -> dict[str, Any]: ...

    @abstractmethod
    def list_indexes(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    def create_index(
        self,
        *,
        name: str,
        model_id: str,
        dimension: int,
        metric: str,
        index_type: str,
        params: dict[str, int],
    ) -> VectorIndex: ...

    @abstractmethod
    def get_index(self, name: str) -> VectorIndex: ...

    @abstractmethod
    def delete_index(self, name: str) -> None: ...