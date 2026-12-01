"""ChromaDB adapter.

Chroma is a vector DATABASE: it stores vectors, documents and metadata and
persists them itself. This adapter only translates between Chroma's API and
VectorVerse's common interface.

Design notes:
- We always pass our own embeddings and embedding_function=None, so Chroma
  never downloads or runs a model of its own.
- Chroma returns distances. We convert them to the same scores FAISS shows.
- VectorVerse's own settings (model, dimension, creation time, HNSW params)
  are stored in the collection metadata with a "vv_" prefix.
- Every record also gets a hidden "_vv_added_at" field, because Chroma
  rejects empty metadata dicts. Hidden keys are stripped from all output.
"""

import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.vectorstores.base import (
    IndexExistsError,
    IndexNotFoundError,
    InvalidRequestError,
    LibraryMissingError,
    SearchHit,
    SearchResult,
    VectorIndex,
    VectorStoreProvider,
)

try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
except ImportError:  # the API still starts; the provider reports "not_installed"
    chromadb = None
    ChromaSettings = None

# Chroma collection names: 3 to 63 characters, alphanumeric at both ends.
NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{1,48}[a-z0-9]$")
MAX_RECORDS = 20_000
MAX_INDEXES = 20

SPACE = {"cosine": "cosine", "euclidean": "l2", "dot": "ip"}
METRIC_OF_SPACE = {v: k for k, v in SPACE.items()}
HIGHER_IS_BETTER = {"cosine": True, "dot": True, "euclidean": False}

HNSW_PARAMS: list[dict[str, Any]] = [
    {"key": "m", "label": "M (links per node)", "min": 4, "max": 64, "default": 16,
     "stage": "build", "help": "More links = better recall and more memory. Fixed at creation."},
    {"key": "ef_construction", "label": "efConstruction", "min": 8, "max": 500, "default": 100,
     "stage": "build", "help": "Build effort. Higher = slower build, better graph. Fixed at creation."},
    {"key": "ef_search", "label": "efSearch", "min": 1, "max": 1000, "default": 64,
     "stage": "build",
     "help": "Candidates explored per query. In this adapter it is fixed at creation. "
             "Keep it at or above the K you search with."},
]


def require_chroma():
    if chromadb is None:
        raise LibraryMissingError(
            "ChromaDB is not installed. Run: pip install chromadb (inside the backend venv)."
        )
    return chromadb


def _validate_params(params: dict[str, Any]) -> dict[str, int]:
    allowed = {s["key"] for s in HNSW_PARAMS}
    unknown = set(params) - allowed
    if unknown:
        raise InvalidRequestError(
            f"Unknown parameter(s) for ChromaDB HNSW: {', '.join(sorted(unknown))}."
        )
    clean: dict[str, int] = {}
    for spec in HNSW_PARAMS:
        value = params.get(spec["key"], spec["default"])
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidRequestError(f"{spec['label']} must be a whole number.")
        if not spec["min"] <= value <= spec["max"]:
            raise InvalidRequestError(
                f"{spec['label']} must be between {spec['min']} and {spec['max']}."
            )
        clean[spec["key"]] = value
    return clean


def _public(metadata: Optional[dict[str, Any]]) -> dict[str, Any]:
    return {k: v for k, v in (metadata or {}).items() if not k.startswith("_vv")}


def _to_where(where: dict[str, Any]) -> dict[str, Any]:
    """{"a": 1, "b": 2} -> Chroma's {"$and": [{"a": 1}, {"b": 2}]} (equality filters only)."""
    clauses = [{key: value} for key, value in where.items()]
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


class ChromaIndex(VectorIndex):
    def __init__(self, collection: Any):
        self._col = collection
        self._lock = threading.RLock()
        md = collection.metadata or {}
        self._metric = METRIC_OF_SPACE.get(md.get("hnsw:space", "l2"), "euclidean")
        self._dimension = int(md.get("vv_dimension", 0))
        self._model_id = str(md.get("vv_model_id", "unknown"))
        self._created_at = str(md.get("vv_created_at", ""))
        self._params = {
            "m": int(md.get("vv_m", 16)),
            "ef_construction": int(md.get("vv_ef_construction", 100)),
            "ef_search": int(md.get("vv_ef_search", 64)),
        }

    def _prepare(self, vectors: Any) -> np.ndarray:
        try:
            arr = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise InvalidRequestError("Vectors must contain only numbers.") from exc
        if arr.ndim != 2 or arr.shape[1] != self._dimension:
            raise InvalidRequestError(
                f"This index stores {self._dimension}-dimensional vectors, "
                f"but received shape {tuple(arr.shape)}. Use the same embedding model."
            )
        if not np.isfinite(arr).all():
            raise InvalidRequestError("Vectors must not contain NaN or infinity.")
        if self._metric == "cosine" and (np.linalg.norm(arr, axis=1) == 0).any():
            raise InvalidRequestError(
                "An all-zero vector has no direction, so cosine similarity cannot use it."
            )
        return np.ascontiguousarray(arr)

    def info(self) -> dict[str, Any]:
        with self._lock:
            count = self._col.count()
            notes = [
                "ChromaDB is a vector database: it stores texts, metadata and vectors itself "
                "and saves them under backend/storage/chroma/.",
                "Chroma uses an HNSW index internally, so results are approximate. The HNSW "
                "settings are fixed when the collection is created.",
                "Chroma deletes records natively. No rebuild is needed.",
                "Metadata filtering is supported: search can be limited to records with a given tag.",
            ]
            if self._metric == "cosine":
                notes.append("Chroma returns cosine distance (1 - similarity). Scores shown are "
                             "1 - distance, so they match Phase 6.")
            if self._metric == "euclidean":
                notes.append("Chroma returns squared L2 distance. Scores shown are square roots.")
            if self._metric == "dot":
                notes.append("Chroma's inner-product distance is 1 - dot. Scores shown are the "
                             "dot product itself.")
            return {
                "name": self._col.name,
                "provider": "chroma",
                "model_id": self._model_id,
                "dimension": self._dimension,
                "metric": self._metric,
                "index_type": "hnsw",
                "params": dict(self._params),
                "count": count,
                "is_trained": True,
                "approximate": True,
                "higher_is_better": HIGHER_IS_BETTER[self._metric],
                "created_at": self._created_at,
                "vector_bytes": count * self._dimension * 4,
                "notes": notes,
            }

    def add(
        self, texts: list[str], vectors: np.ndarray, metadatas: list[dict[str, Any]]
    ) -> list[str]:
        with self._lock:
            arr = self._prepare(vectors)
            if len(texts) != len(arr) or len(metadatas) != len(arr):
                raise InvalidRequestError("Texts, vectors and metadata must have the same length.")
            if self._col.count() + len(arr) > MAX_RECORDS:
                raise InvalidRequestError(
                    f"An index can hold at most {MAX_RECORDS} records in this learning setup."
                )
            now = datetime.now(timezone.utc).isoformat()
            ids = [f"c{uuid.uuid4().hex[:10]}" for _ in texts]
            stored = [{**m, "_vv_added_at": now} for m in metadatas]
            try:
                self._col.add(ids=ids, embeddings=arr.tolist(), documents=texts, metadatas=stored)
            except Exception as exc:
                raise InvalidRequestError(f"Chroma could not add the records: {exc}") from exc
            return ids

    def search(
        self,
        vector: np.ndarray,
        k: int,
        search_params: Optional[dict[str, int]] = None,
        where: Optional[dict[str, Any]] = None,
    ) -> SearchResult:
        if search_params:
            raise InvalidRequestError(
                "Chroma search parameters are fixed when the collection is created in VectorVerse."
            )
        with self._lock:
            query = self._prepare(np.asarray(vector, dtype=np.float32).reshape(1, -1))
            count = self._col.count()
            hits: list[SearchHit] = []
            latency_ms = 0.0
            if count > 0:
                kwargs: dict[str, Any] = {
                    "query_embeddings": query.tolist(),
                    "n_results": min(k, count),
                    "include": ["documents", "metadatas", "distances"],
                }
                if where:
                    kwargs["where"] = _to_where(where)
                start = time.perf_counter()
                try:
                    res = self._col.query(**kwargs)
                except Exception as exc:
                    raise InvalidRequestError(
                        f"Chroma could not run this search: {exc}. "
                        "If it mentions 'ef or M is too small', create the index with a larger "
                        "efSearch than your K."
                    ) from exc
                latency_ms = (time.perf_counter() - start) * 1000
                for rid, doc, meta, dist in zip(
                    res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
                ):
                    d = float(dist)
                    if self._metric == "euclidean":
                        score = float(np.sqrt(max(d, 0.0)))
                    elif self._metric == "cosine":
                        score = max(-1.0, min(1.0, 1.0 - d))
                    else:  # dot
                        score = 1.0 - d
                    hits.append(
                        SearchHit(rank=len(hits) + 1, record_id=rid, score=round(score, 6),
                                  text=doc or "", metadata=_public(meta))
                    )
            return SearchResult(
                hits=hits,
                metric=self._metric,
                higher_is_better=HIGHER_IS_BETTER[self._metric],
                approximate=True,
                latency_ms=round(latency_ms, 4),
                params_used={},
            )

    def delete(self, record_ids: list[str]) -> tuple[int, list[str]]:
        with self._lock:
            unique = list(dict.fromkeys(record_ids))
            existing = set(self._col.get(ids=unique, include=[])["ids"])
            found = [r for r in unique if r in existing]
            missing = [r for r in unique if r not in existing]
            if found:
                self._col.delete(ids=found)
            return len(found), missing

    def list_records(self, offset: int, limit: int) -> tuple[int, list[dict[str, Any]]]:
        with self._lock:
            total = self._col.count()
            res = self._col.get(
                limit=limit, offset=offset, include=["documents", "metadatas", "embeddings"]
            )
            embeddings = res["embeddings"]
            items = []
            for i, rid in enumerate(res["ids"]):
                preview = []
                if embeddings is not None:
                    preview = [round(float(x), 4) for x in embeddings[i][:6]]
                items.append(
                    {
                        "id": rid,
                        "text": res["documents"][i] or "",
                        "metadata": _public(res["metadatas"][i]),
                        "vector_preview": preview,
                    }
                )
            return total, items

    def rebuild(
        self, index_type: Optional[str], params: Optional[dict[str, int]]
    ) -> dict[str, Any]:
        raise InvalidRequestError(
            "ChromaDB manages its own HNSW index and VectorVerse cannot rebuild it with other "
            "settings. Create a new index with the settings you want and add the records again."
        )


class ChromaProvider(VectorStoreProvider):
    provider_id = "chroma"

    def __init__(self, base_dir: Path):
        self._base = Path(base_dir)
        self._client: Any = None
        self._lock = threading.RLock()

    def _get_client(self) -> Any:
        require_chroma()
        with self._lock:
            if self._client is None:
                self._base.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=str(self._base),
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
            return self._client

    def _names(self) -> set[str]:
        # Older Chroma versions return names, newer ones return Collection objects.
        return {getattr(c, "name", c) for c in self._get_client().list_collections()}

    @staticmethod
    def _check_name(name: str) -> None:
        if not NAME_PATTERN.match(name):
            raise InvalidRequestError(
                "ChromaDB names use lowercase letters, digits, '-' and '_', 3 to 50 characters, "
                "starting and ending with a letter or digit."
            )

    def status(self) -> dict[str, Any]:
        if chromadb is None:
            return {"status": "not_installed", "version": None}
        return {"status": "available", "version": getattr(chromadb, "__version__", "unknown")}

    def capabilities(self) -> dict[str, Any]:
        return {
            "is_database": True,
            "summary": (
                "ChromaDB is an embedded vector database. It stores vectors, texts and metadata, "
                "saves them to disk, and can filter searches by metadata."
            ),
            "metadata_filtering": True,
            "supports_rebuild": False,
            "supports_search_params": False,
            "persistence": "Built in: Chroma saves collections under backend/storage/chroma/.",
            "index_types": [
                {
                    "id": "hnsw",
                    "label": "HNSW (approximate)",
                    "summary": "Chroma's index. A layered neighbour graph, fixed per collection.",
                    "approximate": True,
                    "requires_training": False,
                    "metrics": ["cosine", "euclidean", "dot"],
                    "params": HNSW_PARAMS,
                    "delete_note": "Chroma deletes records natively.",
                }
            ],
            "limitations": [
                "Chroma offers HNSW only. Flat and IVF indexes are not available.",
                "Manhattan (L1) is not supported by Chroma.",
                "HNSW settings are fixed at creation. To change them, create a new collection.",
                "VectorVerse filters by equality on metadata fields only. Chroma supports more operators.",
                "Search latency shown here includes Chroma's API and SQLite overhead, so it is "
                "not comparable to FAISS's raw search time.",
            ],
        }

    def list_indexes(self) -> list[dict[str, Any]]:
        require_chroma()
        return [self.get_index(name).info() for name in sorted(self._names())]

    def get_index(self, name: str) -> ChromaIndex:
        self._check_name(name)
        with self._lock:
            if name not in self._names():
                raise IndexNotFoundError(f"Index '{name}' does not exist.")
            collection = self._get_client().get_collection(name=name, embedding_function=None)
            return ChromaIndex(collection)

    def create_index(
        self,
        *,
        name: str,
        model_id: str,
        dimension: int,
        metric: str,
        index_type: str,
        params: dict[str, int],
    ) -> ChromaIndex:
        require_chroma()
        self._check_name(name)
        if index_type != "hnsw":
            raise InvalidRequestError("ChromaDB uses HNSW only in VectorVerse.")
        if metric not in SPACE:
            raise InvalidRequestError(
                f"ChromaDB does not support the {metric} metric. Supported: cosine, euclidean, dot."
            )
        if dimension < 1:
            raise InvalidRequestError("Dimension must be positive.")
        clean = _validate_params(params)

        with self._lock:
            names = self._names()
            if name in names:
                raise IndexExistsError(f"An index named '{name}' already exists.")
            if len(names) >= MAX_INDEXES:
                raise InvalidRequestError(f"At most {MAX_INDEXES} indexes are allowed.")
            collection = self._get_client().create_collection(
                name=name,
                embedding_function=None,
                metadata={
                    "hnsw:space": SPACE[metric],
                    "hnsw:M": clean["m"],
                    "hnsw:construction_ef": clean["ef_construction"],
                    "hnsw:search_ef": clean["ef_search"],
                    "vv_model_id": model_id,
                    "vv_dimension": dimension,
                    "vv_created_at": datetime.now(timezone.utc).isoformat(),
                    "vv_m": clean["m"],
                    "vv_ef_construction": clean["ef_construction"],
                    "vv_ef_search": clean["ef_search"],
                },
            )
            return ChromaIndex(collection)

    def delete_index(self, name: str) -> None:
        self._check_name(name)
        with self._lock:
            if name not in self._names():
                raise IndexNotFoundError(f"Index '{name}' does not exist.")
            self._get_client().delete_collection(name)