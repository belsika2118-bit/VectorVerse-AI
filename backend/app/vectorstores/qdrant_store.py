"""Qdrant adapter.

Two modes, chosen by configuration:
- local  (no URL): qdrant-client's pure-Python implementation, saved to disk.
                   Search is an EXACT scan: there is no HNSW in this mode.
- server (URL):    a real Qdrant server with HNSW.

The adapter reports the mode honestly in its capabilities and index notes.

Design notes:
- Point ids are UUID strings (Qdrant accepts only unsigned ints or UUIDs).
- Payload = {"text": ..., "meta": {...}}; filters use the key "meta.<field>".
- Qdrant returns scores directly (cosine/dot: higher is better; Euclid and
  Manhattan: real distances, lower is better), so no conversion is needed.
- VectorVerse's own settings live in a JSON sidecar next to the data.
"""

import json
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
    from importlib.metadata import version as _pkg_version

    from qdrant_client import QdrantClient, models
except ImportError:  # the API still starts; the provider reports "not_installed"
    QdrantClient = None
    models = None
    _pkg_version = None

NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,49}$")
MAX_RECORDS = 20_000
MAX_INDEXES = 20

METRICS = ("cosine", "euclidean", "dot", "manhattan")
HIGHER_IS_BETTER = {"cosine": True, "dot": True, "euclidean": False, "manhattan": False}

SERVER_PARAMS: list[dict[str, Any]] = [
    {"key": "m", "label": "M (links per node)", "min": 4, "max": 64, "default": 16,
     "stage": "build", "help": "More links = better recall and more memory. Fixed at creation."},
    {"key": "ef_construction", "label": "efConstruction (ef_construct)", "min": 8, "max": 500,
     "default": 100, "stage": "build",
     "help": "Build effort. Higher = slower build, better graph. Fixed at creation."},
    {"key": "ef_search", "label": "efSearch (hnsw_ef)", "min": 1, "max": 1000, "default": 64,
     "stage": "search", "help": "Candidates explored per query. Higher = better recall, slower search."},
]


def require_qdrant():
    if QdrantClient is None:
        raise LibraryMissingError(
            "qdrant-client is not installed. Run: pip install qdrant-client (inside the backend venv)."
        )
    return QdrantClient


def _distance(metric: str) -> Any:
    return {
        "cosine": models.Distance.COSINE,
        "euclidean": models.Distance.EUCLID,
        "dot": models.Distance.DOT,
        "manhattan": models.Distance.MANHATTAN,
    }[metric]


def _validate(specs: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, int]:
    allowed = {s["key"] for s in specs}
    unknown = set(params) - allowed
    if unknown:
        raise InvalidRequestError(f"Unknown parameter(s): {', '.join(sorted(unknown))}.")
    clean: dict[str, int] = {}
    for spec in specs:
        value = params.get(spec["key"], spec["default"])
        if isinstance(value, bool) or not isinstance(value, int):
            raise InvalidRequestError(f"{spec['label']} must be a whole number.")
        if not spec["min"] <= value <= spec["max"]:
            raise InvalidRequestError(
                f"{spec['label']} must be between {spec['min']} and {spec['max']}."
            )
        clean[spec["key"]] = value
    return clean


def _build_filter(where: dict[str, Any]) -> Any:
    conditions = []
    for key, value in where.items():
        if "." in key:
            raise InvalidRequestError("Filter field names cannot contain '.'.")
        if isinstance(value, float):
            raise InvalidRequestError("Filters match text, whole numbers or true/false, not decimals.")
        conditions.append(
            models.FieldCondition(key=f"meta.{key}", match=models.MatchValue(value=value))
        )
    return models.Filter(must=conditions)


class QdrantIndex(VectorIndex):
    def __init__(self, client: Any, lock: threading.RLock, meta: dict[str, Any], server: bool):
        self._c = client
        self._lock = lock
        self._meta = meta
        self._server = server

    @property
    def _name(self) -> str:
        return self._meta["name"]

    @property
    def _dimension(self) -> int:
        return int(self._meta["dimension"])

    def _count(self) -> int:
        return int(self._c.count(collection_name=self._name, exact=True).count)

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
        if self._meta["metric"] == "cosine" and (np.linalg.norm(arr, axis=1) == 0).any():
            raise InvalidRequestError(
                "An all-zero vector has no direction, so cosine similarity cannot use it."
            )
        return np.ascontiguousarray(arr)

    def info(self) -> dict[str, Any]:
        with self._lock:
            count = self._count()
            metric = self._meta["metric"]
            notes = [
                "Qdrant is a vector database: points hold a vector plus a payload "
                "(here: your text and metadata).",
                "Payload filtering is supported: search can be limited to records with a given tag.",
                "Qdrant deletes points natively. No rebuild is needed.",
            ]
            if self._server:
                notes.append(
                    "Server mode: Qdrant builds an HNSW graph once the collection is large enough "
                    "(its indexing threshold). Below that it scans exactly, so small collections "
                    "show no HNSW effect."
                )
            else:
                notes.append(
                    "Local mode (qdrant-client's Python implementation, saved under "
                    "backend/storage/qdrant/): search is an exact scan and there is no HNSW. "
                    "Set QDRANT_URL to use a real Qdrant server."
                )
            if metric == "cosine":
                notes.append("Qdrant normalizes vectors for cosine, so stored vectors look normalized.")
            return {
                "name": self._name,
                "provider": "qdrant",
                "model_id": self._meta["model_id"],
                "dimension": self._dimension,
                "metric": metric,
                "index_type": self._meta["index_type"],
                "params": dict(self._meta["params"]),
                "count": count,
                "is_trained": True,
                "approximate": self._server,
                "higher_is_better": HIGHER_IS_BETTER[metric],
                "created_at": self._meta["created_at"],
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
            if self._count() + len(arr) > MAX_RECORDS:
                raise InvalidRequestError(
                    f"An index can hold at most {MAX_RECORDS} records in this learning setup."
                )
            ids = [str(uuid.uuid4()) for _ in texts]
            points = [
                models.PointStruct(id=pid, vector=vec.tolist(), payload={"text": text, "meta": meta})
                for pid, vec, text, meta in zip(ids, arr, texts, metadatas)
            ]
            try:
                self._c.upsert(collection_name=self._name, points=points, wait=True)
            except Exception as exc:
                raise InvalidRequestError(f"Qdrant could not add the records: {exc}") from exc
            return ids

    def search(
        self,
        vector: np.ndarray,
        k: int,
        search_params: Optional[dict[str, int]] = None,
        where: Optional[dict[str, Any]] = None,
    ) -> SearchResult:
        requested = search_params or {}
        params_used: dict[str, int] = {}
        qdrant_params = None
        if not self._server:
            if requested:
                raise InvalidRequestError(
                    "Local mode scans every vector, so there are no search parameters."
                )
        else:
            unknown = set(requested) - {"ef_search"}
            if unknown:
                raise InvalidRequestError(
                    f"Unknown search parameter(s): {', '.join(sorted(unknown))}. Use 'ef_search'."
                )
            spec = SERVER_PARAMS[2]
            ef = requested.get("ef_search", self._meta["params"]["ef_search"])
            if not spec["min"] <= ef <= spec["max"]:
                raise InvalidRequestError(
                    f"{spec['label']} must be between {spec['min']} and {spec['max']}."
                )
            params_used = {"ef_search": ef}
            qdrant_params = models.SearchParams(hnsw_ef=ef)

        with self._lock:
            query = self._prepare(np.asarray(vector, dtype=np.float32).reshape(1, -1))
            count = self._count()
            metric = self._meta["metric"]
            hits: list[SearchHit] = []
            latency_ms = 0.0
            if count > 0:
                kwargs: dict[str, Any] = {
                    "collection_name": self._name,
                    "query": query[0].tolist(),
                    "limit": min(k, count),
                    "with_payload": True,
                }
                if where:
                    kwargs["query_filter"] = _build_filter(where)
                if qdrant_params is not None:
                    kwargs["search_params"] = qdrant_params
                start = time.perf_counter()
                try:
                    response = self._c.query_points(**kwargs)
                except Exception as exc:
                    raise InvalidRequestError(f"Qdrant could not run this search: {exc}") from exc
                latency_ms = (time.perf_counter() - start) * 1000
                for point in response.points:
                    payload = point.payload or {}
                    score = float(point.score)
                    if metric == "cosine":
                        score = max(-1.0, min(1.0, score))
                    hits.append(
                        SearchHit(
                            rank=len(hits) + 1,
                            record_id=str(point.id),
                            score=round(score, 6),
                            text=payload.get("text", ""),
                            metadata=payload.get("meta", {}),
                        )
                    )
            return SearchResult(
                hits=hits,
                metric=metric,
                higher_is_better=HIGHER_IS_BETTER[metric],
                approximate=self._server,
                latency_ms=round(latency_ms, 4),
                params_used=params_used,
            )

    def delete(self, record_ids: list[str]) -> tuple[int, list[str]]:
        with self._lock:
            valid: dict[str, str] = {}  # as typed -> normalized UUID
            for raw in dict.fromkeys(record_ids):
                try:
                    valid[raw] = str(uuid.UUID(raw))
                except ValueError:
                    pass
            existing: set[str] = set()
            if valid:
                found = self._c.retrieve(
                    collection_name=self._name, ids=list(valid.values()),
                    with_payload=False, with_vectors=False,
                )
                existing = {str(p.id) for p in found}
            deleted = [raw for raw, norm in valid.items() if norm in existing]
            missing = [raw for raw in dict.fromkeys(record_ids) if raw not in deleted]
            if deleted:
                self._c.delete(
                    collection_name=self._name,
                    points_selector=models.PointIdsList(points=[valid[r] for r in deleted]),
                    wait=True,
                )
            return len(deleted), missing

    def list_records(self, offset: int, limit: int) -> tuple[int, list[dict[str, Any]]]:
        with self._lock:
            total = self._count()
            # Qdrant's scroll uses a cursor, not a numeric offset. At learning scale we
            # scroll ids up to the page end, slice, then fetch only that page in full.
            points, _ = self._c.scroll(
                collection_name=self._name, limit=offset + limit,
                with_payload=False, with_vectors=False,
            )
            page_ids = [p.id for p in points][offset: offset + limit]
            if not page_ids:
                return total, []
            full = self._c.retrieve(
                collection_name=self._name, ids=page_ids, with_payload=True, with_vectors=True
            )
            by_id = {str(p.id): p for p in full}
            items = []
            for pid in page_ids:
                point = by_id.get(str(pid))
                if point is None:
                    continue
                payload = point.payload or {}
                vector = point.vector if isinstance(point.vector, list) else []
                items.append(
                    {
                        "id": str(point.id),
                        "text": payload.get("text", ""),
                        "metadata": payload.get("meta", {}),
                        "vector_preview": [round(float(x), 4) for x in vector[:6]],
                    }
                )
            return total, items

    def rebuild(
        self, index_type: Optional[str], params: Optional[dict[str, int]]
    ) -> dict[str, Any]:
        raise InvalidRequestError(
            "VectorVerse cannot rebuild a Qdrant collection with other settings. "
            "Create a new index with the settings you want and add the records again."
        )


class QdrantProvider(VectorStoreProvider):
    provider_id = "qdrant"

    def __init__(
        self, meta_dir: Path, path: Optional[Path] = None, url: str = "", api_key: str = ""
    ):
        self._meta_dir = Path(meta_dir)
        self._path = Path(path) if path else None
        self._url = url.strip()
        self._api_key = api_key.strip() or None
        self._client: Any = None
        self._lock = threading.RLock()

    @property
    def _server(self) -> bool:
        return bool(self._url)

    def _get_client(self) -> Any:
        require_qdrant()
        with self._lock:
            if self._client is None:
                if self._server:
                    self._client = QdrantClient(url=self._url, api_key=self._api_key)
                else:
                    if self._path is None:
                        raise InvalidRequestError("No local storage folder configured for Qdrant.")
                    self._path.mkdir(parents=True, exist_ok=True)
                    self._client = QdrantClient(path=str(self._path))
            return self._client

    def close(self) -> None:
        """Release the client (local mode keeps a lock on its folder)."""
        with self._lock:
            if self._client is not None:
                self._client.close()
                self._client = None

    def _meta_path(self, name: str) -> Path:
        if not NAME_PATTERN.match(name):
            raise InvalidRequestError(
                "Index names use lowercase letters, digits, '-' and '_' (1 to 50 characters)."
            )
        return self._meta_dir / f"{name}.json"

    def _names(self) -> set[str]:
        return {c.name for c in self._get_client().get_collections().collections}

    def status(self) -> dict[str, Any]:
        if QdrantClient is None:
            return {"status": "not_installed", "version": None}
        try:
            self._get_client().get_collections()
        except Exception:
            return {"status": "unreachable", "version": _pkg_version("qdrant-client")}
        return {"status": "available", "version": _pkg_version("qdrant-client")}

    def capabilities(self) -> dict[str, Any]:
        server = self._server
        metrics = list(METRICS)
        if server:
            index_type = {
                "id": "hnsw", "label": "HNSW (approximate)",
                "summary": "Qdrant's graph index. Settings m and ef_construct are fixed at creation; "
                           "hnsw_ef can change per search.",
                "approximate": True, "requires_training": False, "metrics": metrics,
                "params": SERVER_PARAMS, "delete_note": "Qdrant deletes points natively.",
            }
            mode_text = f"Connected to a Qdrant server at {self._url}."
        else:
            index_type = {
                "id": "flat", "label": "Flat (exact scan, local mode)",
                "summary": "Local mode compares the query with every vector. Always exact, "
                           "no HNSW. Use a Qdrant server for HNSW.",
                "approximate": False, "requires_training": False, "metrics": metrics,
                "params": [], "delete_note": "Qdrant deletes points natively.",
            }
            mode_text = "Running in local mode (no server): exact scan, saved under backend/storage/qdrant/."
        return {
            "is_database": True,
            "mode": "server" if server else "local",
            "summary": (
                "Qdrant is a vector database with payload filtering and collection management. "
                + mode_text
            ),
            "metadata_filtering": True,
            "supports_rebuild": False,
            "supports_search_params": server,
            "persistence": (
                "Handled by Qdrant. VectorVerse also keeps a small JSON sidecar per collection "
                "(embedding model, creation time) in backend/storage/qdrant-meta/."
            ),
            "index_types": [index_type],
            "limitations": [
                "Local mode has no HNSW: it is an exact scan. Set QDRANT_URL to a Qdrant server for HNSW.",
                "A server builds HNSW only after the collection passes its indexing threshold; "
                "small collections are scanned exactly.",
                "VectorVerse filters by equality on metadata fields. Qdrant supports ranges and more.",
                "Records are listed in point-id order, not insertion order.",
                "Collections not created by VectorVerse are not listed.",
                "Qdrant has many features VectorVerse does not use: quantization, sparse vectors, "
                "named vectors, payload indexes.",
            ],
        }

    def list_indexes(self) -> list[dict[str, Any]]:
        require_qdrant()
        names = self._names()
        return [
            self.get_index(n).info()
            for n in sorted(names)
            if NAME_PATTERN.match(n) and self._meta_path(n).exists()
        ]

    def get_index(self, name: str) -> QdrantIndex:
        meta_path = self._meta_path(name)
        with self._lock:
            if name not in self._names() or not meta_path.exists():
                raise IndexNotFoundError(f"Index '{name}' does not exist.")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            return QdrantIndex(self._get_client(), self._lock, meta, self._server)

    def create_index(
        self,
        *,
        name: str,
        model_id: str,
        dimension: int,
        metric: str,
        index_type: str,
        params: dict[str, int],
    ) -> QdrantIndex:
        require_qdrant()
        meta_path = self._meta_path(name)
        expected = "hnsw" if self._server else "flat"
        if index_type != expected:
            raise InvalidRequestError(
                f"This Qdrant connection uses the {expected.upper()} index type "
                f"({'server' if self._server else 'local'} mode)."
            )
        if metric not in METRICS:
            raise InvalidRequestError(f"Unknown metric '{metric}'.")
        if dimension < 1:
            raise InvalidRequestError("Dimension must be positive.")
        clean = _validate(SERVER_PARAMS, params) if self._server else _validate([], params)

        with self._lock:
            names = self._names()
            if name in names:
                raise IndexExistsError(f"An index named '{name}' already exists.")
            if len(names) >= MAX_INDEXES:
                raise InvalidRequestError(f"At most {MAX_INDEXES} indexes are allowed.")
            kwargs: dict[str, Any] = {
                "collection_name": name,
                "vectors_config": models.VectorParams(size=dimension, distance=_distance(metric)),
            }
            if self._server:
                kwargs["hnsw_config"] = models.HnswConfigDiff(
                    m=clean["m"], ef_construct=clean["ef_construction"]
                )
            try:
                self._get_client().create_collection(**kwargs)
            except Exception as exc:
                raise InvalidRequestError(f"Qdrant could not create the index: {exc}") from exc
            meta = {
                "name": name, "model_id": model_id, "dimension": dimension, "metric": metric,
                "index_type": index_type, "params": clean,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self._meta_dir.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            return QdrantIndex(self._get_client(), self._lock, meta, self._server)

    def delete_index(self, name: str) -> None:
        meta_path = self._meta_path(name)
        with self._lock:
            if name not in self._names():
                raise IndexNotFoundError(f"Index '{name}' does not exist.")
            self._get_client().delete_collection(name)
            meta_path.unlink(missing_ok=True)