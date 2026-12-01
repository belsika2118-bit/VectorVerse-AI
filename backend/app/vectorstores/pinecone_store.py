"""Pinecone adapter (hosted vector database).

Design notes:
- The API key stays on the backend. Errors never include it.
- One fixed namespace ("vectorverse") is passed in EVERY call, so we do not
  depend on the SDK's default-namespace behaviour.
- Pinecone has no index types to choose: we report "managed".
- Pinecone is eventually consistent: after add/delete we wait briefly until
  the stats reflect the change.
- Record text is stored in the metadata field "_vv_text" (hidden on output).
- VectorVerse's own settings (model, dimension...) live in a JSON sidecar.
- Every call is a network round trip, so latency is not comparable to local stores.
"""

import json
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from app.vectorstores.base import (
    IndexExistsError,
    IndexNotFoundError,
    InvalidRequestError,
    LibraryMissingError,
    ProviderNotConfiguredError,
    RemoteServiceError,
    SearchHit,
    SearchResult,
    VectorIndex,
    VectorStoreError,
    VectorStoreProvider,
)

try:
    from importlib.metadata import version as _pkg_version

    from pinecone import Pinecone
except ImportError:  # the API still starts; the provider reports "not_installed"
    Pinecone = None
    _pkg_version = None

# Pinecone index names: lowercase letters, digits, '-', up to 45 characters.
NAME_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,43}[a-z0-9])?$")
NAMESPACE = "vectorverse"
MAX_RECORDS = 5_000
MAX_INDEXES = 5  # the free plan allows only a few indexes
WAIT_SECONDS = 10.0

PINECONE_METRIC = {"cosine": "cosine", "euclidean": "euclidean", "dot": "dotproduct"}
HIGHER_IS_BETTER = {"cosine": True, "dot": True, "euclidean": False}
# Pinecone documents its euclidean score as a squared distance. If your own
# check (section 7, step E) shows otherwise, set this to False.
EUCLIDEAN_SCORE_IS_SQUARED = True


def require_pinecone():
    if Pinecone is None:
        raise LibraryMissingError(
            "The Pinecone SDK is not installed. Run: pip install pinecone (inside the backend venv)."
        )
    return Pinecone


def _get(obj: Any, key: str) -> Any:
    """Read a field from either a dict or an SDK response object."""
    if obj is None:
        return None
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def _remote(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call Pinecone and turn any failure into a safe, readable error."""
    try:
        return fn(*args, **kwargs)
    except VectorStoreError:
        raise
    except Exception as exc:
        raise RemoteServiceError(
            f"Pinecone request failed: {type(exc).__name__}: {str(exc)[:300]}"
        ) from exc


def _public(metadata: Optional[dict[str, Any]]) -> dict[str, Any]:
    return {k: v for k, v in (metadata or {}).items() if not k.startswith("_vv")}


class PineconeIndex(VectorIndex):
    def __init__(self, data_plane: Any, meta: dict[str, Any]):
        self._idx = data_plane
        self._meta = meta
        self._lock = threading.RLock()

    @property
    def _dimension(self) -> int:
        return int(self._meta["dimension"])

    def _count(self) -> int:
        stats = _remote(self._idx.describe_index_stats)
        namespaces = _get(stats, "namespaces") or {}
        summary = namespaces.get(NAMESPACE)
        return int(_get(summary, "vector_count") or 0) if summary is not None else 0

    def _wait_for_count(self, target: int, *, grow: bool) -> None:
        deadline = time.monotonic() + WAIT_SECONDS
        while time.monotonic() < deadline:
            current = self._count()
            if (current >= target) if grow else (current <= target):
                return
            time.sleep(0.5)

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
                "Pinecone is a hosted (cloud) vector database. Your records live in Pinecone's "
                f"cloud, in the namespace '{NAMESPACE}'.",
                "Pinecone manages its index internally: there is no index type or parameter to choose.",
                "Pinecone is eventually consistent: new records can take a moment to appear. "
                "VectorVerse waits briefly after each add or delete.",
                "Search time includes the network round trip, so it is not comparable to FAISS.",
                "Metadata numbers come back as decimals (3 becomes 3.0).",
                "Deleting this index removes it from Pinecone's cloud.",
            ]
            if metric == "euclidean" and EUCLIDEAN_SCORE_IS_SQUARED:
                notes.append("Pinecone returns squared L2 distance. Scores shown are square roots.")
            return {
                "name": self._meta["name"],
                "provider": "pinecone",
                "model_id": self._meta["model_id"],
                "dimension": self._dimension,
                "metric": metric,
                "index_type": "managed",
                "params": {},
                "count": count,
                "is_trained": True,
                "approximate": True,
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
            before = self._count()
            if before + len(arr) > MAX_RECORDS:
                raise InvalidRequestError(
                    f"An index can hold at most {MAX_RECORDS} records in this learning setup."
                )
            ids = [str(uuid.uuid4()) for _ in texts]
            records = [
                {"id": rid, "values": vec.tolist(), "metadata": {**meta, "_vv_text": text}}
                for rid, vec, text, meta in zip(ids, arr, texts, metadatas)
            ]
            _remote(self._idx.upsert, vectors=records, namespace=NAMESPACE)
            self._wait_for_count(before + len(ids), grow=True)
            return ids

    def search(
        self,
        vector: np.ndarray,
        k: int,
        search_params: Optional[dict[str, int]] = None,
        where: Optional[dict[str, Any]] = None,
    ) -> SearchResult:
        if search_params:
            raise InvalidRequestError("Pinecone has no search parameters to set.")
        with self._lock:
            query = self._prepare(np.asarray(vector, dtype=np.float32).reshape(1, -1))
            metric = self._meta["metric"]
            kwargs: dict[str, Any] = {
                "vector": query[0].tolist(),
                "top_k": k,
                "include_metadata": True,
                "include_values": False,
                "namespace": NAMESPACE,
            }
            if where:
                kwargs["filter"] = {key: {"$eq": value} for key, value in where.items()}
            start = time.perf_counter()
            response = _remote(self._idx.query, **kwargs)
            latency_ms = (time.perf_counter() - start) * 1000
            hits: list[SearchHit] = []
            for match in _get(response, "matches") or []:
                md = dict(_get(match, "metadata") or {})
                score = float(_get(match, "score"))
                if metric == "euclidean" and EUCLIDEAN_SCORE_IS_SQUARED:
                    score = float(np.sqrt(max(score, 0.0)))
                elif metric == "cosine":
                    score = max(-1.0, min(1.0, score))
                hits.append(
                    SearchHit(
                        rank=len(hits) + 1,
                        record_id=str(_get(match, "id")),
                        score=round(score, 6),
                        text=str(md.get("_vv_text", "")),
                        metadata=_public(md),
                    )
                )
            return SearchResult(
                hits=hits,
                metric=metric,
                higher_is_better=HIGHER_IS_BETTER[metric],
                approximate=True,
                latency_ms=round(latency_ms, 4),
                params_used={},
            )

    def delete(self, record_ids: list[str]) -> tuple[int, list[str]]:
        with self._lock:
            unique = [r for r in dict.fromkeys(record_ids) if r]
            if not unique:
                return 0, []
            fetched = _remote(self._idx.fetch, ids=unique, namespace=NAMESPACE)
            existing = set((_get(fetched, "vectors") or {}).keys())
            found = [r for r in unique if r in existing]
            missing = [r for r in unique if r not in existing]
            if found:
                before = self._count()
                _remote(self._idx.delete, ids=found, namespace=NAMESPACE)
                self._wait_for_count(max(before - len(found), 0), grow=False)
            return len(found), missing

    def list_records(self, offset: int, limit: int) -> tuple[int, list[dict[str, Any]]]:
        with self._lock:
            total = self._count()
            need = offset + limit

            def collect() -> list[str]:
                ids: list[str] = []
                for page in self._idx.list(namespace=NAMESPACE):
                    ids.extend(page)
                    if len(ids) >= need:
                        break
                return ids

            page_ids = _remote(collect)[offset: offset + limit]
            if not page_ids:
                return total, []
            fetched = _remote(self._idx.fetch, ids=page_ids, namespace=NAMESPACE)
            vectors = _get(fetched, "vectors") or {}
            items = []
            for rid in page_ids:
                record = vectors.get(rid)
                if record is None:
                    continue
                md = dict(_get(record, "metadata") or {})
                values = _get(record, "values") or []
                items.append(
                    {
                        "id": rid,
                        "text": str(md.get("_vv_text", "")),
                        "metadata": _public(md),
                        "vector_preview": [round(float(x), 4) for x in list(values)[:6]],
                    }
                )
            return total, items

    def rebuild(
        self, index_type: Optional[str], params: Optional[dict[str, int]]
    ) -> dict[str, Any]:
        raise InvalidRequestError(
            "Pinecone manages its own index, so there is nothing to rebuild. "
            "To change the metric, create a new index and add the records again."
        )


class PineconeProvider(VectorStoreProvider):
    provider_id = "pinecone"

    def __init__(
        self,
        meta_dir: Path,
        api_key: str = "",
        cloud: str = "aws",
        region: str = "us-east-1",
        client: Any = None,  # tests inject a fake client here
    ):
        self._meta_dir = Path(meta_dir)
        self._api_key = api_key.strip()
        self._cloud = cloud
        self._region = region
        self._client = client
        self._open: dict[str, PineconeIndex] = {}
        self._status_cache: Optional[tuple[float, dict[str, Any]]] = None
        self._lock = threading.RLock()

    def _get_client(self) -> Any:
        with self._lock:
            if self._client is None:
                if not self._api_key:
                    raise ProviderNotConfiguredError(
                        "Pinecone needs an API key. Add PINECONE_API_KEY to backend/.env "
                        "and restart the backend."
                    )
                require_pinecone()
                self._client = Pinecone(api_key=self._api_key)
            return self._client

    def _meta_path(self, name: str) -> Path:
        if not NAME_PATTERN.match(name):
            raise InvalidRequestError(
                "Pinecone index names use lowercase letters, digits and '-' only "
                "(no underscores), up to 45 characters."
            )
        return self._meta_dir / f"{name}.json"

    def _names(self) -> set[str]:
        return {_get(i, "name") for i in _remote(self._get_client().list_indexes)}

    def status(self) -> dict[str, Any]:
        sdk_version = _pkg_version("pinecone") if (_pkg_version and Pinecone) else None
        if self._client is None:
            if Pinecone is None:
                return {"status": "not_installed", "version": None}
            if not self._api_key:
                return {"status": "not_configured", "version": sdk_version}
        # Cache for 30 s so loading the page does not hammer the API.
        now = time.monotonic()
        if self._status_cache and now - self._status_cache[0] < 30:
            return self._status_cache[1]
        try:
            _remote(self._get_client().list_indexes)
            result = {"status": "available", "version": sdk_version}
        except VectorStoreError:
            result = {"status": "unreachable", "version": sdk_version}
        self._status_cache = (now, result)
        return result

    def capabilities(self) -> dict[str, Any]:
        return {
            "is_database": True,
            "mode": "cloud",
            "summary": (
                "Pinecone is a hosted vector database. It stores vectors and metadata in the cloud, "
                "filters by metadata, and manages its index for you. It is optional: it needs an "
                "API key, and real indexes in your Pinecone account."
            ),
            "metadata_filtering": True,
            "supports_rebuild": False,
            "supports_search_params": False,
            "persistence": (
                "Handled by Pinecone's cloud. VectorVerse keeps a small JSON sidecar per index "
                "(embedding model, creation time) in backend/storage/pinecone-meta/."
            ),
            "index_types": [
                {
                    "id": "managed",
                    "label": "Managed by Pinecone (approximate)",
                    "summary": "Pinecone chooses and tunes the index. There are no parameters to set.",
                    "approximate": True,
                    "requires_training": False,
                    "metrics": ["cosine", "euclidean", "dot"],
                    "params": [],
                    "delete_note": "Pinecone deletes vectors natively.",
                }
            ],
            "limitations": [
                "Index internals are not exposed: no HNSW or IVF settings.",
                "Manhattan (L1) is not supported.",
                "Eventually consistent: a record can take a moment to become searchable.",
                "Metadata numbers come back as decimals (3 becomes 3.0).",
                f"All VectorVerse data lives in the namespace '{NAMESPACE}' of each index.",
                "Records are listed in id order, not insertion order.",
                f"Indexes are created in {self._cloud} / {self._region}. The free plan allows only "
                "a few indexes: delete the ones you no longer need.",
                "Index creation and deletion are real operations in your Pinecone account.",
            ],
        }

    def list_indexes(self) -> list[dict[str, Any]]:
        names = self._names()
        return [
            self.get_index(n).info()
            for n in sorted(names)
            if NAME_PATTERN.match(n) and self._meta_path(n).exists()
        ]

    def get_index(self, name: str) -> PineconeIndex:
        meta_path = self._meta_path(name)
        with self._lock:
            cached = self._open.get(name)
            if cached is not None:
                return cached
            client = self._get_client()
            if name not in self._names() or not meta_path.exists():
                raise IndexNotFoundError(f"Index '{name}' does not exist.")
            host = _get(_remote(client.describe_index, name), "host")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            index = PineconeIndex(_remote(client.Index, host=host), meta)
            self._open[name] = index
            return index

    def create_index(
        self,
        *,
        name: str,
        model_id: str,
        dimension: int,
        metric: str,
        index_type: str,
        params: dict[str, int],
    ) -> PineconeIndex:
        meta_path = self._meta_path(name)
        client = self._get_client()
        if index_type != "managed":
            raise InvalidRequestError("Pinecone indexes are 'managed': Pinecone chooses the index type.")
        if params:
            raise InvalidRequestError("Pinecone indexes have no parameters.")
        if metric not in PINECONE_METRIC:
            raise InvalidRequestError(
                f"Pinecone does not support the {metric} metric. Supported: cosine, euclidean, dot."
            )
        if dimension < 1:
            raise InvalidRequestError("Dimension must be positive.")

        with self._lock:
            names = self._names()
            if name in names:
                raise IndexExistsError(f"An index named '{name}' already exists.")
            if len(names) >= MAX_INDEXES:
                raise InvalidRequestError(
                    f"VectorVerse allows at most {MAX_INDEXES} Pinecone indexes. Delete one first."
                )
            # Creating a serverless index can take up to about a minute.
            _remote(
                client.create_index,
                name=name,
                dimension=dimension,
                metric=PINECONE_METRIC[metric],
                spec={"serverless": {"cloud": self._cloud, "region": self._region}},
            )
            meta = {
                "name": name, "model_id": model_id, "dimension": dimension, "metric": metric,
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
            self._meta_dir.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
            self._status_cache = None
            return self.get_index(name)

    def delete_index(self, name: str) -> None:
        meta_path = self._meta_path(name)
        with self._lock:
            client = self._get_client()
            if name not in self._names():
                raise IndexNotFoundError(f"Index '{name}' does not exist.")
            _remote(client.delete_index, name)
            meta_path.unlink(missing_ok=True)
            self._open.pop(name, None)
            self._status_cache = None