"""FAISS adapter.

FAISS is a similarity-search LIBRARY, not a database. It stores only vectors
and returns integer positions. This adapter adds what a database would give us:

* record ids, texts and metadata (kept in a sidecar and saved as JSON),
* persistence (vectors saved as .npy, the FAISS index is rebuilt on load),
* deletion (the index is rebuilt without the removed vectors).

Design notes:
- The adapter keeps its own float32 copy of the stored vectors. That makes
  rebuilds, index-type switches and persistence simple, and it is fine at
  learning scale (MAX_RECORDS). Real databases do this internally.
- For the "cosine" metric vectors are L2-normalized and stored normalized.
- Vectors are saved with np.save and loaded WITHOUT pickle (safe to load).
"""

import json
import os
import re
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from app.vectorstores.base import (
    IndexExistsError,
    IndexNotFoundError,
    IndexNotReadyError,
    InvalidRequestError,
    LibraryMissingError,
    SearchHit,
    SearchResult,
    VectorIndex,
    VectorStoreProvider,
)

try:
    import faiss
except ImportError:  # the API still starts; the provider reports "not_installed"
    faiss = None

NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,49}$")
MAX_RECORDS = 20_000  # per index: learning scale, saved as JSON on every change
MAX_INDEXES = 20

METRICS = ("cosine", "euclidean", "dot", "manhattan")
HIGHER_IS_BETTER = {"cosine": True, "dot": True, "euclidean": False, "manhattan": False}

# Which metrics each index type supports in THIS adapter. We never claim more.
INDEX_METRICS: dict[str, tuple[str, ...]] = {
    "flat": ("cosine", "euclidean", "dot", "manhattan"),
    "hnsw": ("cosine", "euclidean", "dot"),
    "ivf": ("cosine", "euclidean", "dot"),
}

PARAM_SPECS: dict[str, list[dict[str, Any]]] = {
    "flat": [],
    "hnsw": [
        {"key": "m", "label": "M (links per node)", "min": 4, "max": 64, "default": 16,
         "stage": "build",
         "help": "More links = better recall and more memory. Fixed when the index is built."},
        {"key": "ef_construction", "label": "efConstruction", "min": 8, "max": 500,
         "default": 200, "stage": "build",
         "help": "How hard the build searches for good links. Higher = slower build, better graph."},
        {"key": "ef_search", "label": "efSearch", "min": 1, "max": 1000, "default": 64,
         "stage": "search",
         "help": "Candidates explored per query. Higher = better recall, slower search."},
    ],
    "ivf": [
        {"key": "nlist", "label": "nlist (clusters)", "min": 1, "max": 4096, "default": 16,
         "stage": "build",
         "help": "Number of clusters. Needs at least this many vectors to train."},
        {"key": "nprobe", "label": "nprobe (clusters searched)", "min": 1, "max": 4096,
         "default": 4, "stage": "search",
         "help": "Clusters scanned per query. nprobe = nlist scans everything (exact)."},
    ],
}

INDEX_TYPE_INFO: dict[str, dict[str, Any]] = {
    "flat": {
        "label": "Flat (exact)",
        "summary": "Compares the query with every vector. Always correct, linear cost.",
        "approximate": False,
        "requires_training": False,
        "delete_note": "FAISS Flat can remove vectors; VectorVerse rebuilds the index without them.",
    },
    "hnsw": {
        "label": "HNSW (graph, approximate)",
        "summary": "Navigates a layered neighbour graph. Fast, may miss some true neighbours.",
        "approximate": True,
        "requires_training": False,
        "delete_note": "FAISS HNSW cannot remove vectors; VectorVerse rebuilds the index without them.",
    },
    "ivf": {
        "label": "IVF (clusters, approximate)",
        "summary": "Clusters the vectors, then searches only the nearest clusters.",
        "approximate": True,
        "requires_training": True,
        "delete_note": "FAISS IVF can remove vectors; VectorVerse rebuilds (and retrains) instead.",
    },
}


def require_faiss():
    if faiss is None:
        raise LibraryMissingError(
            "FAISS is not installed. Run: pip install faiss-cpu (inside the backend venv)."
        )
    return faiss


def validate_params(index_type: str, params: dict[str, Any]) -> dict[str, int]:
    """Check parameters against PARAM_SPECS and fill in defaults."""
    if index_type not in PARAM_SPECS:
        raise InvalidRequestError(f"Unknown index type '{index_type}'.")
    specs = PARAM_SPECS[index_type]
    allowed = {s["key"] for s in specs}
    unknown = set(params) - allowed
    if unknown:
        raise InvalidRequestError(
            f"Unknown parameter(s) for {index_type}: {', '.join(sorted(unknown))}."
        )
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
    if index_type == "ivf":
        if "nprobe" not in params:
            clean["nprobe"] = min(clean["nprobe"], clean["nlist"])
        if clean["nprobe"] > clean["nlist"]:
            raise InvalidRequestError("nprobe cannot be larger than nlist.")
    return clean


def build_empty_index(dimension: int, metric: str, index_type: str, params: dict[str, int]):
    """Create an empty FAISS index. Returns (index, quantizer).

    The IVF quantizer must stay referenced as long as the index is used, so the
    caller keeps it.
    """
    lib = require_faiss()
    quantizer = None

    if index_type == "flat":
        if metric == "euclidean":
            return lib.IndexFlatL2(dimension), None
        if metric == "manhattan":
            return lib.IndexFlat(dimension, lib.METRIC_L1), None
        return lib.IndexFlatIP(dimension), None  # cosine (normalized) and dot

    faiss_metric = lib.METRIC_L2 if metric == "euclidean" else lib.METRIC_INNER_PRODUCT

    if index_type == "hnsw":
        index = lib.IndexHNSWFlat(dimension, params["m"], faiss_metric)
        index.hnsw.efConstruction = params["ef_construction"]
        index.hnsw.efSearch = params["ef_search"]
        return index, None

    if index_type == "ivf":
        quantizer = (
            lib.IndexFlatL2(dimension) if metric == "euclidean" else lib.IndexFlatIP(dimension)
        )
        index = lib.IndexIVFFlat(quantizer, dimension, params["nlist"], faiss_metric)
        index.nprobe = params["nprobe"]
        return index, quantizer

    raise InvalidRequestError(f"Unknown index type '{index_type}'.")


def _check_metric(index_type: str, metric: str) -> None:
    if metric not in METRICS:
        raise InvalidRequestError(f"Unknown metric '{metric}'.")
    if metric not in INDEX_METRICS[index_type]:
        raise InvalidRequestError(
            f"The {index_type.upper()} index does not support the {metric} metric in "
            f"VectorVerse. Supported: {', '.join(INDEX_METRICS[index_type])}."
        )


def _atomic_write_bytes_path(tmp: Path, final: Path) -> None:
    os.replace(tmp, final)


# ======================================================================
# One FAISS index
# ======================================================================

class FaissIndex(VectorIndex):
    def __init__(self, directory: Path, meta: dict[str, Any], vectors: np.ndarray):
        require_faiss()
        self._dir = directory
        self._meta = meta
        self._vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self._lock = threading.RLock()
        self._index: Any = None
        self._quantizer: Any = None
        self._build_index()

    # ---------- internal helpers ----------

    @property
    def _dimension(self) -> int:
        return int(self._meta["dimension"])

    def _build_index(self) -> None:
        """(Re)create the FAISS index from the stored vectors."""
        self._index, self._quantizer = build_empty_index(
            self._dimension, self._meta["metric"], self._meta["index_type"], self._meta["params"]
        )
        self._fill_index()

    def _fill_index(self) -> None:
        n = len(self._vectors)
        if n == 0:
            return
        if not self._index.is_trained:  # IVF only
            if n < self._meta["params"]["nlist"]:
                return  # not enough vectors to train yet: stays untrained
            self._index.train(self._vectors)
        self._index.add(self._vectors)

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
        arr = np.ascontiguousarray(arr)
        if self._meta["metric"] == "cosine":
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            if (norms == 0).any():
                raise InvalidRequestError(
                    "An all-zero vector has no direction, so cosine similarity cannot use it."
                )
            arr = np.ascontiguousarray(arr / norms)
        return arr

    def _save(self) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        tmp_vectors = self._dir / "vectors.tmp.npy"
        np.save(tmp_vectors, self._vectors)
        os.replace(tmp_vectors, self._dir / "vectors.npy")

        tmp_meta = self._dir / "meta.tmp.json"
        tmp_meta.write_text(json.dumps(self._meta, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_meta, self._dir / "meta.json")

    def _apply_search_params(self, requested: dict[str, int]) -> dict[str, int]:
        index_type = self._meta["index_type"]
        search_specs = [s for s in PARAM_SPECS[index_type] if s["stage"] == "search"]
        if not search_specs:
            if requested:
                raise InvalidRequestError("A Flat index has no search parameters.")
            return {}
        spec = search_specs[0]
        unknown = set(requested) - {spec["key"]}
        if unknown:
            raise InvalidRequestError(
                f"Unknown search parameter(s): {', '.join(sorted(unknown))}. "
                f"Use '{spec['key']}'."
            )
        value = requested.get(spec["key"], self._meta["params"][spec["key"]])
        if not spec["min"] <= value <= spec["max"]:
            raise InvalidRequestError(
                f"{spec['label']} must be between {spec['min']} and {spec['max']}."
            )
        if index_type == "ivf":
            if value > self._meta["params"]["nlist"]:
                raise InvalidRequestError("nprobe cannot be larger than nlist.")
            self._index.nprobe = value
        else:
            self._index.hnsw.efSearch = value
        return {spec["key"]: value}

    # ---------- public API ----------

    def info(self) -> dict[str, Any]:
        with self._lock:
            metric = self._meta["metric"]
            index_type = self._meta["index_type"]
            count = len(self._vectors)
            trained = bool(self._index.is_trained)

            notes: list[str] = []
            if metric == "cosine":
                notes.append(
                    "FAISS has no native cosine metric. Vectors are L2-normalized and compared "
                    "with inner product, which gives cosine similarity."
                )
            if metric == "euclidean":
                notes.append(
                    "FAISS computes squared L2 distance internally. Scores shown here are the "
                    "square root, so they match Phase 6. The ranking is the same either way."
                )
            if index_type != "flat":
                notes.append(
                    "Approximate index: results may miss some true nearest neighbours. "
                    "Raise the search parameter to trade speed for recall."
                )
            if index_type == "ivf" and not trained:
                notes.append(
                    f"This IVF index is not trained yet. It needs at least "
                    f"{self._meta['params']['nlist']} vectors (it has {count}) before it can search."
                )
            notes.append(INDEX_TYPE_INFO[index_type]["delete_note"])

            return {
                "name": self._meta["name"],
                "provider": "faiss",
                "model_id": self._meta["model_id"],
                "dimension": self._dimension,
                "metric": metric,
                "index_type": index_type,
                "params": dict(self._meta["params"]),
                "count": count,
                "is_trained": trained,
                "approximate": INDEX_TYPE_INFO[index_type]["approximate"],
                "higher_is_better": HIGHER_IS_BETTER[metric],
                "created_at": self._meta["created_at"],
                "vector_bytes": count * self._dimension * 4,
                "notes": notes,
            }

    def add(
        self, texts: list[str], vectors: np.ndarray, metadatas: list[dict[str, Any]]
    ) -> list[str]:
        with self._lock:
            new = self._prepare(vectors)
            if len(texts) != len(new) or len(metadatas) != len(new):
                raise InvalidRequestError("Texts, vectors and metadata must have the same length.")
            if len(self._vectors) + len(new) > MAX_RECORDS:
                raise InvalidRequestError(
                    f"An index can hold at most {MAX_RECORDS} records in this learning setup."
                )

            start = int(self._meta["next_seq"])
            new_ids = [f"r{start + i}" for i in range(len(new))]
            self._meta["next_seq"] = start + len(new)
            self._meta["ids"].extend(new_ids)
            self._meta["texts"].extend(texts)
            self._meta["metadatas"].extend(metadatas)
            self._vectors = np.ascontiguousarray(np.vstack([self._vectors, new]))

            if self._index.is_trained:
                self._index.add(new)
            else:
                self._build_index()  # IVF: may be able to train now
            self._save()
            return new_ids

    def search(
        self,
        vector: np.ndarray,
        k: int,
        search_params: Optional[dict[str, int]] = None,
        where: Optional[dict[str, Any]] = None,
    ) -> SearchResult:
        if where:
            raise InvalidRequestError(
                "FAISS cannot filter by metadata. Filtering needs a vector database such as Qdrant."
            )
        with self._lock:
            index_type = self._meta["index_type"]
            metric = self._meta["metric"]
            if index_type == "ivf" and not self._index.is_trained:
                raise IndexNotReadyError(
                    f"The IVF index is not trained yet: it needs at least "
                    f"{self._meta['params']['nlist']} vectors and has {len(self._vectors)}. "
                    "Add more records or rebuild it as Flat or HNSW."
                )
            query = self._prepare(np.asarray(vector, dtype=np.float32).reshape(1, -1))
            params_used = self._apply_search_params(search_params or {})

            count = len(self._vectors)
            hits: list[SearchHit] = []
            latency_ms = 0.0
            if count > 0:
                start = time.perf_counter()
                scores, labels = self._index.search(query, min(k, count))
                latency_ms = (time.perf_counter() - start) * 1000
                for rank, (score, label) in enumerate(zip(scores[0], labels[0]), start=1):
                    if label < 0:  # FAISS pads with -1 when it finds fewer than k
                        continue
                    value = float(score)
                    if metric == "euclidean":
                        value = float(np.sqrt(max(value, 0.0)))
                    elif metric == "cosine":
                        value = max(-1.0, min(1.0, value))
                    hits.append(
                        SearchHit(
                            rank=len(hits) + 1,
                            record_id=self._meta["ids"][label],
                            score=round(value, 6),
                            text=self._meta["texts"][label],
                            metadata=self._meta["metadatas"][label],
                        )
                    )
            return SearchResult(
                hits=hits,
                metric=metric,
                higher_is_better=HIGHER_IS_BETTER[metric],
                approximate=INDEX_TYPE_INFO[index_type]["approximate"],
                latency_ms=round(latency_ms, 4),
                params_used=params_used,
            )

    def delete(self, record_ids: list[str]) -> tuple[int, list[str]]:
        with self._lock:
            position = {rid: i for i, rid in enumerate(self._meta["ids"])}
            unique = list(dict.fromkeys(record_ids))
            found = [position[r] for r in unique if r in position]
            missing = [r for r in unique if r not in position]
            if found:
                keep = np.ones(len(self._meta["ids"]), dtype=bool)
                keep[found] = False
                self._vectors = np.ascontiguousarray(self._vectors[keep])
                for key in ("ids", "texts", "metadatas"):
                    self._meta[key] = [x for x, kept in zip(self._meta[key], keep) if kept]
                self._build_index()
                self._save()
            return len(found), missing

    def list_records(self, offset: int, limit: int) -> tuple[int, list[dict[str, Any]]]:
        with self._lock:
            total = len(self._meta["ids"])
            items = []
            for i in range(offset, min(offset + limit, total)):
                items.append(
                    {
                        "id": self._meta["ids"][i],
                        "text": self._meta["texts"][i],
                        "metadata": self._meta["metadatas"][i],
                        "vector_preview": [round(float(x), 4) for x in self._vectors[i][:6]],
                    }
                )
            return total, items

    def rebuild(
        self, index_type: Optional[str], params: Optional[dict[str, int]]
    ) -> dict[str, Any]:
        with self._lock:
            old_type, old_params = self._meta["index_type"], self._meta["params"]
            new_type = index_type or old_type
            if new_type not in INDEX_METRICS:
                raise InvalidRequestError(f"Unknown index type '{new_type}'.")
            _check_metric(new_type, self._meta["metric"])
            source = params if params is not None else (old_params if new_type == old_type else {})
            new_params = validate_params(new_type, source)

            self._meta["index_type"], self._meta["params"] = new_type, new_params
            try:
                self._build_index()
            except Exception:
                self._meta["index_type"], self._meta["params"] = old_type, old_params
                self._build_index()
                raise
            self._save()
        return self.info()


# ======================================================================
# The provider: owns all FAISS indexes stored on disk
# ======================================================================

class FaissProvider(VectorStoreProvider):
    provider_id = "faiss"

    def __init__(self, base_dir: Path):
        self._base = Path(base_dir)
        self._open: dict[str, FaissIndex] = {}
        self._lock = threading.RLock()

    def _path(self, name: str) -> Path:
        if not NAME_PATTERN.match(name):
            raise InvalidRequestError(
                "Index names use lowercase letters, digits, '-' and '_' (1 to 50 characters)."
            )
        path = (self._base / name).resolve()
        if path.parent != self._base.resolve():  # belt and braces against path traversal
            raise InvalidRequestError("Invalid index name.")
        return path

    def status(self) -> dict[str, Any]:
        if faiss is None:
            return {"status": "not_installed", "version": None}
        return {"status": "available", "version": getattr(faiss, "__version__", "unknown")}

    def capabilities(self) -> dict[str, Any]:
        index_types = [
            {
                "id": type_id,
                "label": INDEX_TYPE_INFO[type_id]["label"],
                "summary": INDEX_TYPE_INFO[type_id]["summary"],
                "approximate": INDEX_TYPE_INFO[type_id]["approximate"],
                "requires_training": INDEX_TYPE_INFO[type_id]["requires_training"],
                "metrics": list(INDEX_METRICS[type_id]),
                "params": PARAM_SPECS[type_id],
                "delete_note": INDEX_TYPE_INFO[type_id]["delete_note"],
            }
            for type_id in ("flat", "hnsw", "ivf")
        ]
        return {
            "is_database": False,
            "summary": (
                "FAISS is a similarity-search library from Meta. It stores vectors and finds "
                "neighbours quickly. Texts, metadata, persistence and deletion are provided by "
                "VectorVerse's adapter, not by FAISS."
            ),
            "metadata_filtering": False,
            "persistence": (
                "Provided by the VectorVerse adapter: vectors and metadata are saved under "
                "backend/storage/faiss/ and the index is rebuilt when loaded."
            ),
            "index_types": index_types,
            "limitations": [
                "FAISS is a library, not a database: no server, no users, no built-in text or "
                "metadata storage, and no metadata filtering.",
                "FAISS has no native cosine metric. Cosine = normalized vectors + inner product.",
                "Euclidean: FAISS computes squared L2. Scores shown are square roots.",
                "Manhattan (L1) is offered on the Flat index only.",
                "FAISS HNSW cannot remove vectors. VectorVerse rebuilds the index without them "
                "(for every index type, for simplicity).",
                "IVF must be trained on at least nlist vectors before it can search.",
                "FAISS has many more index types (product quantization, IVFPQ, ...) that "
                "VectorVerse does not expose.",
            ],
        }

    def _load_from_disk(self, name: str) -> FaissIndex:
        directory = self._path(name)
        meta_path = directory / "meta.json"
        vectors_path = directory / "vectors.npy"
        if not meta_path.exists() or not vectors_path.exists():
            raise IndexNotFoundError(f"Index '{name}' does not exist.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        vectors = np.load(vectors_path, allow_pickle=False)
        if vectors.shape != (len(meta["ids"]), meta["dimension"]):
            raise InvalidRequestError(f"Index '{name}' is corrupted (sizes do not match).")
        return FaissIndex(directory, meta, vectors)

    def get_index(self, name: str) -> FaissIndex:
        require_faiss()
        with self._lock:
            index = self._open.get(name)
            if index is None:
                index = self._load_from_disk(name)
                self._open[name] = index
            return index

    def list_indexes(self) -> list[dict[str, Any]]:
        require_faiss()
        if not self._base.exists():
            return []
        infos = []
        for child in sorted(self._base.iterdir()):
            if child.is_dir() and NAME_PATTERN.match(child.name) and (child / "meta.json").exists():
                infos.append(self.get_index(child.name).info())
        return infos

    def create_index(
        self,
        *,
        name: str,
        model_id: str,
        dimension: int,
        metric: str,
        index_type: str,
        params: dict[str, int],
    ) -> FaissIndex:
        require_faiss()
        directory = self._path(name)
        if index_type not in INDEX_METRICS:
            raise InvalidRequestError(f"Unknown index type '{index_type}'.")
        _check_metric(index_type, metric)
        clean = validate_params(index_type, params)
        if dimension < 1:
            raise InvalidRequestError("Dimension must be positive.")

        with self._lock:
            if (directory / "meta.json").exists():
                raise IndexExistsError(f"An index named '{name}' already exists.")
            if len(self.list_indexes()) >= MAX_INDEXES:
                raise InvalidRequestError(f"At most {MAX_INDEXES} indexes are allowed.")
            meta = {
                "name": name,
                "model_id": model_id,
                "dimension": dimension,
                "metric": metric,
                "index_type": index_type,
                "params": clean,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "next_seq": 0,
                "ids": [],
                "texts": [],
                "metadatas": [],
            }
            index = FaissIndex(directory, meta, np.zeros((0, dimension), dtype=np.float32))
            index._save()
            self._open[name] = index
            return index

    def delete_index(self, name: str) -> None:
        directory = self._path(name)
        with self._lock:
            if not (directory / "meta.json").exists():
                raise IndexNotFoundError(f"Index '{name}' does not exist.")
            self._open.pop(name, None)
            shutil.rmtree(directory)