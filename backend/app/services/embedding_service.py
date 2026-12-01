"""Embedding generation with Sentence Transformers.

Design rules:
- Only models in MODEL_CATALOG can be loaded (a user must not be able to make
  the server download arbitrary models from the internet).
- The vector dimension is always read from the model's real output.
- Models are loaded lazily and cached, because loading is slow.
"""

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Base class for embedding problems."""


class UnknownModelError(EmbeddingError):
    """The requested model is not in the allowlist."""


class ModelLoadError(EmbeddingError):
    """The model could not be downloaded or loaded."""


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    label: str
    description: str
    approx_size_mb: int
    languages: str


MODEL_CATALOG: dict[str, ModelSpec] = {
    spec.model_id: spec
    for spec in [
        ModelSpec(
            model_id="sentence-transformers/all-MiniLM-L6-v2",
            label="all-MiniLM-L6-v2 (default)",
            description="Small and fast general-purpose English model. A great starting point.",
            approx_size_mb=90,
            languages="English",
        ),
        ModelSpec(
            model_id="BAAI/bge-small-en-v1.5",
            label="bge-small-en-v1.5",
            description="Small English retrieval-oriented model from BAAI.",
            approx_size_mb=130,
            languages="English",
        ),
        ModelSpec(
            model_id="sentence-transformers/all-mpnet-base-v2",
            label="all-mpnet-base-v2",
            description="Larger and usually more accurate English model, but slower and bigger.",
            approx_size_mb=420,
            languages="English",
        ),
        ModelSpec(
            model_id="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            label="paraphrase-multilingual-MiniLM-L12-v2",
            description="Multilingual paraphrase model. Check its model card for the language list.",
            approx_size_mb=470,
            languages="50+ languages",
        ),
    ]
}

_models: dict[str, Any] = {}
_lock = threading.Lock()


def resolve_model_id(model_id: Optional[str]) -> str:
    resolved = model_id or get_settings().embedding_default_model
    if resolved not in MODEL_CATALOG:
        raise UnknownModelError("Unknown model. Choose one of the listed models.")
    return resolved


def is_model_loaded(model_id: str) -> bool:
    return model_id in _models


def get_model(model_id: str) -> Any:
    """Return a cached model, loading (and on first use, downloading) it if needed."""
    if model_id not in MODEL_CATALOG:
        raise UnknownModelError("Unknown model. Choose one of the listed models.")

    with _lock:
        model = _models.get(model_id)
        if model is None:
            # Imported here because importing torch takes several seconds;
            # this keeps API startup fast.
            from sentence_transformers import SentenceTransformer

            try:
                logger.info("Loading embedding model %s", model_id)
                model = SentenceTransformer(model_id)
            except Exception as exc:  # network, disk, corrupted cache...
                logger.exception("Could not load model %s", model_id)
                raise ModelLoadError(
                    "Could not load the model. The first use downloads it, so check "
                    "your internet connection and free disk space, then try again."
                ) from exc
            _models[model_id] = model
        return model


def list_models() -> tuple[str, list[dict[str, Any]]]:
    """Describe the catalog. Dimension is reported only for loaded models."""
    default_id = resolve_model_id(None)
    items: list[dict[str, Any]] = []
    for spec in MODEL_CATALOG.values():
        loaded_model = _models.get(spec.model_id)
        dimension = None
        if loaded_model is not None:
            dimension = int(loaded_model.encode(["x"], show_progress_bar=False).shape[1])
        items.append(
            {
                "model_id": spec.model_id,
                "label": spec.label,
                "description": spec.description,
                "approx_size_mb": spec.approx_size_mb,
                "languages": spec.languages,
                "loaded": loaded_model is not None,
                "dimension": dimension,
            }
        )
    return default_id, items


@dataclass
class EmbeddingBatch:
    model_id: str
    dimension: int
    max_seq_length: Optional[int]
    vectors: np.ndarray  # shape: (number_of_texts, dimension)
    token_counts: list[int]
    model_load_ms: float
    encode_ms: float


def embed_texts(texts: list[str], model_id: Optional[str] = None) -> EmbeddingBatch:
    resolved = resolve_model_id(model_id)

    start = time.perf_counter()
    model = get_model(resolved)
    model_load_ms = (time.perf_counter() - start) * 1000

    start = time.perf_counter()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=False,  # show what the model really outputs
        show_progress_bar=False,
    )
    encode_ms = (time.perf_counter() - start) * 1000

    encoded = model.tokenizer(texts, add_special_tokens=True, truncation=False)
    token_counts = [len(ids) for ids in encoded["input_ids"]]

    max_len = getattr(model, "max_seq_length", None)
    return EmbeddingBatch(
        model_id=resolved,
        dimension=int(vectors.shape[1]),  # read from the real output
        max_seq_length=int(max_len) if max_len else None,
        vectors=np.asarray(vectors, dtype=np.float64),
        token_counts=token_counts,
        model_load_ms=model_load_ms,
        encode_ms=encode_ms,
    )


def cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity: normalize every row, then take dot products.

    This is exactly the idea from Phase 4: for unit vectors, dot product = cosine.
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # avoid dividing by zero for an all-zero vector
    unit = vectors / norms
    return np.clip(unit @ unit.T, -1.0, 1.0)