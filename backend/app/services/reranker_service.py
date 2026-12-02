"""Cross-encoder reranking. Only models from the allowlist can be loaded."""

import threading
import time
from typing import Any

RERANKER_CATALOG: dict[str, dict[str, Any]] = {
    "cross-encoder/ms-marco-MiniLM-L-6-v2": {
        "label": "MS MARCO MiniLM cross-encoder (English)",
        "max_length": 512,
    },
}


class RerankerError(Exception):
    """Reranking failed. The message is safe to show."""


class UnknownRerankerError(RerankerError):
    pass


class RerankerLoadError(RerankerError):
    pass


_models: dict[str, Any] = {}
_lock = threading.Lock()


def get_reranker(model_id: str) -> Any:
    if model_id not in RERANKER_CATALOG:
        raise UnknownRerankerError(
            f"'{model_id}' is not an allowed reranking model. Allowed: {', '.join(RERANKER_CATALOG)}."
        )
    with _lock:
        if model_id not in _models:
            try:
                from sentence_transformers import CrossEncoder

                _models[model_id] = CrossEncoder(
                    model_id, max_length=RERANKER_CATALOG[model_id]["max_length"]
                )
            except Exception as exc:
                raise RerankerLoadError(
                    "Could not load the reranking model. The first use downloads it, "
                    "so an internet connection is needed."
                ) from exc
        return _models[model_id]


def rerank_scores(query: str, texts: list[str], model_id: str) -> tuple[list[float], float]:
    """Return one score per text (higher = more relevant) and the time taken in ms."""
    model = get_reranker(model_id)
    started = time.perf_counter()
    try:
        scores = model.predict([(query, text) for text in texts], show_progress_bar=False)
    except Exception as exc:
        raise RerankerError("Reranking failed.") from exc
    return [float(s) for s in scores], (time.perf_counter() - started) * 1000