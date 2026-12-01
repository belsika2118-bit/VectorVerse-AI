"""Knows which vector databases exist and which are really integrated."""

import threading
from typing import Any

from app.core.config import get_settings
from app.vectorstores.base import (
    ProviderNotFoundError,
    ProviderNotIntegratedError,
    VectorStoreProvider,
)
from app.vectorstores.faiss_store import FaissProvider
from app.vectorstores.qdrant_store import QdrantProvider

# "integrated" flips to True in the phase that builds the adapter.
PROVIDER_CATALOG: list[dict[str, Any]] = [
    {"provider": "faiss", "label": "FAISS", "kind": "Similarity-search library",
     "integrated": True, "optional": False, "phase": 7,
     "summary": "Meta's library for exact and approximate vector search."},
    {"provider": "chroma", "label": "ChromaDB", "kind": "Embedded vector database",
     "integrated": False, "optional": False, "phase": 8,
     "summary": "Local vector database with collections and metadata filtering."},
    {"provider": "qdrant", "label": "Qdrant", "kind": "Vector database",
     "integrated": True, "optional": False, "phase": 9,
     "summary": "Vector database with payload filtering and collection management."},
    {"provider": "pinecone", "label": "Pinecone", "kind": "Hosted vector database",
     "integrated": False, "optional": True, "phase": 10,
     "summary": "Optional hosted service. Needs an API key in the backend environment."},
]

_providers: dict[str, VectorStoreProvider] = {}
_lock = threading.Lock()


def get_provider(name: str) -> VectorStoreProvider:
    entry = next((p for p in PROVIDER_CATALOG if p["provider"] == name), None)
    if entry is None:
        raise ProviderNotFoundError(f"Unknown vector database '{name}'.")
    if not entry["integrated"]:
        raise ProviderNotIntegratedError(
            f"{entry['label']} is not integrated yet. It is built in Phase {entry['phase']}."
        )
    with _lock:
        if name not in _providers:
            if name == "faiss":
                _providers[name] = FaissProvider(get_settings().faiss_dir)
            elif name == "qdrant":
                settings = get_settings()
                _providers[name] = QdrantProvider(
                    meta_dir=settings.qdrant_meta_dir,
                    path=settings.qdrant_dir,
                    url=settings.qdrant_url,
                    api_key=settings.qdrant_api_key,
                )
        return _providers[name]


def describe_providers() -> list[dict[str, Any]]:
    described = []
    for entry in PROVIDER_CATALOG:
        item: dict[str, Any] = {**entry, "status": "not_integrated", "version": None,
                                "capabilities": None}
        if entry["integrated"]:
            provider = get_provider(entry["provider"])
            status = provider.status()
            item["status"] = status["status"]
            item["version"] = status.get("version")
            item["capabilities"] = provider.capabilities()
        described.append(item)
    return described