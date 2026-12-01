"""FAISS indexing experiment: Flat vs HNSW vs IVF on a synthetic dataset.

Everything reported here is measured on the machine running the server.
"""

import os
import platform
import threading
import time
from typing import Any

import numpy as np

from app.vectorstores.base import ExperimentBusyError
from app.vectorstores.faiss_store import build_empty_index, require_faiss

# Only one experiment at a time: overlapping runs would distort each other's timings.
_RUN_LOCK = threading.Lock()


def generate_dataset(cfg: Any) -> tuple[np.ndarray, np.ndarray]:
    """Clustered Gaussian data. Same seed = same dataset, so runs are repeatable."""
    rng = np.random.default_rng(cfg.seed)
    centers = rng.normal(0.0, 3.0, size=(cfg.n_clusters, cfg.dimension))

    def draw(count: int) -> np.ndarray:
        assignment = rng.integers(0, cfg.n_clusters, size=count)
        points = centers[assignment] + rng.normal(0.0, 1.0, size=(count, cfg.dimension))
        return np.ascontiguousarray(points, dtype=np.float32)

    data, queries = draw(cfg.n_vectors), draw(cfg.n_queries)
    if cfg.metric == "cosine":  # cosine = normalize + inner product
        data = np.ascontiguousarray(data / np.linalg.norm(data, axis=1, keepdims=True))
        queries = np.ascontiguousarray(queries / np.linalg.norm(queries, axis=1, keepdims=True))
    return data, queries


def measure_latency(index: Any, queries: np.ndarray, k: int, repeats: int) -> tuple[float, float]:
    """Single-query latency in ms: (mean, 95th percentile). A warm-up pass runs first."""
    for query in queries[: min(5, len(queries))]:
        index.search(query.reshape(1, -1), k)
    times: list[float] = []
    for _ in range(repeats):
        for query in queries:
            start = time.perf_counter()
            index.search(query.reshape(1, -1), k)
            times.append((time.perf_counter() - start) * 1000)
    return float(np.mean(times)), float(np.percentile(times, 95))


def recall_at_k(truth: np.ndarray, found: np.ndarray, k: int) -> float:
    """Average fraction of the exact top-k that the approximate search also returned."""
    hits = 0
    for true_row, found_row in zip(truth, found):
        hits += len(set(true_row.tolist()) & {x for x in found_row.tolist() if x >= 0})
    return hits / (len(truth) * k)


def _serialized_mb(index: Any) -> float:
    lib = require_faiss()
    return len(lib.serialize_index(index)) / (1024 * 1024)


def _entry(
    entry_id: str,
    family: str,
    label: str,
    params: dict[str, int],
    build_ms: float,
    avg: float,
    p95: float,
    recall: float,
    size_mb: float,
) -> dict[str, Any]:
    return {
        "id": entry_id,
        "family": family,
        "label": label,
        "params": params,
        "build_ms": round(build_ms, 2),
        "avg_latency_ms": round(avg, 4),
        "p95_latency_ms": round(p95, 4),
        "qps": round(1000.0 / avg, 1) if avg > 0 else 0.0,
        "recall_at_k": round(recall, 4),
        "serialized_mb": round(size_mb, 3),
    }


def _insights(results: list[dict[str, Any]], k: int) -> list[str]:
    flat = results[0]
    notes: list[str] = []
    for family, name in (("hnsw", "HNSW"), ("ivf", "IVF")):
        group = [r for r in results if r["family"] == family]
        if not group:
            continue
        good = [r for r in group if r["recall_at_k"] >= 0.95]
        if good:
            best = min(good, key=lambda r: r["avg_latency_ms"])
            ratio = flat["avg_latency_ms"] / best["avg_latency_ms"]
            if ratio >= 1.1:
                notes.append(
                    f"{name} ({best['label']}) reached recall@{k} = {best['recall_at_k']:.3f} "
                    f"and was {ratio:.1f}x faster than Flat."
                )
            else:
                notes.append(
                    f"{name} reached recall@{k} of at least 0.95 but was not faster than Flat "
                    f"({ratio:.2f}x). At this dataset size exact search is already quick. "
                    "Try more vectors."
                )
        else:
            top = max(group, key=lambda r: r["recall_at_k"])
            notes.append(
                f"No {name} setting reached recall@{k} of 0.95. The best was {top['label']} "
                f"with {top['recall_at_k']:.3f}. Try a larger search parameter."
            )
    notes.append(
        "Higher efSearch / nprobe increases recall and latency together: that is the core "
        "speed vs accuracy trade-off of approximate search."
    )
    return notes


def hardware_info() -> dict[str, Any]:
    lib = require_faiss()
    omp = getattr(lib, "omp_get_max_threads", None)
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "faiss": getattr(lib, "__version__", "unknown"),
        "faiss_threads": omp() if omp else None,
    }


def run_faiss_experiment(cfg: Any) -> dict[str, Any]:
    require_faiss()
    if not _RUN_LOCK.acquire(blocking=False):
        raise ExperimentBusyError(
            "Another experiment is running. Wait for it to finish so timings stay fair."
        )
    started = time.perf_counter()
    try:
        data, queries = generate_dataset(cfg)
        d, k, metric = cfg.dimension, cfg.k, cfg.metric
        results: list[dict[str, Any]] = []
        warnings: list[str] = []

        if cfg.n_vectors < 1000:
            warnings.append(
                "Small dataset: index types barely differ below about 1,000 vectors. "
                "Try 10,000 or more."
            )

        # ---- Flat: the exact ground truth ----
        flat, _ = build_empty_index(d, metric, "flat", {})
        t0 = time.perf_counter()
        flat.add(data)
        flat_build_ms = (time.perf_counter() - t0) * 1000
        _, truth = flat.search(queries, k)
        avg, p95 = measure_latency(flat, queries, k, cfg.repeats)
        results.append(
            _entry("flat", "flat", "Flat (exact)", {}, flat_build_ms, avg, p95, 1.0,
                   _serialized_mb(flat))
        )

        # ---- HNSW: build once, sweep efSearch ----
        if cfg.include_hnsw:
            params = {"m": cfg.hnsw_m, "ef_construction": cfg.hnsw_ef_construction,
                      "ef_search": cfg.hnsw_ef_search[0]}
            hnsw, _q = build_empty_index(d, metric, "hnsw", params)
            t0 = time.perf_counter()
            hnsw.add(data)
            build_ms = (time.perf_counter() - t0) * 1000
            size = _serialized_mb(hnsw)
            for ef in sorted(set(cfg.hnsw_ef_search)):
                hnsw.hnsw.efSearch = ef
                _, found = hnsw.search(queries, k)
                avg, p95 = measure_latency(hnsw, queries, k, cfg.repeats)
                results.append(
                    _entry(f"hnsw-ef{ef}", "hnsw", f"HNSW efSearch={ef}",
                           {**params, "ef_search": ef}, build_ms, avg, p95,
                           recall_at_k(truth, found, k), size)
                )

        # ---- IVF: train + build once, sweep nprobe ----
        if cfg.include_ivf:
            if cfg.n_vectors < 39 * cfg.ivf_nlist:
                warnings.append(
                    f"FAISS recommends at least 39 training vectors per cluster "
                    f"({39 * cfg.ivf_nlist} for nlist={cfg.ivf_nlist}); you have "
                    f"{cfg.n_vectors}. Clustering quality may suffer."
                )
            params = {"nlist": cfg.ivf_nlist, "nprobe": cfg.ivf_nprobe[0]}
            ivf, quantizer = build_empty_index(d, metric, "ivf", params)  # keep quantizer alive
            t0 = time.perf_counter()
            ivf.train(data)
            ivf.add(data)
            build_ms = (time.perf_counter() - t0) * 1000
            size = _serialized_mb(ivf)
            for nprobe in sorted(set(cfg.ivf_nprobe)):
                ivf.nprobe = nprobe
                _, found = ivf.search(queries, k)
                avg, p95 = measure_latency(ivf, queries, k, cfg.repeats)
                results.append(
                    _entry(f"ivf-np{nprobe}", "ivf", f"IVF nprobe={nprobe}",
                           {**params, "nprobe": nprobe}, build_ms, avg, p95,
                           recall_at_k(truth, found, k), size)
                )
            del quantizer

        return {
            "dataset": {
                "n_vectors": cfg.n_vectors, "dimension": d, "n_queries": cfg.n_queries,
                "n_clusters": cfg.n_clusters, "k": k, "metric": metric,
                "seed": cfg.seed, "repeats": cfg.repeats,
            },
            "results": results,
            "insights": _insights(results, k),
            "warnings": warnings,
            "hardware": hardware_info(),
            "total_ms": round((time.perf_counter() - started) * 1000, 1),
        }
    finally:
        _RUN_LOCK.release()