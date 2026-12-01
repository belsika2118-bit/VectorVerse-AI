import os
import numpy as np
import pytest
pytest.importorskip("faiss")

from app.vectorstores import faiss_store as fs  # noqa: E402
from app.vectorstores.base import (  # noqa: E402
    IndexExistsError,
    IndexNotFoundError,
    IndexNotReadyError,
    InvalidRequestError,
)


@pytest.fixture
def provider(tmp_path):
    return fs.FaissProvider(tmp_path)


def make(provider, name="t", metric="cosine", index_type="flat", params=None, dim=2):
    return provider.create_index(
        name=name, model_id="test-model", dimension=dim,
        metric=metric, index_type=index_type, params=params or {},
    )


def add(index, vectors):
    arr = np.array(vectors, dtype=np.float32)
    return index.add([f"text-{i}" for i in range(len(arr))], arr, [{} for _ in arr])


def order(index, query, k=3, **kwargs):
    return [h.text for h in index.search(np.array(query, dtype=np.float32), k, **kwargs).hits]


# ---------- exact search and metrics ----------

# A = [1,0], B = [0,1], C = [10,10]; query = [1,0]
VECTORS = [[1, 0], [0, 1], [10, 10]]


@pytest.mark.parametrize(
    "metric, expected",
    [
        ("cosine", ["text-0", "text-2", "text-1"]),
        ("dot", ["text-2", "text-0", "text-1"]),
        ("euclidean", ["text-0", "text-1", "text-2"]),
        ("manhattan", ["text-0", "text-1", "text-2"]),
    ],
)
def test_flat_ranks_follow_each_metric(provider, metric, expected):
    index = make(provider, name=f"m-{metric}", metric=metric)
    add(index, VECTORS)
    assert order(index, [1, 0]) == expected


def test_euclidean_score_is_a_real_distance_not_squared(provider):
    index = make(provider, metric="euclidean")
    add(index, [[3, 4]])
    hit = index.search(np.array([0, 0], dtype=np.float32), 1).hits[0]
    assert hit.score == pytest.approx(5.0)


def test_cosine_ignores_length(provider):
    index = make(provider, metric="cosine")
    add(index, [[2, 0]])
    hit = index.search(np.array([5, 0], dtype=np.float32), 1).hits[0]
    assert hit.score == pytest.approx(1.0)


# ---------- approximate indexes ----------

def test_hnsw_finds_a_stored_vector(provider):
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(300, 16))
    index = make(provider, metric="euclidean", index_type="hnsw", dim=16,
                 params={"m": 16, "ef_search": 64})
    add(index, vectors)
    assert order(index, vectors[17], k=1) == ["text-17"]


def test_ivf_needs_training_then_works(provider):
    rng = np.random.default_rng(1)
    index = make(provider, metric="euclidean", index_type="ivf", dim=8,
                 params={"nlist": 8, "nprobe": 2})
    add(index, rng.normal(size=(5, 8)))
    assert index.info()["is_trained"] is False
    with pytest.raises(IndexNotReadyError):
        index.search(np.zeros(8, dtype=np.float32), 3)

    index.add(["more"] * 20, rng.normal(size=(20, 8)).astype(np.float32), [{} for _ in range(20)])
    assert index.info()["is_trained"] is True
    assert len(index.search(np.zeros(8, dtype=np.float32), 3).hits) == 3


def test_ivf_probing_every_list_matches_exact_search(provider):
    rng = np.random.default_rng(2)
    vectors = rng.normal(size=(400, 8))
    flat = make(provider, name="flat", metric="euclidean", dim=8)
    ivf = make(provider, name="ivf", metric="euclidean", index_type="ivf", dim=8,
               params={"nlist": 8, "nprobe": 1})
    add(flat, vectors)
    add(ivf, vectors)
    for q in vectors[:5]:
        exact = [h.record_id for h in flat.search(q, 5).hits]
        full = [h.record_id for h in ivf.search(q, 5, {"nprobe": 8}).hits]
        assert exact == full  # nprobe = nlist scans every cluster


# ---------- deletion, persistence, rebuild ----------

@pytest.mark.parametrize("index_type, params", [("flat", {}), ("hnsw", {}), ("ivf", {"nlist": 4})])
def test_delete_works_for_every_index_type(provider, index_type, params):
    rng = np.random.default_rng(3)
    vectors = rng.normal(size=(60, 8))
    index = make(provider, name=f"d-{index_type}", metric="euclidean", index_type=index_type,
                 params=params, dim=8)
    add(index, vectors)
    deleted, missing = index.delete(["r3", "nope"])
    assert (deleted, missing) == (1, ["nope"])
    assert index.info()["count"] == 59
    assert "text-3" not in order(index, vectors[3], k=5)


def test_persistence_roundtrip(provider, tmp_path):
    index = make(provider, name="saved", metric="cosine", index_type="hnsw", dim=3)
    add(index, [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    before = order(index, [1, 0.1, 0], k=3)

    reloaded = fs.FaissProvider(tmp_path).get_index("saved")  # a brand-new provider
    assert reloaded.info()["count"] == 3
    assert order(reloaded, [1, 0.1, 0], k=3) == before


def test_rebuild_switches_index_type(provider):
    rng = np.random.default_rng(4)
    index = make(provider, metric="euclidean", dim=8)
    add(index, rng.normal(size=(50, 8)))
    info = index.rebuild("hnsw", {"m": 8})
    assert info["index_type"] == "hnsw" and info["params"]["m"] == 8
    assert len(index.search(np.zeros(8, dtype=np.float32), 3).hits) == 3


def test_failed_rebuild_keeps_the_old_index(provider):
    index = make(provider, metric="manhattan", dim=2)
    add(index, VECTORS)
    with pytest.raises(InvalidRequestError):
        index.rebuild("hnsw", None)  # manhattan is Flat-only
    assert index.info()["index_type"] == "flat"
    assert order(index, [1, 0]) == ["text-0", "text-1", "text-2"]


# ---------- validation and safety ----------

def test_unsupported_combinations_are_rejected(provider):
    with pytest.raises(InvalidRequestError):
        make(provider, metric="manhattan", index_type="hnsw")
    with pytest.raises(InvalidRequestError):
        make(provider, index_type="hnsw", params={"nprobe": 3})
    with pytest.raises(InvalidRequestError):
        make(provider, index_type="ivf", params={"nlist": 4, "nprobe": 9})


def test_names_are_validated_against_path_traversal(provider):
    for bad in ["../evil", "a/b", "A", "", "x" * 51, "a.b"]:
        with pytest.raises(InvalidRequestError):
            provider.get_index(bad)


def test_duplicate_and_missing_indexes(provider):
    make(provider, name="one")
    with pytest.raises(IndexExistsError):
        make(provider, name="one")
    with pytest.raises(IndexNotFoundError):
        provider.get_index("missing")


def test_vector_validation(provider):
    index = make(provider, metric="cosine", dim=2)
    with pytest.raises(InvalidRequestError):
        add(index, [[1, 2, 3]])  # wrong dimension
    with pytest.raises(InvalidRequestError):
        add(index, [[0, 0]])  # zero vector has no cosine direction
    with pytest.raises(InvalidRequestError):
        add(index, [[float("nan"), 1]])


def test_flat_has_no_search_parameters(provider):
    index = make(provider)
    add(index, VECTORS)
    with pytest.raises(InvalidRequestError):
        index.search(np.array([1, 0], dtype=np.float32), 1, {"ef_search": 5})