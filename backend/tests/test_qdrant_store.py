import numpy as np
import pytest

pytest.importorskip("qdrant_client")

from app.vectorstores import qdrant_store as qs  # noqa: E402
from app.vectorstores.base import (  # noqa: E402
    IndexExistsError,
    IndexNotFoundError,
    InvalidRequestError,
)


@pytest.fixture
def provider(isolated_providers):
    return isolated_providers["qdrant"]


def make(provider, name="test-index", metric="cosine", dim=2, index_type="flat", params=None):
    return provider.create_index(
        name=name, model_id="test-model", dimension=dim,
        metric=metric, index_type=index_type, params=params or {},
    )


def add(index, vectors, metadatas=None):
    arr = np.array(vectors, dtype=np.float32)
    return index.add([f"text-{i}" for i in range(len(arr))], arr,
                     metadatas or [{} for _ in arr])


def order(index, query, k=3, **kwargs):
    return [h.text for h in index.search(np.array(query, dtype=np.float32), k, **kwargs).hits]


VECTORS = [[1, 0], [0, 1], [10, 10]]  # query = [1, 0]


@pytest.mark.parametrize(
    "metric, expected",
    [
        ("cosine", ["text-0", "text-2", "text-1"]),
        ("dot", ["text-2", "text-0", "text-1"]),
        ("euclidean", ["text-0", "text-1", "text-2"]),
        ("manhattan", ["text-0", "text-1", "text-2"]),
    ],
)
def test_ranks_follow_each_metric(provider, metric, expected):
    index = make(provider, name=f"m-{metric}", metric=metric)
    add(index, VECTORS)
    assert order(index, [1, 0]) == expected


def test_euclidean_score_is_a_real_distance(provider):
    index = make(provider, metric="euclidean")
    add(index, [[3, 4]])
    hit = index.search(np.array([0, 0], dtype=np.float32), 1).hits[0]
    assert hit.score == pytest.approx(5.0, rel=1e-3)


def test_payload_filter(provider):
    index = make(provider)
    add(index, [[1, 0], [0.9, 0.1], [0, 1]],
        [{"tag": "a"}, {"tag": "b"}, {"tag": "a", "n": 3}])
    assert order(index, [1, 0], where={"tag": "b"}) == ["text-1"]
    assert set(order(index, [1, 0], where={"tag": "a"})) == {"text-0", "text-2"}
    assert order(index, [1, 0], where={"tag": "a", "n": 3}) == ["text-2"]
    with pytest.raises(InvalidRequestError):
        index.search(np.array([1, 0], dtype=np.float32), 1, where={"x": 1.5})


def test_delete_and_list(provider):
    index = make(provider)
    ids = add(index, [[1, 0], [0, 1], [1, 1]], [{"tag": "x"}, {}, {}])
    assert index.delete([ids[0], "not-a-uuid", "00000000-0000-0000-0000-000000000000"]) == (
        1, ["not-a-uuid", "00000000-0000-0000-0000-000000000000"])
    total, items = index.list_records(0, 10)
    assert total == 2 and len(items) == 2
    assert all(len(i["vector_preview"]) == 2 for i in items)


def test_pagination(provider):
    index = make(provider)
    add(index, [[1, i] for i in range(1, 8)])
    seen = []
    for offset in (0, 3, 6):
        _, items = index.list_records(offset, 3)
        seen += [i["id"] for i in items]
    assert len(seen) == 7 and len(set(seen)) == 7


def test_persistence(provider, isolated_providers, tmp_path):
    index = make(provider, name="saved", dim=3)
    add(index, [[1, 0, 0], [0, 1, 0]])
    provider.close()  # local mode locks its folder
    reopened = qs.QdrantProvider(
        meta_dir=tmp_path / "qdrant-meta", path=tmp_path / "qdrant"
    )
    try:
        info = reopened.get_index("saved").info()
        assert info["count"] == 2 and info["dimension"] == 3 and info["model_id"] == "test-model"
    finally:
        reopened.close()


def test_local_mode_is_honest(provider):
    caps = provider.capabilities()
    assert caps["mode"] == "local"
    assert [t["id"] for t in caps["index_types"]] == ["flat"]
    assert caps["supports_search_params"] is False
    index = make(provider)
    add(index, VECTORS)
    assert index.info()["approximate"] is False
    with pytest.raises(InvalidRequestError):
        index.search(np.array([1, 0], dtype=np.float32), 1, {"ef_search": 10})
    with pytest.raises(InvalidRequestError):
        index.rebuild("flat", None)
    with pytest.raises(InvalidRequestError):
        make(provider, name="h", index_type="hnsw")


def test_names_duplicates_and_validation(provider):
    for bad in ["../evil", "a/b", "A", "", "x" * 51]:
        with pytest.raises(InvalidRequestError):
            provider.get_index(bad)
    make(provider, name="one")
    with pytest.raises(IndexExistsError):
        make(provider, name="one")
    provider.delete_index("one")
    with pytest.raises(IndexNotFoundError):
        provider.get_index("one")
    index = make(provider, name="v", dim=2)
    with pytest.raises(InvalidRequestError):
        add(index, [[1, 2, 3]])
    with pytest.raises(InvalidRequestError):
        add(index, [[0, 0]])