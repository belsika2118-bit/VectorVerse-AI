import numpy as np
import pytest

pytest.importorskip("chromadb")

from app.vectorstores import chroma_store as cs  # noqa: E402
from app.vectorstores.base import (  # noqa: E402
    IndexExistsError,
    IndexNotFoundError,
    InvalidRequestError,
)


@pytest.fixture
def provider(tmp_path):
    return cs.ChromaProvider(tmp_path / "chroma")


def make(provider, name="test-index", metric="cosine", dim=2, params=None):
    return provider.create_index(
        name=name, model_id="test-model", dimension=dim,
        metric=metric, index_type="hnsw", params=params or {},
    )


def add(index, vectors, metadatas=None):
    arr = np.array(vectors, dtype=np.float32)
    metas = metadatas or [{} for _ in arr]
    return index.add([f"text-{i}" for i in range(len(arr))], arr, metas)


def order(index, query, k=3, **kwargs):
    return [h.text for h in index.search(np.array(query, dtype=np.float32), k, **kwargs).hits]


def test_cosine_ranking_and_score(provider):
    index = make(provider)
    add(index, [[1, 0], [0.9, 0.1], [0, 1]])
    result = index.search(np.array([1, 0], dtype=np.float32), 3)
    assert [h.text for h in result.hits] == ["text-0", "text-1", "text-2"]
    assert result.hits[0].score == pytest.approx(1.0, abs=1e-3)


def test_euclidean_score_is_a_real_distance(provider):
    index = make(provider, metric="euclidean")
    add(index, [[3, 4]])
    hit = index.search(np.array([0, 0], dtype=np.float32), 1).hits[0]
    assert hit.score == pytest.approx(5.0, rel=1e-3)


def test_dot_product_prefers_long_vectors(provider):
    index = make(provider, metric="dot")
    add(index, [[1, 0], [10, 10]])
    result = index.search(np.array([1, 0], dtype=np.float32), 2)
    assert [h.text for h in result.hits] == ["text-1", "text-0"]
    assert result.hits[0].score == pytest.approx(10.0, rel=1e-3)


def test_metadata_filter(provider):
    index = make(provider)
    add(index, [[1, 0], [0.9, 0.1], [0, 1]],
        [{"tag": "a"}, {"tag": "b"}, {"tag": "a", "lang": "en"}])
    assert order(index, [1, 0], where={"tag": "b"}) == ["text-1"]
    assert set(order(index, [1, 0], where={"tag": "a"})) == {"text-0", "text-2"}
    assert order(index, [1, 0], where={"tag": "a", "lang": "en"}) == ["text-2"]


def test_metadata_is_returned_without_internal_fields(provider):
    index = make(provider)
    add(index, [[1, 0], [0, 1]], [{"tag": "x"}, {}])
    hits = {h.text: h.metadata for h in index.search(np.array([1, 0], dtype=np.float32), 2).hits}
    assert hits == {"text-0": {"tag": "x"}, "text-1": {}}
    total, items = index.list_records(0, 10)
    assert total == 2 and all("_vv_added_at" not in i["metadata"] for i in items)


def test_delete_is_native(provider):
    index = make(provider)
    ids = add(index, [[1, 0], [0, 1], [1, 1]])
    deleted, missing = index.delete([ids[0], "nope"])
    assert (deleted, missing) == (1, ["nope"])
    assert index.info()["count"] == 2
    assert "text-0" not in order(index, [1, 0], k=3)


def test_persistence(provider, tmp_path):
    index = make(provider, name="saved", dim=3)
    add(index, [[1, 0, 0], [0, 1, 0]])
    reopened = cs.ChromaProvider(tmp_path / "chroma").get_index("saved")
    info = reopened.info()
    assert info["count"] == 2 and info["dimension"] == 3 and info["model_id"] == "test-model"


def test_rebuild_and_search_params_are_refused(provider):
    index = make(provider)
    add(index, [[1, 0], [0, 1]])
    with pytest.raises(InvalidRequestError):
        index.rebuild("hnsw", {"m": 8})
    with pytest.raises(InvalidRequestError):
        index.search(np.array([1, 0], dtype=np.float32), 1, {"ef_search": 10})


def test_unsupported_combinations(provider):
    with pytest.raises(InvalidRequestError):
        make(provider, metric="manhattan")
    with pytest.raises(InvalidRequestError):
        provider.create_index(name="abc", model_id="m", dimension=2, metric="cosine",
                              index_type="ivf", params={})
    with pytest.raises(InvalidRequestError):
        make(provider, params={"nprobe": 3})


def test_names_and_lifecycle(provider):
    for bad in ["ab", "-abc", "abc-", "Abc", "a/b", "x" * 51]:
        with pytest.raises(InvalidRequestError):
            provider.get_index(bad)
    make(provider, name="one")
    with pytest.raises(IndexExistsError):
        make(provider, name="one")
    provider.delete_index("one")
    with pytest.raises(IndexNotFoundError):
        provider.get_index("one")


def test_vector_validation(provider):
    index = make(provider)
    with pytest.raises(InvalidRequestError):
        add(index, [[1, 2, 3]])
    with pytest.raises(InvalidRequestError):
        add(index, [[0, 0]])