import numpy as np
import pytest
from fake_pinecone import FakePinecone

from app.vectorstores import pinecone_store as ps
from app.vectorstores.base import (
    IndexExistsError,
    IndexNotFoundError,
    InvalidRequestError,
    ProviderNotConfiguredError,
)


@pytest.fixture
def fake():
    return FakePinecone()


@pytest.fixture
def provider(fake, tmp_path):
    return ps.PineconeProvider(tmp_path / "meta", client=fake)


def make(provider, name="test-index", metric="cosine", dim=2):
    return provider.create_index(
        name=name, model_id="test-model", dimension=dim,
        metric=metric, index_type="managed", params={},
    )


def add(index, vectors, metadatas=None):
    arr = np.array(vectors, dtype=np.float32)
    return index.add([f"text-{i}" for i in range(len(arr))], arr, metadatas or [{} for _ in arr])


def order(index, query, k=3, **kwargs):
    return [h.text for h in index.search(np.array(query, dtype=np.float32), k, **kwargs).hits]


VECTORS = [[1, 0], [0, 1], [10, 10]]  # query = [1, 0]


@pytest.mark.parametrize(
    "metric, expected",
    [
        ("cosine", ["text-0", "text-2", "text-1"]),
        ("dot", ["text-2", "text-0", "text-1"]),
        ("euclidean", ["text-0", "text-1", "text-2"]),
    ],
)
def test_ranks_follow_each_metric(provider, metric, expected):
    index = make(provider, name=f"m-{metric}", metric=metric)
    add(index, VECTORS)
    assert order(index, [1, 0]) == expected


def test_metric_is_translated_for_pinecone(provider, fake):
    make(provider, name="dots", metric="dot")
    assert fake.created_with["dots"]["metric"] == "dotproduct"
    assert fake.created_with["dots"]["spec"] == {"serverless": {"cloud": "aws", "region": "us-east-1"}}


def test_euclidean_squared_score_becomes_a_real_distance(provider):
    index = make(provider, metric="euclidean")
    add(index, [[3, 4]])
    hit = index.search(np.array([0, 0], dtype=np.float32), 1).hits[0]
    assert hit.score == pytest.approx(5.0)


def test_metadata_filter_and_hidden_text_field(provider):
    index = make(provider)
    add(index, [[1, 0], [0.9, 0.1], [0, 1]], [{"tag": "a"}, {"tag": "b"}, {"tag": "a"}])
    assert order(index, [1, 0], where={"tag": "b"}) == ["text-1"]
    hits = index.search(np.array([1, 0], dtype=np.float32), 3).hits
    assert all("_vv_text" not in h.metadata for h in hits)
    assert hits[0].text == "text-0"


def test_delete_reports_missing_ids(provider):
    index = make(provider)
    ids = add(index, [[1, 0], [0, 1], [1, 1]])
    assert index.delete([ids[0], "nope"]) == (1, ["nope"])
    assert index.info()["count"] == 2
    assert "text-0" not in order(index, [1, 0])


def test_records_are_paged(provider):
    index = make(provider)
    add(index, [[1, i] for i in range(1, 8)])
    seen = []
    for offset in (0, 3, 6):
        total, items = index.list_records(offset, 3)
        assert total == 7
        seen += [i["id"] for i in items]
    assert len(seen) == 7 and len(set(seen)) == 7


def test_sidecar_survives_a_new_provider(provider, fake, tmp_path):
    make(provider, name="saved", dim=3)
    reopened = ps.PineconeProvider(tmp_path / "meta", client=fake).get_index("saved")
    info = reopened.info()
    assert info["dimension"] == 3 and info["model_id"] == "test-model"
    assert info["index_type"] == "managed" and info["approximate"] is True


def test_unsupported_things_are_refused(provider):
    with pytest.raises(InvalidRequestError):
        make(provider, metric="manhattan")
    with pytest.raises(InvalidRequestError):
        provider.create_index(name="x1", model_id="m", dimension=2, metric="cosine",
                              index_type="hnsw", params={})
    index = make(provider)
    add(index, VECTORS)
    with pytest.raises(InvalidRequestError):
        index.rebuild("managed", None)
    with pytest.raises(InvalidRequestError):
        index.search(np.array([1, 0], dtype=np.float32), 1, {"ef_search": 5})


def test_names_duplicates_and_limits(provider):
    for bad in ["has_underscore", "Upper", "-lead", "trail-", "../evil", "x" * 46, ""]:
        with pytest.raises(InvalidRequestError):
            provider.get_index(bad)
    make(provider, name="one")
    with pytest.raises(IndexExistsError):
        make(provider, name="one")
    provider.delete_index("one")
    with pytest.raises(IndexNotFoundError):
        provider.get_index("one")
    for i in range(ps.MAX_INDEXES):
        make(provider, name=f"idx-{i}")
    with pytest.raises(InvalidRequestError):
        make(provider, name="one-too-many")


def test_vector_validation(provider):
    index = make(provider)
    with pytest.raises(InvalidRequestError):
        add(index, [[1, 2, 3]])
    with pytest.raises(InvalidRequestError):
        add(index, [[0, 0]])


def test_without_a_key_the_provider_is_not_configured(tmp_path):
    provider = ps.PineconeProvider(tmp_path / "meta", api_key="")
    assert provider.status()["status"] in ("not_configured", "not_installed")
    assert provider.capabilities()["index_types"][0]["id"] == "managed"
    if ps.Pinecone is not None:
        with pytest.raises(ProviderNotConfiguredError):
            provider.list_indexes()