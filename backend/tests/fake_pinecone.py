"""A tiny in-memory stand-in for the Pinecone client, used only in tests."""

from types import SimpleNamespace as NS

import numpy as np


class FakeIndex:
    def __init__(self, metric):
        self.metric = metric
        self.data: dict[str, dict] = {}  # namespace -> {id: (vector, metadata)}

    def _ns(self, namespace):
        assert namespace, "the adapter must always pass an explicit namespace"
        return self.data.setdefault(namespace, {})

    def upsert(self, vectors, namespace=None):
        store = self._ns(namespace)
        for v in vectors:
            store[v["id"]] = (np.array(v["values"], dtype=np.float64), dict(v["metadata"]))

    def query(self, vector, top_k, include_metadata=False, include_values=False,
              filter=None, namespace=None):
        q = np.array(vector, dtype=np.float64)
        scored = []
        for rid, (vec, md) in self._ns(namespace).items():
            if filter and any(md.get(k) != cond["$eq"] for k, cond in filter.items()):
                continue
            if self.metric == "cosine":
                score = float(q @ vec / (np.linalg.norm(q) * np.linalg.norm(vec)))
            elif self.metric == "dotproduct":
                score = float(q @ vec)
            else:  # euclidean: Pinecone documents SQUARED distance
                score = float(((q - vec) ** 2).sum())
            scored.append((score, rid, md))
        scored.sort(key=lambda t: t[0], reverse=self.metric != "euclidean")
        return NS(matches=[NS(id=r, score=s, metadata=m) for s, r, m in scored[:top_k]])

    def fetch(self, ids, namespace=None):
        store = self._ns(namespace)
        return NS(vectors={i: NS(id=i, values=list(store[i][0]), metadata=store[i][1])
                           for i in ids if i in store})

    def delete(self, ids, namespace=None):
        store = self._ns(namespace)
        for i in ids:
            store.pop(i, None)

    def list(self, namespace=None, **kwargs):
        ids = sorted(self._ns(namespace))
        for start in range(0, len(ids), 2):  # tiny pages on purpose
            yield ids[start:start + 2]

    def describe_index_stats(self):
        return NS(namespaces={ns: NS(vector_count=len(s)) for ns, s in self.data.items() if s})


class FakePinecone:
    def __init__(self):
        self.indexes: dict[str, FakeIndex] = {}
        self.created_with: dict[str, dict] = {}

    def list_indexes(self):
        return [NS(name=n) for n in self.indexes]

    def create_index(self, name, dimension, metric, spec):
        self.indexes[name] = FakeIndex(metric)
        self.created_with[name] = {"dimension": dimension, "metric": metric, "spec": spec}

    def describe_index(self, name):
        return NS(host=f"fake-{name}")

    def Index(self, host=None):
        return self.indexes[host.removeprefix("fake-")]

    def delete_index(self, name):
        self.indexes.pop(name, None)