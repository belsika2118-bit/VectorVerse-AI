from app.services.history_core import diff, flatten, numeric_metrics


def test_flatten_and_metrics():
    data = {"vector": {"hit_rate": 0.8, "name": "x"}, "ok": True, "list": [3]}
    assert flatten(data) == {"vector.hit_rate": 0.8, "vector.name": "x", "ok": True, "list.0": 3}
    assert numeric_metrics(data) == {"vector.hit_rate": 0.8, "list.0": 3.0}  # no bools, no strings
    assert numeric_metrics(None) == {} and numeric_metrics(float("nan")) == {}


def test_diff_shows_only_differences():
    rows = diff({"k": 5, "alpha": 0.5, "old": 1}, {"k": 5, "alpha": 0.7, "new": 2})
    by_key = {r["key"]: r for r in rows}
    assert set(by_key) == {"alpha", "old", "new"}
    assert by_key["alpha"]["only_in"] is None and by_key["old"]["only_in"] == "a" and by_key["new"]["only_in"] == "b"
    assert diff({"k": 5}, {"k": 5}) == []